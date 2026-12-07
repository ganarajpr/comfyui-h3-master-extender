"""Tests for audio_token_mlp and audio_final_adaln token-gated audio-only patches."""
import contextlib
import json
import logging
import os
import re
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None

SRC = (Path(__file__).resolve().parents[1] / "pdd_pure_engine.py").read_text()
NS = {
    "contextlib": contextlib,
    "os": os,
    "re": re,
    "torch": torch,
    "json": json,
    "_LOG": logging.getLogger("t"),
    "AUDIO_MOD_TAG": 2,
    "BLOCK_MOD_ORDER": ("shift", "scale", "gate", "shift", "scale", "gate"),
    "_PIH3_LINEAR_FALLBACK_WARNED": False,
}
exec([l for l in SRC.splitlines() if l.startswith("FINAL_LAYER_PARTS = ")][0], NS)
for fn in (
    "parse_chain_overlap_stab", "parse_pih3_adapter_opts",
    "_parse_block_set",
    "_pih3_outside_malloc_graph",
    "_pih3_get_attr",
    "_pih3_base_raw",
    "_pih3_base_tensor",
    "_pih3_step_sigma",
    "_pih3_modality_spans",
    "_pih3_audio_spans",
    "_pih3_minimax_helpers",
    "_pih3_is_quantized_tensor",
    "_pih3_mlp_chunk_size",
    "_pih3_linear_safe",
    "_pih3_base_mlp_chunked",
    "_pih3_pinned_copy",
    "_pih3_to_compute_device",
    "_pih3_lora_factors",
    "_pih3_base_mlp_lowrank",
    "patch_pih3_token_mlps",
    "patch_pih3_audio_token_mlp",
    "patch_pih3_video_token_mlp",
    "edit_pih3_dwd_norm_scale",
    "edit_pih3_dwd_rgb_fold",
    "patch_pih3_audio_final_adaln",
    "_pih3_context_tail_frames",
    "_move_nested_to_cpu",
    "_pih3_text_spans",
    "_pih3_attn_runtime",
    "patch_pih3_text_attn_boost",
):
    s = SRC.index(f"def {fn}")
    ends = [idx for idx in (SRC.find("\ndef ", s + 5), SRC.find("\nclass ", s + 5)) if idx != -1]
    e = min(ends) if ends else len(SRC)
    exec(SRC[s:e], NS)

P = NS["parse_pih3_adapter_opts"]


class FakePatcher:
    def __init__(self, dm):
        self.model = type("M", (), {"diffusion_model": dm})()
        self.object_patches = {}

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj


class AudioTokenGateParseTests(unittest.TestCase):
    def test_audio_token_mlp_parse_defaults_and_clamp(self):
        self.assertEqual(
            P('{"audio_token_mlp": {}}')["audio_token_mlp"],
            {"blocks": "46-49", "mix": 0.0, "sigma_max": 1.0},
        )
        self.assertEqual(
            P('{"audio_token_mlp": {"blocks": "40-49", "mix": -0.5, "sigma_max": 0.7}}')["audio_token_mlp"],
            {"blocks": "40-49", "mix": -0.5, "sigma_max": 0.7},
        )
        self.assertEqual(P('{"audio_token_mlp": {"mix": -5}}')["audio_token_mlp"]["mix"], -2.0)
        self.assertEqual(P('{"audio_token_mlp": {"mix": 5}}')["audio_token_mlp"]["mix"], 1.0)
        for bad in (
            '{"audio_token_mlp": {"blocks": "50"}}',
            '{"audio_token_mlp": {"blocks": ""}}',
            '{"audio_token_mlp": {"sigma_max": 0}}',
            '{"audio_token_mlp": {"sigma_max": 1.2}}',
            '{"audio_token_mlp": {"nope": 1}}',
        ):
            with self.assertRaises(ValueError):
                P(bad)

    def test_audio_final_adaln_parse_defaults_and_validation(self):
        self.assertEqual(
            P('{"audio_final_adaln": {}}')["audio_final_adaln"],
            {"mix": 0.0, "parts": ["scale", "shift"], "sigma_max": 1.0},
        )
        self.assertEqual(
            P('{"audio_final_adaln": {"mix": -0.5, "parts": "shift", "sigma_max": 0.5}}')["audio_final_adaln"],
            {"mix": -0.5, "parts": ["shift"], "sigma_max": 0.5},
        )
        self.assertEqual(P('{"audio_final_adaln": {"mix": -4}}')["audio_final_adaln"]["mix"], -2.0)
        self.assertEqual(P('{"audio_final_adaln": {"mix": 2}}')["audio_final_adaln"]["mix"], 1.0)
        for bad in (
            '{"audio_final_adaln": {"parts": ["gate"]}}',
            '{"audio_final_adaln": {"parts": []}}',
            '{"audio_final_adaln": {"sigma_max": 0}}',
            '{"audio_final_adaln": {"sigma_max": 2.0}}',
            '{"audio_final_adaln": {"bad": true}}',
        ):
            with self.assertRaises(ValueError):
                P(bad)

    def test_blend_pih3_audio_modality_has_no_undefined_chroma(self):
        s = SRC.index("def blend_pih3_audio_modality")
        e = SRC.index("\ndef ", s + 5)
        body = SRC[s:e]
        self.assertNotIn("chroma_channels", body)
        s2 = SRC.index("def edit_pih3_modality")
        e2 = SRC.index("\ndef ", s2 + 5)
        self.assertIn("chans = set(chroma_channels(patched, chroma)) if chroma else None", SRC[s2:e2])

    def test_pih3_recipes_parse_cleanly(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("pih3_recipes", Path(__file__).resolve().parents[1] / "pih3_recipes.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        opt_v2_key = "1.5 DWD 4-step clean audio + balanced look (opt_v2, recommended)"
        opt_v1_key = "1.5 DWD 4-step clean audio + trunk only (opt_v1, no RGB fold)"
        self.assertIn(opt_v2_key, mod.PIH3_RECIPES)
        self.assertIn(opt_v1_key, mod.PIH3_RECIPES)
        o2 = P(mod.PIH3_RECIPES[opt_v2_key])
        self.assertTrue(o2["keep_base_audio_out"])
        self.assertEqual(o2["audio_token_mlp"], {"blocks": "46-49", "mix": -0.4, "sigma_max": 1.0})
        self.assertEqual(o2["audio_final_adaln"], {"mix": 0.35, "parts": ["scale", "shift"], "sigma_max": 1.0})
        self.assertEqual(o2["video_token_mlp"], {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7})
        self.assertEqual(o2["dwd_rgb_fold"], {"contrast": 0.94, "lift": -0.012, "sat": 0.93})
        o1 = P(mod.PIH3_RECIPES[opt_v1_key])
        self.assertEqual(o1["audio_token_mlp"]["mix"], -0.35)
        self.assertNotIn("dwd_rgb_fold", o1)

    def test_visual_opts_parse_and_validation(self):
        self.assertEqual(
            P('{"video_token_mlp": {"blocks": "46-49", "mix": 0.5, "sigma_max": 0.7}}')["video_token_mlp"],
            {"blocks": "46-49", "mix": 0.5, "sigma_max": 0.7},
        )
        self.assertEqual(P('{"dwd_norm_scale": 0.85}')["dwd_norm_scale"], 0.85)
        self.assertEqual(
            P('{"dwd_rgb_fold": {"contrast": 0.88, "lift": 0.025, "sat": 0.92}}')["dwd_rgb_fold"],
            {"contrast": 0.88, "lift": 0.025, "sat": 0.92},
        )
        self.assertEqual(
            P('{"dwd_rgb_fold": {}}')["dwd_rgb_fold"],
            {"contrast": 1.0, "lift": 0.0, "sat": 1.0},
        )
        for bad in (
            '{"video_token_mlp": {"sigma_max": 0}}',
            '{"dwd_norm_scale": 0.1}',
            '{"dwd_norm_scale": 2.5}',
            '{"dwd_rgb_fold": {"contrast": 0.1}}',
            '{"dwd_rgb_fold": {"lift": 0.8}}',
            '{"dwd_rgb_fold": {"sat": -0.1}}',
            '{"dwd_rgb_fold": {"gamma": 1.0}}',
            '{"text_attn_boost": {"blocks": "50"}}',
            '{"text_attn_boost": {"k_scale": 0.1}}',
            '{"text_attn_boost": {"k_scale": 5.0}}',
            '{"text_attn_boost": {"v_scale": 0.0}}',
            '{"text_attn_boost": {"sigma_min": 1.2}}',
            '{"text_attn_boost": {"bad": 1}}',
        ):
            with self.assertRaises(ValueError):
                P(bad)

    def test_text_attn_boost_parse_defaults(self):
        self.assertEqual(
            P('{"text_attn_boost": {}}')["text_attn_boost"],
            {"blocks": "0-20", "k_scale": 1.15, "v_scale": 1.0, "sigma_min": 0.85},
        )
        self.assertEqual(
            P('{"text_attn_boost": {"blocks": "0-16", "k_scale": 1.25, "v_scale": 1.05, "sigma_min": 0.9}}')["text_attn_boost"],
            {"blocks": "0-16", "k_scale": 1.25, "v_scale": 1.05, "sigma_min": 0.9},
        )


@unittest.skipIf(torch is None, "torch not installed here; run with ComfyUI python")
class AudioTokenGateRuntimeTests(unittest.TestCase):
    def _build_block(self, hidden=8, ffn=16, t_dim=6):
        class MockAdaln(nn.Module):
            def __init__(self, expand, modalities):
                super().__init__()
                self.expand = expand
                self.modalities = modalities
                self.hidden = hidden
                self.apply_silu = True
                self.linear = nn.Linear(t_dim, expand * hidden * modalities, bias=True)

            def forward(self, t_emb):
                x = self.linear(F.silu(t_emb))
                x = x.view(x.shape[0] * self.modalities, self.expand * self.hidden)
                return x.chunk(self.expand, dim=-1)

        class MockMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(hidden, ffn * 2, bias=False)
                self.fc2 = nn.Linear(ffn, hidden, bias=False)

            def forward(self, x):
                gate, up = self.fc1(x).chunk(2, dim=-1)
                return self.fc2(F.silu(gate) * up)

        class MockAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(hidden, hidden, bias=False)

            def forward(self, h, rope_freqs=None, transformer_options={}):
                return self.proj(h)

        class MockRMS(nn.Module):
            def forward(self, x):
                return x / (x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt())

        _mod_scale_shift, _mod_gate, _ = NS["_pih3_minimax_helpers"]()

        class MockBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm1 = MockRMS()
                self.norm2 = MockRMS()
                self.attn = MockAttn()
                self.mlp = MockMLP()
                self.adaln_proj = MockAdaln(6, 3)

            def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
                attn = self.attn if attention is None else attention
                s1, sc1, g1, s2, sc2, g2 = self.adaln_proj(t_emb)
                h = _mod_scale_shift(self.norm1(x.clone()), s1, sc1, mod_segments)
                x = _mod_gate(x.clone(), g1, attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
                h = _mod_scale_shift(self.norm2(x), s2, sc2, mod_segments)
                return _mod_gate(x, g2, self.mlp(h), mod_segments)

        return MockBlock()

    def _build_final_layer(self, hidden=8, t_dim=6, vdim=4, adim=3):
        class MockAdaln(nn.Module):
            def __init__(self):
                super().__init__()
                self.expand = 2
                self.modalities = 1
                self.hidden = hidden
                self.apply_silu = True
                self.linear = nn.Linear(t_dim, 2 * hidden, bias=True)

            def forward(self, t_emb):
                x = self.linear(F.silu(t_emb))
                x = x.view(x.shape[0] * self.modalities, self.expand * self.hidden)
                return x.chunk(self.expand, dim=-1)

        class MockRMS(nn.Module):
            def forward(self, x):
                return x / (x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt())

        class MockFinal(nn.Module):
            def __init__(self):
                super().__init__()
                self.video_dim = vdim
                self.norm = MockRMS()
                self.adaln_proj = MockAdaln()
                self.video_out = nn.Linear(hidden, vdim, bias=True)
                self.audio_out = nn.Linear(hidden, adim, bias=True)

            @property
            def pdd_steps(self):
                return self.video_out.weight.shape[0] // self.video_dim

            def _modulate(self, x, shift, scale, seg):
                a, b, row = seg
                return (self.norm(x[a:b]) * (1.0 + scale[row].to(scale.dtype)) + shift[row].to(shift.dtype)).to(torch.float32)

            def forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
                shift, scale = self.adaln_proj(t_emb)
                return [
                    self.video_out(self._modulate(x, shift, scale, video_seg)),
                    self.audio_out(self._modulate(x, shift, scale, audio_seg)),
                ]

        return MockFinal()

    def test_audio_token_mlp_video_exact_and_audio_blended(self):
        torch.manual_seed(0)
        blk = self._build_block()
        base_fc1 = blk.mlp.fc1.weight.detach().clone()
        base_fc2 = blk.mlp.fc2.weight.detach().clone()
        dm = type("DM", (), {"blocks": nn.ModuleList([blk])})()

        # Capture base weights before simulating adapter weight replacement
        patcher_m0 = FakePatcher(dm)
        NS["patch_pih3_audio_token_mlp"](patcher_m0, "0", mix=0.0, sigma_max=1.0)
        patcher_mn05 = FakePatcher(dm)
        NS["patch_pih3_audio_token_mlp"](patcher_mn05, "0", mix=-0.5, sigma_max=1.0)
        patcher_sig = FakePatcher(dm)
        NS["patch_pih3_audio_token_mlp"](patcher_sig, "0", mix=0.0, sigma_max=0.5)

        # Mutate block MLP to distinct adapter weights
        with torch.no_grad():
            ad_fc1 = torch.randn_like(base_fc1)
            ad_fc2 = torch.randn_like(base_fc2)
            blk.mlp.fc1.weight.copy_(ad_fc1)
            blk.mlp.fc2.weight.copy_(ad_fc2)

        x = torch.randn(14, 8)
        t_emb = torch.randn(2, 6)
        # Scalar segments: [0:4] text (row=1), [4:10] video (row=0), [10:14] audio (row=5 -> 5%3==2)
        segs_scalar = [(0, 4, 1), (4, 10, 0), (10, 14, 5)]

        # Reference adapter output and pure-base output (same attention/norm/adaln, only MLP swapped)
        out_ad = blk.forward(x.clone(), t_emb, segs_scalar, None, {"sigmas": torch.tensor([0.8])})
        with torch.no_grad():
            blk.mlp.fc1.weight.copy_(base_fc1)
            blk.mlp.fc2.weight.copy_(base_fc2)
        out_base = blk.forward(x.clone(), t_emb, segs_scalar, None, {"sigmas": torch.tensor([0.8])})
        with torch.no_grad():
            blk.mlp.fc1.weight.copy_(ad_fc1)
            blk.mlp.fc2.weight.copy_(ad_fc2)

        fn_m0 = patcher_m0.object_patches["diffusion_model.blocks.0.forward"]
        fn_mn05 = patcher_mn05.object_patches["diffusion_model.blocks.0.forward"]
        fn_sig = patcher_sig.object_patches["diffusion_model.blocks.0.forward"]

        # mix = 0.0 -> video & text bit-for-bit identical to adapter; audio matches base (fp16 tol)
        out_m0 = fn_m0(x.clone(), t_emb, segs_scalar, None, {"sigmas": torch.tensor([0.8])})
        self.assertTrue(torch.equal(out_m0[:10], out_ad[:10]), "video/text tokens must be bit-for-bit identical")
        self.assertTrue(torch.allclose(out_m0[10:], out_base[10:], atol=1e-2, rtol=1e-2))

        # mix = -0.5 -> video & text bit-for-bit identical; audio = -0.5*ad + 1.5*base
        out_mn05 = fn_mn05(x.clone(), t_emb, segs_scalar, None, {"sigmas": torch.tensor([0.8])})
        self.assertTrue(torch.equal(out_mn05[:10], out_ad[:10]))
        expected_aud = -0.5 * out_ad[10:] + 1.5 * out_base[10:]
        self.assertTrue(torch.allclose(out_mn05[10:], expected_aud, atol=1e-2, rtol=1e-2))

        # sigma_max gating: sigma=0.8 > 0.5 -> untouched adapter; sigma=0.4 <= 0.5 -> base on audio
        out_hi = fn_sig(x.clone(), t_emb, segs_scalar, None, {"sigmas": torch.tensor([0.8])})
        self.assertTrue(torch.equal(out_hi, out_ad))
        out_lo = fn_sig(x.clone(), t_emb, segs_scalar, None, {"sigmas": torch.tensor([0.4])})
        self.assertTrue(torch.equal(out_lo[:10], out_ad[:10]))
        self.assertTrue(torch.allclose(out_lo[10:], out_base[10:], atol=1e-2, rtol=1e-2))

        # Per-token tensor mod_segments with mixed rows
        row_t = torch.tensor([0, 2, 1, 5, 3, 2], dtype=torch.long)  # audio at local indices 1, 3, 5 -> global 5, 7, 9
        segs_tensor = [(0, 4, 0), (4, 10, row_t), (10, 14, 1)]
        out_ad_t = blk.forward(x.clone(), t_emb, segs_tensor, None, {"sigmas": torch.tensor([0.4])})
        with torch.no_grad():
            blk.mlp.fc1.weight.copy_(base_fc1)
            blk.mlp.fc2.weight.copy_(base_fc2)
        out_base_t = blk.forward(x.clone(), t_emb, segs_tensor, None, {"sigmas": torch.tensor([0.4])})
        with torch.no_grad():
            blk.mlp.fc1.weight.copy_(ad_fc1)
            blk.mlp.fc2.weight.copy_(ad_fc2)
        out_m0_t = fn_m0(x.clone(), t_emb, segs_tensor, None, {"sigmas": torch.tensor([0.4])})
        non_aud = [0, 1, 2, 3, 4, 6, 8, 10, 11, 12, 13]
        aud_idx = [5, 7, 9]
        self.assertTrue(torch.equal(out_m0_t[non_aud], out_ad_t[non_aud]))
        self.assertTrue(torch.allclose(out_m0_t[aud_idx], out_base_t[aud_idx], atol=1e-2, rtol=1e-2))

    def test_audio_final_adaln_video_exact_and_audio_blended(self):
        torch.manual_seed(1)
        fl = self._build_final_layer()
        base_w = fl.adaln_proj.linear.weight.detach().clone()
        base_b = fl.adaln_proj.linear.bias.detach().clone()
        dm = type("DM", (), {"final_layer": fl})()

        p_both = FakePatcher(dm)
        NS["patch_pih3_audio_final_adaln"](p_both, mix=0.0, parts=["shift", "scale"], sigma_max=1.0)
        p_half = FakePatcher(dm)
        NS["patch_pih3_audio_final_adaln"](p_half, mix=0.5, parts=["shift", "scale"], sigma_max=1.0)
        p_sig = FakePatcher(dm)
        NS["patch_pih3_audio_final_adaln"](p_sig, mix=0.0, parts=["shift", "scale"], sigma_max=0.5)

        with torch.no_grad():
            ad_w = torch.randn_like(base_w)
            ad_b = torch.randn_like(base_b)
            fl.adaln_proj.linear.weight.copy_(ad_w)
            fl.adaln_proj.linear.bias.copy_(ad_b)

        x = torch.randn(10, 8)
        t_emb = torch.randn(2, 6)
        vseg, aseg = (0, 6, 0), (6, 10, 1)
        grids = (None, None)

        v_ad, a_ad = fl.forward(x, t_emb, vseg, aseg, 0.7, None, grids)
        with torch.no_grad():
            fl.adaln_proj.linear.weight.copy_(base_w)
            fl.adaln_proj.linear.bias.copy_(base_b)
        _, a_base = fl.forward(x, t_emb, vseg, aseg, 0.7, None, grids)
        with torch.no_grad():
            fl.adaln_proj.linear.weight.copy_(ad_w)
            fl.adaln_proj.linear.bias.copy_(ad_b)

        fn_both = p_both.object_patches["diffusion_model.final_layer.forward"]
        fn_half = p_half.object_patches["diffusion_model.final_layer.forward"]
        fn_sig = p_sig.object_patches["diffusion_model.final_layer.forward"]

        v0, a0 = fn_both(x, t_emb, vseg, aseg, 0.7, None, grids)
        self.assertTrue(torch.equal(v0, v_ad), "video_out must be bit-for-bit identical")
        self.assertTrue(torch.allclose(a0, a_base, atol=1e-5))

        v5, a5 = fn_half(x, t_emb, vseg, aseg, 0.7, None, grids)
        self.assertTrue(torch.equal(v5, v_ad))
        self.assertTrue(torch.allclose(a5, 0.5 * a_ad + 0.5 * a_base, atol=1e-5))

        # sigma_max gating
        vhi, ahi = fn_sig(x, t_emb, vseg, aseg, 0.7, None, grids)
        self.assertTrue(torch.equal(vhi, v_ad))
        self.assertTrue(torch.equal(ahi, a_ad))
        vlo, alo = fn_sig(x, t_emb, vseg, aseg, 0.3, None, grids)
        self.assertTrue(torch.equal(vlo, v_ad))
        self.assertTrue(torch.allclose(alo, a_base, atol=1e-5))

    def test_audio_and_video_token_mlp_compose_on_same_block(self):
        torch.manual_seed(2)
        blk = self._build_block()
        base_fc1 = blk.mlp.fc1.weight.detach().clone()
        base_fc2 = blk.mlp.fc2.weight.detach().clone()
        dm = type("DM", (), {"blocks": nn.ModuleList([blk])})()

        patcher = FakePatcher(dm)
        NS["patch_pih3_token_mlps"](
            patcher,
            audio_cfg={"blocks": "0", "mix": -0.5, "sigma_max": 1.0},
            video_cfg={"blocks": "0", "mix": 0.5, "sigma_max": 0.70},
        )

        with torch.no_grad():
            ad_fc1 = torch.randn_like(base_fc1)
            ad_fc2 = torch.randn_like(base_fc2)
            blk.mlp.fc1.weight.copy_(ad_fc1)
            blk.mlp.fc2.weight.copy_(ad_fc2)

        x = torch.randn(14, 8)
        t_emb = torch.randn(2, 6)
        segs = [(0, 4, 1), (4, 10, 0), (10, 14, 5)]  # text, video, audio

        out_ad = blk.forward(x.clone(), t_emb, segs, None, {"sigmas": torch.tensor([0.9])})
        with torch.no_grad():
            blk.mlp.fc1.weight.copy_(base_fc1)
            blk.mlp.fc2.weight.copy_(base_fc2)
        out_base = blk.forward(x.clone(), t_emb, segs, None, {"sigmas": torch.tensor([0.9])})
        with torch.no_grad():
            blk.mlp.fc1.weight.copy_(ad_fc1)
            blk.mlp.fc2.weight.copy_(ad_fc2)

        fn = patcher.object_patches["diffusion_model.blocks.0.forward"]

        # At sigma=0.9 (> 0.70): audio blended (-0.5), video & text bit-for-bit untouched
        out_s9 = fn(x.clone(), t_emb, segs, None, {"sigmas": torch.tensor([0.9])})
        self.assertTrue(torch.equal(out_s9[:10], out_ad[:10]))
        self.assertTrue(torch.allclose(out_s9[10:], -0.5 * out_ad[10:] + 1.5 * out_base[10:], atol=1e-2, rtol=1e-2))

        # At sigma=0.6667 (<= 0.70): text untouched, video blended (0.5), audio blended (-0.5)
        out_s6 = fn(x.clone(), t_emb, segs, None, {"sigmas": torch.tensor([0.6667])})
        self.assertTrue(torch.equal(out_s6[:4], out_ad[:4]))
        self.assertTrue(torch.allclose(out_s6[4:10], 0.5 * out_ad[4:10] + 0.5 * out_base[4:10], atol=1e-2, rtol=1e-2))
        self.assertTrue(torch.allclose(out_s6[10:], -0.5 * out_ad[10:] + 1.5 * out_base[10:], atol=1e-2, rtol=1e-2))

    def test_lowrank_base_path_matches_dense_base_path(self):
        """A block whose adapter is a plain LoRA: the low-rank base path (patched layers minus the LoRA term) gives the same
        output as the dense path that runs the stored base weights."""
        torch.manual_seed(4)
        blk = self._build_block()
        base_fc1 = blk.mlp.fc1.weight.detach().clone()
        base_fc2 = blk.mlp.fc2.weight.detach().clone()
        dm = type("DM", (), {"blocks": nn.ModuleList([blk])})()
        r = 3

        class Lora:
            name = "lora"
            def __init__(self, up, down, alpha):
                self.weights = (up, down, alpha, None, None, None)

        u1, d1 = torch.randn(base_fc1.shape[0], r), torch.randn(r, base_fc1.shape[1])
        u2, d2 = torch.randn(base_fc2.shape[0], r), torch.randn(r, base_fc2.shape[1])
        alpha, strength = 1.5, 0.8
        cfgs = dict(audio_cfg={"blocks": "0", "mix": -0.4, "sigma_max": 1.0}, video_cfg={"blocks": "0", "mix": 0.5, "sigma_max": 0.7})

        dense = FakePatcher(dm)  # no .patches -> dense base-weight path
        NS["patch_pih3_token_mlps"](dense, **cfgs)
        lowrank = FakePatcher(dm)
        lowrank.patches = {"diffusion_model.blocks.0.mlp.fc1.weight": [(strength, Lora(u1, d1, alpha), 1.0, None, None)],
                           "diffusion_model.blocks.0.mlp.fc2.weight": [(strength, Lora(u2, d2, alpha), 1.0, None, None)]}
        NS["patch_pih3_token_mlps"](lowrank, **cfgs)
        # a "set" (full replacement) patch is not low-rank: dense path
        setp = FakePatcher(dm)
        setp.patches = {"diffusion_model.blocks.0.mlp.fc1.weight": [(1.0, ("set", (base_fc1,)), 1.0, None, None)]}
        self.assertIsNone(NS["_pih3_lora_factors"](setp, "blocks.0.mlp.fc1.weight"))

        with torch.no_grad():  # the adapter-patched weights the model would run with
            blk.mlp.fc1.weight.copy_(base_fc1 + strength * alpha / r * (u1 @ d1))
            blk.mlp.fc2.weight.copy_(base_fc2 + strength * alpha / r * (u2 @ d2))

        x = torch.randn(14, 8)
        t_emb = torch.randn(2, 6)
        row_t = torch.tensor([0, 2, 1, 5, 3, 2], dtype=torch.long)
        for segs in ([(0, 4, 1), (4, 10, 0), (10, 14, 5)], [(0, 4, 0), (4, 10, row_t), (10, 14, 1)]):
            for sig in (0.9, 0.6667):
                opts = {"sigmas": torch.tensor([sig])}
                out_d = dense.object_patches["diffusion_model.blocks.0.forward"](x.clone(), t_emb, segs, None, opts)
                out_l = lowrank.object_patches["diffusion_model.blocks.0.forward"](x.clone(), t_emb, segs, None, opts)
                self.assertTrue(torch.allclose(out_l, out_d, atol=2e-2, rtol=2e-2), (segs, sig, (out_l - out_d).abs().max()))

    def test_dwd_norm_scale_exact(self):
        torch.manual_seed(3)
        hidden, t_dim = 16, 8
        w = torch.randn(2 * hidden, t_dim)
        b = torch.randn(2 * hidden)
        sd_orig = {"dwd_norm_out.linear.weight": w.clone(), "dwd_norm_out.linear.bias": b.clone()}
        sd_edit = {"dwd_norm_out.linear.weight": w.clone(), "dwd_norm_out.linear.bias": b.clone()}
        g = 0.85
        NS["edit_pih3_dwd_norm_scale"](sd_edit, g)

        t_emb = torch.randn(3, t_dim)
        x = torch.randn(5, hidden)
        ln_x = F.layer_norm(x, (hidden,), eps=1e-6)

        s0, sh0 = F.linear(F.silu(t_emb), sd_orig["dwd_norm_out.linear.weight"], sd_orig["dwd_norm_out.linear.bias"]).chunk(2, dim=-1)
        s1, sh1 = F.linear(F.silu(t_emb), sd_edit["dwd_norm_out.linear.weight"], sd_edit["dwd_norm_out.linear.bias"]).chunk(2, dim=-1)

        self.assertTrue(torch.allclose(sh1, sh0, atol=1e-6))
        self.assertTrue(torch.allclose(1.0 + s1, g * (1.0 + s0), atol=1e-5))
        y_expected = ln_x * (g * (1.0 + s0[1])) + sh0[1]
        y_actual = ln_x * (1.0 + s1[1]) + sh1[1]
        self.assertTrue(torch.allclose(y_actual, y_expected, atol=1e-5))

    def test_dwd_rgb_fold_exact(self):
        torch.manual_seed(4)
        D = 12
        # Mirror sol_h3.py exact shapes: first_frame (3*256), proj_out (3*1024)
        sd_orig = {
            "dwd_pixel_refiner.first_frame_proj_out.weight": torch.randn(3 * 256, D),
            "dwd_pixel_refiner.first_frame_proj_out.bias": torch.randn(3 * 256),
            "dwd_pixel_refiner.proj_out.weight": torch.randn(3 * 1024, D),
            "dwd_pixel_refiner.proj_out.bias": torch.randn(3 * 1024),
        }
        sd_fold = {k: v.clone() for k, v in sd_orig.items()}
        contrast, lift, sat = 0.88, 0.025, 0.92
        NS["edit_pih3_dwd_rgb_fold"](sd_fold, contrast=contrast, lift=lift, sat=sat)

        mean = torch.tensor((-0.03, -0.088, -0.188)).view(1, 3, 1)
        std = torch.tensor((0.458, 0.448, 0.45)).view(1, 3, 1)
        lw = torch.tensor((0.2126, 0.7152, 0.0722))
        m_sat = sat * torch.eye(3) + (1.0 - sat) * torch.ones(3, 1) * lw[None, :]

        y_in = torch.randn(5, D)
        for prefix, k_pix in (("dwd_pixel_refiner.first_frame_proj_out", 256), ("dwd_pixel_refiner.proj_out", 1024)):
            raw_orig = F.linear(y_in, sd_orig[f"{prefix}.weight"], sd_orig[f"{prefix}.bias"]).view(5, 3, k_pix)
            raw_fold = F.linear(y_in, sd_fold[f"{prefix}.weight"], sd_fold[f"{prefix}.bias"]).view(5, 3, k_pix)
            rgb_orig = 0.5 * (raw_orig * std + mean + 1.0)
            rgb_fold = 0.5 * (raw_fold * std + mean + 1.0)
            rgb_exp = contrast * torch.einsum("ij,njk->nik", m_sat, rgb_orig - 0.5) + 0.5 + lift
            self.assertTrue(torch.allclose(rgb_fold, rgb_exp, atol=1e-5), f"mismatch on {prefix}")

    def test_text_attn_boost_post_knorm_and_sigma_gate(self):
        torch.manual_seed(7)
        hidden, heads, head_dim = 8, 2, 4

        class MockRMS(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(head_dim))
                self.eps = 1e-6

            def forward(self, x):
                return (x / (x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt())) * self.weight

        class MockAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.heads = heads
                self.head_dim = head_dim
                self.qkv_proj = nn.Linear(hidden, hidden * 3, bias=False)
                self.q_norm = MockRMS()
                self.k_norm = MockRMS()
                self.out_proj = nn.Linear(hidden, hidden, bias=False)
                self.comfy_attention = None

        blk = type("Blk", (), {"attn": MockAttn()})()
        dm = type("DM", (), {"blocks": [blk]})()
        p_ref = FakePatcher(dm)
        NS["patch_pih3_text_attn_boost"](p_ref, "0", k_scale=1.0, v_scale=1.0, sigma_min=0.85)
        p_boost = FakePatcher(dm)
        NS["patch_pih3_text_attn_boost"](p_boost, "0", k_scale=1.25, v_scale=1.10, sigma_min=0.85)

        fn_ref = p_ref.object_patches["diffusion_model.blocks.0.attn.forward"]
        fn_boost = p_boost.object_patches["diffusion_model.blocks.0.attn.forward"]

        layout = type("L", (), {"segments": [(0, 3, "text"), (3, 7, "audio"), (7, 12, "video")]})()
        x = torch.randn(12, hidden)

        def run_and_capture(fn, sigma_val):
            cap = {}
            def _ov(orig, q, k, v, h, **kw):
                cap["q"] = getattr(q, "tensor", q).detach().clone()
                cap["k"] = getattr(k, "tensor", k).detach().clone()
                cap["v"] = getattr(v, "tensor", v).detach().clone()
                return orig(q, k, v, h, **kw)
            opts = {"sigmas": torch.tensor([sigma_val]), "minimax_h3_layout": layout, "optimized_attention_override": _ov}
            out = fn(x, rope_freqs=None, transformer_options=opts)
            return out, cap

        out_ref_hi, cap_ref_hi = run_and_capture(fn_ref, 0.90)
        out_b_hi, cap_b_hi = run_and_capture(fn_boost, 0.90)
        self.assertTrue(torch.equal(cap_b_hi["q"], cap_ref_hi["q"]))
        self.assertTrue(torch.allclose(cap_b_hi["k"][:, :, :3, :], 1.25 * cap_ref_hi["k"][:, :, :3, :], atol=1e-5))
        self.assertTrue(torch.equal(cap_b_hi["k"][:, :, 3:, :], cap_ref_hi["k"][:, :, 3:, :]))
        self.assertTrue(torch.allclose(cap_b_hi["v"][:, :, :3, :], 1.10 * cap_ref_hi["v"][:, :, :3, :], atol=1e-5))
        self.assertTrue(torch.equal(cap_b_hi["v"][:, :, 3:, :], cap_ref_hi["v"][:, :, 3:, :]))
        self.assertFalse(torch.equal(out_b_hi, out_ref_hi))

        # Below sigma_min (step 4: 0.6667 < 0.85) -> completely inactive, bit-for-bit identical
        out_ref_lo, cap_ref_lo = run_and_capture(fn_ref, 0.6667)
        out_b_lo, cap_b_lo = run_and_capture(fn_boost, 0.6667)
        self.assertTrue(torch.equal(cap_b_lo["k"], cap_ref_lo["k"]))
        self.assertTrue(torch.equal(cap_b_lo["v"], cap_ref_lo["v"]))
        self.assertTrue(torch.equal(out_b_lo, out_ref_lo))


class Pih3SpeedOptTests(unittest.TestCase):
    def test_context_tail_frames_trims_to_context_length(self):
        fn = NS["_pih3_context_tail_frames"]
        # 15s clip: total_t=107 (107 % 5 == 2), DWD tail=39 frames (12 steps)
        self.assertEqual(fn(107, 39, 22), 22)
        self.assertEqual(fn(107, 39, 5), 5)
        self.assertEqual(fn(107, 39, 39), 39)
        self.assertEqual(fn(107, 39, None), 39)
        self.assertEqual(fn(107, 39, 56), 39)  # capped to available tail
        # Phase mismatch (total_t=108 -> (108 - 7) % 5 != 0): stays at tail_frames
        self.assertEqual(fn(108, 39, 22), 39)

    def test_ff_chunk_stays_at_27k_sweet_spot(self):
        import math
        self.assertIn("FF_TOKENS_PER_CHUNK = 27000", SRC)
        self.assertEqual(math.ceil(98440 / 27000), 4)

    def test_pending_preencode_indices_skips_cached_prefix(self):
        msrc = (Path(__file__).resolve().parents[1] / "master_node.py").read_text()
        s = msrc.index("def _pending_preencode_indices(")
        e = msrc.index("\ndef ", s + 5)
        mns = {}
        # Stub _clip_fingerprint to deterministic hash of (prev_fp, prompt, seed)
        def fake_fp(prev_fp, cfg, seed, *args, **kwargs):
            return f"{prev_fp}|{cfg.get('prompt')}|{seed}"
        mns["_clip_fingerprint"] = fake_fp
        exec(msrc[s:e], mns)
        fn = mns["_pending_preencode_indices"]

        clips = [
            {"prompt": "clip1", "seed": 1, "validated": True},
            {"prompt": "clip2", "seed": 2, "validated": False},
            {"prompt": "clip3", "seed": 3, "validated": False},
        ]
        fp0 = fake_fp(None, clips[0], 1)
        fp1 = fake_fp(fp0, clips[1], 2)
        fp2 = fake_fp(fp1, clips[2], 3)

        # Nothing on disk -> all 3 pending
        self.assertEqual(fn(clips, 0, [], None, True, False, "off", False), [0, 1, 2])
        # Clip 0 cached -> Clips 1 and 2 pending
        self.assertEqual(fn(clips, 1, [fp0], None, True, False, "off", False), [1, 2])
        # Clips 0 and 1 cached, clip 2 changed -> only [2]
        self.assertEqual(fn(clips, 3, [fp0, fp1, "stale"], None, True, False, "off", False), [2])
        # All 3 cached -> []
        self.assertEqual(fn(clips, 3, [fp0, fp1, fp2], None, True, False, "off", False), [])
        # Clip 0 changed -> entire downstream chain [0, 1, 2]
        self.assertEqual(fn(clips, 3, ["stale", fp1, fp2], None, True, False, "off", False), [0, 1, 2])

    @unittest.skipIf(torch is None, "torch not installed")
    def test_quantized_pinned_copy_preserves_int8_and_matches_dequant(self):
        import dataclasses

        @dataclasses.dataclass(frozen=True)
        class FakeParams:
            scale: torch.Tensor
            orig_dtype: torch.dtype
            orig_shape: tuple

            def _tensor_fields(self):
                return ["scale"]

            def to_device(self, dev):
                return FakeParams(self.scale.to(dev), self.orig_dtype, self.orig_shape)

        class FakeQT:
            def __init__(self, qdata, layout_cls, params):
                self._qdata = qdata
                self._layout_cls = layout_cls
                self._params = params
                self.dtype = params.orig_dtype
                self.shape = params.orig_shape

            def dequantize(self):
                return self._qdata.float() * self._params.scale

        torch.manual_seed(7)
        q1 = torch.randint(-120, 120, (16, 8), dtype=torch.int8)
        s1 = torch.rand(16, 1) * 0.05 + 0.01
        qt1 = FakeQT(q1, "FakeInt8", FakeParams(s1, torch.float32, (16, 8)))
        q2 = torch.randint(-120, 120, (8, 8), dtype=torch.int8)
        s2 = torch.rand(8, 1) * 0.05 + 0.01
        qt2 = FakeQT(q2, "FakeInt8", FakeParams(s2, torch.float32, (8, 8)))

        p1 = NS["_pih3_pinned_copy"](qt1)
        p2 = NS["_pih3_pinned_copy"](qt2)
        self.assertTrue(NS["_pih3_is_quantized_tensor"](p1))
        self.assertEqual(p1._qdata.dtype, torch.int8)
        self.assertEqual(p1._qdata.nbytes, q1.numel())  # 1 byte/elem vs 2 bytes/elem fp16
        # Must not alias original qdata
        q1.zero_()
        self.assertGreater(int(p1._qdata.abs().sum()), 0)

        w1_cpu = NS["_pih3_to_compute_device"](p1, torch.device("cpu"), torch.float32)
        w2_cpu = NS["_pih3_to_compute_device"](p2, torch.device("cpu"), torch.float32)
        x = torch.randn(10, 8)
        out_opt = NS["_pih3_base_mlp_chunked"](x, w1_cpu, None, w2_cpu, None, chunk=4)
        out_ref = NS["_pih3_base_mlp_chunked"](x, p1.dequantize(), None, p2.dequantize(), None, chunk=100)
        self.assertTrue(torch.allclose(out_opt, out_ref, atol=1e-6))

        # Test _move_nested_to_cpu preserves nested structure
        nested = {"out_p1": ([{"k": x}], (x,)), "neg_p1": None}
        moved = NS["_move_nested_to_cpu"](nested)
        self.assertEqual(moved["neg_p1"], None)
        self.assertTrue(torch.equal(moved["out_p1"][0][0]["k"], x))


if __name__ == "__main__":
    unittest.main()
