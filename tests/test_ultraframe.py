"""UltraFrame DWD (Ref2VA) integration: versions / steps / schedules, adapter_json parsing, the 70/30 rank-concat merge, the
closed-loop overlap stabilizer and the boundary crossfade. Helpers are exec'd from the engine source (no ComfyUI needed);
uf_overlap is pure torch / numpy and is loaded from its file."""
import ast
import importlib.util
import json
import logging
import re
import sys
import time
import types
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "pdd_pure_engine.py").read_text(encoding="utf-8")
UF = "UltraFrame DWD (Ref2VA)"
OTHERS = ("1.0 DWD", "1.5 DWD", "1.5 LoRA (Kijai, VAE decode)", "1.0 LoRA (Kijai, VAE decode)")

_spec = importlib.util.spec_from_file_location("uf_overlap", ROOT / "uf_overlap.py")
ufo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ufo)


def _ns():
    tree = ast.parse(SRC)
    names = {"PIH3_STEPS", "PIH3_SCHEDULE", "PIH3_SCHEDULE_15", "PIH3_SCHEDULE_ULTRAFRAME", "PIH3_VERSION_ULTRAFRAME",
             "PIH3_VERSION_DEFAULT", "PIH3_VERSIONS", "UF_DEFAULT_CHAIN_STAB", "PIH3_UF_SHIFT_AUDIO", "PIH3_DEFAULT_SHIFT_AUDIO", "FINAL_LAYER_PARTS",
             "PIH3_AUDIO_FIRST_DEFAULTS", "PIH3_AUDIO_POST_DEFAULTS", "PIH3_AUDIO_POST_PRECISIONS", "PIH3_AUDIO_POST_BACKENDS",
             "_AP_KV_D", "_AP_KV_BLOCKS", "_AP_KV_AUDIO_ROWS", "_AP_KV_TEXT_ROWS_FALLBACK"}
    funcs = {"check_pih3_steps", "check_pih3_version", "pih3_is_ultraframe", "pih3_steps_for", "pih3_shift_audio_for",
             "pih3_adapter_file", "pih3_raw_ts", "pih3_sigmas", "pih3_tail_sigmas", "check_pih3_tail", "parse_chain_overlap_stab",
             "parse_pih3_adapter_opts", "blend_pih3_adapters", "_parse_block_set", "_parse_chroma", "parse_pih3_audio_first",
             "parse_pih3_audio_post"}
    body = [n for n in tree.body
            if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name in funcs)]
    ns = {"torch": torch, "re": re, "json": json, "os": __import__("os"), "contextlib": __import__("contextlib"),
          "_LOG": logging.getLogger("test_ultraframe"), "AUDIO_MOD_TAG": 2,
          "BLOCK_MOD_ORDER": ("shift", "scale", "gate", "shift", "scale", "gate")}
    exec(compile(ast.Module(body=body, type_ignores=[]), "pdd_pure_engine.py", "exec"), ns)
    return ns


NS = _ns()


class Versions(unittest.TestCase):
    def test_steps_and_schedules(self):
        self.assertEqual(NS["PIH3_STEPS"], (2, 3, 4))
        self.assertEqual(NS["PIH3_SCHEDULE_ULTRAFRAME"], {2: (0.0, 0.93, 0.85), 3: (0.0, 0.96, 0.45), 4: (0.0, 0.96, 0.70)})
        files, schedule = NS["PIH3_VERSIONS"][UF]
        self.assertEqual(files, {s: "DWD_Ultraframe.safetensors" for s in (2, 3, 4)})
        self.assertIs(schedule, NS["PIH3_SCHEDULE_ULTRAFRAME"])
        self.assertTrue(NS["pih3_is_ultraframe"](UF))
        for v in OTHERS + ("", None):
            self.assertFalse(NS["pih3_is_ultraframe"](v))

    def test_ultraframe_accepts_2_3_4_and_everything_else_rejects_3(self):
        check, adapter = NS["check_pih3_steps"], NS["pih3_adapter_file"]
        for s in (2, 3, 4):
            self.assertEqual(check(s, UF), s)
            self.assertEqual(adapter(s, UF), "DWD_Ultraframe.safetensors")
        for v in OTHERS:
            self.assertEqual(NS["pih3_steps_for"](v), (2, 4))
            for ok in (2, 4):
                self.assertEqual(check(ok, v), ok)
            with self.assertRaises(ValueError):
                check(3, v)
            with self.assertRaises(ValueError):
                adapter(3, v)
        with self.assertRaises(ValueError):
            check(5, UF)
        with self.assertRaises(ValueError):
            check(1, UF)

    def test_raw_ts_follow_the_pi_flow_scheduler_formula(self):
        for steps, (_, mx, fs) in NS["PIH3_SCHEDULE_ULTRAFRAME"].items():
            want = torch.linspace(mx, mx * fs / (steps - 1 + fs), steps).tolist()
            self.assertEqual(NS["pih3_raw_ts"](steps, UF), want)
        # 3 steps: 0.96, then half way to 0.96*0.45/2.45
        ts = NS["pih3_raw_ts"](3, UF)
        self.assertAlmostEqual(ts[0], 0.96)
        self.assertAlmostEqual(ts[-1], 0.96 * 0.45 / 2.45, places=6)
        with self.assertRaises(ValueError):
            NS["pih3_raw_ts"](3, "1.5 DWD")

    def test_sigmas_pass_the_ultraframe_schedule_to_the_scheduler(self):
        calls = []

        class Sched:
            def get_sigmas(self, model, steps, a, b, c):
                calls.append((steps, a, b, c))
                return ([1.0],)
        for steps in (2, 3, 4):
            NS["pih3_sigmas"](Sched, object(), steps, UF)
        self.assertEqual(calls, [(2, 0.0, 0.93, 0.85), (3, 0.0, 0.96, 0.45), (4, 0.0, 0.96, 0.70)])

    def test_two_pass_split_points(self):
        grid4 = [0.9965, 0.9656, 0.9045, 0.7270, 0.0]
        self.assertEqual(NS["pih3_tail_sigmas"](grid4, 1), [0.7270, 0.0])
        self.assertEqual(grid4[:3 + 1], [0.9965, 0.9656, 0.9045, 0.7270])     # pass 1 of 3+1: first k = 4 - 1 steps
        grid3 = [0.9965, 0.9404, 0.7198, 0.0]
        self.assertEqual(NS["pih3_tail_sigmas"](grid3, 1), [0.7198, 0.0])
        self.assertEqual(grid3[:2 + 1], [0.9965, 0.9404, 0.7198])             # 2+1

    def test_audio_shift_is_derived_from_the_version(self):
        self.assertEqual(NS["pih3_shift_audio_for"](UF), 6.0)
        for v in OTHERS:
            self.assertEqual(NS["pih3_shift_audio_for"](v), 3.0)

    def test_node_wiring(self):
        node = (ROOT / "master_node.py").read_text(encoding="utf-8")
        for name in ("pih3_steps", "pih3_refine_steps"):
            self.assertRegex(node, rf'"{name}": \("INT", \{{"default": 2, "min": 2, "max": 4, "step": 1')
        i = node.index("def VALIDATE_INPUTS")
        block = node[i:node.index("def IS_CHANGED")]
        self.assertIn("pih3_version=None", block)
        self.assertIn("pih3_steps_for(version)", block)
        self.assertIn("shift_audio=pih3_shift_audio_for(pih3_version)", node)
        self.assertIn("check_pih3_steps(kwargs.get(\"pih3_steps\") or 2, pih3_version)", node)


class AdapterJson(unittest.TestCase):
    P = staticmethod(lambda text: NS["parse_pih3_adapter_opts"](text))

    def test_chain_overlap_stab_forms(self):
        P = self.P
        self.assertEqual(P('{"chain_overlap_stab": true}'), {"chain_overlap_stab": {"enabled": True, "lut_hf": True}})
        self.assertEqual(P('{"chain_overlap_stab": false}'), {"chain_overlap_stab": {"enabled": False}})
        self.assertEqual(P('{"chain_overlap_stab": null}'), {"chain_overlap_stab": {"enabled": None}})
        full = P('{"chain_overlap_stab": {"enabled": true, "hf_radius": 0.85, "hf_max": 0.35, "xfade_frames": 12}}')
        self.assertEqual(full["chain_overlap_stab"], {"enabled": True, "lut_hf": True, "hf_radius": 0.85, "hf_max": 0.35, "xfade_frames": 12})
        self.assertEqual(P('{"chain_overlap_stab": {"hf_max": 0.2}}')["chain_overlap_stab"],
                         {"enabled": True, "lut_hf": True, "hf_radius": 0.85, "hf_max": 0.2, "xfade_frames": 12})
        self.assertEqual(P('{"chain_overlap_stab": {"lut_hf": false, "xfade_frames": 4}}')["chain_overlap_stab"],
                         {"enabled": True, "lut_hf": False, "hf_radius": 0.85, "hf_max": 0.35, "xfade_frames": 4})
        for bad in ('{"chain_overlap_stab": "yes"}', '{"chain_overlap_stab": {"oops": 1}}', '{"chain_overlap_stab": {"hf_max": 2}}',
                    '{"chain_overlap_stab": {"xfade_frames": -1}}', '{"chain_overlap_stab": {"xfade_frames": 1.5}}',
                    '{"chain_overlap_stab": {"hf_radius": 0}}', '{"chain_overlap_stab": {"lut_hf": "no"}}'):
            with self.assertRaises(ValueError, msg=bad):
                P(bad)

    def test_default_on_for_ultraframe_unless_explicitly_false(self):
        # the engine resolves it in __init__: enabled None -> on for UltraFrame only; an explicit false always wins
        self.assertIn("_stab_on = pih3_is_ultraframe(self.pih3_version)", SRC)
        self.assertIn('self.pih3_adapter_opts.pop("chain_overlap_stab", None)', SRC)
        # popped BEFORE the adapter cache key is built, so it never changes which model is cached
        self.assertLess(SRC.index('pop("chain_overlap_stab"'), SRC.index("self.pih3_adapter_key = json.dumps"))

    def test_adapter_blend_modules(self):
        o = self.P('{"adapter_blend": {"file": "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors", "mix": 0.30, "blocks": "0-45", "modules": ["attn", "mlp"]}}')
        ab = o["adapter_blend"]
        self.assertEqual(ab["modules"], ["attn", "mlp"])
        self.assertEqual(ab["blocks"], list(range(46)))
        self.assertEqual(ab["mix"], 0.30)
        self.assertFalse(ab["nonblock"])

    def test_recipes_parse_and_are_listed(self):
        spec = importlib.util.spec_from_file_location("pih3_recipes", ROOT / "pih3_recipes.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        stock = "UltraFrame \u00b7 stock (Ref2VA, overlap stab)"
        v3 = "UltraFrame \u00b7 v3 clean chain + polish (recommended)"
        real = "UltraFrame \u00b7 v3 clean chain + RealismSlider (photoreal)"
        ap = "UltraFrame \u00b7 v3 clean chain + Audio-Post 320p 8-step CFG4"
        self.assertEqual([k for k in mod.PIH3_RECIPES if k.startswith("UltraFrame")], [stock, v3, real, ap], "exactly the four, superseded ones gone")
        # stock keeps the legacy LUT + HF stabilizer opt-in
        self.assertEqual(self.P(mod.PIH3_RECIPES[stock])["chain_overlap_stab"], {"enabled": True, "lut_hf": True})
        gentle = {"contrast": 0.96, "lift": 0.0, "sat": 0.96}   # no flat negative lift: it eats the dark blue channel hardest
        for n in (v3, real, ap):
            o = self.P(mod.PIH3_RECIPES[n])
            self.assertNotIn("adapter_blend", o, "pure DWD_Ultraframe: no pi-H3 1.5 / FL2VA merge")
            self.assertNotIn("video_token_mlp", o)
            self.assertEqual({k: o["dwd_rgb_fold"][k] for k in gentle}, gentle, n)
            self.assertEqual(o["text_attn_boost"]["blocks"], "0-20")
            self.assertEqual(o["text_attn_boost"]["k_scale"], 1.25)
            self.assertEqual(o["text_attn_boost"]["sigma_min"], 0.85)
            cs = o["chain_overlap_stab"]
            self.assertEqual((cs["enabled"], cs["lut_hf"], cs["hf_max"], cs["xfade_frames"]), (True, True, 0.0, 4), n)   # LUT only, zero blur
        for n in (v3, real):
            self.assertEqual(self.P(mod.PIH3_RECIPES[n])["audio_token_mlp"]["mix"], -0.35)
            self.assertEqual(self.P(mod.PIH3_RECIPES[n])["audio_token_mlp"]["blocks"], "46-49")
            self.assertNotIn("audio_post", self.P(mod.PIH3_RECIPES[n]))
        # RealismSlider: ONE backslash after parsing the JSON text
        self.assertEqual(self.P(mod.PIH3_RECIPES[real])["pre_loras"], [["h3\\MMH3-RealismSlider-V1.safetensors", 1.2]])
        self.assertEqual(json.loads(mod.PIH3_RECIPES[real])["pre_loras"][0][0], "h3\\MMH3-RealismSlider-V1.safetensors")
        self.assertNotIn("pre_loras", self.P(mod.PIH3_RECIPES[v3]))
        # Audio-Post replaces the audio, so audio_token_mlp stays off there
        o = self.P(mod.PIH3_RECIPES[ap])
        self.assertNotIn("audio_token_mlp", o)
        self.assertEqual({k: o["audio_post"][k] for k in ("width", "height", "steps", "cfg")}, {"width": 320, "height": 192, "steps": 8, "cfg": 4.0})
        # nothing in any UltraFrame recipe names the old merge
        for n, text in mod.PIH3_RECIPES.items():
            if n.startswith("UltraFrame"):
                self.assertNotIn("pi_h3_1_5_4step", text, n)


class LutOnly(unittest.TestCase):
    """hf_max <= 0: the LUT runs, no sharpness measure and no blur at all."""

    def test_smooth_mode_blurs_only_through_the_gated_cap(self):
        ref = _frames(t=40, seed=1, tex_amp=0.02)
        pix = _drift(_frames(t=60, seed=1, tex_amp=0.02), tint=(1.15, 1.05, 0.9), contrast=1.0, sharpen=0.0)    # no sharpness gap to the tail
        calls = []
        saved = (ufo.gaussian_blur_frames, ufo.fit_hf_attenuation, ufo.apply_hf_attenuation_inplace)
        for name in ("gaussian_blur_frames", "fit_hf_attenuation", "apply_hf_attenuation_inplace"):
            setattr(ufo, name, (lambda n: lambda *a, **k: calls.append(n))(name))
        try:
            out = pix.clone()
            info = ufo.stabilize_dwd_overlap_frames(out, ref, 22, floor_lap_v=123.0, hf_radius=2.0, hf_max=0.0)
        finally:
            (ufo.gaussian_blur_frames, ufo.fit_hf_attenuation, ufo.apply_hf_attenuation_inplace) = saved
        self.assertEqual(calls, [], "lapV not above 1.15x the tail's: no blur, no HF fit, no HF apply")
        self.assertTrue(info["applied"])
        self.assertEqual(info["hf_a"], 0.0)
        self.assertNotIn("src_lap_v", info)
        self.assertFalse(torch.equal(out, pix), "the grade still changed the pixels")
        # the cast moves back toward the reference
        before = (pix[24:40].mean((0, 1, 2)) - ref[-16:].mean((0, 1, 2))).abs().max()
        after = (out[24:40].mean((0, 1, 2)) - ref[-16:].mean((0, 1, 2))).abs().max()
        self.assertLess(float(after), float(before))

    def test_hf_max_zero_is_the_smooth_ycbcr_grade_and_keeps_every_guard(self):
        ref = _frames(t=40, seed=1, tex_amp=0.02)
        pix = _drift(_frames(t=60, seed=1, tex_amp=0.02), tint=(1.15, 1.05, 0.9), contrast=1.0)
        smooth, legacy = pix.clone(), pix.clone()
        a = ufo.stabilize_dwd_overlap_frames(smooth, ref, 22, hf_max=0.0)
        b = ufo.stabilize_dwd_overlap_frames(legacy, ref, 22, hf_max=0.35)
        self.assertEqual(a["mode"], "smooth_ycbcr")
        self.assertNotIn("lut", a, "no 256-bin per-channel CDF LUT in the default mode")
        self.assertTrue(a["applied"])
        self.assertTrue(0.0 <= a["hf_a"] <= ufo.SMOOTH_HF_MAX)
        for k in ("gamma", "c_gain", "cb_gain", "cr_gain"):
            self.assertIn(k, a)
        # the legacy hf_max > 0 branch still fits the anchored, clamped CDF LUT
        self.assertEqual(float(np.abs(b["lut"] - np.arange(256)).max()) <= 18.0 + 1e-9, True)
        self.assertTrue(np.all(b["lut"][:, 0] == 0.0))
        # the scene-cut guard still applies in smooth mode
        cut = _frames(t=60, seed=9) * 0.4
        before = cut.clone()
        info = ufo.stabilize_dwd_overlap_frames(cut, _frames(t=40, seed=1) * 0.5 + 0.35, 22, hf_max=0.0)
        self.assertFalse(info["applied"])
        self.assertTrue(torch.equal(cut, before))

    def test_engine_logs_lut_only_and_skips_the_floor(self):
        self.assertIn('float(cfg.get("hf_max", 0.0)) > 0.0', SRC)
        self.assertIn("smooth YCbCr seam match (gamma=%.3f, c_gain=%.2f, cb_g=%.2f, cr_g=%.2f, ovl_mad=%.3f, ", SRC)
        self.assertIn("cut overlap-sensor calibration (ovl_mad=%.3f, gamma=%.3f, c_gain=%.2f, cb_g=%.2f, cr_g=%.2f, hf_a=%.2f, lapV %.1f->%.1f)", SRC)
        self.assertIn("ovl/body Y=%.2f/%.2f std=%.2f/%.2f, hf_a=%.2f, lapV %.1f/%.1f)", SRC)


class ScenecutSafeSeam(unittest.TestCase):
    """boundary_offset_decay and seam_hf_ease_inplace across cuts, blacks, whites and sharpness pops."""

    def test_boundary_offset_decay_skips_a_scene_cut(self):
        prev, cur = torch.full((4, 16, 16, 3), 0.80), torch.full((20, 16, 16, 3), 0.30)
        before = cur.clone()
        self.assertIsNone(ufo.boundary_offset_decay(prev, cur))
        self.assertTrue(torch.equal(cur, before), "a hard cut is never offset")
        # just under the threshold still corrects
        cur2 = torch.full((20, 16, 16, 3), 0.80 - ufo.CUT_SEAM_MAD + 0.01)
        self.assertIsNotNone(ufo.boundary_offset_decay(prev, cur2))

    def test_boundary_offset_decay_keeps_pure_blacks_and_whites(self):
        prev = torch.full((4, 64, 64, 3), 0.50)
        cur = torch.full((60, 64, 64, 3), 0.44)
        cur[:, :4, :4] = 0.0          # pure black patch
        cur[:, 56:, 56:] = 1.0        # pure white patch
        off = ufo.boundary_offset_decay(prev, cur, hold_frames=12, decay_frames=36)
        self.assertEqual(float(cur[:, :4, :4].max()), 0.0, "blacks never lift into grey")
        self.assertEqual(float(cur[:, 56:, 56:].min()), 1.0, "whites never clip flat or dim")
        mid = cur[:, 30:34, 30:34]
        self.assertGreater(float(off[0]), 0.0)
        self.assertAlmostEqual(float(mid[0].mean()), 0.44 + float(off[0]), delta=1e-5)    # midtones are corrected in full
        self.assertAlmostEqual(float(mid[59].mean()), 0.44, delta=1e-5)         # and decay back to the clip's own value
        # shadows ramp in: a 0.04 pixel gets half the offset
        shadow = torch.full((10, 64, 64, 3), 0.44)
        shadow[:, :4, :4] = 0.04
        ufo.boundary_offset_decay(prev, shadow, hold_frames=12, decay_frames=36)
        self.assertAlmostEqual(float(shadow[0, 0, 0, 0]) - 0.04, 0.06 * 0.5, delta=1e-5)

    def sharp_pair(self, jump):
        base = _frames(t=40, seed=2, tex_amp=0.2)
        prev = base[:8].clone()
        cur = _sharpen(base[8:], jump)
        return prev, cur

    def test_seam_hf_ease_reduces_the_pop_and_leaves_the_body_bit_identical(self):
        prev, cur = self.sharp_pair(2.0)
        self.assertGreater(ufo.lap_variance(cur[:4]), ufo.lap_variance(prev[-4:]) * 1.12)
        before = cur.clone()
        a0 = ufo.seam_hf_ease_inplace(prev, cur, ease_frames=12, max_a=0.6)
        self.assertGreater(a0, 0.01)
        self.assertLessEqual(a0, 0.6)
        self.assertLess(ufo.lap_variance(cur[:1]), ufo.lap_variance(before[:1]))      # frame 0 is softer
        self.assertEqual(float((cur[12:] - before[12:]).abs().max()), 0.0)            # frames 12+ are bit-identical
        self.assertTrue(torch.equal(cur[12:], before[12:]))
        self.assertGreater(float((cur[0] - before[0]).abs().max()), 0.0)
        # the ease fades out: frame 0 changes more than frame 8, which changes more than frame 11
        d = [float((cur[i] - before[i]).abs().mean()) for i in (0, 8, 11)]
        self.assertGreater(d[0], d[1])
        self.assertGreater(d[1], d[2])
        self.assertEqual(cur.shape[0], before.shape[0])

    def test_seam_hf_ease_skips_cuts_and_non_pops(self):
        prev, cur = self.sharp_pair(2.0)
        before = cur.clone()
        cut = torch.full_like(prev, 0.9)                                      # the previous clip ended on a very different shot
        self.assertEqual(ufo.seam_hf_ease_inplace(cut, cur), 0.0)
        self.assertTrue(torch.equal(cur, before))
        prev2, cur2 = self.sharp_pair(0.0)                                    # no sharpness difference
        b2 = cur2.clone()
        self.assertEqual(ufo.seam_hf_ease_inplace(prev2, cur2), 0.0)
        self.assertTrue(torch.equal(cur2, b2))
        self.assertEqual(ufo.seam_hf_ease_inplace(prev, cur[:3]), 0.0)         # too few frames
        self.assertEqual(ufo.seam_hf_ease_inplace(prev[:1], cur), 0.0)
        self.assertEqual(ufo.seam_hf_ease_inplace(None, cur), 0.0)
        flat = torch.full((8, 16, 16, 3), 0.5)                                # ref_lv <= 1: nothing to match
        self.assertEqual(ufo.seam_hf_ease_inplace(flat, torch.full((20, 16, 16, 3), 0.5)), 0.0)


def _natural_clip(t=40, h=48, w=64, seed=0):
    """A colourful, smooth synthetic clip (hue sweeps across x, brightness down y) with a pure-black and a pure-white patch."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    r = 0.30 + 0.45 * xx
    gch = 0.25 + 0.35 * yy
    b = 0.55 - 0.30 * xx + 0.10 * yy
    base = torch.stack([r, gch, b], dim=-1).unsqueeze(0).repeat(t, 1, 1, 1)
    base = base + 0.02 * (torch.rand(t, h, w, 3, generator=g) - 0.5)
    base = base.clamp(0.05, 0.95)
    base[:, :4, :4] = 0.0
    base[:, -4:, -4:] = 1.0
    return base


def _warm_blue_collapse(frames):
    """The bb39e965 failure: reds up, blues down (chroma and R/B rise), luma almost unchanged."""
    x = frames * torch.tensor([1.22, 1.0, 0.62])
    x = x.clamp(0, 1)
    x[:, :4, :4] = 0.0
    x[:, -4:, -4:] = 1.0
    return x


class BodyGrade(unittest.TestCase):
    def rb(self, frames):
        body = frames[:, 8:-8, 8:-8]
        return float(body[..., 0].mean() / body[..., 2].mean())

    def test_color_space_round_trip_and_coefficients(self):
        rgb = torch.rand(5, 7, 3)
        y, cb, cr = ufo._rgb_to_ycbcr(rgb)
        self.assertTrue(torch.allclose(ufo._ycbcr_to_rgb(y, cb, cr), rgb, atol=1e-4))
        self.assertAlmostEqual(float(ufo._rgb_to_ycbcr(torch.tensor([1.0, 0.0, 0.0]))[0]), 0.2990, places=6)
        self.assertAlmostEqual(float(ufo._rgb_to_ycbcr(torch.tensor([0.0, 0.0, 1.0]))[1]), 0.5, places=6)
        w = ufo._rgb_to_ycbcr(torch.tensor([1.0, 1.0, 1.0]))
        self.assertAlmostEqual(float(w[0]), 1.0, places=5)
        self.assertAlmostEqual(abs(float(w[1])) + abs(float(w[2])), 0.0, places=5)

    def test_stats_shape_validation_and_black_exclusion(self):
        st = ufo.compute_body_grade_stats(_natural_clip())
        self.assertEqual(set(st), {"ym", "ys", "cbm", "cbs", "crm", "crs", "cb_rms", "cr_rms", "blk_frac", "y_p95", "b_p99"})
        self.assertTrue(all(isinstance(v, float) for v in st.values()))
        self.assertIsNone(ufo.compute_body_grade_stats(None))
        self.assertIsNone(ufo.compute_body_grade_stats(torch.zeros(0, 4, 4, 3)))
        self.assertIsNone(ufo.compute_body_grade_stats(torch.zeros(4, 4, 3)))
        bad = _natural_clip(t=4)
        bad[1, 2, 2, 1] = float("nan")
        self.assertIsNone(ufo.compute_body_grade_stats(bad))
        # deep blacks do not dilute the chroma stats: adding a black border leaves cbm / crm unchanged
        base = _natural_clip(t=4)
        framed = torch.zeros(4, 96, 128, 3)
        framed[:, 24:72, 32:96] = base
        a, b = ufo.compute_body_grade_stats(base), ufo.compute_body_grade_stats(framed)
        self.assertAlmostEqual(a["cbm"], b["cbm"], delta=0.01)
        self.assertAlmostEqual(a["crm"], b["crm"], delta=0.01)
        self.assertLess(b["ym"], a["ym"])                         # luma still counts every pixel
        tiny = torch.zeros(1, 4, 4, 3)                            # < 100 non-black pixels: falls back to all pixels
        self.assertIsNotNone(ufo.compute_body_grade_stats(tiny))

    def test_warm_blue_collapsed_clip_is_pulled_back_with_black_and_white_anchored(self):
        ref = ufo.compute_body_grade_stats(_natural_clip(seed=1))
        pix = _warm_blue_collapse(_natural_clip(seed=2))
        before = ufo.compute_body_grade_stats(pix)
        rb_ref, rb_before = self.rb(_natural_clip(seed=2)), self.rb(pix)
        self.assertGreater(rb_before, rb_ref * 1.5)
        info = ufo.match_body_grade_inplace(pix, ref, overlap=0)
        self.assertTrue(info["applied"], info)
        after = ufo.compute_body_grade_stats(pix)
        for k in ("cb_rms", "cr_rms"):                       # the zero-anchored gain matches the chroma RMS (no additive shift)
            self.assertLess(abs(after[k] - ref[k]), abs(before[k] - ref[k]), k)
        rb_after = self.rb(pix)
        self.assertLess(abs(rb_after - rb_ref), abs(rb_before - rb_ref))
        self.assertLess(rb_after, rb_before * 0.92)
        # pure black / white stay exactly put
        self.assertEqual(float(pix[:, :4, :4].abs().max()), 0.0)
        self.assertLess(float((pix[:, -4:, -4:] - 1.0).abs().max()), 1e-5)
        self.assertGreaterEqual(float(pix.min()), 0.0)
        self.assertLessEqual(float(pix.max()), 1.0)
        # the clamps hold: gains within 0.72..1.28, shifts within +-0.08, gamma 0.88..1.15, contrast gain 0.88..1.14
        self.assertTrue(0.65 <= info["cb_gain"] <= 1.35 and 0.65 <= info["cr_gain"] <= 1.35)
        self.assertTrue(abs(info["cb_shift"]) <= 0.08 and abs(info["cr_shift"]) <= 0.08)
        self.assertTrue(0.88 <= info["gamma"] <= 1.15 and 0.88 <= info["c_gain"] <= 1.14)

    def test_a_genuine_lighting_change_is_left_bit_identical(self):
        dark = _natural_clip(seed=1) * 0.28 + 0.0
        bright = (_natural_clip(seed=2) * 0.5 + 0.40).clamp(0, 1)
        ref = ufo.compute_body_grade_stats(dark)
        self.assertGreaterEqual(abs(ufo.compute_body_grade_stats(bright)["ym"] - ref["ym"]), ufo.BODY_GRADE_MAX_LUMA_DIFF)
        before = bright.clone()
        info = ufo.match_body_grade_inplace(bright, ref)
        self.assertFalse(info["applied"])
        self.assertIn("lighting change", info["reason"])
        self.assertTrue(torch.equal(bright, before))
        self.assertEqual(ufo.BODY_GRADE_MAX_LUMA_DIFF, 0.15)
        # no stats on either side: nothing to do
        self.assertEqual(ufo.match_body_grade_inplace(bright, None)["reason"], "no stats")
        self.assertEqual(ufo.match_body_grade_inplace(torch.zeros(0, 4, 4, 3), ref)["reason"], "no stats")
        self.assertTrue(torch.equal(bright, before))

    def test_ramp_leaves_the_seam_frames_untouched_and_corrects_the_body(self):
        overlap = 22
        ref = ufo.compute_body_grade_stats(_natural_clip(seed=1))
        pix = _warm_blue_collapse(_natural_clip(t=80, seed=2))
        orig = pix.clone()
        info = ufo.match_body_grade_inplace(pix, ref, overlap=overlap, chroma_str=0.65, luma_str=0.35, ramp_frames=24)
        self.assertTrue(info["applied"], info)
        self.assertEqual(float((pix[:overlap + 1] - orig[:overlap + 1]).abs().max()), 0.0)     # frames 0..overlap bit-identical
        self.assertTrue(torch.equal(pix[:overlap + 1], orig[:overlap + 1]))
        d = [float((pix[t] - orig[t]).abs().mean()) for t in (overlap + 1, overlap + 6, overlap + 12, overlap + 24, overlap + 40)]
        self.assertEqual(d[0] < d[1] < d[2] < d[3], True, d)                                   # eases in
        self.assertAlmostEqual(d[3], d[4], delta=0.01)                                         # then holds at full strength
        self.assertGreater(d[4], 0.005)
        body_after = ufo.compute_body_grade_stats(pix[overlap + 24:])
        body_before = ufo.compute_body_grade_stats(orig[overlap + 24:])
        self.assertLess(abs(body_after["crm"] - ref["crm"]) + abs(body_after["cbm"] - ref["cbm"]),
                        abs(body_before["crm"] - ref["crm"]) + abs(body_before["cbm"] - ref["cbm"]))
        self.assertEqual(float(pix[overlap + 30:, :4, :4].abs().max()), 0.0)

    def test_short_clips_use_all_frames_for_the_fit(self):
        ref = ufo.compute_body_grade_stats(_natural_clip(seed=1))
        pix = _warm_blue_collapse(_natural_clip(t=20, seed=2))        # 20 <= overlap + 4: the body is the whole clip
        self.assertTrue(ufo.match_body_grade_inplace(pix, ref, overlap=22)["applied"])

    def test_recipes_have_no_negative_lift(self):
        spec = importlib.util.spec_from_file_location("pih3_recipes", ROOT / "pih3_recipes.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        names = [n for n in mod.PIH3_RECIPES if n.startswith("UltraFrame \u00b7 v3 clean chain")]
        self.assertEqual(len(names), 3)
        for n in names:
            fold = json.loads(mod.PIH3_RECIPES[n])["dwd_rgb_fold"]
            self.assertEqual(fold["lift"], 0.0, n)
            self.assertEqual((fold["contrast"], fold["sat"]), (0.96, 0.96), n)


def _scene(t, lo, hi, seed, h=48, w=64):
    """A smooth colour scene (gradient lo -> hi across x, brightness ramp down y) with a faint static texture and temporal jitter."""
    g = torch.Generator().manual_seed(seed)
    x = torch.linspace(0, 1, w).view(1, 1, w, 1)
    yv = torch.linspace(0, 1, h).view(1, h, 1, 1)
    lo_t, hi_t = torch.tensor(lo).view(1, 1, 1, 3), torch.tensor(hi).view(1, 1, 1, 3)
    base = ((lo_t + (hi_t - lo_t) * x) * (1.0 - 0.15 * yv)).expand(t, h, w, 3).clone()
    tex = 0.01 * (torch.rand(1, h, w, 3, generator=g) - 0.5) + 0.001 * (torch.rand(t, h, w, 3, generator=g) - 0.5)
    return (base + tex).clamp(0.03, 0.97)


def _generator_boost(frames, chroma, contrast):
    """What a CleanB49 / PRISM + DWD pass does to every clip: chroma std x`chroma`, luma contrast x`contrast` about the frame mean."""
    y, cb, cr = ufo._rgb_to_ycbcr(frames)
    ym = y.mean(dim=(1, 2), keepdim=True)
    return ufo._ycbcr_to_rgb((ym + (y - ym) * contrast).clamp(0, 1), cb * chroma, cr * chroma).clamp(0.0, 1.0)


def _cbs(frames):
    return ufo.compute_body_grade_stats(frames)["cbs"]


class UnityGain(unittest.TestCase):
    """Self-calibrating unity-gain stabilization: the generator's own boost is measured and cancelled, with no clip-1 anchor."""
    OVERLAP = 22
    WARM_DARK = ((0.20, 0.12, 0.08), (0.40, 0.26, 0.17))
    COOL_BRIGHT = ((0.45, 0.60, 0.80), (0.70, 0.82, 0.95))

    def cut_clip(self):
        """Clip 1 = a dark warm scene; clip 2 = its conditioned overlap (the same dark warm scene, boosted 1.25x chroma / 1.15x contrast)
        followed by a bright cool scene (a hard cut inside the clip)."""
        a = _scene(60, *self.WARM_DARK, seed=1)
        ovl = _generator_boost(_scene(self.OVERLAP, *self.WARM_DARK, seed=1), 1.25, 1.15)
        body = _scene(60 - self.OVERLAP, *self.COOL_BRIGHT, seed=2)
        return a, torch.cat([ovl, body])

    def test_hard_cut_calibrates_from_the_overlap_and_keeps_the_new_scene_bright(self):
        a, pix = self.cut_clip()
        tail = a[-(self.OVERLAP + 2):]
        body_before = pix[self.OVERLAP:].clone()
        ym_before = float(ufo._rgb_to_ycbcr(body_before)[0].mean())
        info = ufo.stabilize_dwd_overlap_frames(pix, tail, self.OVERLAP, hf_max=0.0)
        self.assertEqual(info["mode"], "overlap_sensor_ycbcr", info)
        self.assertTrue(info["lut_skipped"])                       # the caller still treats it as a cut: xfade 0, skip_seam_correct
        self.assertTrue(info["applied"])
        self.assertTrue(info["cut_reason"].startswith("scene cut"))
        self.assertLessEqual(info["ovl_mad"], ufo.OVL_MATCH_MAX_MAD)
        self.assertAlmostEqual(info["cb_gain"], 1 / 1.25, delta=0.05)                 # ~0.80: the injected boost is recovered
        self.assertAlmostEqual(info["cr_gain"], 1 / 1.25, delta=0.05)
        self.assertGreater(info["cb_gain"], ufo.GRADE_CHROMA_GAIN_LO)                 # not saturating the clamp
        # the kept clip is the new shot's BODY: BODY_PERSISTENCE (0.72) of the measured boost is cancelled uniformly (exact geometric share)
        self.assertEqual(info["body_persistence"], ufo.BODY_PERSISTENCE)
        ref_ovl = tail[-self.OVERLAP + ufo.SKIP_FRAMES:-ufo.OVL_TAIL_GUARD]
        self.assertAlmostEqual(_cbs(pix[ufo.SKIP_FRAMES:self.OVERLAP - ufo.OVL_TAIL_GUARD]) / _cbs(ref_ovl), 1.25 ** (1 - ufo.BODY_PERSISTENCE), delta=0.02)
        # the bright cool scene is NOT dragged to the dark room's brightness
        ym_after = float(ufo._rgb_to_ycbcr(pix[self.OVERLAP:])[0].mean())
        self.assertGreater(ym_after, 0.9 * ym_before)
        self.assertGreater(ym_after, 0.5)
        self.assertLess(_cbs(pix[self.OVERLAP:]), _cbs(body_before))                 # but the generator's chroma boost is taken out of it too

    def test_overlap_that_does_not_match_the_tail_is_left_untouched(self):
        a, pix = self.cut_clip()
        before = pix.clone()
        wrong_tail = _scene(24, *self.COOL_BRIGHT, seed=5).flip(2) * 0.2 + 0.7      # the conditioning did not hold
        info = ufo.stabilize_dwd_overlap_frames(pix, wrong_tail, self.OVERLAP, hf_max=0.0)
        self.assertFalse(info["applied"])
        self.assertTrue(info["lut_skipped"])
        self.assertGreater(info["ovl_mad"], ufo.OVL_MATCH_MAX_MAD)
        self.assertTrue(torch.equal(pix, before))

    def test_overlap_sensor_constants_and_short_overlap_guard(self):
        self.assertEqual((ufo.OVL_MATCH_MAX_MAD, ufo.OVL_TAIL_GUARD), (0.18, 2))
        # overlap 8: overlap - SKIP_FRAMES = 4 < 6, so the guard is 0 and the sensor window is pixels[4:8]
        a = _scene(40, *self.WARM_DARK, seed=1)
        pix = _generator_boost(a.clone(), 1.25, 1.15)
        pix[12:] = _scene(28, *self.COOL_BRIGHT, seed=2)
        info = ufo.stabilize_dwd_overlap_frames(pix, a[-10:], 8, hf_max=0.0)
        self.assertEqual(info["mode"], "overlap_sensor_ycbcr")
        pix2 = _generator_boost(a.clone(), 1.25, 1.15)
        pix2[12:] = _scene(28, *self.COOL_BRIGHT, seed=2)
        short_tail = ufo.stabilize_dwd_overlap_frames(pix2, a[-5:], 8, hf_max=0.0)
        self.assertFalse(short_tail["applied"])                                       # a cut with a tail shorter than the overlap: no sensor
        self.assertIn("overlap sensor: tail shorter than the overlap", short_tail["reason"])

    def test_truncated_chain_memory_join_calibrates_from_the_ctx_tail_overlap(self):
        scene = _scene(80, *self.WARM_DARK, seed=3)
        ctx_tail = scene[:24].clone()                                  # the earlier shot the clip was conditioned on
        pix = _generator_boost(scene[:60].clone(), 1.25, 1.15)         # continuous with it (same scene), boosted by the generator
        info = ufo.stabilize_dwd_overlap_frames(pix, ctx_tail, self.OVERLAP, hf_max=0.0, force_overlap_sensor=True)
        self.assertEqual(info["mode"], "overlap_sensor_ycbcr")
        self.assertTrue(info["lut_skipped"])
        self.assertEqual(info["cut_reason"], "forced overlap sensor")
        self.assertAlmostEqual(info["cb_gain"], 0.8, delta=0.05)
        self.assertAlmostEqual(_cbs(pix[self.OVERLAP:]) / _cbs(scene[self.OVERLAP:60]), 1.0, delta=0.08)
        # without the force flag the same continuous clip takes the body fit (a continuous join)
        pix2 = _generator_boost(scene[:60].clone(), 1.25, 1.15)
        self.assertEqual(ufo.stabilize_dwd_overlap_frames(pix2, ctx_tail, self.OVERLAP, hf_max=0.0)["mode"], "smooth_ycbcr")

    def test_continuous_join_cancels_a_1_28x_chroma_boost_completely(self):
        scene = _scene(80, *self.WARM_DARK, seed=4)
        tail = scene[:40].clone()
        pix = _generator_boost(scene[:60].clone(), 1.28, 1.14)
        before = _cbs(pix[self.OVERLAP:]) / _cbs(tail)
        self.assertAlmostEqual(before, 1.28, delta=0.06)
        info = ufo.stabilize_dwd_overlap_frames(pix, tail, self.OVERLAP, hf_max=0.0)
        self.assertEqual(info["mode"], "smooth_ycbcr")
        self.assertFalse(info["lut_skipped"])
        self.assertAlmostEqual(info["cb_gain"], 1 / 1.28, delta=0.04)
        self.assertLess(info["cb_gain"], 0.82, "past the old 0.82 floor: this is what saturated every hop")
        self.assertGreater(info["cb_gain"], ufo.GRADE_CHROMA_GAIN_LO)
        after = _cbs(pix[self.OVERLAP:]) / _cbs(tail)
        self.assertAlmostEqual(after, 1.0, delta=0.05)                # unity: nothing left to leak into the next clip
        # contrast too (chroma_str 1.0, luma_str 1.0)
        ys_ratio = ufo.compute_body_grade_stats(pix[self.OVERLAP:])["ys"] / ufo.compute_body_grade_stats(tail)["ys"]
        self.assertAlmostEqual(ys_ratio, 1.0, delta=0.06)
        for k in ("ovl_mad", "ovl_ym", "ovl_ys", "body_ym", "body_ys", "ref_lap_v", "post_lap_v"):
            self.assertIn(k, info)

    def test_unity_gain_does_not_ratchet_over_many_hops(self):
        """Sixteen hops of a generator whose boost relaxes to 72 % (log space) after the seam, like the measured checkpoints: the clip's END stays at
        the previous clip's grade (no drift, no clip-1 anchor)."""
        scene = _scene(140, *self.WARM_DARK, seed=6)
        tail = scene[:40].clone()
        ref_cbs = _cbs(tail)
        for hop in range(16):
            pix = scene.clone()
            pix[:40] = _generator_boost(pix[:40], 1.25, 1.15)
            pix[40:] = _generator_boost(pix[40:], 1.25 ** 0.72, 1.15 ** 0.72)
            info = ufo.stabilize_dwd_overlap_frames(pix, tail, self.OVERLAP, hf_max=0.0)
            self.assertEqual(info["mode"], "smooth_ycbcr", hop)
            self.assertLess(abs(_cbs(pix[-12:]) / ref_cbs - 1.0), 0.05, hop)                       # the end (past the 48-frame ease)
            self.assertLess(abs(_cbs(pix[self.OVERLAP + 2:self.OVERLAP + 10]) / ref_cbs - 1.0), 0.05, hop)   # and the seam
            tail = pix[-24:].clone()

    def engine(self):
        tree = ast.parse(SRC)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
        fns = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("_collect_dwd_pixels", "_stabilize_dwd_pixels")]
        self.stash, self.sunk = {}, []
        dwd = types.SimpleNamespace(DWD_PIXELS=self.stash, latent_fingerprint=lambda v: "fp")
        ns = {"inspect": __import__("inspect"), "_LOG": logging.getLogger("t"), "uf_overlap": ufo, "pih3_dwd_module": lambda pack: dwd,
              "_pih3_pack": lambda: None, "_streams_from_latent": lambda latent, name: (latent["video"], None)}
        exec(compile(ast.fix_missing_locations(ast.Module(body=fns, type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)
        eng = types.SimpleNamespace(chain_overlap_stab=dict(NS["UF_DEFAULT_CHAIN_STAB"]),
                                    dwd_sink=lambda v, p, xfade_frames=None, skip_seam_correct=False: (self.sunk.append((xfade_frames, skip_seam_correct)), True)[1],
                                    _uf_overlap=self.OVERLAP, _uf_prev_tail=None, _uf_floor_lap_v=None, pih3_audio_post=None, _last_dwd_frames=None,
                                    _uf_ctx_tail=None, _uf_ctx_truncated=False)
        eng._stabilize_dwd_pixels = types.MethodType(ns["_stabilize_dwd_pixels"], eng)
        eng._collect = types.MethodType(ns["_collect_dwd_pixels"], eng)
        return eng

    def test_engine_end_to_end_cut_then_continuous_then_truncated(self):
        eng = self.engine()
        a, cut_pix = self.cut_clip()
        self.stash["fp"] = a.clone()
        eng._collect({"video": "v"}, 0)
        self.stash["fp"] = cut_pix
        eng._collect({"video": "v"}, 1)                                # a hard cut: overlap-sensor calibration, still a cut for the join
        self.assertEqual(self.sunk[1], (None, True))
        self.assertAlmostEqual(_cbs(cut_pix[ufo.SKIP_FRAMES:self.OVERLAP - ufo.OVL_TAIL_GUARD]) / _cbs(a[-self.OVERLAP + ufo.SKIP_FRAMES:-ufo.OVL_TAIL_GUARD]),
                               1.25 ** (1 - ufo.BODY_PERSISTENCE), delta=0.02)
        scene = _scene(80, *self.COOL_BRIGHT, seed=2)
        nxt = _generator_boost(scene[:60].clone(), 1.25, 1.15)         # continuous with clip 2's registered tail, boosted again
        eng._uf_prev_tail = scene[:40].clone()
        self.stash["fp"] = nxt
        eng._collect({"video": "v"}, 2)
        self.assertEqual(self.sunk[2], (4, True))                      # a continuous join: crossfade + no legacy correction
        trunc = _generator_boost(scene[:60].clone(), 1.25, 1.15)
        eng._uf_ctx_tail, eng._uf_ctx_truncated = scene[:24].clone(), True
        self.stash["fp"] = trunc
        eng._collect({"video": "v"}, 3)
        self.assertEqual(self.sunk[3], (None, True))                   # chain-memory join: a visual cut
        self.assertAlmostEqual(_cbs(trunc[self.OVERLAP:]) / _cbs(scene[self.OVERLAP:60]), 1.0, delta=0.08)

    def test_soften_feedback_ref_returns_a_new_softer_tensor(self):
        img = _frames(t=3, seed=1, tex_amp=0.5)
        before = img.clone()
        out = ufo.soften_feedback_ref(img, radius=0.6, alpha=0.25)
        self.assertTrue(torch.equal(img, before), "the input is never mutated")
        self.assertIsNot(out, img)
        self.assertEqual((out.shape, out.dtype, out.device), (img.shape, img.dtype, img.device))
        self.assertLess(ufo.lap_variance(out), ufo.lap_variance(img))
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        one = ufo.soften_feedback_ref(img[0], 0.6, 0.25)                    # (H, W, 3)
        self.assertEqual(one.shape, img[0].shape)
        self.assertTrue(torch.allclose(one, out[0], atol=1e-6))
        self.assertIs(ufo.soften_feedback_ref(img, alpha=0.0), img)
        self.assertIsNone(ufo.soften_feedback_ref(None))
        half = ufo.soften_feedback_ref(img.half(), 0.6, 0.25)
        self.assertEqual(half.dtype, torch.float16)

    def render_clip_snippet(self):
        tree = ast.parse(SRC)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "render_clip")
        node = next(n for n in fn.body if isinstance(n, ast.If) and "self.pih3_refine" in ast.unparse(n.test) and "chain_overlap_stab" in ast.unparse(n.test))
        return compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), "pdd_pure_engine.py", "exec")

    def run_snippet(self, stab, version=UF, pih3=True, refine=False):
        mem, last = _frames(t=1, seed=3, tex_amp=0.5), _frames(t=1, seed=4, tex_amp=0.5)
        mem0, last0 = mem.clone(), last.clone()
        ns = {"self": types.SimpleNamespace(pih3_mode=pih3, pih3_refine=refine, pih3_version=version, chain_overlap_stab=stab), "uf_overlap": ufo,
              "pih3_is_ultraframe": NS["pih3_is_ultraframe"], "memory_frame": mem, "last_frame_guide": last}
        exec(self.render_clip_snippet(), ns)
        return mem, last, mem0, last0, ns

    def test_render_clip_softens_only_the_continuity_copies_under_the_ultraframe_stabilizer(self):
        mem, last, mem0, last0, ns = self.run_snippet(dict(NS["UF_DEFAULT_CHAIN_STAB"]))
        self.assertTrue(torch.equal(mem, mem0) and torch.equal(last, last0), "the caller's tensors are untouched")
        self.assertIsNot(ns["memory_frame"], mem)
        self.assertIsNot(ns["last_frame_guide"], last)
        self.assertLess(ufo.lap_variance(ns["memory_frame"]), ufo.lap_variance(mem))
        self.assertLess(ufo.lap_variance(ns["last_frame_guide"]), ufo.lap_variance(last))
        for stab, version, pih3 in ((None, UF, True), ({"lut_hf": False, "xfade_frames": 4}, UF, True),
                                    (dict(NS["UF_DEFAULT_CHAIN_STAB"]), UF, False)):
            mem, last, _, _, ns = self.run_snippet(stab, version, pih3)
            self.assertIs(ns["memory_frame"], mem, (stab, version, pih3))
            self.assertIs(ns["last_frame_guide"], last, (stab, version, pih3))

    def test_render_clip_softens_for_every_pih3_dwd_version_under_the_stabilizer(self):
        for version in ("1.0 DWD", "1.5 DWD", UF):
            for pih3, refine in ((True, False), (False, True), (True, True)):
                mem, last, mem0, last0, ns = self.run_snippet(dict(NS["UF_DEFAULT_CHAIN_STAB"]), version, pih3, refine)
                self.assertTrue(torch.equal(mem, mem0) and torch.equal(last, last0), "the caller's tensors are untouched")
                self.assertIsNot(ns["memory_frame"], mem, (version, pih3, refine))
                self.assertIsNot(ns["last_frame_guide"], last, (version, pih3, refine))
                self.assertLess(ufo.lap_variance(ns["memory_frame"]), ufo.lap_variance(mem))
            mem, last, _, _, ns = self.run_snippet(None, version, True, True)                   # stabilizer off: untouched
            self.assertIs(ns["memory_frame"], mem, version)

    def test_render_clip_never_softens_user_pictures(self):
        body = SRC[SRC.index("    def render_clip("):]
        i = body.index("soften_feedback_ref(memory_frame")
        self.assertNotIn("ref_images", body[body.index("# DWD-sharpened frames"):i])
        self.assertEqual(body.count("soften_feedback_ref("), 2)               # only memory_frame and last_frame_guide
        self.assertLess(body.index("soften_feedback_ref(last_frame_guide"), body.index("        if memory_frame is not None:\n            if len(ref_images)"))


class ZeroAnchoredChroma(unittest.TestCase):
    OVERLAP = 22
    WARM = ((0.45, 0.30, 0.20), (0.75, 0.55, 0.40))

    def test_neutrals_stay_neutral_after_a_warm_calibration(self):
        warm = _scene(30, *self.WARM, seed=1)
        boosted = _generator_boost(warm, 1.25, 1.0)
        src, ref = ufo.compute_body_grade_stats(boosted), ufo.compute_body_grade_stats(warm)
        self.assertLess(src["cbm"], 0.0)                              # a warm seam: cb < 0, cr > 0
        self.assertGreater(src["crm"], 0.0)
        grey = torch.linspace(0.08, 0.92, 64).view(1, 1, 64, 1).expand(20, 48, 64, 3).clone()   # neutral frames: r == g == b
        grey[:, :4, :4] = 0.0
        grey[:, -4:, -4:] = 1.0
        px = torch.cat([boosted, grey])
        info = ufo._apply_ycbcr_grade_inplace(px, src, ref, boosted, chroma_str=1.0, luma_str=1.0)
        self.assertEqual((info["cb_shift"], info["cr_shift"]), (0.0, 0.0))
        self.assertLess(info["cb_gain"], 1.0)
        out = px[30:]
        _, cb, cr = ufo._rgb_to_ycbcr(out)
        self.assertLess(float(cb.abs().max()), 1e-5, "no additive shift: neutral pixels keep cb = 0")
        self.assertLess(float(cr.abs().max()), 1e-5)
        self.assertLess(float((out[..., 0] - out[..., 2]).abs().max()), 1e-5)         # no cyan / blue cast on greys or whites
        self.assertEqual(float(out[:, :4, :4].abs().max()), 0.0)
        # and chroma that IS there is scaled multiplicatively: the warm frames' cb / cr shrink in proportion, signs preserved
        _, cb_w, cr_w = ufo._rgb_to_ycbcr(px[:30])
        _, cb_b, cr_b = ufo._rgb_to_ycbcr(boosted)
        self.assertTrue(bool((cb_w * cb_b >= -1e-7).all()))
        self.assertLess(float(cb_w.abs().mean()), float(cb_b.abs().mean()))

    def test_no_shift_keys_survive_and_gains_are_log_space(self):
        warm = _scene(30, *self.WARM, seed=1)
        boosted = _generator_boost(warm, 1.25, 1.0)
        src, ref = ufo.compute_body_grade_stats(boosted), ufo.compute_body_grade_stats(warm)
        full = ufo._apply_ycbcr_grade_inplace(boosted.clone(), src, ref, boosted, chroma_str=1.0)
        part = ufo._apply_ycbcr_grade_inplace(boosted.clone(), src, ref, boosted, chroma_str=0.72)
        self.assertAlmostEqual(part["cb_gain"], full["cb_gain"] ** 0.72, places=6)
        self.assertAlmostEqual(full["cb_gain"], ref["cb_rms"] / src["cb_rms"], places=6)
        self.assertEqual(part["body_persistence"], 1.0)

    def test_near_grayscale_keeps_gain_one(self):
        gray = torch.linspace(0.1, 0.9, 64).view(1, 1, 64, 1).expand(20, 48, 64, 3).clone()
        gray[..., 0] += 0.004                                          # a whisper of tint: cb_rms far below GRADE_CHROMA_RMS_MIN
        src = ufo.compute_body_grade_stats(gray)
        self.assertLess(src["cb_rms"], ufo.GRADE_CHROMA_RMS_MIN)
        ref = ufo.compute_body_grade_stats(_natural_clip(t=20, seed=1))
        info = ufo._apply_ycbcr_grade_inplace(gray.clone(), src, ref, gray, chroma_str=1.0)
        self.assertEqual(info["cb_gain"], 1.0)
        info2 = ufo._apply_ycbcr_grade_inplace(gray.clone(), ref, src, gray, chroma_str=1.0)        # the reference is the gray one
        self.assertEqual((info2["cb_gain"], info2["cr_gain"]), (1.0, 1.0))
        self.assertEqual(ufo.GRADE_CHROMA_RMS_MIN, 0.008)

    def test_seam_to_body_persistence_easing(self):
        scene = _scene(170, *self.WARM, seed=3)
        tail = scene[:40].clone()
        ref_rms = ufo.compute_body_grade_stats(tail)["cb_rms"]
        pix = scene.clone()
        pix[:40] = _generator_boost(pix[:40], 1.20, 1.0)               # the seam transient: 1.20x
        pix[40:] = _generator_boost(pix[40:], 1.14, 1.0)               # what persists to the end: 1.14x (= 1.20 ** 0.72)
        orig = pix.clone()

        def ratio(frames, i):
            return ufo.compute_body_grade_stats(frames[i:i + 1])["cb_rms"] / ref_rms
        info = ufo.stabilize_dwd_overlap_frames(pix, tail, self.OVERLAP, hf_max=0.0)
        self.assertEqual(info["mode"], "smooth_ycbcr")
        self.assertEqual(info["body_persistence"], ufo.BODY_PERSISTENCE)
        self.assertAlmostEqual(ratio(pix, self.OVERLAP + 4), 1.00, delta=0.03)       # the seam matches the previous clip at 1.00x
        self.assertAlmostEqual(ratio(pix, self.OVERLAP + 120), 1.00, delta=0.03)     # and so does the end (not 0.94x)
        # control: the same correction applied at full strength everywhere would over-correct the end by ~6 %
        ctrl = orig.clone()
        src, refst = ufo.compute_body_grade_stats(orig[24:40]), ufo.compute_body_grade_stats(tail[-16:])
        ufo._apply_ycbcr_grade_inplace(ctrl, src, refst, orig[24:40], chroma_str=1.0, luma_str=1.0, body_persistence=1.0)
        self.assertLess(ratio(ctrl, self.OVERLAP + 120), 0.96)
        self.assertEqual((ufo.BODY_PERSISTENCE, ufo.SEAM_EASE_FRAMES), (0.72, 48))
        # the easing is monotone from the end of the fit window to the end of the ramp
        r = [ratio(pix, t) for t in (40, 52, 64, 76, 88)]
        self.assertTrue(all(abs(b - a) < 0.05 for a, b in zip(r, r[1:])), r)

    def test_persistence_exponent_is_exact_and_constant_without_ease(self):
        scene = _scene(40, *self.WARM, seed=1)
        boosted = _generator_boost(scene, 1.25, 1.0)
        src, ref = ufo.compute_body_grade_stats(boosted), ufo.compute_body_grade_stats(scene)
        a, b = boosted.clone(), boosted.clone()
        ufo._apply_ycbcr_grade_inplace(a, src, ref, boosted, chroma_str=1.0, luma_str=1.0, body_persistence=1.0)
        info = ufo._apply_ycbcr_grade_inplace(b, src, ref, boosted, chroma_str=1.0, luma_str=1.0, body_persistence=0.72, ease_frames=0)
        ra, rb = ufo.compute_body_grade_stats(a)["cb_rms"], ufo.compute_body_grade_stats(b)["cb_rms"]
        rs, r0 = ufo.compute_body_grade_stats(scene)["cb_rms"], src["cb_rms"]
        self.assertAlmostEqual(ra / rs, 1.0, delta=0.02)
        self.assertAlmostEqual(rb / r0, (rs / r0) ** 0.72, delta=0.02)             # exactly the geometric 0.72 share
        self.assertEqual(info["body_persistence"], 0.72)

    def test_gated_hf_cap_does_nothing_unless_clearly_sharper(self):
        base = _frames(t=60, seed=1, tex_amp=0.25)
        window = slice(24, 40)
        for ratio in (1.0, 1.10, 1.15):
            px = base.clone()
            hf_a, pre, post = ufo._apply_gated_hf_cap(px, px[window], ufo.lap_variance(px[window]) / ratio)      # post / ref == ratio
            self.assertEqual(hf_a, 0.0, ratio)
            self.assertTrue(torch.equal(px, base), "zero blur")
            self.assertEqual(pre, post)
        self.assertEqual((ufo.SMOOTH_HF_TRIGGER_RATIO, ufo.SMOOTH_HF_TARGET_RATIO, ufo.SMOOTH_HF_RADIUS, ufo.SMOOTH_HF_MAX), (1.15, 1.05, 0.70, 0.25))
        self.assertEqual(ufo._apply_gated_hf_cap(base.clone(), base[window], 0.0)[0], 0.0)           # no reference sharpness: nothing to match

    def test_gated_hf_cap_pulls_excess_sharpening_down_but_never_below_the_reference(self):
        base = _frames(t=60, seed=1, tex_amp=0.25)
        window = slice(24, 40)
        post = ufo.lap_variance(base[window])
        for ratio, tol in ((1.30, 0.04), (1.80, 0.16)):
            px = base.clone()
            ref_lv = post / ratio
            hf_a, pre, after = ufo._apply_gated_hf_cap(px, px[window], ref_lv)
            self.assertGreater(hf_a, 0.0, ratio)
            self.assertLessEqual(hf_a, ufo.SMOOTH_HF_MAX + 1e-9)
            self.assertAlmostEqual(pre / ref_lv, ratio, places=4)
            self.assertLess(after, pre)
            self.assertGreaterEqual(after, ref_lv, "never below the reference")
            self.assertLessEqual(after / ref_lv, 1.05 + tol, (ratio, after / ref_lv))
            self.assertAlmostEqual(ufo.lap_variance(px[window]), after, places=3)
            self.assertFalse(torch.equal(px, base))                  # applied to the clip

    def test_continuous_join_reports_the_gated_cap(self):
        ref = _frames(t=40, seed=1, tex_amp=0.25)
        flat = _frames(t=60, seed=1, tex_amp=0.25)
        info = ufo.stabilize_dwd_overlap_frames(flat.clone(), ref, self.OVERLAP, hf_max=0.0)
        self.assertEqual(info["mode"], "smooth_ycbcr")
        self.assertEqual(info["hf_a"], 0.0)
        for k in ("ref_lap_v", "pre_hf_lap_v", "post_lap_v"):
            self.assertIn(k, info)
        self.assertEqual(info["pre_hf_lap_v"], info["post_lap_v"])
        sharp = _sharpen(flat, 0.4)
        out = sharp.clone()
        info2 = ufo.stabilize_dwd_overlap_frames(out, ref, self.OVERLAP, hf_max=0.0)
        self.assertGreater(info2["pre_hf_lap_v"], info2["ref_lap_v"] * ufo.SMOOTH_HF_TRIGGER_RATIO)
        self.assertGreater(info2["hf_a"], 0.0)
        self.assertLess(info2["post_lap_v"], info2["pre_hf_lap_v"])
        self.assertGreaterEqual(info2["post_lap_v"], info2["ref_lap_v"])


class MixedPikaUltraFrameRefine(unittest.TestCase):
    """Pika (Turbo LoRA) pass 1 + UltraFrame pi-H3 pass 2: the UltraFrame pieces must follow the REFINE, not only pass 1."""

    @staticmethod
    def init_block():
        start = SRC.index('        _stab = self.pih3_adapter_opts.pop("chain_overlap_stab", None) or {}')
        end = SRC.index("        self._uf_prev_tail = None", start)
        import textwrap
        return "def f(self):\n" + textwrap.indent(textwrap.dedent(SRC[start:end]), "    ") + "    return self.chain_overlap_stab\n"

    def stab(self, mode, refine, version=UF, opts=None):
        ns = {"pih3_is_ultraframe": NS["pih3_is_ultraframe"], "UF_DEFAULT_CHAIN_STAB": NS["UF_DEFAULT_CHAIN_STAB"], "uf_overlap": ufo}
        exec(self.init_block(), ns)
        me = types.SimpleNamespace(pih3_adapter_opts=dict(opts or {}), pih3_mode=mode, pih3_refine=refine, pih3_version=version)
        return ns["f"](me), me

    def test_turbo_pass1_with_an_ultraframe_refine_gets_the_default_stabilizer(self):
        cfg, me = self.stab(mode=False, refine=True)                 # accel_mode "Turbo LoRA" + pass2_engine = pi-H3 refine + UltraFrame
        self.assertEqual(cfg, NS["UF_DEFAULT_CHAIN_STAB"])
        self.assertIsNot(cfg, NS["UF_DEFAULT_CHAIN_STAB"], "a copy")
        self.assertNotIn("chain_overlap_stab", me.pih3_adapter_opts, "popped before the adapter cache key")
        # the pure UltraFrame mode (pass 1 on pi-H3) is unchanged
        self.assertEqual(self.stab(mode=True, refine=False)[0], NS["UF_DEFAULT_CHAIN_STAB"])
        self.assertEqual(self.stab(mode=True, refine=True)[0], NS["UF_DEFAULT_CHAIN_STAB"])

    def test_explicit_false_and_other_cases_stay_off(self):
        self.assertIsNone(self.stab(mode=False, refine=True, opts={"chain_overlap_stab": {"enabled": False}})[0])
        self.assertIsNone(self.stab(mode=False, refine=False)[0])                                  # neither pass is pi-H3
        self.assertIsNone(self.stab(mode=False, refine=True, version="1.5 DWD")[0])                # not UltraFrame: off by default
        self.assertIsNone(self.stab(mode=False, refine=True, version="1.0 DWD")[0])

    def test_explicit_true_enables_the_legacy_lut_for_a_refine_only_engine(self):
        cfg, _ = self.stab(mode=False, refine=True, opts={"chain_overlap_stab": {"enabled": True, "lut_hf": True, "hf_max": 0.35, "xfade_frames": 12}})
        self.assertEqual((cfg["lut_hf"], cfg["hf_max"], cfg["xfade_frames"]), (True, 0.35, 12))

    def test_feedback_ref_softening_follows_the_refine_too(self):
        stab = dict(NS["UF_DEFAULT_CHAIN_STAB"])
        helper = UnityGain()
        mem, last, mem0, last0, ns = helper.run_snippet(stab, UF, pih3=False, refine=True)
        self.assertTrue(torch.equal(mem, mem0) and torch.equal(last, last0), "the caller's tensors are untouched")
        self.assertIsNot(ns["memory_frame"], mem)
        self.assertIsNot(ns["last_frame_guide"], last)
        self.assertLess(ufo.lap_variance(ns["memory_frame"]), ufo.lap_variance(mem))
        self.assertLess(ufo.lap_variance(ns["last_frame_guide"]), ufo.lap_variance(last))
        mem, last, _, _, ns = helper.run_snippet(stab, UF, pih3=False, refine=False)            # neither pass pi-H3: untouched
        self.assertIs(ns["memory_frame"], mem)
        self.assertIs(ns["last_frame_guide"], last)
        mem, last, _, _, ns = helper.run_snippet(stab, "1.5 DWD", pih3=False, refine=True)       # any DWD version softens under the stabilizer
        self.assertIsNot(ns["memory_frame"], mem)
        mem, last, _, _, ns = helper.run_snippet(None, UF, pih3=False, refine=True)
        self.assertIs(ns["memory_frame"], mem)
        self.assertIn("if ((self.pih3_mode or self.pih3_refine) and getattr(self, \"chain_overlap_stab\", None) is not None", SRC)

    def refine_method(self):
        tree = ast.parse(SRC)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "initialize_pih3_refine_model")
        pack = types.SimpleNamespace(LakonLabAdapterLoader=object, get_dwd_pixels=lambda *a: None)
        ns = dict(NS)
        ns.update({"_pih3_pack": lambda: pack, "cache_pih3_model": lambda key, loader: (("patched", key), True),
                   "load_pih3_model": lambda *a, **k: None, "pih3_base_key": lambda m: ("input", id(m), ""), "_LOG": logging.getLogger("t"),
                   "pih3_missing_pack_error": lambda: RuntimeError("no pack")})
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)
        return ns["initialize_pih3_refine_model"]

    def engine(self, version, shift_audio):
        calls = []
        me = types.SimpleNamespace(pih3_refine_model=None, initialize_model=lambda: None, pih3_base_file="base.safetensors", raw_model=object(), pih3_refine_steps=4,
                                   pih3_version=version, pih3_refine_tail=1, shift_audio=shift_audio, pih3_adapter_key="", pih3_adapter_opts=None)
        me._apply_sigma_shift = lambda model, shift_audio=None: (calls.append(shift_audio), model)[1]
        me._finish_model = lambda model, pih3=False: ("finished", model)
        return me, calls

    def test_ultraframe_refine_gets_its_trained_audio_shift_even_with_a_turbo_pass1(self):
        fn = self.refine_method()
        me, calls = self.engine(UF, shift_audio=3.0)                  # Turbo LoRA pass 1 runs at audio shift 3
        out = fn(me)
        self.assertEqual(calls, [6.0])
        self.assertEqual(out[0], "finished")
        self.assertIs(fn(me), out, "cached after the first call")
        self.assertEqual(calls, [6.0])
        for version in ("1.0 DWD", "1.5 DWD"):
            me2, calls2 = self.engine(version, shift_audio=3.0)
            fn(me2)
            self.assertEqual(calls2, [3.0], version)                  # the other versions keep their 3.0

    def test_apply_sigma_shift_override(self):
        tree = ast.parse(SRC)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_apply_sigma_shift")
        seen = []

        class Shift:
            @staticmethod
            def execute(model, shift_video, shift_audio):
                seen.append((shift_video, shift_audio))
                return (model,)
        ns = {"MiniMaxH3SigmaShift": Shift, "_LOG": logging.getLogger("t")}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)
        me = types.SimpleNamespace(shift_video=12.0, shift_audio=3.0)
        ns["_apply_sigma_shift"](me, "m")
        ns["_apply_sigma_shift"](me, "m", shift_audio=6)
        ns["_apply_sigma_shift"](me, "m", shift_audio=None)
        self.assertEqual(seen, [(12.0, 3.0), (12.0, 6.0), (12.0, 3.0)])
        self.assertIn("pih3_shift_audio_for(self.pih3_version)", SRC)


class IntraWindowCuts(unittest.TestCase):
    OVERLAP = 22

    def shots(self):
        a = _frames(t=80, seed=1, tex_amp=0.02)
        b = (_frames(t=80, seed=7, tex_amp=0.02) * 0.4)          # a very different, darker shot
        return a, b

    def test_trim_helpers(self):
        a, b = self.shots()
        clip = torch.cat([a[:8], b[:8]])                          # a cut between index 7 and 8
        self.assertEqual(ufo._trim_before_first_cut(clip).shape[0], 8)
        self.assertEqual(ufo._trim_after_last_cut(clip).shape[0], 8)
        self.assertTrue(torch.equal(ufo._trim_before_first_cut(clip), a[:8]))
        self.assertTrue(torch.equal(ufo._trim_after_last_cut(clip), b[:8]))
        self.assertEqual(ufo._trim_before_first_cut(a[:8]).shape[0], 8)           # no cut: untouched
        self.assertEqual(ufo._trim_after_last_cut(a[:8]).shape[0], 8)
        self.assertEqual(ufo._trim_before_first_cut(a[:1]).shape[0], 1)

    def test_a_cut_inside_the_fit_window_does_not_poison_the_lut(self):
        a, b = self.shots()
        ref = a[:40].clone()
        clean = a[:60].clone()
        clean = (clean * 0.97 + 0.01).clamp(0, 1)                    # a mild drift of the same shot
        cut = clean.clone()
        cut[self.OVERLAP + 2 + 8:] = b[self.OVERLAP + 2 + 8:60]       # camera cut at +8 inside pixels[overlap+2 : overlap+18]
        x_clean, x_cut = clean.clone(), cut.clone()
        i_clean = ufo.stabilize_dwd_overlap_frames(x_clean, ref, self.OVERLAP, hf_max=0.35)      # the legacy CDF LUT path exposes the LUT
        i_cut = ufo.stabilize_dwd_overlap_frames(x_cut, ref, self.OVERLAP, hf_max=0.35)
        self.assertTrue(i_cut["applied"], i_cut)
        # the LUT is fitted on the 8 pre-cut frames only: it matches what the clean clip got from its first 8-frame prefix
        prefix = clean.clone()
        prefix[self.OVERLAP + 2 + 8:] = clean[self.OVERLAP + 2 + 8:]
        lut_prefix = ufo.fit_cdf_lut(ufo._histograms(clean[self.OVERLAP + 2:self.OVERLAP + 10])[0], ufo._histograms(ref[-16:])[0])
        self.assertTrue(np.allclose(i_cut["lut"][0], lut_prefix, atol=1e-6) or float(np.abs(i_cut["lut"][0] - i_clean["lut"][0]).max()) < 4.0)
        # without the trim a dark second shot would drag the LUT far from the clean one
        poisoned = ufo.fit_cdf_lut(ufo._histograms(cut[self.OVERLAP + 2:self.OVERLAP + 18])[0], ufo._histograms(ref[-16:])[0])
        self.assertGreater(float(np.abs(poisoned - i_clean["lut"][0]).max()), float(np.abs(i_cut["lut"][0] - i_clean["lut"][0]).max()))

    def test_a_late_cut_in_the_reference_tail_is_trimmed(self):
        a, b = self.shots()
        ref = torch.cat([b[:24], a[:16]])                            # the previous clip cut to shot A 16 frames before its end
        pix = (a[:60] * 0.97 + 0.01).clamp(0, 1)
        info = ufo.stabilize_dwd_overlap_frames(pix.clone(), ref, self.OVERLAP, hf_max=0.0)
        self.assertTrue(info["applied"], info)
        self.assertLess(float(abs(info["luma_diff"])), 0.05)          # compared against shot A only, not the dark shot B

    def test_too_few_clean_frames_is_an_intra_window_cut_calibrated_from_the_overlap(self):
        a, b = self.shots()
        pix = a[:60].clone()
        pix[self.OVERLAP + 2 + 1:] = b[self.OVERLAP + 2 + 1:60]       # cut after only 2 usable fit frames
        info = ufo.stabilize_dwd_overlap_frames(pix, a[:40].clone(), self.OVERLAP, hf_max=0.0)
        self.assertTrue(info["lut_skipped"])
        self.assertEqual(info["cut_reason"], "scene cut (intra-window cut)")
        self.assertEqual(info["mode"], "overlap_sensor_ycbcr")        # the body is two shots: only the conditioned overlap is comparable
        # with the legacy path the same clip is simply skipped, untouched
        pix2 = a[:60].clone()
        pix2[self.OVERLAP + 2 + 1:] = b[self.OVERLAP + 2 + 1:60]
        before = pix2.clone()
        legacy = ufo.stabilize_dwd_overlap_frames(pix2, a[:40].clone(), self.OVERLAP, hf_max=0.35)
        self.assertFalse(legacy["applied"])
        self.assertEqual(legacy["reason"], "scene cut (intra-window cut)")
        self.assertTrue(torch.equal(pix2, before))
        # a reference that ends just after a cut is a different shot from the new clip: a cut, calibrated from the overlap before the guard frames
        info = ufo.stabilize_dwd_overlap_frames(a[:60].clone(), torch.cat([a[:38], b[:2]]), self.OVERLAP, hf_max=0.0)
        self.assertTrue(info["lut_skipped"])
        self.assertTrue(info["cut_reason"].startswith("scene cut"))

    def test_a_cut_right_at_the_first_output_frame_is_caught(self):
        a, b = self.shots()
        pix = torch.cat([a[:22], b[:38]])                             # frame +0 (pixels[overlap]) is already shot B
        info = ufo.stabilize_dwd_overlap_frames(pix, a[:40].clone(), self.OVERLAP, hf_max=0.0)
        self.assertTrue(info["lut_skipped"])
        self.assertGreater(info["seam_mad"], ufo.CUT_SEAM_MAD)
        self.assertTrue(info["cut_reason"].startswith("scene cut"))
        # when the overlap does not match the tail either (the conditioning did not hold) nothing is touched
        pix2 = torch.cat([a[:22], b[:38]])
        before = pix2.clone()
        info2 = ufo.stabilize_dwd_overlap_frames(pix2, b[:40].clone() * 0.3 + 0.6, self.OVERLAP, hf_max=0.0)
        self.assertFalse(info2["applied"])
        self.assertTrue(info2["lut_skipped"])
        self.assertIn("overlap sensor", info2["reason"])
        self.assertTrue(torch.equal(pix2, before))


class DwdRegistry(unittest.TestCase):
    """motion_context_disk's DWD frame registry (register_dwd_frames / register_dwd_truncated_tail), exec'd from source."""

    def setUp(self):
        import collections
        import hashlib
        import threading
        disk = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        tree = ast.parse(disk)
        want = {"dwd_latent_key", "_video_t", "_pair_previous_tail_frames", "register_dwd_frames", "register_dwd_truncated_tail",
                "clear_dwd_frames", "_take_dwd_full", "_dwd_tail", "_dwd_xfade_frames", "_pixels_to_u8_chunked"}
        body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in want)
                or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("PAIR_PREVIOUS_TAIL_T", "_DWD_MAX_ENTRIES", "_FULL_U8_CHUNK_FRAMES") for t in n.targets))]

        def frames_from_video_t(t):          # the H3 VAE grid: latent steps follow the cycle 1, 4, 4, 4, 4
            return sum((1, 4, 4, 4, 4)[i % 5] for i in range(int(t)))
        self.ns = {"torch": torch, "collections": collections, "hashlib": hashlib, "threading": threading, "log": logging.getLogger("t"),
                   "_frames_from_video_t": frames_from_video_t, "_DWD_FRAMES": collections.OrderedDict(), "_X0_CONTEXT": collections.OrderedDict(), "_DWD_LOCK": threading.Lock()}
        exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), "motion_context_disk.py", "exec"), self.ns)
        self.n = self.ns
        self.fv = frames_from_video_t

    def clip(self, t, seed):
        g = torch.Generator().manual_seed(seed)
        video = torch.randn(1, 4, t, 2, 2, generator=g)
        frames = torch.rand(self.fv(t), 4, 4, 3, generator=g)
        return video, frames

    def test_full_u8_is_kept_on_the_newest_entry_only(self):
        reg, frames_ = self.n["register_dwd_frames"], self.n["_DWD_FRAMES"]
        clips = [self.clip(20, s) for s in (1, 2, 3)]
        for v, f in clips:
            self.assertTrue(reg(v, f))
        entries = [frames_[self.n["dwd_latent_key"](v)] for v, _ in clips]
        self.assertIsNone(entries[0]["full_u8"])
        self.assertIsNone(entries[1]["full_u8"])
        self.assertEqual(entries[2]["full_u8"].dtype, torch.uint8)
        self.assertTrue(torch.allclose(entries[2]["full_u8"].float() / 255.0, clips[2][1], atol=1 / 255 / 2 + 1e-6))
        self.n["clear_dwd_frames"]()
        self.assertEqual(len(frames_), 0)

    def test_entries_store_the_join_metadata_and_the_cap_is_six(self):
        self.assertEqual(self.n["_DWD_MAX_ENTRIES"], 6)
        reg, frames_ = self.n["register_dwd_frames"], self.n["_DWD_FRAMES"]
        v, f = self.clip(20, 1)
        reg(v, f, xfade_frames=4, skip_seam_correct=True)
        e = frames_[self.n["dwd_latent_key"](v)]
        self.assertEqual((e["xfade_frames"], e["skip_seam_correct"]), (4, True))
        v2, f2 = self.clip(20, 2)
        reg(v2, f2)
        e2 = frames_[self.n["dwd_latent_key"](v2)]
        self.assertEqual((e2["xfade_frames"], e2["skip_seam_correct"]), (0, False))
        for s in range(10, 20):
            reg(*self.clip(20, s))
        self.assertEqual(len(frames_), 6)

    def test_truncated_tail_is_exactly_the_frames_ending_at_the_context_end(self):
        reg, trunc = self.n["register_dwd_frames"], self.n["register_dwd_truncated_tail"]
        v, f = self.clip(20, 1)                                   # 20 latent steps
        reg(v, f)
        tv = v[:, :, :15]                                         # chain memory dropped 5 steps = one 17-frame cycle
        end = self.fv(15)
        tail_len = min(end, self.n["_pair_previous_tail_frames"](15))
        self.assertLess(tail_len, end)
        # the full float pixels are still there (before the clip's own final decode)
        got = trunc(v, tv, end)
        self.assertTrue(torch.equal(got, f[end - tail_len:end]))
        self.assertTrue(torch.equal(self.n["_dwd_tail"](tv), got), "the truncated latent's key now resolves to its tail")
        # after _take_dwd_full released the float pixels, the 8-bit copy still serves the slice (within 1/255)
        self.n["_take_dwd_full"](v)
        tv2 = v[:, :, :10]
        end2 = self.fv(10)
        got2 = trunc(v, tv2, end2)
        n2 = got2.shape[0]
        self.assertTrue(torch.allclose(got2, f[end2 - n2:end2], atol=1 / 255 / 2 + 1e-6))
        self.assertEqual(got2.dtype, torch.float32)
        self.assertGreaterEqual(float(got2.min()), 0.0)
        self.assertLessEqual(float(got2.max()), 1.0)
        e = self.n["_DWD_FRAMES"][self.n["dwd_latent_key"](tv2)]
        self.assertEqual((e["full"], e["full_u8"], e["xfade_frames"], e["skip_seam_correct"]), (None, None, 0, False))

    def test_truncated_tail_returns_none_when_nothing_fits(self):
        reg, trunc = self.n["register_dwd_frames"], self.n["register_dwd_truncated_tail"]
        v, f = self.clip(20, 1)
        tv = v[:, :, :15]
        self.assertIsNone(trunc(v, tv, self.fv(15)))             # clip never registered
        reg(v, f)
        self.assertIsNone(trunc(v, tv, 0))
        self.assertIsNone(trunc(v, tv, int(f.shape[0]) + 5))     # end beyond the clip
        # a newer clip evicts the u8 copy: with the float pixels also gone there is nothing to slice
        self.n["_take_dwd_full"](v)
        reg(*self.clip(20, 2))
        self.assertIsNone(trunc(v, tv, self.fv(15)))

    def test_pair_decode_hands_skip_seam_correct_to_the_render(self):
        disk = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        i = disk.index("def _dwd_pair_decoded")
        self.assertIn('meta["skip_seam_correct"] = bool(entry.get("skip_seam_correct", False))', disk[i:i + 2500])

    def test_master_node_registers_the_truncated_tail_and_resets_the_flags_per_clip(self):
        node = (ROOT / "master_node.py").read_text(encoding="utf-8")
        i = node.index("ctx_latent, ctx_draft = previous_proxy, previous_draft")
        block = node[i:node.index("engine.chain_memory_pick =", i)]
        self.assertLess(block.index("engine._uf_ctx_tail = None"), block.index("truncate_context_latent_info"))
        self.assertLess(block.index("engine._uf_ctx_truncated = False"), block.index("truncate_context_latent_info"))
        self.assertIn('motion_context_disk.register_dwd_truncated_tail(', block)
        self.assertIn('int(cinfo["context_end_frame"])', block)
        self.assertIn("registered %d truncated DWD tail frames ending at frame %d for chain memory context", block)
        self.assertIn("engine._uf_ctx_tail = trunc_tail", block)
        self.assertIn("engine._uf_ctx_truncated = True", block)


class RecipeAliases(unittest.TestCase):
    OLD = {mix: [f"UltraFrame \u00b7 {mix} pi-H3 1.5 + v2 {k}" for k in ("polish (recommended)", "polish + RealismSlider (photoreal)", "polish + Audio-Post 320p 8-step CFG4")]
           for mix in ("50/50", "70/30")}
    NEW = ["UltraFrame \u00b7 v3 clean chain + polish (recommended)", "UltraFrame \u00b7 v3 clean chain + RealismSlider (photoreal)",
           "UltraFrame \u00b7 v3 clean chain + Audio-Post 320p 8-step CFG4"]

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("pih3_recipes", ROOT / "pih3_recipes.py")
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)
        node = (ROOT / "master_node.py").read_text(encoding="utf-8")
        check = node[node.index("        # pih3_recipe: a retired"):node.index("        # accel_mode: API graphs saved before PDD mode was removed")]
        cls.node = node
        cls.check_src = check

    def validate(self, name):
        """Run master_node's pih3_recipe validation lines on their own."""
        import textwrap
        ns = {"PIH3_RECIPES": self.mod.PIH3_RECIPES, "PIH3_RECIPE_ALIASES": self.mod.PIH3_RECIPE_ALIASES, "pih3_recipe": name}
        src = "def f():\n" + textwrap.indent(textwrap.dedent(self.check_src), "    ") + "    return None\n"
        exec(src, ns)
        return ns["f"]()

    def test_alias_table_is_exactly_the_six_retired_names(self):
        al = self.mod.PIH3_RECIPE_ALIASES
        self.assertEqual(len(al), 6)
        for mix in ("50/50", "70/30"):
            self.assertEqual([al[n] for n in self.OLD[mix]], self.NEW)
        for old in al:
            self.assertNotIn(old, self.mod.PIH3_RECIPES)
        for new in al.values():
            self.assertIn(new, self.mod.PIH3_RECIPES)

    def test_retired_names_resolve_to_the_exact_v3_json(self):
        for mix in ("50/50", "70/30"):
            for old, new in zip(self.OLD[mix], self.NEW):
                got = self.mod.resolve_pih3_adapter_json("", old)
                self.assertEqual(got, self.mod.PIH3_RECIPES[new], old)
                self.assertNotIn("adapter_blend", got)
        # a wired socket still wins, unknown / empty names still mean stock, current names are unchanged
        self.assertEqual(self.mod.resolve_pih3_adapter_json('{"x": 1}', self.OLD["50/50"][0]), '{"x": 1}')
        self.assertEqual(self.mod.resolve_pih3_adapter_json("", "gone"), "")
        self.assertEqual(self.mod.resolve_pih3_adapter_json("", None), "")
        self.assertEqual(self.mod.resolve_pih3_adapter_json("", self.NEW[0]), self.mod.PIH3_RECIPES[self.NEW[0]])

    def test_validate_inputs_accepts_current_retired_and_empty_names_but_not_bogus_ones(self):
        self.assertIn("pih3_version=None, pih3_recipe=None):", self.node)
        for name in list(self.mod.PIH3_RECIPES) + self.OLD["50/50"] + self.OLD["70/30"] + ["", None]:
            self.assertIsNone(self.validate(name), name)
        for bad in ("UltraFrame \u00b7 50/50 pi-H3 1.5 + v2 polish (typo)", "nope", "UltraFrame \u00b7 90/10 pi-H3 1.5 + v2 polish (recommended)"):
            err = self.validate(bad)
            self.assertIsInstance(err, str)
            self.assertIn("pih3_recipe", err)
            self.assertIn(bad, err)

    def test_frontend_migrates_the_same_names(self):
        js = (ROOT / "web" / "master_extender.js").read_text(encoding="utf-8")
        self.assertIn('["50/50", "70/30"]', js)
        self.assertIn("pih3RecipeValue(PIH3_RECIPE_ALIASES[pih3Recipe.value] ?? pih3Recipe.value, comboValues(pih3Recipe))", js)
        for new in self.NEW:
            self.assertIn(new.replace("\u00b7", "\\u00b7"), js)


class ChainStabModes(unittest.TestCase):
    """lut_hf false = boundary crossfade only: the LUT / HF stabilizer is never called but xfade_frames still reaches register_dwd_frames."""

    def build(self, cfg, info=None):
        tree = ast.parse(SRC)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
        fns = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("_collect_dwd_pixels", "_stabilize_dwd_pixels")]
        self.calls = []
        self.registered = []
        self.skips = []
        self.refs = []
        self.forced = []
        calls = self.calls
        info = info or {"applied": True, "hf_a": 0.1, "src_lap_v": 1, "ref_lap_v": 1, "target_lap_v": 1}
        fake_ufo = types.SimpleNamespace(
            stabilize_dwd_overlap_frames=lambda *a, **k: (calls.append(("stabilize", a[2], a[3], a[5])), self.refs.append(a[1]),
                                                          self.forced.append(k.get("force_overlap_sensor")), info)[3],
            tail_floor_lap_v=lambda frames: (calls.append(("floor",)), 7.0)[1],
            maybe_update_anchor=lambda anchor, clip, **k: clip if anchor is None else anchor,
            compute_body_grade_stats=lambda frames: (self.stats_made.append({"clip": len(self.stats_made)}), self.stats_made[-1])[1],
            match_body_grade_inplace=lambda pixels, ref, **k: (self.grade_calls.append((ref, k)),
                                                               {"applied": True, "gamma": 1.0, "c_gain": 1.0, "cb_gain": 1.0, "cr_gain": 1.0})[1])
        self.stats_made, self.grade_calls = [], []
        pix = torch.rand(30, 8, 8, 3)
        dwd = types.SimpleNamespace(DWD_PIXELS={"fp": pix}, latent_fingerprint=lambda v: "fp")
        ns = {"inspect": __import__("inspect"), "_LOG": logging.getLogger("t"), "uf_overlap": fake_ufo,
              "pih3_dwd_module": lambda pack: dwd, "_pih3_pack": lambda: None,
              "_streams_from_latent": lambda latent, name: (latent["video"], None)}
        exec(compile(ast.fix_missing_locations(ast.Module(body=fns, type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)

        def sink(video, pixels, xfade_frames=None, skip_seam_correct=False):
            self.registered.append(xfade_frames)
            self.skips.append(skip_seam_correct)
            return True
        eng = types.SimpleNamespace(chain_overlap_stab=cfg, dwd_sink=sink, _uf_overlap=22, _uf_prev_tail=None, _uf_floor_lap_v=None, pih3_audio_post=None,
                                    _last_dwd_frames=None, _uf_ctx_tail=None, _uf_ctx_truncated=False)
        eng._stabilize_dwd_pixels = types.MethodType(ns["_stabilize_dwd_pixels"], eng)
        eng._collect = types.MethodType(ns["_collect_dwd_pixels"], eng)
        return eng, pix

    def run_clips(self, eng, n=2):
        for clip_index in range(n):
            eng._collect({"video": "v"}, clip_index)
            eng._collect.__func__.__globals__["pih3_dwd_module"](None).DWD_PIXELS["fp"] = torch.rand(30, 8, 8, 3)

    LUT_ONLY = {"lut_hf": True, "hf_radius": 2.0, "hf_max": 0.0, "xfade_frames": 4}

    def test_continuous_join_gets_the_crossfade_and_skips_the_legacy_seam_correction(self):
        eng, _ = self.build(dict(self.LUT_ONLY))
        self.run_clips(eng)
        self.assertEqual((self.registered, self.skips), ([None, 4], [False, True]))

    def test_scene_cut_gets_no_crossfade_and_no_legacy_seam_correction(self):
        eng, _ = self.build(dict(self.LUT_ONLY), info={"applied": False, "lut_skipped": True, "reason": "scene cut (mad=0.3)"})
        self.run_clips(eng)
        # xfade 0 (so no boundary_offset_decay) AND skip_seam_correct (so no legacy _correct_current_segment either)
        self.assertEqual((self.registered, self.skips), ([None, None], [False, True]))

    def test_failed_or_impossible_fit_is_treated_like_a_cut(self):
        eng, _ = self.build(dict(self.LUT_ONLY), info={"applied": False, "reason": "tail shorter than the overlap"})
        self.run_clips(eng)
        self.assertEqual((self.registered, self.skips), ([None, None], [False, True]))

    def test_chain_memory_context_join_is_a_visual_cut_but_the_lut_uses_the_truncated_tail(self):
        eng, _ = self.build(dict(self.LUT_ONLY))
        eng._collect({"video": "v"}, 0)
        eng._collect.__func__.__globals__["pih3_dwd_module"](None).DWD_PIXELS["fp"] = torch.rand(30, 8, 8, 3)
        ctx_tail = torch.full((12, 8, 8, 3), 0.25)
        eng._uf_ctx_tail, eng._uf_ctx_truncated = ctx_tail, True
        eng._collect({"video": "v"}, 1)
        self.assertIs(self.refs[-1], ctx_tail, "the LUT compares against the frames that conditioned the clip, not clip i-1's last frames")
        self.assertEqual((self.registered, self.skips), ([None, None], [False, True]))
        self.assertIsNone(eng._uf_ctx_tail)                      # consumed
        self.assertFalse(eng._uf_ctx_truncated)

    def test_chain_memory_join_without_lut_is_still_a_cut(self):
        eng, _ = self.build({"lut_hf": False, "hf_radius": 2.0, "hf_max": 0.45, "xfade_frames": 4})
        eng._uf_ctx_truncated = True
        eng._collect({"video": "v"}, 0)
        eng._collect.__func__.__globals__["pih3_dwd_module"](None).DWD_PIXELS["fp"] = torch.rand(30, 8, 8, 3)
        eng._uf_ctx_truncated = True
        eng._collect({"video": "v"}, 1)
        self.assertEqual((self.registered[1], self.skips[1]), (None, True))
        self.assertEqual(self.calls, [])

    SENSOR = {"applied": True, "lut_skipped": True, "mode": "overlap_sensor_ycbcr", "ovl_mad": 0.02, "gamma": 1.0, "c_gain": 0.9,
              "cb_gain": 0.8, "cr_gain": 0.85, "ref_lap_v": 30.0, "post_lap_v": 31.0}
    SMOOTH = {"applied": True, "lut_skipped": False, "mode": "smooth_ycbcr", "gamma": 1.0, "c_gain": 0.9, "cb_gain": 0.8, "cr_gain": 0.85}

    def test_overlap_sensor_calibration_on_a_cut_is_still_a_cut_for_the_join(self):
        eng, _ = self.build(dict(self.LUT_ONLY), info=dict(self.SENSOR))
        self.run_clips(eng, n=3)
        self.assertEqual((self.registered, self.skips), ([None, None, None], [False, True, True]))      # no xfade, no legacy correction
        self.assertEqual(self.forced, [False, False])                                                    # not a chain-memory join

    def test_continuous_join_with_smooth_grade_gets_the_crossfade(self):
        eng, _ = self.build(dict(self.LUT_ONLY), info=dict(self.SMOOTH))
        self.run_clips(eng, n=3)
        self.assertEqual((self.registered, self.skips), ([None, 4, 4], [False, True, True]))

    def test_truncated_join_forces_the_overlap_sensor_on_the_ctx_tail_and_stays_a_cut(self):
        eng, _ = self.build(dict(self.LUT_ONLY), info=dict(self.SENSOR))
        eng._collect({"video": "v"}, 0)
        eng._collect.__func__.__globals__["pih3_dwd_module"](None).DWD_PIXELS["fp"] = torch.rand(30, 8, 8, 3)
        ctx_tail = torch.full((24, 8, 8, 3), 0.25)
        eng._uf_ctx_tail, eng._uf_ctx_truncated = ctx_tail, True
        eng._collect({"video": "v"}, 1)
        self.assertIs(self.refs[-1], ctx_tail)
        self.assertEqual(self.forced, [True])
        self.assertEqual((self.registered[1], self.skips[1]), (None, True))
        self.assertFalse(eng._uf_ctx_truncated)
        self.assertIsNone(eng._uf_ctx_tail)

    def test_body_grade_state_and_calls_are_gone_from_the_engine(self):
        i = SRC.index("    def _stabilize_dwd_pixels")
        block = SRC[SRC.index("def _collect_dwd_pixels"):SRC.index("    def _pih3_clean_context(self, previous_draft")]
        self.assertNotIn("match_body_grade_inplace", block)
        self.assertNotIn("_uf_prev_body_grade", SRC)
        # the only body statistics the engine keeps are clip 1's weak long-chain anchor (never a pairwise "previous body" grade)
        self.assertIn("_uf_anchor_stats", block)
        self.assertNotIn("_uf_prev_body", block)
        self.assertIn("force_overlap_sensor=ctx_truncated", SRC[i:])

    def test_old_sinks_without_the_new_keywords_keep_working(self):
        eng, _ = self.build(dict(self.LUT_ONLY))
        got = []
        eng.dwd_sink = lambda video, pixels: (got.append(1), True)[1]
        self.run_clips(eng)
        self.assertEqual(got, [1, 1])

    def test_lut_hf_false_skips_the_stabilizer_but_passes_xfade_4(self):
        eng, pix = self.build({"lut_hf": False, "hf_radius": 2.0, "hf_max": 0.45, "xfade_frames": 4})
        for clip_index in (0, 1, 2):
            eng._collect({"video": "v"}, clip_index)
            # re-arm the stash for the next clip (the engine pops it)
            eng._collect.__func__.__globals__["pih3_dwd_module"](None).DWD_PIXELS["fp"] = torch.rand(30, 8, 8, 3)
        self.assertEqual(self.calls, [], "no LUT / HF call, no floor bookkeeping")
        self.assertEqual(self.registered, [None, 4, 4])         # clip 1: plain register; clips 2+: xfade_frames=4
        self.assertIsNone(eng._uf_prev_tail)
        self.assertIsNone(eng._uf_floor_lap_v)

    def test_lut_hf_true_still_runs_the_stabilizer(self):
        cfg = {"lut_hf": True, "hf_radius": 0.85, "hf_max": 0.35, "xfade_frames": 12}
        eng, pix = self.build(cfg)
        eng._collect({"video": "v"}, 0)
        self.assertEqual(self.calls, [("floor",)])
        self.assertIsNotNone(eng._uf_prev_tail)                  # the next clip's reference was kept
        dwd = eng._collect.__func__.__globals__["pih3_dwd_module"](None)
        dwd.DWD_PIXELS["fp"] = torch.rand(30, 8, 8, 3)
        eng._collect({"video": "v"}, 1)
        self.assertIn(("stabilize", 22, 7.0, 0.35), self.calls)      # hf_max > 0: the floor was recorded on clip 1 and is used
        self.assertEqual(self.registered, [None, 12])

    def test_default_is_lut_only_no_floor_no_blur_and_xfade_4(self):
        self.assertEqual(NS["UF_DEFAULT_CHAIN_STAB"], {"lut_hf": True, "hf_radius": 2.0, "hf_max": 0.0, "xfade_frames": 4, "anchor_pull": 0.20})
        eng, pix = self.build(dict(NS["UF_DEFAULT_CHAIN_STAB"]))
        for clip_index in (0, 1):
            eng._collect({"video": "v"}, clip_index)
            eng._collect.__func__.__globals__["pih3_dwd_module"](None).DWD_PIXELS["fp"] = torch.rand(30, 8, 8, 3)
        self.assertNotIn(("floor",), self.calls, "no blur floor is needed without a blur")
        self.assertEqual(self.calls, [("stabilize", 22, None, 0.0)])
        self.assertIsNone(eng._uf_floor_lap_v)
        self.assertIsNotNone(eng._uf_prev_tail)                        # the LUT matches against the previous clip's registered tail
        self.assertEqual(self.registered, [None, 4])

    def test_defaults_and_wiring(self):
        self.assertEqual(NS["UF_DEFAULT_CHAIN_STAB"], {"lut_hf": True, "hf_radius": 2.0, "hf_max": 0.0, "xfade_frames": 4, "anchor_pull": 0.20})
        self.assertIn("self.chain_overlap_stab = dict(UF_DEFAULT_CHAIN_STAB)", SRC)
        self.assertIn('(getattr(self, "chain_overlap_stab", None) or {}).get("lut_hf")', SRC)     # render_clip tail capture only for lut_hf
        # an explicit false still turns the whole thing off, and the default is only for UltraFrame
        self.assertIn('_stab.get("enabled") is None and _stab_on', SRC)


def _lora(sd, root, out_f, in_f, rank, seed):
    g = torch.Generator().manual_seed(seed)
    sd[root + ".lora_A.weight"] = torch.randn(rank, in_f, generator=g)
    sd[root + ".lora_B.weight"] = torch.randn(out_f, rank, generator=g)


def _delta(sd, root):
    a, b = sd[root + ".lora_A.weight"], sd[root + ".lora_B.weight"]
    scale = float(sd[root + ".alpha"]) / a.shape[0] if root + ".alpha" in sd else 1.0
    return scale * (b @ a)


class Blend(unittest.TestCase):
    """UltraFrame-shaped state dicts: rank-64-style LoRAs on blocks 0-45 attn/mlp, adaln_proj everywhere, full weights on 46-49,
    an FP16 dwd_pixel_refiner and final_layer.audio_out."""

    def build(self, seed):
        sd = {}
        for blk in range(50):
            if blk <= 45:
                _lora(sd, f"blocks.{blk}.attn.qkv_proj", 6, 4, 3, seed + blk)
                _lora(sd, f"blocks.{blk}.mlp.fc1", 8, 4, 2, seed + 100 + blk)
            else:
                sd[f"blocks.{blk}.attn.qkv_proj.weight"] = torch.randn(6, 4, generator=torch.Generator().manual_seed(seed + blk))
            sd[f"blocks.{blk}.adaln_proj.linear.weight"] = torch.randn(18, 4, generator=torch.Generator().manual_seed(seed + 200 + blk))
            sd[f"blocks.{blk}.adaln_proj.linear.bias"] = torch.randn(18, generator=torch.Generator().manual_seed(seed + 300 + blk))
        sd["dwd_pixel_refiner.conv.weight"] = torch.randn(3, 3, generator=torch.Generator().manual_seed(seed + 400)).half()
        sd["final_layer.audio_out.weight"] = torch.randn(2, 4, generator=torch.Generator().manual_seed(seed + 500))
        return sd

    def test_rank_concat_on_blocks_0_45_attn_mlp_only(self):
        sd, other = self.build(1), self.build(7)
        ref = {k: v.clone() for k, v in sd.items()}
        mix = 0.30
        pairs, full, skipped = NS["blend_pih3_adapters"](sd, other, mix, set(range(46)), False, ["attn", "mlp"])
        self.assertEqual(pairs, 46 * 2)
        self.assertEqual(full, 0)
        for blk in (0, 17, 45):
            for lay in ("attn.qkv_proj", "mlp.fc1"):
                root = f"blocks.{blk}.{lay}"
                want = (1 - mix) * _delta(ref, root) + mix * _delta(other, root)
                self.assertTrue(torch.allclose(_delta(sd, root), want, atol=1e-5), root)
                # exact rank concatenation: r1 + r2
                self.assertEqual(sd[root + ".lora_A.weight"].shape[0], ref[root + ".lora_A.weight"].shape[0] + other[root + ".lora_A.weight"].shape[0])
        untouched = [k for k in ref if not re.match(r"blocks\.(\d|[1-3]\d|4[0-5])\.(attn|mlp)\.", k)]
        self.assertGreater(len(untouched), 100)
        for k in untouched:      # adaln_proj, blocks 46-49, dwd_pixel_refiner, final_layer.audio_out stay 100 % UltraFrame
            self.assertTrue(torch.equal(sd[k], ref[k]), k)
        for k in ("blocks.20.adaln_proj.linear.weight", "blocks.47.attn.qkv_proj.weight", "dwd_pixel_refiner.conv.weight", "final_layer.audio_out.weight"):
            self.assertTrue(torch.equal(sd[k], ref[k]), k)

    def test_mix_zero_is_a_noop(self):
        sd, other = self.build(1), self.build(7)
        ref = {k: v.clone() for k, v in sd.items()}
        self.assertEqual(NS["blend_pih3_adapters"](sd, other, 0.0, set(range(46)), False, ["attn", "mlp"]), (0, 0, 0))
        self.assertTrue(all(torch.equal(sd[k], ref[k]) for k in ref))


def _frames(t=30, h=48, w=64, seed=0, tex_amp=0.25):
    """A structured clip: moving gradient + texture, with a patch of exact black (0) in every frame."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    base = torch.stack([0.2 + 0.6 * xx, 0.15 + 0.6 * yy, 0.3 + 0.4 * (xx * yy)], dim=-1)
    # texture is spatial and (almost) static over time, like real video: consecutive frames differ by a small jitter only
    # (frame-independent noise would read as a camera cut to the intra-window cut detector)
    static = torch.rand(h, w, 3, generator=g) - 0.5
    jitter = torch.rand(t, h, w, 3, generator=g) - 0.5
    tex = (static.unsqueeze(0) + 0.08 * jitter) * tex_amp
    clip = (base.unsqueeze(0) + tex).clamp(0, 1)
    clip[:, :6, :8] = 0.0
    return clip


def _sharpen(frames, amount):
    return (frames + amount * (frames - ufo.gaussian_blur_frames(frames, 1.0))).clamp(0, 1)


def _drift(frames, tint=(1.06, 1.0, 0.95), contrast=1.08, sharpen=1.0):
    """A realistic per-clip grade drift (a few levels of orange cast and contrast, black stays black) plus extra sharpness. Stays inside
    the stabilizer's +-18-level LUT clamp and below its scene-cut thresholds."""
    x = frames * torch.tensor(list(tint))
    x = ((x - 0.5) * contrast + 0.5) * (frames > 0)
    return _sharpen(x.clamp(0, 1), sharpen) * (frames > 0)      # exact blacks stay exact


class Stabilizer(unittest.TestCase):
    OVERLAP = 22

    def setUp(self):
        self.ref = _frames(seed=1)                       # the previous clip's registered tail
        self.pix = _drift(_frames(seed=1))               # the new clip, drifted in colour / contrast / sharpness
        self.floor = ufo.tail_floor_lap_v(self.ref[-self.OVERLAP:])

    def mad(self, a, b):
        return float((a - b).abs().mean())

    def test_color_contrast_and_sharpness_are_pulled_back(self):
        pix = self.pix.clone()
        ref_ovl = self.ref[-(self.OVERLAP - 4):]
        before = self.mad(pix[4:self.OVERLAP], ref_ovl)
        lv_before = ufo.lap_variance(pix[4:self.OVERLAP])
        ref_lv = ufo.lap_variance(ref_ovl)
        self.assertGreater(lv_before, ref_lv * 1.03)
        info = ufo.stabilize_dwd_overlap_frames(pix, self.ref, self.OVERLAP, floor_lap_v=self.floor)
        self.assertTrue(info["applied"])
        after = self.mad(pix[4:self.OVERLAP], ref_ovl)
        self.assertLess(after, before * 0.85, (before, after))   # texture differs frame to frame; the cast is checked below
        # per-channel means (the orange cast) move back toward the reference
        cast_before = (self.pix[4:self.OVERLAP].mean((0, 1, 2)) - ref_ovl.mean((0, 1, 2))).abs().max()
        cast_after = (pix[4:self.OVERLAP].mean((0, 1, 2)) - ref_ovl.mean((0, 1, 2))).abs().max()
        self.assertLess(float(cast_after), float(cast_before) * 0.4)
        # contrast (luma std) too
        self.assertLess(abs(float(ufo._luma(pix[4:self.OVERLAP]).std()) - float(ufo._luma(ref_ovl).std())),
                        abs(float(ufo._luma(self.pix[4:self.OVERLAP]).std()) - float(ufo._luma(ref_ovl).std())))
        # sharpness lands near the target (max of reference and floor) and never below the floor
        lv_after = ufo.lap_variance(pix[4:self.OVERLAP])
        self.assertLess(lv_after, lv_before)
        self.assertGreaterEqual(lv_after, self.floor * 0.97)
        self.assertGreater(info["hf_a"], 0.0)
        self.assertLessEqual(info["hf_a"], 0.35 + 1e-9)

    def test_blacks_stay_anchored(self):
        info = ufo.stabilize_dwd_overlap_frames(self.pix.clone(), self.ref, self.OVERLAP, floor_lap_v=self.floor)
        lut = info["lut"]
        self.assertEqual(lut.shape, (3, 256))
        self.assertTrue(np.all(lut[:, 0] == 0.0))
        self.assertTrue(np.all(lut[:, 255] == 255.0))
        self.assertTrue(np.all(np.diff(lut, axis=1) >= -1e-9), "monotone")
        # the LUT alone maps 0 -> 0 exactly in every frame
        lut_only = self.pix.clone()
        ufo.apply_luts_inplace(lut_only, lut)
        self.assertEqual(float(lut_only[:, :6, :8].max()), 0.0)
        # with the HF blend on top, the interior of the black patch (away from its edges, which blur into neighbours) stays 0
        pix = self.pix.clone()
        ufo.stabilize_dwd_overlap_frames(pix, self.ref, self.OVERLAP, floor_lap_v=self.floor)
        self.assertEqual(float(pix[:, :2, :2].max()), 0.0)

    def test_floor_stops_the_sharpness_walking_down(self):
        base = self.pix.clone()
        a = base.clone()
        ufo.stabilize_dwd_overlap_frames(a, self.ref, self.OVERLAP, floor_lap_v=0.0)
        high_floor = ufo.lap_variance(self.pix[4:self.OVERLAP]) * 0.9       # a floor above the reference's own sharpness
        b = base.clone()
        info = ufo.stabilize_dwd_overlap_frames(b, self.ref, self.OVERLAP, floor_lap_v=high_floor)
        self.assertEqual(info["target_lap_v"], max(info["ref_lap_v"], high_floor))
        self.assertGreaterEqual(ufo.lap_variance(b[4:self.OVERLAP]), ufo.lap_variance(a[4:self.OVERLAP]))   # less blur with a higher floor
        # an already-soft clip is never blurred further
        soft = ufo.gaussian_blur_frames(self.ref, 1.5)
        s = soft.clone()
        info = ufo.stabilize_dwd_overlap_frames(s, self.ref, self.OVERLAP, floor_lap_v=self.floor)
        self.assertEqual(info["hf_a"], 0.0)

    def test_identical_clip_is_left_essentially_alone(self):
        pix = self.ref.clone()
        ufo.stabilize_dwd_overlap_frames(pix, self.ref, self.OVERLAP, floor_lap_v=self.floor)
        self.assertLess(self.mad(pix, self.ref), 0.02)

    def test_edge_cases_leave_pixels_untouched(self):
        cases = {
            "overlap < 8": (self.pix.clone(), self.ref, 7),
            "short tail": (self.pix.clone(), self.ref[:2], self.OVERLAP),
            "short tail, tiny clip": (self.pix[:25].clone(), self.ref[:10], self.OVERLAP),
            "clip shorter than the overlap": (self.pix[:15].clone(), self.ref, self.OVERLAP),
            "size mismatch": (self.pix.clone(), self.ref[:, :40], self.OVERLAP),
        }
        for name, (pix, tail, overlap) in cases.items():
            before = pix.clone()
            info = ufo.stabilize_dwd_overlap_frames(pix, tail, overlap, floor_lap_v=self.floor)
            self.assertFalse(info["applied"], name)
            self.assertTrue(torch.equal(pix, before), name)
        nan = self.pix.clone()
        nan[26, 3, 3, 0] = float("nan")      # inside the fit window pixels[24:40]
        info = ufo.stabilize_dwd_overlap_frames(nan, self.ref, self.OVERLAP)
        self.assertFalse(info["applied"])
        self.assertFalse(ufo.stabilize_dwd_overlap_frames(None, self.ref, self.OVERLAP)["applied"])
        self.assertFalse(ufo.stabilize_dwd_overlap_frames(self.pix.clone(), None, self.OVERLAP)["applied"])

    def test_degenerate_content_does_not_crash(self):
        flat = torch.full((30, 16, 16, 3), 0.4)
        out = flat.clone()
        info = ufo.stabilize_dwd_overlap_frames(out, flat.clone(), 12, floor_lap_v=1.0)
        self.assertTrue(info["applied"])
        self.assertTrue(torch.isfinite(out).all())
        self.assertLessEqual(float(out.max()), 1.0)
        black = torch.zeros(30, 16, 16, 3)
        o2 = black.clone()
        ufo.stabilize_dwd_overlap_frames(o2, black.clone(), 12)
        self.assertEqual(float(o2.max()), 0.0)

    def test_hf_blur_is_a_normalised_separable_gaussian(self):
        k = ufo._gauss_kernel(0.85)
        self.assertAlmostEqual(float(k.sum()), 1.0, places=6)
        const = torch.full((2, 9, 9, 3), 0.5)
        self.assertTrue(torch.allclose(ufo.gaussian_blur_frames(const, 0.85), const, atol=1e-6))

    def test_engine_registers_stabilized_pixels_and_keeps_the_sink_signature(self):
        # stabilizer runs before the sink call; an old (video, pixels) sink still works because xfade_frames is only passed when it is accepted
        i = SRC.index("def _collect_dwd_pixels")
        block = SRC[i:SRC.index("def _stabilize_dwd_pixels")]
        self.assertLess(block.index("_stabilize_dwd_pixels"), block.index("sink(video, pixels"))
        self.assertIn('"xfade_frames" in params', block)
        self.assertIn('"skip_seam_correct" in params', block)
        self.assertIn("ok = bool(sink(video, pixels, **extra))", block)
        disk = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        self.assertIn("def register_dwd_frames(video, pixels, xfade_frames=None, skip_seam_correct=False, keep_full_u8=True):", disk)
        self.assertIn('"xfade_frames": int(xfade_frames or 0)', disk)


class CleanWindow(unittest.TestCase):
    """The fit window is the generated body (pixels[overlap + 2 : overlap + 18]), never the conditioned overlap."""
    OVERLAP = 22

    def clip(self, spike):
        ref = _frames(t=40, seed=3)
        body = _frames(t=60, seed=3)
        pix = body.clone()
        if spike:      # the conditioned overlap: +0.04 brighter (~+10 luma) and 2-3x sharper than the generated body
            ov = _sharpen((pix[:self.OVERLAP] + 0.04).clamp(0, 1), 2.0)
            ov[:, :6, :8] = 0.0
            pix[:self.OVERLAP] = ov
        return ref, pix, body

    def test_overlap_spike_does_not_darken_or_blur_the_body(self):
        ref, pix, body = self.clip(spike=True)
        floor = ufo.tail_floor_lap_v(ref[-self.OVERLAP:])
        before_mean = float(pix[self.OVERLAP:].mean())
        info = ufo.stabilize_dwd_overlap_frames(pix, ref, self.OVERLAP, floor_lap_v=floor)
        self.assertEqual(info["window"], "body")
        self.assertTrue(info["applied"])
        # the body already matches the reference, so the body is left essentially alone (an overlap-fitted LUT would darken it ~0.04)
        self.assertAlmostEqual(float(pix[self.OVERLAP:].mean()), before_mean, delta=0.01)
        self.assertLess(float((pix[self.OVERLAP:] - body[self.OVERLAP:]).abs().mean()), 0.01)
        self.assertEqual(info["hf_a"], 0.0)                                 # the spike's sharpness never reaches the fit
        # contrast (luma std) of the body is preserved
        self.assertAlmostEqual(float(ufo._luma(pix[self.OVERLAP:]).std()), float(ufo._luma(body[self.OVERLAP:]).std()), delta=0.01)

    def test_window_choice_and_fallback(self):
        ref, pix, _ = self.clip(spike=False)
        self.assertEqual(ufo.stabilize_dwd_overlap_frames(pix.clone(), ref, self.OVERLAP)["window"], "body")
        self.assertEqual(ufo.stabilize_dwd_overlap_frames(pix[:self.OVERLAP + 7].clone(), ref, self.OVERLAP)["window"], "overlap")
        self.assertEqual(ufo.stabilize_dwd_overlap_frames(pix[:self.OVERLAP + 8].clone(), ref, self.OVERLAP)["window"], "body")
        # the body window starts overlap + 2 and is at most 16 frames: change frames outside it and the fit does not move
        a, b = pix.clone(), pix.clone()
        b[:self.OVERLAP] = 1.0 - b[:self.OVERLAP]          # the conditioned overlap: never read by the fit
        b[self.OVERLAP + 18:] = 0.0
        la = ufo.stabilize_dwd_overlap_frames(a, ref, self.OVERLAP)["lut"]
        lb = ufo.stabilize_dwd_overlap_frames(b, ref, self.OVERLAP)["lut"]
        self.assertTrue(np.array_equal(la, lb))

    def test_all_frames_are_stabilized(self):
        ref, pix, _ = self.clip(spike=False)
        drifted = _drift(pix)
        out = drifted.clone()
        ufo.stabilize_dwd_overlap_frames(out, ref, self.OVERLAP)
        for sl in (slice(0, 5), slice(30, 35), slice(55, 60)):     # overlap, body and tail all moved back
            self.assertLess(float((out[sl] - pix[sl]).abs().mean()), float((drifted[sl] - pix[sl]).abs().mean()))

    def test_hf_bisection_is_accurate_and_monotone(self):
        base = _frames(t=8, seed=5)
        sharp = _sharpen(base, 2.0)
        blur = ufo.gaussian_blur_frames(sharp[ufo._pick_indices(8)], 0.85)
        probe = sharp[ufo._pick_indices(8)]

        def lv(a):
            return ufo.lap_variance(probe * (1 - a) + blur * a)
        grid = [lv(0.35 * i / 10) for i in range(11)]
        self.assertTrue(all(x > y for x, y in zip(grid, grid[1:])), "lapV falls monotonically with the blend weight")
        target = lv(0.17)
        a = ufo.fit_hf_attenuation(sharp, target, 0.85, 0.35)
        self.assertAlmostEqual(a, 0.17, delta=0.01)
        self.assertAlmostEqual(lv(a), target, delta=target * 0.02)
        self.assertEqual(ufo.fit_hf_attenuation(sharp, grid[0] * 2, 0.85, 0.35), 0.0)          # not sharper than the target
        self.assertEqual(ufo.fit_hf_attenuation(sharp, grid[-1] * 0.5, 0.85, 0.35), 0.35)       # unreachable target: capped at hf_max
        self.assertEqual(ufo.fit_hf_attenuation(sharp, target, 0.85, 0.0), 0.0)

    def test_hf_fit_blurs_once_and_bisects(self):
        calls = []
        orig = ufo.gaussian_blur_frames
        sharp = _sharpen(_frames(t=8, seed=5), 2.0)
        ufo.gaussian_blur_frames = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
        try:
            ufo.fit_hf_attenuation(sharp, ufo.lap_variance(sharp) * 0.8, 0.85, 0.35)
        finally:
            ufo.gaussian_blur_frames = orig
        self.assertEqual(len(calls), 1)

    def test_chunk_passes_use_cuda_when_available(self):
        src = (ROOT / "uf_overlap.py").read_text(encoding="utf-8")
        self.assertIn("torch.cuda.is_available()", src)
        self.assertGreaterEqual(src.count("_device()"), 4)


class LutGuards(unittest.TestCase):
    def hist(self, lo, hi, n=20000, seed=0):
        v = np.random.default_rng(seed).integers(lo, hi + 1, n)
        return np.bincount(v, minlength=256).astype(np.float64)

    def test_lut_is_always_black_anchored_even_without_pure_blacks_in_the_reference(self):
        src = self.hist(0, 200)                 # has blacks
        ref = self.hist(5, 200, seed=1)         # a dusk reference: p0 = 5, rh[0] == 0
        self.assertEqual(ref[0], 0)
        lut = ufo.fit_cdf_lut(src, ref)
        self.assertEqual(lut[0], 0.0)
        self.assertEqual(lut[255], 255.0)
        self.assertTrue(np.all(np.diff(lut) >= -1e-9))
        # chained: re-fitting on its own output against the same raised-black reference never walks the blacks upward
        pix = torch.zeros(4, 8, 8, 3)
        pix[..., :] = torch.linspace(0, 0.8, 8).view(1, 1, 8, 1)
        ufo.apply_luts_inplace(pix, np.stack([lut] * 3))
        self.assertEqual(float(pix[:, :, 0].max()), 0.0)

    def test_lut_shift_is_clamped_to_max_delta(self):
        ident = np.arange(256, dtype=np.float64)
        for src, ref in ((self.hist(0, 120), self.hist(100, 255, seed=2)), (self.hist(100, 255), self.hist(0, 80, seed=3)), (self.hist(0, 255), self.hist(0, 255, seed=4))):
            lut = ufo.fit_cdf_lut(src, ref)
            # the clamp is applied before the smoothing, which only averages neighbours: the bound holds (smoothing cannot exceed it)
            self.assertLessEqual(float(np.abs(lut - ident).max()), 18.0 + 1e-9)
        wide = ufo.fit_cdf_lut(self.hist(0, 120), self.hist(100, 255, seed=2), max_delta=40.0)
        self.assertGreater(float(np.abs(wide - ident).max()), 18.0)
        self.assertLessEqual(float(np.abs(wide - ident).max()), 40.0 + 1e-9)


class SceneCutGuard(unittest.TestCase):
    OVERLAP = 22

    def clips(self, tail_luma, body_luma, same_content=True, T=60):
        ref = _frames(t=40, seed=1)
        body = _frames(t=T, seed=1 if same_content else 9)
        ref = (ref * 0 + ref * 0.5 + tail_luma * 0.5).clamp(0, 1)
        pix = (body * 0.5 + body_luma * 0.5).clamp(0, 1)
        return ref, pix

    def test_hard_cut_keeps_the_native_grade(self):
        # a bright wide shot -> a dark close-up of different content right at the join
        ref = _frames(t=40, seed=1) * 0.5 + 0.35
        pix = _frames(t=60, seed=9) * 0.4
        before = pix.clone()
        info = ufo.stabilize_dwd_overlap_frames(pix, ref.clamp(0, 1), self.OVERLAP, floor_lap_v=1.0)
        self.assertFalse(info["applied"])
        self.assertTrue(info.get("lut_skipped"))
        self.assertIn("scene cut", info["reason"])
        self.assertTrue(info["seam_mad"] > 0.10 or info.get("luma_diff", 0) > 0.10, info)
        self.assertTrue(torch.equal(pix, before), "pixels untouched: no cross-shot LUT, no forced blur")

    def test_lighting_jump_alone_skips(self):
        ref = _frames(t=40, seed=1)
        pix = (_frames(t=60, seed=1) + 0.13).clamp(0, 1)        # same shot, +33 levels: a hard lighting step at the seam
        before = pix.clone()
        info = ufo.stabilize_dwd_overlap_frames(pix, ref, self.OVERLAP)
        self.assertFalse(info["applied"])
        self.assertTrue(info["lut_skipped"])
        self.assertTrue(info["reason"].startswith("scene cut"))
        self.assertGreater(info["seam_mad"], ufo.CUT_SEAM_MAD)
        self.assertTrue(torch.equal(pix, before))

    def test_continuous_scene_with_mild_drift_is_still_stabilized(self):
        # smooth content (real adjacent frames are near-identical; the default synthetic texture is frame-independent noise)
        ref = _frames(t=40, seed=1, tex_amp=0.02)
        pix = _drift(_frames(t=60, seed=1, tex_amp=0.02), tint=(1.15, 1.05, 0.9), contrast=1.0)
        info = ufo.stabilize_dwd_overlap_frames(pix, ref, self.OVERLAP, floor_lap_v=0.0)
        self.assertTrue(info["applied"], info)
        self.assertLess(info["seam_mad"], 0.10)
        self.assertGreater(info["luma_diff"], 0.02)       # a real drift (dluma ~ 0.03-0.06), not a cut
        self.assertLess(info["luma_diff"], 0.10)

    def test_overlap_fallback_window_has_no_cut_guard(self):
        ref = _frames(t=40, seed=1)
        info = ufo.stabilize_dwd_overlap_frames(_drift(_frames(t=25, seed=1)), ref, self.OVERLAP)
        self.assertEqual(info["window"], "overlap")
        self.assertNotIn("seam_mad", info)

    def test_guard_thresholds(self):
        self.assertEqual((ufo.CUT_SEAM_MAD, ufo.CUT_LUMA_DIFF, ufo.MAX_LUT_DELTA), (0.10, 0.10, 18.0))


class DiskJoinUltraFrameBranch(unittest.TestCase):
    """_render_one_final_video_segment: stabilized UltraFrame clips (xfade > 0) force shift 0 and skip the legacy photometric fix."""

    def test_branch_source(self):
        disk = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        i = disk.index("def _render_one_final_video_segment")
        body = disk[i:disk.index("def _render_one_final_audio_segment")]
        self.assertIn("stabilized = xfade > 0 or skip_seam_correct", body)
        self.assertIn("if stabilized and forced_shift is None:\n        forced_shift = 0", body)
        self.assertLess(body.index("forced_shift = 0"), body.index("_decode_pair_video("))
        self.assertIn("current_video = current_raw if stabilized else _correct_current_segment(previous_raw, current_raw)", body)
        self.assertIn("uf_overlap.boundary_offset_decay(previous_raw, current_video, hold_frames=xfade)", body)
        self.assertIn("uf_overlap.seam_hf_ease_inplace(previous_raw, current_video)", body)
        self.assertIn("if xfade > 0:\n        try:\n            from . import uf_overlap", body)
        self.assertLess(body.index("_correct_current_segment("), body.index("boundary_offset_decay"))

    def test_behaviour_with_stubbed_internals(self):
        """Run the real function body with the heavy helpers stubbed, for xfade > 0 and xfade == 0."""
        disk = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        tree = ast.parse(disk)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_render_one_final_video_segment")
        calls = {}

        def make(xfade, skip=False):
            calls.clear()
            prev_raw = torch.full((4, 8, 8, 3), 0.50)
            cur = torch.full((10, 8, 8, 3), 0.44)

            def decode_pair(vae, chain, meta, decode_fn=None, forced_shift=None):
                calls["forced_shift"] = forced_shift
                return None, prev_raw, cur, (-2 if forced_shift is None else forced_shift)

            def correct(p, c):
                calls["corrected"] = True
                return c

            ns = {"torch": torch, "time": time, "log": logging.getLogger("t"), "_load_segment_video": lambda *a: None,
                  "_take_dwd_full": lambda v: None,
                  "_build_pair_video": lambda *a: ("chain", {"xfade_frames": xfade, "skip_seam_correct": skip}),
                  "_dwd_pair_decoded": lambda *a: torch.zeros(1) , "_decode_pair_video": decode_pair, "_correct_current_segment": correct,
                  "__package__": "pkg"}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), "motion_context_disk.py", "exec"), ns)
            return ns, prev_raw, cur

        # xfade metadata present: the stubbed _dwd_pair_decoded marks the clip as DWD; shift forced to 0, no photometric correction
        import importlib
        pkg = types.ModuleType("pkg")
        pkg.__path__ = [str(ROOT)]
        sys.modules["pkg"] = pkg
        sys.modules["pkg.uf_overlap"] = ufo
        try:
            ns, prev_raw, cur = make(12)
            video, shift = ns["_render_one_final_video_segment"]("p", [{"frames": 10}, {"frames": 10}], 1, None)
            self.assertEqual(calls["forced_shift"], 0)
            self.assertEqual(shift, 0)
            self.assertNotIn("corrected", calls)
            self.assertEqual(video.shape[0], 10)
            self.assertLess(float((video[0] - prev_raw[-1]).abs().mean()), 0.01)     # boundary_offset_decay ran
            # a scene cut / chain-memory join (xfade 0, skip_seam_correct): shift forced 0, no legacy correction, no boundary offset
            ns, prev_raw, cur = make(0, skip=True)
            video, shift = ns["_render_one_final_video_segment"]("p", [{"frames": 10}, {"frames": 10}], 1, None)
            self.assertEqual(calls["forced_shift"], 0)
            self.assertEqual(shift, 0)
            self.assertNotIn("corrected", calls)
            self.assertTrue(torch.equal(video, torch.full((10, 8, 8, 3), 0.44)), "nothing moved the frames across the cut")
            # xfade == 0 (pi-H3 1.5 / VAE): unchanged behaviour: auto shift, legacy correction
            ns, prev_raw, cur = make(0)
            video, shift = ns["_render_one_final_video_segment"]("p", [{"frames": 10}, {"frames": 10}], 1, None)
            self.assertIsNone(calls["forced_shift"])
            self.assertEqual(shift, -2)
            self.assertTrue(calls["corrected"])
        finally:
            sys.modules.pop("pkg", None)
            sys.modules.pop("pkg.uf_overlap", None)


class Crossfade(unittest.TestCase):
    def test_cosine_crossfade_keeps_frame_count_and_eases(self):
        a, b = torch.zeros(12, 4, 4, 3), torch.ones(12, 4, 4, 3)
        out = ufo.cosine_crossfade(a, b)
        self.assertEqual(out.shape[0], 12)
        w = out[:, 0, 0, 0]
        self.assertTrue(torch.all(w[1:] > w[:-1]))
        self.assertLess(float(w[0]), 0.05)
        self.assertGreater(float(w[-1]), 0.95)
        self.assertAlmostEqual(float(w[5] + w[6]), 1.0, places=5)          # symmetric about the middle
        with self.assertRaises(ValueError):
            ufo.cosine_crossfade(a, b[:5])

    def test_boundary_offset_decay_preserves_count_and_reduces_the_step(self):
        prev = torch.full((6, 8, 8, 3), 0.50)
        cur = torch.full((60, 8, 8, 3), 0.44)                               # clip 2 starts 0.06 darker than clip 1 ended
        step_before = float((cur[0] - prev[-1]).abs().mean())
        n = cur.shape[0]
        off = ufo.boundary_offset_decay(prev, cur, hold_frames=12, decay_frames=36)
        self.assertEqual(cur.shape[0], n)                                   # frame count untouched
        step_after = float((cur[0] - prev[-1]).abs().mean())
        self.assertLess(step_after, step_before * 0.05)
        self.assertTrue(torch.allclose(off, torch.full((3,), 0.06), atol=1e-6))
        # held for 12 frames, then decays monotonically to the clip's own value, frames beyond hold + decay are untouched
        lev = cur[:, 0, 0, 0]
        self.assertTrue(torch.allclose(lev[:12], torch.full((12,), 0.50), atol=1e-6))
        self.assertTrue(torch.all(lev[12:48] <= lev[11:47] + 1e-7))
        self.assertTrue(torch.allclose(lev[48:], torch.full((12,), 0.44), atol=1e-6))
        # the frame-to-frame jump anywhere inside the ramp is far smaller than the original boundary step
        self.assertLess(float((lev[1:] - lev[:-1]).abs().max()), 0.06 * 0.1)

    def test_offset_is_capped_and_degenerate_inputs_are_safe(self):
        prev, cur = torch.full((4, 16, 16, 3), 0.50), torch.full((10, 16, 16, 3), 0.42)    # an 0.08 step: a seam, not a cut
        off = ufo.boundary_offset_decay(prev, cur)
        self.assertTrue(torch.all(off.abs() <= 0.06 + 1e-9))
        self.assertEqual(cur.shape[0], 10)
        self.assertIsNone(ufo.boundary_offset_decay(None, cur))
        self.assertIsNone(ufo.boundary_offset_decay(prev, torch.zeros(0, 16, 16, 3)))
        short = torch.full((3, 16, 16, 3), 0.5)
        ufo.boundary_offset_decay(torch.full((1, 16, 16, 3), 0.6), short, hold_frames=12, decay_frames=36)
        self.assertEqual(short.shape[0], 3)

    def test_disk_join_wiring_leaves_the_frame_count_alone(self):
        disk = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        self.assertIn("uf_overlap.boundary_offset_decay(previous_raw, current_video, hold_frames=xfade)", disk)
        i = disk.index("def _final_frame_count")
        self.assertIn("int(desc[\"frames\"]) - int(desc[\"trim_frames\"])", disk[i:i + 300])   # unchanged


class TwoPassGate(unittest.TestCase):
    def method(self):
        tree = ast.parse(SRC)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_uf_two_pass_active")
        ns = dict(NS)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)
        return ns["_uf_two_pass_active"]

    def eng(self, **kw):
        base = dict(pih3_mode=True, pih3_refine=True, pih3_version=UF, handover_steps=0, pih3_steps=4, pih3_refine_steps=4, pih3_refine_tail=1)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_gate(self):
        f = self.method()
        self.assertTrue(f(self.eng(), True))
        self.assertTrue(f(self.eng(pih3_steps=3, pih3_refine_steps=3), True))        # 2+1
        self.assertFalse(f(self.eng(), False))                                         # single pass
        self.assertFalse(f(self.eng(pih3_version="1.5 DWD"), True))
        self.assertFalse(f(self.eng(pih3_refine=False), True))
        self.assertFalse(f(self.eng(pih3_mode=False), True))
        self.assertFalse(f(self.eng(pih3_refine_steps=3), True))                       # mismatched steps: falls back, with a warning
        self.assertFalse(f(self.eng(pih3_steps=2, pih3_refine_steps=2, pih3_refine_tail=2), True))   # k would be 0
        self.assertFalse(f(self.eng(handover_steps=2), True))

    def test_render_clip_wiring(self):
        i = SRC.index("    def render_clip(")
        body = SRC[i:]
        self.assertIn("uf_two_pass = self._uf_two_pass_active(pass2_enabled)", body)
        self.assertIn("sigmas_p1 = sigmas_p1[:k_uf + 1]", body)
        self.assertIn("k_uf = self.pih3_steps - self.pih3_refine_tail", body)
        self.assertIn("seed=seed + 1000 if (uf_two_pass or (self.anyflow2_mode and self.pass1_steps > 0) or (self.pih3_mode and self.pih3_refine)) else seed", body)
        self.assertIn("if not uf_two_pass and not self.upscale_only and not self._pih3_pass1_is_the_refine_model():\n                    # UltraFrame two-pass / any pi-H3 refine on the same adapter as pass 1: pass 1 and pass 2 share", body)
        self.assertIn("self._pih3_clean_context_for_size(previous_latent, (h1, w1), clip_index", body)
        # early stop samples with return_denoised so the 3D upscaler gets the clean x0 estimate
        self.assertIn("return_denoised=early_stop", body)


class LongChainAnchor(unittest.TestCase):
    """Long-chain degradation fixes: explicit smooth_ycbcr mode, clip-1 anchor, shadow-crush guard, chroma-only feedback softening."""
    OVERLAP = 22
    BRIGHT = ((0.35, 0.40, 0.55), (0.75, 0.70, 0.85))

    def pair(self, boost=(1.2, 1.1), seed=3):
        a = _scene(60, *self.BRIGHT, seed=seed)
        return a, _generator_boost(a[:60].clone(), *boost)

    # -- mode ----------------------------------------------------------------------------------------------------------------
    def test_mode_none_keeps_the_hf_max_dispatch(self):
        a, pix = self.pair()
        smooth = ufo.stabilize_dwd_overlap_frames(pix.clone(), a[-24:], self.OVERLAP, hf_max=0.0)
        legacy = ufo.stabilize_dwd_overlap_frames(pix.clone(), a[-24:], self.OVERLAP, hf_max=0.35)
        self.assertEqual(smooth["mode"], "smooth_ycbcr")
        self.assertNotIn("mode", legacy)
        self.assertIn("lut", legacy)

    def test_explicit_mode_overrides_hf_max(self):
        a, pix = self.pair()
        forced = ufo.stabilize_dwd_overlap_frames(pix.clone(), a[-24:], self.OVERLAP, hf_max=0.35, hf_radius=0.7, mode="smooth_ycbcr")
        self.assertEqual(forced["mode"], "smooth_ycbcr")
        self.assertNotIn("lut", forced)
        legacy = ufo.stabilize_dwd_overlap_frames(pix.clone(), a[-24:], self.OVERLAP, hf_max=0.0, mode="legacy_lut")
        self.assertIn("lut", legacy)
        with self.assertRaises(ValueError):
            ufo.stabilize_dwd_overlap_frames(pix.clone(), a[-24:], self.OVERLAP, mode="nope")

    def test_smooth_mode_with_explicit_hf_max_caps_the_blur_at_smooth_hf_max(self):
        a = _frames(seed=1)
        pix = _drift(_frames(seed=1), sharpen=3.0)
        seen = []
        real = ufo.fit_hf_attenuation
        ufo.fit_hf_attenuation = lambda probe, target, hf_radius=0.0, hf_max=0.0: (seen.append(hf_max), real(probe, target, hf_radius, hf_max))[1]
        try:
            ufo.stabilize_dwd_overlap_frames(pix.clone(), a[-24:], self.OVERLAP, hf_max=0.10, mode="smooth_ycbcr")
            ufo.stabilize_dwd_overlap_frames(pix.clone(), a[-24:], self.OVERLAP, hf_max=0.90, mode="smooth_ycbcr")
            ufo.stabilize_dwd_overlap_frames(pix.clone(), a[-24:], self.OVERLAP, hf_max=0.0, mode="smooth_ycbcr")
        finally:
            ufo.fit_hf_attenuation = real
        self.assertEqual(seen, [0.10, ufo.SMOOTH_HF_MAX, ufo.SMOOTH_HF_MAX])

    def test_forced_overlap_sensor_still_works_in_smooth_mode(self):
        a, pix = self.pair()
        info = ufo.stabilize_dwd_overlap_frames(pix.clone(), a[-24:], self.OVERLAP, mode="smooth_ycbcr", force_overlap_sensor=True)
        self.assertEqual(info["mode"], "overlap_sensor_ycbcr")
        self.assertTrue(info["lut_skipped"])

    # -- stats / anchor --------------------------------------------------------------------------------------------------------
    def test_stats_have_the_collapse_indicators(self):
        dark = torch.full((4, 32, 32, 3), 0.01)
        st = ufo.compute_body_grade_stats(dark)
        self.assertEqual(st["blk_frac"], 1.0)
        bright = ufo.compute_body_grade_stats(_scene(4, *self.BRIGHT, seed=1))
        self.assertEqual(bright["blk_frac"], 0.0)
        self.assertGreater(bright["y_p95"], 0.5)
        self.assertGreater(bright["b_p99"], bright["y_p95"] * 0.8)

    def test_blend_anchor_stats(self):
        ref = {"ym": 0.50, "ys": 0.20, "cbm": 0.0, "cbs": 0.10, "crm": 0.0, "crs": 0.10, "cb_rms": 0.10, "cr_rms": 0.10,
               "blk_frac": 0.0, "y_p95": 0.8, "b_p99": 0.9}
        anchor = {**ref, "ym": 0.55, "ys": 0.30, "cb_rms": 0.20, "cr_rms": 0.05, "blk_frac": 0.01, "y_p95": 0.85}
        self.assertEqual(ufo.blend_anchor_stats(ref, None), ref)
        self.assertEqual(ufo.blend_anchor_stats(ref, anchor, pull=0.0), ref)
        far = {**anchor, "ym": 0.80}
        self.assertEqual(ufo.blend_anchor_stats(ref, far), ref, "an intentional lighting change is never pulled")
        self.assertEqual(ufo.blend_anchor_stats(ref, {**anchor, "ym": 0.62}, max_luma_diff=0.12), ref, "at / over the limit")
        out = ufo.blend_anchor_stats(ref, anchor, pull=0.2)
        self.assertIsNot(out, ref)
        self.assertAlmostEqual(out["ym"], 0.8 * 0.50 + 0.2 * 0.55)
        self.assertAlmostEqual(out["ys"], 0.20 ** 0.8 * 0.30 ** 0.2)                        # log space
        self.assertAlmostEqual(out["cb_rms"], 0.10 ** 0.8 * 0.20 ** 0.2)
        self.assertAlmostEqual(out["cr_rms"], 0.10 ** 0.8 * 0.05 ** 0.2)
        self.assertAlmostEqual(out["blk_frac"], 0.2 * 0.01)
        self.assertEqual(ref["ym"], 0.50, "the input is never mutated")

    def test_collapsed_reference_gets_a_stronger_pull(self):
        anchor = {"ym": 0.50, "ys": 0.25, "cbm": 0.0, "cbs": 0.1, "crm": 0.0, "crs": 0.1, "cb_rms": 0.1, "cr_rms": 0.1, "blk_frac": 0.0, "y_p95": 0.85, "b_p99": 0.9}
        healthy = {**anchor, "ym": 0.46, "ys": 0.20}
        crushed = {**healthy, "blk_frac": 0.20}                                              # shadow crush
        washed = {**healthy, "y_p95": 0.60}                                                  # highlight collapse
        base = ufo.blend_anchor_stats(healthy, anchor, pull=0.2)["ys"]
        for bad in (crushed, washed):
            out = ufo.blend_anchor_stats(bad, anchor, pull=0.2)
            self.assertAlmostEqual(out["ys"], 0.20 ** 0.6 * 0.25 ** 0.4, msg="pull doubled to 0.4")
            self.assertGreater(abs(out["ys"] - 0.20), abs(base - 0.20))
        self.assertAlmostEqual(ufo.blend_anchor_stats(crushed, anchor, pull=0.4)["ym"], 0.55 * 0.46 + 0.45 * 0.50, msg="capped at 0.45")

    def test_maybe_update_anchor(self):
        anchor = {"ym": 0.30, "blk_frac": 0.02, "y_p95": 0.6}
        self.assertEqual(ufo.maybe_update_anchor(None, anchor), anchor)
        self.assertEqual(ufo.maybe_update_anchor(anchor, None), anchor)
        same = {"ym": 0.34, "blk_frac": 0.02, "y_p95": 0.62}
        self.assertIs(ufo.maybe_update_anchor(anchor, same), anchor, "no lighting jump: the anchor stays on clip 1")
        bright = {"ym": 0.65, "blk_frac": 0.01, "y_p95": 0.9}
        self.assertIs(ufo.maybe_update_anchor(anchor, bright), bright, "a deliberate lighting change re-anchors")
        crushed = {"ym": 0.65, "blk_frac": 0.30, "y_p95": 0.9}
        self.assertIs(ufo.maybe_update_anchor(anchor, crushed), anchor, "never onto a shadow-crushed clip")
        collapsed = {"ym": 0.10, "blk_frac": 0.02, "y_p95": 0.30}
        self.assertIs(ufo.maybe_update_anchor(anchor, collapsed), anchor, "never onto a highlight-collapsed clip")

    # -- stabilizer with an anchor ---------------------------------------------------------------------------------------------
    def test_anchor_pull_moves_a_drifted_join_toward_clip_one(self):
        a = _scene(60, *self.BRIGHT, seed=3)
        drifted_prev = _generator_boost(a.clone(), 0.80, 0.85)               # the previous clip already lost chroma + contrast
        anchor = ufo.compute_body_grade_stats(a)
        nxt = drifted_prev.clone()
        plain = nxt.clone()
        ufo.stabilize_dwd_overlap_frames(plain, drifted_prev[-24:], self.OVERLAP, mode="smooth_ycbcr")
        pulled = nxt.clone()
        info = ufo.stabilize_dwd_overlap_frames(pulled, drifted_prev[-24:], self.OVERLAP, mode="smooth_ycbcr", anchor_stats=anchor, anchor_pull=0.3)
        self.assertTrue(info["anchor_blended"])
        target = anchor["cb_rms"]
        d_plain = abs(ufo.compute_body_grade_stats(plain[self.OVERLAP:])["cb_rms"] - target)
        d_pulled = abs(ufo.compute_body_grade_stats(pulled[self.OVERLAP:])["cb_rms"] - target)
        self.assertLess(d_pulled, d_plain)

    def test_anchor_is_ignored_across_a_lighting_change_and_when_pull_is_zero(self):
        a = _scene(60, *self.BRIGHT, seed=3)
        dark_anchor = ufo.compute_body_grade_stats(_scene(60, (0.05, 0.05, 0.08), (0.15, 0.12, 0.2), seed=4))
        base = _generator_boost(a.clone(), 1.1, 1.05)
        ref_pix = base.clone()
        ufo.stabilize_dwd_overlap_frames(ref_pix, a[-24:], self.OVERLAP, mode="smooth_ycbcr")
        for kw in ({"anchor_stats": dark_anchor, "anchor_pull": 0.3}, {"anchor_stats": ufo.compute_body_grade_stats(a), "anchor_pull": 0.0}):
            got = base.clone()
            info = ufo.stabilize_dwd_overlap_frames(got, a[-24:], self.OVERLAP, mode="smooth_ycbcr", **kw)
            self.assertTrue(torch.allclose(got, ref_pix, atol=1e-6), kw["anchor_pull"])
            self.assertFalse(info.get("anchor_blended", False))

    def test_shadow_crush_guard_never_darkens_further(self):
        anchor = {"ym": 0.50, "ys": 0.25, "cbm": 0.0, "cbs": 0.1, "crm": 0.0, "crs": 0.1, "cb_rms": 0.1, "cr_rms": 0.1, "blk_frac": 0.0, "y_p95": 0.9, "b_p99": 0.9}
        crushed = {**anchor, "ym": 0.40, "blk_frac": 0.2}
        self.assertEqual(ufo._crush_max_gamma(crushed, anchor), 1.0)
        self.assertIsNone(ufo._crush_max_gamma({**crushed, "blk_frac": 0.03}, anchor))
        self.assertIsNone(ufo._crush_max_gamma({**crushed, "ym": 0.60}, anchor), "a brighter-than-anchor clip is not crushed")
        self.assertIsNone(ufo._crush_max_gamma(crushed, None))
        frames = _scene(6, (0.3, 0.3, 0.3), (0.6, 0.6, 0.6), seed=1)
        src = ufo.compute_body_grade_stats(frames)
        want_dark = {**src, "ym": src["ym"] * 0.6}                                           # asks for a darker picture: gamma > 1
        free, capped = frames.clone(), frames.clone()
        p_free = ufo._apply_ycbcr_grade_inplace(free, src, want_dark, frames, chroma_str=0.0, luma_str=1.0)
        p_cap = ufo._apply_ycbcr_grade_inplace(capped, src, want_dark, frames, chroma_str=0.0, luma_str=1.0, max_gamma=1.0)
        self.assertGreater(p_free["gamma"], 1.0)
        self.assertEqual(p_cap["gamma"], 1.0)
        self.assertGreaterEqual(float(capped.mean()), float(free.mean()))

    def test_cut_join_with_anchor_runs_a_bounded_second_pass_only_on_drift(self):
        scene_a = _scene(60, *self.BRIGHT, seed=3)
        anchor = ufo.compute_body_grade_stats(scene_a)
        # a hard cut to a DIFFERENT bright scene whose contrast / chroma collapsed compared to the anchor
        body = _generator_boost(_scene(60 - self.OVERLAP, *self.BRIGHT, seed=9), 0.6, 0.6)
        ovl = _generator_boost(scene_a[:self.OVERLAP].clone(), 1.0, 1.0)
        cut = torch.cat([ovl, body])
        tail = scene_a[-(self.OVERLAP + 2):].clone()
        info = ufo.stabilize_dwd_overlap_frames(cut.clone(), tail, self.OVERLAP, mode="smooth_ycbcr", anchor_stats=anchor, anchor_pull=0.3,
                                                force_overlap_sensor=True)
        self.assertEqual(info["mode"], "overlap_sensor_ycbcr")
        self.assertTrue(info.get("anchor_pulled"), info)
        no_anchor = ufo.stabilize_dwd_overlap_frames(cut.clone(), tail, self.OVERLAP, mode="smooth_ycbcr", force_overlap_sensor=True)
        self.assertNotIn("anchor_pulled", no_anchor)
        # an anchor from another lighting regime leaves the cut alone
        dark = ufo.compute_body_grade_stats(_scene(60, (0.03, 0.03, 0.05), (0.10, 0.1, 0.12), seed=1))
        far = ufo.stabilize_dwd_overlap_frames(cut.clone(), tail, self.OVERLAP, mode="smooth_ycbcr", anchor_stats=dark, anchor_pull=0.3,
                                               force_overlap_sensor=True)
        self.assertNotIn("anchor_pulled", far)

    # -- chroma-only feedback softening ----------------------------------------------------------------------------------------
    def test_soften_feedback_ref_without_chroma_args_is_unchanged(self):
        img = _frames(t=3, seed=1, tex_amp=0.5)
        self.assertTrue(torch.equal(ufo.soften_feedback_ref(img, 0.6, 0.25), ufo.soften_feedback_ref(img, 0.6, 0.25, chroma_radius=0.0, chroma_alpha=0.0)))
        self.assertTrue(torch.equal(ufo.soften_feedback_ref(img, 0.6, 0.25), ufo.soften_feedback_ref(img, 0.6, 0.25, chroma_radius=2.0, chroma_alpha=0.0)))
        self.assertTrue(torch.equal(ufo.soften_feedback_ref(img, 0.6, 0.25), ufo.soften_feedback_ref(img, 0.6, 0.25, chroma_radius=0.0, chroma_alpha=0.35)))

    def test_chroma_only_blur_leaves_luma_sharp_and_dissolves_chroma_blotches(self):
        g = torch.Generator().manual_seed(0)
        y0 = torch.rand(2, 40, 48, 1, generator=g) * 0.4 + 0.3
        blotch = (torch.rand(2, 40, 48, 1, generator=g) - 0.5) * 0.2                 # high-frequency chroma noise
        img = (y0.expand(2, 40, 48, 3) + torch.cat([blotch, -blotch, torch.zeros_like(blotch)], dim=-1)).clamp(0, 1)
        before = img.clone()
        out = ufo.soften_feedback_ref(img, radius=0.6, alpha=0.0, chroma_radius=2.0, chroma_alpha=0.5)   # chroma step alone
        self.assertTrue(torch.equal(img, before), "the input is never mutated")
        self.assertEqual((out.shape, out.dtype, out.device), (img.shape, img.dtype, img.device))
        self.assertTrue(bool(((out >= 0) & (out <= 1)).all()))
        y_in, cb_in, cr_in = ufo._rgb_to_ycbcr(img)
        y_out, cb_out, cr_out = ufo._rgb_to_ycbcr(out)
        self.assertLess(float((y_out - y_in).abs().max()), 0.02, "luma stays sharp (only the clamp rounds it)")
        self.assertLess(float(cb_out.std()), 0.8 * float(cb_in.std()))
        self.assertLess(float(cr_out.std()), 0.8 * float(cr_in.std()))
        both = ufo.soften_feedback_ref(img, radius=0.6, alpha=0.25, chroma_radius=2.0, chroma_alpha=0.35)
        self.assertLess(ufo.lap_variance(both), ufo.lap_variance(img))
        three = ufo.soften_feedback_ref(img[0], radius=0.6, alpha=0.25, chroma_radius=2.0, chroma_alpha=0.35)
        self.assertEqual(three.shape, img[0].shape)


    # -- engine wiring ---------------------------------------------------------------------------------------------------------
    def engine(self, cfg):
        tree = ast.parse(SRC)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
        fns = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_stabilize_dwd_pixels"]
        self.kw, self.updates = [], []
        fake = types.SimpleNamespace(
            compute_body_grade_stats=lambda frames: {"ym": 0.5, "n": int(frames.shape[0])},
            stabilize_dwd_overlap_frames=lambda *a, **k: (self.kw.append(k), {"applied": True, "mode": "smooth_ycbcr"})[1],
            maybe_update_anchor=lambda anchor, clip: (self.updates.append((anchor, clip)), clip)[1],
            tail_floor_lap_v=lambda f: 1.0)
        ns = {"_LOG": logging.getLogger("t"), "uf_overlap": fake}
        exec(compile(ast.fix_missing_locations(ast.Module(body=fns, type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)
        eng = types.SimpleNamespace(chain_overlap_stab=cfg, _uf_overlap=22, _uf_prev_tail=torch.zeros(24, 8, 8, 3), _uf_floor_lap_v=None,
                                    _uf_ctx_tail=None, _uf_ctx_truncated=False, _uf_anchor_stats=None)
        eng.stab = types.MethodType(ns["_stabilize_dwd_pixels"], eng)
        return eng

    def test_engine_records_the_anchor_on_clip_one_and_forwards_mode_and_pull(self):
        cfg = {"lut_hf": True, "hf_radius": 0.7, "hf_max": 0.0, "xfade_frames": 4, "mode": "smooth_ycbcr", "anchor_pull": 0.2}
        eng = self.engine(cfg)
        self.assertIsNone(eng.stab(torch.rand(40, 8, 8, 3), 0))
        self.assertEqual(eng._uf_anchor_stats, {"ym": 0.5, "n": 40}, "recorded from clip 1's pixels even without a blur floor")
        eng.stab(torch.rand(40, 8, 8, 3), 1)
        self.assertEqual(self.kw[0]["mode"], "smooth_ycbcr")
        self.assertEqual(self.kw[0]["anchor_pull"], 0.2)
        self.assertEqual(self.kw[0]["anchor_stats"], {"ym": 0.5, "n": 40})
        self.assertEqual(self.updates[0][0], {"ym": 0.5, "n": 40})
        self.assertEqual(self.updates[0][1]["n"], 40 - 22, "the updated anchor is computed from the stabilized body pixels[overlap:]")

    def test_engine_defaults_leave_old_configs_unchanged(self):
        eng = self.engine({"lut_hf": True, "hf_radius": 0.85, "hf_max": 0.35, "xfade_frames": 4})
        eng.stab(torch.rand(40, 8, 8, 3), 0)
        eng.stab(torch.rand(40, 8, 8, 3), 1)
        self.assertIsNone(self.kw[0]["mode"])
        self.assertEqual(self.kw[0]["anchor_pull"], 0.0)

    def test_engine_source_wiring(self):
        self.assertIn("self._uf_anchor_stats = None", SRC)
        self.assertIn("uf_overlap.soften_feedback_ref(memory_frame, radius=0.6, alpha=0.25, chroma_radius=2.0, chroma_alpha=0.35)", SRC)
        self.assertIn("uf_overlap.soften_feedback_ref(last_frame_guide, radius=0.6, alpha=0.25, chroma_radius=2.0, chroma_alpha=0.35)", SRC)


if __name__ == "__main__":
    unittest.main()
