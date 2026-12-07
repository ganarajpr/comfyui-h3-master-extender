"""pih3_adapter_json: parsing and adapter state-dict filtering (helpers exec'd from the engine source, no ComfyUI)."""
import json, logging, os, re, sys, types, unittest
try:
    import torch
except ImportError:
    torch = None
from pathlib import Path
SRC = (Path(__file__).resolve().parents[1] / "pdd_pure_engine.py").read_text()
NS = {"contextlib": __import__("contextlib"), "os": os, "re": re, "torch": torch, "json": json, "_LOG": logging.getLogger("t"), "AUDIO_MOD_TAG": 2,
      "BLOCK_MOD_ORDER": ("shift", "scale", "gate", "shift", "scale", "gate")}
exec([l for l in SRC.splitlines() if l.startswith("FINAL_LAYER_PARTS = ")][0], NS)
for fn in ("parse_chain_overlap_stab", "parse_pih3_adapter_opts", "filter_pih3_adapter_sd", "blend_pih3_final_layer", "scale_pih3_block_loras",
           "audio_channel_scores", "filter_lora_blocks", "audio_mod_rows", "select_audio_neurons",
           "mask_pih3_audio_neurons", "blend_pih3_adapters"):
    s = SRC.index(f"def {fn}"); e = SRC.index("\ndef ", s + 5); exec(SRC[s:e], NS)
P, F = NS["parse_pih3_adapter_opts"], NS["filter_pih3_adapter_sd"]


class Opts(unittest.TestCase):
    def test_empty_is_the_adapter_as_shipped(self):
        self.assertEqual(P(""), {}); self.assertEqual(P(None), {})

    def test_parse(self):
        self.assertEqual(P('{"strength": 0.7}'), {"strength": 0.7})
        self.assertEqual(P('{"blocks": "0-2,48-49"}')["blocks"], [0, 1, 2, 48, 49])
        self.assertEqual(P('{"keep_base_audio_out": true}'), {"keep_base_audio_out": True})
        with self.assertRaises(ValueError):
            P('{"oops": 1}')

    def test_filter_keeps_dwd_and_drops_outside_blocks_and_audio(self):
        sd = {f"blocks.{i}.mlp.fc1.lora_A.weight": 1 for i in range(50)}
        sd.update({"final_layer.audio_out.weight": 1, "final_layer.video_out.weight": 1, "dwd_norm_out.linear.weight": 1})
        dropped = F(sd, P('{"blocks": "0-24", "keep_base_audio_out": true}'))
        self.assertEqual(len(dropped), 26)
        self.assertIn("dwd_norm_out.linear.weight", sd)
        self.assertIn("final_layer.video_out.weight", sd)
        self.assertNotIn("blocks.30.mlp.fc1.lora_A.weight", sd)

    def test_options_are_part_of_the_model_cache_key(self):
        self.assertEqual(SRC.count('getattr(self, "pih3_adapter_key", "")'), 2)

    def test_final_layer_mix_parse_and_clamp(self):
        self.assertEqual(P('{"final_layer_mix": 0.25}'), {"final_layer_mix": 0.25})
        self.assertEqual(P('{"final_layer_mix": 3}')["final_layer_mix"], 1.0)
        self.assertEqual(P('{"final_layer_mix": -1}')["final_layer_mix"], 0.0)
        self.assertEqual(P('{"final_layer_mix": 0}'), {"final_layer_mix": 0.0})
        with self.assertRaises(ValueError):
            P('{"final_layer_mix": 0.5, "nope": 1}')

    def test_final_layer_mix_parts_parse(self):
        self.assertEqual(P('{"final_layer_mix": 0.5, "final_layer_mix_parts": ["video_out"]}')["final_layer_mix_parts"], ["video_out"])
        self.assertEqual(P('{"final_layer_mix_parts": "norm, video_out"}')["final_layer_mix_parts"], ["norm", "video_out"])
        for bad in ('{"final_layer_mix_parts": ["audio_out"]}', '{"final_layer_mix_parts": []}'):
            with self.assertRaises(ValueError):
                P(bad)

    def test_pre_loras_and_block_strength_parse(self):
        o = P('{"pre_loras": [["h3\\\\pika.safetensors", 0.3], {"file": "dmad.safetensors"}], "block_strength": {"0-2": 0.8, "5": 1.1}}')
        self.assertEqual(o["pre_loras"], [["h3\\pika.safetensors", 0.3], ["dmad.safetensors", 1.0]])
        self.assertEqual(o["block_strength"], {"0": 0.8, "1": 0.8, "2": 0.8, "5": 1.1})
        with self.assertRaises(ValueError):
            P('{"pre_loras": [{"strength": 0.5}]}')

    def test_block_strength_scales_only_lora_B_in_named_blocks(self):
        sd = {"blocks.0.mlp.fc1.lora_B.weight": 2.0, "blocks.0.mlp.fc1.lora_A.weight": 2.0,
              "blocks.1.mlp.fc1.lora_B.weight": 2.0, "blocks.0.adaln_proj.linear.weight": 2.0}
        n = NS["scale_pih3_block_loras"](sd, {"0": 0.5})
        self.assertEqual(n, 1)
        self.assertEqual(sd["blocks.0.mlp.fc1.lora_B.weight"], 1.0)
        self.assertEqual(sd["blocks.0.mlp.fc1.lora_A.weight"], 2.0)
        self.assertEqual(sd["blocks.1.mlp.fc1.lora_B.weight"], 2.0)
        self.assertEqual(sd["blocks.0.adaln_proj.linear.weight"], 2.0)

    def test_audio_channel_mix_parse(self):
        self.assertEqual(P('{"audio_channel_mix": {"k": 256, "mix": 0}}')["audio_channel_mix"], {"k": 256, "mix": 0.0, "parts": ["scale", "shift"]})
        self.assertEqual(P('{"audio_channel_mix": {"k": 64, "mix": 2, "parts": ["shift"]}}')["audio_channel_mix"]["mix"], 1.0)
        self.assertEqual(P('{"audio_channel_mix": {"k": 64, "mix": -0.3}}')["audio_channel_mix"]["mix"], -0.3)
        self.assertEqual(P('{"audio_channel_mix": {"k": 64, "mix": -5}}')["audio_channel_mix"]["mix"], -1.0)
        with self.assertRaises(ValueError):
            P('{"audio_channel_mix": {"k": 0}}')

    def test_audio_channel_scores_rank_audio_only_channels_first(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed here")
        audio = torch.zeros(2, 4); audio[:, 1] = 1.0; audio[:, 3] = 0.1
        video = torch.ones(3, 4); video[:, 1] = 0.01
        r = NS["audio_channel_scores"](audio, video)
        self.assertEqual(int(r.argmax()), 1)

    def test_pre_lora_block_range(self):
        o = P('{"pre_loras": [["d.safetensors", 1.0, "17-49"], ["c.safetensors", 0.2]]}')
        self.assertEqual(o["pre_loras"], [["d.safetensors", 1.0, "17-49"], ["c.safetensors", 0.2]])
        sd = {"diffusion_model.blocks.3.mlp.fc1.lora_A.weight": 1, "diffusion_model.blocks.20.mlp.fc1.lora_A.weight": 2,
              "diffusion_model.token_refiner.blocks.20.attn.qkv_proj.lora_A.weight": 3}
        out, n = NS["filter_lora_blocks"](sd, "17-49")
        self.assertEqual(list(out), ["diffusion_model.blocks.20.mlp.fc1.lora_A.weight"])

    def test_audio_mod_rows_are_the_audio_modality_block(self):
        rows = NS["audio_mod_rows"](18 * 4, 4, ["shift", "scale", "gate"])
        self.assertEqual(rows, list(range(48, 72)))   # modality 2 of 3, all 6 chunks of hidden=4
        rows = NS["audio_mod_rows"](18 * 4, 4, ["gate"])
        self.assertEqual(rows, list(range(56, 60)) + list(range(68, 72)))
        o = P('{"audio_mod_mix": {"blocks": "17-49", "mix": 0, "parts": ["shift", "scale"]}}')["audio_mod_mix"]
        self.assertEqual(o, {"blocks": "17-49", "mix": 0.0, "parts": ["scale", "shift"]})

    def test_audio_lora_mask_parse(self):
        o = P('{"audio_lora_mask": {"k": 512, "blocks": "17-49", "factor": 0}}')["audio_lora_mask"]
        self.assertEqual(o, {"k": 512, "blocks": "17-49", "factor": 0.0, "layers": ["attn.out_proj", "mlp.fc2"]})

    def test_activation_probe_and_neuron_mask_parse(self):
        self.assertEqual(P('{"activation_probe": {"out": "m.json"}}'), {"activation_probe": {"out": "m.json"}})
        for bad in ('{"activation_probe": {}}', '{"activation_probe": {"out": "../m.json"}}', '{"activation_probe": {"out": "m.txt"}}'):
            with self.assertRaises(ValueError):
                P(bad)
        o = P('{"audio_neuron_mask": {"map": "m.json"}}')["audio_neuron_mask"]
        self.assertEqual(o, {"map": "m.json", "top": 0.05, "ratio_min": 4.0, "blocks": "17-49", "factor": 0.0})
        with self.assertRaises(ValueError):
            P('{"audio_neuron_mask": {"top": 0.1}}')

    def test_select_audio_neurons_ratio_and_cap(self):
        sel = NS["select_audio_neurons"]
        audio = [8.0, 1.0, 5.0, 100.0, 4.1, 0.0]
        video = [1.0, 1.0, 1.0, 10.0, 1.0, 1.0]
        self.assertEqual(sel(audio, video, 1.0, 4.0), [0, 2, 3, 4])
        self.assertEqual(sel(audio, video, 0.5, 4.0), [0, 2, 3])   # int(0.5*6)=3 strongest ratios: 10, 8, 5
        self.assertEqual(sel(audio, video, 1.0, 50.0), [])

    @unittest.skipIf(torch is None, "torch is not installed here; runs with ComfyUI's python on the box")
    def test_mask_scales_fc1_rows_and_fc2_columns(self):
        ffn, rank, hidden = 6, 2, 3
        sd = {"blocks.17.mlp.fc1.lora_B.weight": torch.ones(2 * ffn, rank), "blocks.17.mlp.fc2.lora_A.weight": torch.ones(rank, ffn),
              "blocks.17.mlp.fc1.lora_A.weight": torch.ones(rank, hidden), "blocks.17.mlp.fc2.lora_B.weight": torch.ones(hidden, rank),
              "blocks.46.mlp.fc1.weight": torch.ones(2 * ffn, hidden)}
        pm = {"audio_mean": [8.0, 1.0, 5.0, 100.0, 4.1, 0.0], "video_mean": [1.0, 1.0, 1.0, 10.0, 1.0, 1.0]}
        done = NS["mask_pih3_audio_neurons"](sd, {"blocks": {"17": pm, "46": pm}}, 1.0, 4.0, "17-49", 0.0)
        self.assertEqual(done, {17: 4})
        b, a = sd["blocks.17.mlp.fc1.lora_B.weight"], sd["blocks.17.mlp.fc2.lora_A.weight"]
        for j in range(ffn):
            f = 0.0 if j in (0, 2, 3, 4) else 1.0
            self.assertTrue(bool((b[j] == f).all()) and bool((b[j + ffn] == f).all()) and bool((a[:, j] == f).all()), j)
        self.assertTrue(bool((sd["blocks.17.mlp.fc1.lora_A.weight"] == 1).all()))
        self.assertTrue(bool((sd["blocks.17.mlp.fc2.lora_B.weight"] == 1).all()))
        self.assertEqual(b.dtype, torch.float32)

    @unittest.skipIf(torch is None, "torch is not installed here; runs with ComfyUI's python on the box")
    def test_probe_splits_audio_and_video_tokens(self):
        import torch.nn as nn
        ns = dict(NS); s0 = SRC.index("class Pih3ActivationProbe"); e0 = SRC.index("\ndef ", s0)
        exec(SRC[s0:e0], ns)
        ffn = 4
        class MLP(nn.Module):
            def __init__(self): super().__init__(); self.fc1 = nn.Linear(3, 2 * ffn, bias=False)
        class Blk(nn.Module):
            def __init__(self): super().__init__(); self.mlp = MLP()
            def forward(self, x, t_emb, mod_segments, rope_freqs): return self.mlp.fc1(x)
        dm = types.SimpleNamespace(blocks=nn.ModuleList([Blk(), Blk()]))
        probe = ns["Pih3ActivationProbe"](); probe.install(dm)
        x = torch.randn(7, 3)
        segs = [(0, 2, 0), (2, 4, 1), (4, 5, 5), (5, 7, torch.tensor([3, 6]))]   # video, text, audio, video(per token)
        for blk in dm.blocks:
            blk(x, None, segs, None); blk(x, None, segs, None)
        probe.remove()
        self.assertEqual(len(dm.blocks[0]._forward_pre_hooks) + len(dm.blocks[0].mlp.fc1._forward_hooks), 0)
        y = dm.blocks[0].mlp.fc1(x); act = (torch.nn.functional.silu(y[:, :ffn]) * y[:, ffn:]).abs()
        self.assertEqual(probe.counts[0].tolist(), [2.0, 8.0])   # audio 1 token, video 4 tokens, x2 forwards
        a_mean = act[4].tolist(); v_mean = act[[0, 1, 5, 6]].mean(0).tolist()
        import tempfile
        path = os.path.join(tempfile.mkdtemp(), "sub", "m.json"); self.assertEqual(probe.write(path), 2)
        out = json.load(open(path))["blocks"]["0"]
        for got, want in ((out["audio_mean"], a_mean), (out["video_mean"], v_mean)):
            for g, w in zip(got, want): self.assertAlmostEqual(g, w, places=4)
        self.assertEqual((out["audio_tokens"], out["video_tokens"]), (2, 8))


    @unittest.skipIf(torch is None, "torch is not installed here; runs with ComfyUI's python on the box")
    def test_probe_hooks_never_raise_and_disable_themselves(self):
        import torch.nn as nn
        ns = dict(NS); s0 = SRC.index("class Pih3ActivationProbe"); e0 = SRC.index("\ndef ", s0)
        exec(SRC[s0:e0], ns)
        class MLP(nn.Module):
            def __init__(self): super().__init__(); self.fc1 = nn.Linear(3, 8, bias=False)
        class Blk(nn.Module):
            def __init__(self): super().__init__(); self.mlp = MLP()
            def forward(self, x, t_emb, mod_segments, rope_freqs): return self.mlp.fc1(x)
        for rows, segs in ((5, [(0, 99, 0)]), (7, [(0, 3, torch.tensor([0, 1]))])):
            dm = types.SimpleNamespace(blocks=nn.ModuleList([Blk()]))
            probe = ns["Pih3ActivationProbe"](); probe.install(dm)
            out = dm.blocks[0](torch.randn(rows, 3), None, segs, None)
            self.assertEqual(out.shape[0], rows)
            self.assertTrue(probe.disabled, segs)
            probe.remove()
            self.assertEqual(len(dm.blocks[0]._forward_pre_hooks), 0)
        dm = types.SimpleNamespace(blocks=nn.ModuleList([Blk()]))
        probe = ns["Pih3ActivationProbe"](); probe.install(dm)
        dm.blocks[0].mlp.fc1(torch.randn(4, 3))   # fc1 called with no preceding mod_segments (chunked/other caller)
        self.assertTrue(probe.disabled); probe.remove()

    def test_mod_edits_parse(self):
        o = P('{"mod_edits": [{"modality": "text", "blocks": "0-19", "parts": ["scale"], "gain": 1.3}]}')["mod_edits"]
        self.assertEqual(o, [{"modality": "text", "blocks": "0-19", "parts": ["scale"], "mix": 1.0, "gain": 1.3}])
        with self.assertRaises(ValueError):
            P('{"mod_edits": [{"modality": "music"}]}')

    def test_audio_neuron_full_parse(self):
        o = P('{"audio_neuron_full": {"map": "m.json", "top": 0.05, "blocks": "46-49", "mix": -0.3}}')["audio_neuron_full"]
        self.assertEqual(o, {"map": "m.json", "top": 0.05, "ratio_min": 4.0, "blocks": "46-49", "mix": -0.3})
        with self.assertRaises(ValueError):
            P('{"audio_neuron_full": {"top": 0.05}}')


class FakeT:
    shape = (1,); device = "cpu"; dtype = "bf16"
    def __init__(self, v): self.v = v
    def float(self): return self
    def to(self, *_): return self
    def __rmul__(self, k): return FakeT(k * self.v)
    def __add__(self, o): return FakeT(self.v + o.v)


class Blend(unittest.TestCase):
    def test_blend_final_layer_but_not_audio_out(self):
        base = {"final_layer.linear.weight": FakeT(0.0), "final_layer.audio_out.weight": FakeT(0.0)}
        comfy = types.ModuleType("comfy"); cu = types.ModuleType("comfy.utils")
        cu.get_attr = lambda obj, name: base[name]
        comfy.utils = cu
        sys.modules["comfy"], sys.modules["comfy.utils"] = comfy, cu
        a1, a2, a3 = FakeT(2.0), FakeT(2.0), FakeT(2.0)
        pt = lambda t: [(1.0, ("set", (t,)), 1.0, None, None)]
        patched = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=object()), patches={
            "diffusion_model.final_layer.linear.weight": pt(a1),
            "diffusion_model.final_layer.audio_out.weight": pt(a2),
            "diffusion_model.blocks.0.x.weight": pt(a3)})
        NS["blend_pih3_final_layer"](patched, 0.25)
        self.assertAlmostEqual(patched.patches["diffusion_model.final_layer.linear.weight"][0][1][1][0].v, 0.5)
        self.assertIs(patched.patches["diffusion_model.final_layer.audio_out.weight"][0][1][1][0], a2)
        self.assertIs(patched.patches["diffusion_model.blocks.0.x.weight"][0][1][1][0], a3)
        self.assertEqual(patched.patches["diffusion_model.final_layer.linear.weight"][0][2:], (1.0, None, None))

    def test_blend_only_the_named_parts(self):
        base = {"final_layer.video_out.weight": FakeT(0.0), "final_layer.adaln_proj.linear.weight": FakeT(0.0)}
        comfy = types.ModuleType("comfy"); cu = types.ModuleType("comfy.utils")
        cu.get_attr = lambda obj, name: base[name]
        comfy.utils = cu
        sys.modules["comfy"], sys.modules["comfy.utils"] = comfy, cu
        v, a = FakeT(2.0), FakeT(2.0)
        pt = lambda t: [(1.0, ("set", (t,)), 1.0, None, None)]
        patched = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=object()), patches={
            "diffusion_model.final_layer.video_out.weight": pt(v),
            "diffusion_model.final_layer.adaln_proj.linear.weight": pt(a)})
        NS["blend_pih3_final_layer"](patched, 0.25, ["video_out"])
        self.assertAlmostEqual(patched.patches["diffusion_model.final_layer.video_out.weight"][0][1][1][0].v, 0.5)
        self.assertIs(patched.patches["diffusion_model.final_layer.adaln_proj.linear.weight"][0][1][1][0], a)


@unittest.skipIf(torch is None, "torch not installed")
class AdapterBlend(unittest.TestCase):
    def lora(self, root, rank, alpha=None, seed=0):
        g = torch.Generator().manual_seed(seed)
        d = {root + ".lora_A.weight": torch.randn(rank, 8, generator=g), root + ".lora_B.weight": torch.randn(6, rank, generator=g)}
        if alpha is not None:
            d[root + ".alpha"] = torch.tensor(float(alpha))
        return d

    def dw(self, d, root):
        a, b = d[root + ".lora_A.weight"], d[root + ".lora_B.weight"]
        sc = float(d[root + ".alpha"]) / a.shape[0] if root + ".alpha" in d else 1.0
        return sc * (b @ a)

    def test_parse(self):
        ab = P('{"adapter_blend": {"file": "x.safetensors", "mix": 0.3, "blocks": "0-16,30-34"}}')["adapter_blend"]
        self.assertEqual((ab["file"], ab["mix"], ab["nonblock"]), ("x.safetensors", 0.3, False))
        self.assertEqual(ab["blocks"], list(range(17)) + list(range(30, 35)))
        self.assertTrue(P('{"adapter_blend": {"file": "x", "mix": 1}}')["adapter_blend"]["nonblock"])
        self.assertTrue(P('{"adapter_blend": {"file": "x", "mix": 0.5, "blocks": "3", "nonblock": true}}')["adapter_blend"]["nonblock"])
        for bad in ('{"adapter_blend": {"mix": 0.5}}', '{"adapter_blend": {"file": "x", "mix": 1.5}}',
                    '{"adapter_blend": {"file": "x", "mix": 0.5, "blocks": "0-50"}}', '{"adapter_blend": {"file": "x", "oops": 1}}'):
            with self.assertRaises(ValueError):
                P(bad)

    def test_lora_rank_concat_is_the_exact_blend(self):
        B = NS["blend_pih3_adapters"]
        sd = {**self.lora("blocks.1.mlp.fc1", 3, alpha=6, seed=1), **self.lora("blocks.2.mlp.fc1", 3, seed=2)}
        other = {**self.lora("blocks.1.mlp.fc1", 5, alpha=2.5, seed=3), **self.lora("blocks.2.mlp.fc1", 5, seed=4)}
        w1, w2 = self.dw(sd, "blocks.1.mlp.fc1"), self.dw(other, "blocks.1.mlp.fc1")
        keep2 = self.dw(sd, "blocks.2.mlp.fc1")
        m = 0.3
        pairs, full, skipped = B(sd, other, m, {0, 1}, False)
        self.assertEqual((pairs, full), (1, 0))
        self.assertNotIn("blocks.1.mlp.fc1.alpha", sd)
        self.assertEqual(tuple(sd["blocks.1.mlp.fc1.lora_A.weight"].shape), (8, 8))
        self.assertTrue(torch.allclose(self.dw(sd, "blocks.1.mlp.fc1"), (1 - m) * w1 + m * w2, atol=1e-4))
        self.assertTrue(torch.allclose(self.dw(sd, "blocks.2.mlp.fc1"), keep2))

    def test_full_tensors_nonblock_and_dwd(self):
        B = NS["blend_pih3_adapters"]
        sd = {"blocks.0.adaln_proj.linear.weight": torch.zeros(2, 2), "final_layer.video_out.weight": torch.zeros(2),
              "dwd_x.weight": torch.zeros(2), "blocks.0.only_here.weight": torch.ones(1)}
        other = {"blocks.0.adaln_proj.linear.weight": torch.ones(2, 2), "final_layer.video_out.weight": torch.ones(2),
                 "dwd_x.weight": torch.ones(2)}
        pairs, full, skipped = B(sd, other, 0.25, {0}, False)
        self.assertEqual((pairs, full, skipped), (0, 1, 1))
        self.assertTrue(torch.allclose(sd["blocks.0.adaln_proj.linear.weight"], torch.full((2, 2), 0.25)))
        self.assertEqual(float(sd["final_layer.video_out.weight"].sum()), 0.0)
        self.assertEqual(float(sd["dwd_x.weight"].sum()), 0.0)
        B(sd, other, 0.25, {0}, True)
        self.assertTrue(torch.allclose(sd["final_layer.video_out.weight"], torch.full((2,), 0.25)))
        self.assertEqual(float(sd["dwd_x.weight"].sum()), 0.0)

    def test_mix_one_takes_the_other_lora_with_its_scale(self):
        B = NS["blend_pih3_adapters"]
        sd = self.lora("blocks.0.mlp.fc2", 2, seed=1); other = self.lora("blocks.0.mlp.fc2", 4, alpha=2, seed=2)
        w2 = self.dw(other, "blocks.0.mlp.fc2")
        B(sd, other, 1.0, {0}, False)
        self.assertTrue(torch.allclose(self.dw(sd, "blocks.0.mlp.fc2"), w2, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
