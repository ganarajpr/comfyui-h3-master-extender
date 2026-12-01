"""pih3_adapter_json: parsing and adapter state-dict filtering (helpers exec'd from the engine source, no ComfyUI)."""
import json, logging, re, sys, types, unittest
from pathlib import Path
SRC = (Path(__file__).resolve().parents[1] / "pdd_pure_engine.py").read_text()
NS = {"re": re, "json": json, "_LOG": logging.getLogger("t"), "AUDIO_MOD_TAG": 2,
      "BLOCK_MOD_ORDER": ("shift", "scale", "gate", "shift", "scale", "gate")}
exec([l for l in SRC.splitlines() if l.startswith("FINAL_LAYER_PARTS = ")][0], NS)
for fn in ("parse_pih3_adapter_opts", "filter_pih3_adapter_sd", "blend_pih3_final_layer", "scale_pih3_block_loras",
           "audio_channel_scores", "filter_lora_blocks", "audio_mod_rows"):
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


if __name__ == "__main__":
    unittest.main()
