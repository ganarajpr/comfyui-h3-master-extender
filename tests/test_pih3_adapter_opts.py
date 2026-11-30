"""pih3_adapter_json: parsing and adapter state-dict filtering (helpers exec'd from the engine source, no ComfyUI)."""
import json, re, unittest
from pathlib import Path
SRC = (Path(__file__).resolve().parents[1] / "pdd_pure_engine.py").read_text()
NS = {"re": re, "json": json}
for fn in ("parse_pih3_adapter_opts", "filter_pih3_adapter_sd"):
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


if __name__ == "__main__":
    unittest.main()
