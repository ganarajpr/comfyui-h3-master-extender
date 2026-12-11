"""pi-H3 audio-first (pih3_adapter_json "audio_first"): parsing, latent freezing, recipes, cache keys and the engine
orchestration with stubs. CPU only, no ComfyUI, no GPU."""
import importlib.util
import json
import logging
import os
import re
import textwrap
import time
import types
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "pdd_pure_engine.py").read_text()


class FakeNested:
    is_nested = True

    def __init__(self, parts):
        self.parts = tuple(parts)

    def unbind(self):
        return self.parts


NS = {"contextlib": __import__("contextlib"), "os": os, "re": re, "torch": torch, "json": json, "time": time,
      "_LOG": logging.getLogger("t"), "AUDIO_MOD_TAG": 2,
      "BLOCK_MOD_ORDER": ("shift", "scale", "gate", "shift", "scale", "gate"),
      "comfy": types.SimpleNamespace(nested_tensor=types.SimpleNamespace(NestedTensor=FakeNested))}
exec([l for l in SRC.splitlines() if l.startswith("FINAL_LAYER_PARTS = ")][0], NS)
exec([l for l in SRC.splitlines() if l.startswith("PIH3_CONTEXT_SOURCES = ")][0], NS)
for _prefix in ("PIH3_AUDIO_FIRST_DEFAULTS = ", "PIH3_AUDIO_POST_PRECISIONS = ", "MOD_TAGS = "):
    exec([l for l in SRC.splitlines() if l.startswith(_prefix)][0], NS)
_i = SRC.index("PIH3_AUDIO_POST_DEFAULTS = "); exec(SRC[_i:SRC.index("\n\n", _i)], NS)
for fn in ("_parse_block_set", "_parse_chroma", "parse_chain_overlap_stab", "parse_pih3_adapter_opts", "parse_pih3_audio_first", "parse_pih3_audio_post", "freeze_audio_in_av_latent", "strip_video_guides_from_conditioning"):
    s = SRC.index(f"def {fn}"); e = SRC.index("\ndef ", s + 5); exec(SRC[s:e], NS)
P = NS["parse_pih3_adapter_opts"]
DEFAULTS = {"width": 128, "height": 64, "steps": 12, "cfg": 4.0, "scheduler": "simple", "negative_prompt": ""}


def af(value):
    return P(json.dumps({"audio_first": value}))


class Parse(unittest.TestCase):
    def test_true_is_the_defaults(self):
        self.assertEqual(af(True), {"audio_first": DEFAULTS})

    def test_false_and_null_are_off(self):
        self.assertEqual(af(False), {})
        self.assertEqual(af(None), {})

    def test_full_dict(self):
        full = {"width": 256, "height": 96, "steps": 20, "cfg": 5.5, "scheduler": "beta", "negative_prompt": "hiss"}
        self.assertEqual(af(full)["audio_first"], full)

    def test_partial_dict_fills_defaults(self):
        self.assertEqual(af({"steps": 8, "cfg": 3})["audio_first"], {**DEFAULTS, "steps": 8, "cfg": 3.0})
        self.assertEqual(af({})["audio_first"], DEFAULTS)

    def test_rejects(self):
        bad = [{"width": 100}, {"width": 16}, {"width": 544}, {"width": 128.0}, {"width": "128"}, {"width": True},
               {"height": 70}, {"height": 0}, {"steps": 1}, {"steps": 51}, {"steps": 12.5}, {"cfg": 0.5}, {"cfg": 12.5},
               {"cfg": "4"}, {"cfg": True}, {"scheduler": ""}, {"scheduler": "  "}, {"scheduler": 3},
               {"negative_prompt": 5}, {"oops": 1}]
        for b in bad:
            with self.subTest(b=b), self.assertRaises(ValueError):
                af(b)
        for b in ("yes", 1, [1]):
            with self.subTest(b=b), self.assertRaises(ValueError):
                af(b)

    def test_edges_accepted(self):
        o = af({"width": 32, "height": 512, "steps": 2, "cfg": 1.0})["audio_first"]
        self.assertEqual((o["width"], o["height"], o["steps"], o["cfg"]), (32, 512, 2, 1.0))
        self.assertEqual(af({"steps": 50, "cfg": 12})["audio_first"]["cfg"], 12.0)


@unittest.skipIf(torch is None, "torch not installed")
class Freeze(unittest.TestCase):
    def setUp(self):
        self.v = torch.randn(1, 4, 6, 4, 8)
        self.a_old = torch.zeros(1, 8, 20, 5)
        self.a_clean = torch.randn(1, 8, 20, 5, dtype=torch.float64)

    def test_clip0_no_prior_mask(self):
        out = NS["freeze_audio_in_av_latent"]({"samples": FakeNested((self.v, self.a_old)), "x": 1}, self.a_clean)
        v, a = out["samples"].unbind()
        self.assertIs(v, self.v)
        self.assertEqual(a.dtype, self.v.dtype)
        self.assertTrue(torch.equal(a, self.a_clean.to(self.v.dtype)))
        vm, am = out["noise_mask"].unbind()
        self.assertEqual(tuple(vm.shape), (1, 1, 6, 4, 8)); self.assertTrue(bool((vm == 1).all()))
        self.assertEqual(tuple(am.shape), (1, 1, 20, 5)); self.assertTrue(bool((am == 0).all()))
        self.assertEqual(out["x"], 1)

    def test_clip_gt0_keeps_video_mask_bit_for_bit(self):
        vm0 = torch.rand(1, 1, 6, 4, 8); vm0[:, :, :2] = 0
        am0 = torch.ones(1, 1, 20, 5)
        src = {"samples": FakeNested((self.v, self.a_old)), "noise_mask": FakeNested((vm0, am0))}
        out = NS["freeze_audio_in_av_latent"](src, self.a_clean)
        vm, am = out["noise_mask"].unbind()
        self.assertTrue(torch.equal(vm, vm0))
        self.assertTrue(bool((am == 0).all()))
        self.assertTrue(torch.equal(out["samples"].unbind()[1], self.a_clean.to(self.v.dtype)))
        self.assertIs(src["samples"].unbind()[1], self.a_old)  # the input latent is not modified
        self.assertTrue(bool((am0 == 1).all()))

    def test_strip_video_guides_keeps_only_audio(self):
        cond = [["c", {"minimax_keyframes": [{"latent": 1}, {"latent": 2}, {"audio_latent": 3}], "other": 1}]]
        out = NS["strip_video_guides_from_conditioning"](cond)
        self.assertEqual(out[0][1]["minimax_keyframes"], [{"audio_latent": 3}])
        self.assertEqual(out[0][1]["other"], 1)
        self.assertEqual(len(cond[0][1]["minimax_keyframes"]), 3)  # input untouched
        legacy = NS["strip_video_guides_from_conditioning"]([["c", {"minimax_keyframes": [{"latent": 1}], "minimax_refs": [{"kind": "audio"}]}]])
        self.assertEqual(legacy[0][1]["minimax_keyframes"], [])
        self.assertEqual(legacy[0][1]["minimax_refs"], [{"kind": "audio"}])


class Recipes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("pih3_recipes", ROOT / "pih3_recipes.py")
        cls.mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.mod)

    def test_every_recipe_parses(self):
        for name, text in self.mod.PIH3_RECIPES.items():
            with self.subTest(recipe=name):
                P(text)

    def test_new_recipes(self):
        r = self.mod.PIH3_RECIPES
        rec = r["1.5 DWD 4-step · Audio-First CFG4 + balanced look (recommended)"]
        o = P(rec)
        self.assertEqual(o["audio_first"], DEFAULTS)
        self.assertNotIn("text_attn_boost", o)
        boost = P(r["1.5 DWD 4-step · Audio-First CFG4 + balanced look + prompt boost"])
        self.assertEqual(boost["text_attn_boost"]["k_scale"], 1.25)
        self.assertEqual(boost["audio_first"], DEFAULTS)
        base = P(r["1.5 DWD 4-step · base audio_out + balanced look (weight-only, no static)"])
        self.assertTrue(base["keep_base_audio_out"]); self.assertNotIn("audio_first", base)

    def test_old_recipes_kept(self):
        for k in ("stock (adapter as shipped)", "4-step audio-only (s4o_g14, picture = stock)", "1.5 DWD 4-step audio-only (d15a)",
                  "1.5 DWD 4-step clean audio + balanced look (opt_v2, recommended)",
                  "1.5 DWD 4-step clean audio + balanced look + prompt boost (opt_v2_prompt)",
                  "1.5 DWD 4-step clean audio + trunk only (opt_v1, no RGB fold)"):
            self.assertIn(k, self.mod.PIH3_RECIPES)
        self.assertEqual(next(iter(self.mod.PIH3_RECIPES)), "stock (adapter as shipped)")


class CacheKeys(unittest.TestCase):
    def test_audio_first_is_popped_before_the_weight_patch_key(self):
        init = SRC[SRC.index("self.pih3_adapter_opts = parse_pih3_adapter_opts"):]
        init = init[:init.index("self.pih3_refine_model = None")]
        self.assertLess(init.index('pop("audio_first"'), init.index("self.pih3_adapter_key ="))

    def test_key_unchanged_by_audio_first(self):
        base = '{"keep_base_audio_out": true, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}}'
        with_af = json.loads(base); with_af["audio_first"] = True
        a = P(base)
        b = P(json.dumps(with_af)); self.assertIn("audio_first", b); b.pop("audio_first")
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_pass1_fingerprint_follows_audio_first(self):
        ns = {"json": json, "hashlib": __import__("hashlib"), "_clip_identity": lambda c: c.get("prompt", "")}
        src = (ROOT / "master_projects.py").read_text()
        s = src.index("def _pass1_fingerprint"); e = src.index("\ndef ", s + 5); exec(src[s:e], ns)
        fp = ns["_pass1_fingerprint"]
        clip = {"prompt": "x"}
        off = fp(None, clip, 1, {"pih3": ["b", 4]})
        on = fp(None, clip, 1, {"pih3": ["b", 4], "audio_first": af(True)["audio_first"]})
        on2 = fp(None, clip, 1, {"pih3": ["b", 4], "audio_first": af({"cfg": 5})["audio_first"]})
        self.assertEqual(len({off, on, on2}), 3)
        mn = (ROOT / "master_node.py").read_text()
        self.assertIn('p1_settings["audio_first"] = engine.pih3_audio_first', mn)
        self.assertIn("if engine.pih3_audio_first:", mn)  # only when on: old fingerprints unchanged


def _method(name):
    s = SRC.index(f"    def {name}(")
    e = SRC.index("\n    def ", s + 5)
    ns = dict(NS)
    exec(textwrap.dedent(SRC[s:e]), ns)
    return ns[name]


@unittest.skipIf(torch is None, "torch not installed")
class Orchestration(unittest.TestCase):
    def make_engine(self, cfg=4.0):
        calls = types.SimpleNamespace(encode=[], sample=[], apply=[], unload=[])
        eng = types.SimpleNamespace(pih3_mode=True, pih3_audio_first=dict(DEFAULTS, cfg=cfg, negative_prompt="hiss"), pih3_af_model="M",
                                    clip="clip", vae="vae", audio_vae="avae")

        class Ref:
            @staticmethod
            def execute(**kw):
                calls.encode.append(kw)
                return ([["cond:" + kw["prompt"], {}]], {"samples": FakeNested((torch.zeros(1, 4, 6, 4, 8), torch.zeros(1, 8, 20, 5)))})
        gl = {"MiniMaxH3ReferenceToVideo": Ref, "_safe_get_output": lambda out, i, name: out[i]}
        gl["_streams_from_latent"] = lambda lat, name: lat["samples"].unbind()
        eng._basic_sigmas = lambda model, steps, denoise, scheduler=None: ("sigmas", steps, scheduler)

        def sample(model, positive, latent, sigmas, seed, sampler_name=None, cfg=1.0, negative=None):
            calls.sample.append(dict(positive=positive, latent=latent, sigmas=sigmas, seed=seed, cfg=cfg, negative=negative,
                                     sampler_name=sampler_name))
            return {"samples": FakeNested((torch.zeros(1, 4, 6, 4, 8), torch.full((1, 8, 20, 5), 7.0)))}
        eng._sample_euler = sample
        eng._initialize_pih3_audio_first_model = lambda: "AF"
        eng.motion_ram = types.SimpleNamespace(apply=lambda *a: calls.apply.append(a) or (
            [["ctx", {"minimax_keyframes": [{"latent": 1}, {"audio_latent": 2}]}]],))
        ns = dict(NS); ns.update(gl)
        for n in ("_audio_first_active", "_encode_audio_first", "_audio_first_context", "_sample_pih3_audio_first"):
            s = SRC.index(f"    def {n}("); e = SRC.index("\n    def ", s + 5)
            exec(textwrap.dedent(SRC[s:e]), ns)
            setattr(eng, n, types.MethodType(ns[n], eng))
        eng.calls = calls
        return eng

    def test_active_only_in_pih3_mode(self):
        eng = self.make_engine(); self.assertTrue(eng._audio_first_active())
        eng.pih3_audio_first = None; self.assertFalse(eng._audio_first_active())
        eng.pih3_audio_first = DEFAULTS; eng.pih3_mode = False; self.assertFalse(eng._audio_first_active())

    def test_encode_is_tiny_and_pictureless_with_a_negative(self):
        eng = self.make_engine()
        pos, neg, lat = eng._encode_audio_first("a line", 361, {"ref_video_audio_1": "A"}, None)
        pe, ne = eng.calls.encode
        for kw in (pe, ne):
            self.assertEqual((kw["width"], kw["height"], kw["length"]), (128, 64, 361))
            self.assertEqual(kw["ref_images"], {}); self.assertIsNone(kw["ref_videos"])
            self.assertEqual(kw["ref_video_audios"], {"ref_video_audio_1": "A"}); self.assertIsNone(kw["ref_audios"])
        self.assertEqual((pe["prompt"], ne["prompt"]), ("a line", "hiss"))
        self.assertEqual(pos[0][0], "cond:a line"); self.assertEqual(neg[0][0], "cond:hiss")

    def test_no_negative_at_cfg_1(self):
        eng = self.make_engine(cfg=1.0)
        _, neg, _ = eng._encode_audio_first("p", 100)
        self.assertIsNone(neg); self.assertEqual(len(eng.calls.encode), 1)

    def test_sample_clip0_returns_clean_audio(self):
        eng = self.make_engine()
        pos, neg, lat = eng._encode_audio_first("p", 100)
        a = eng._sample_pih3_audio_first(pos, neg, lat, 42, 0)
        self.assertTrue(bool((a == 7.0).all()))
        c = eng.calls.sample[0]
        self.assertEqual((c["sigmas"], c["cfg"], c["seed"]), (("sigmas", 12, "simple"), 4.0, 42))
        self.assertIs(c["negative"], neg); self.assertEqual(eng.calls.apply, [])
        self.assertEqual(c["sampler_name"], "euler")  # never the engine's sampler_name widget

    def test_sample_clip1_carries_audio_only(self):
        eng = self.make_engine()
        pos, neg, lat = eng._encode_audio_first("p", 100)
        prev = {"samples": FakeNested((torch.zeros(1, 4, 11, 40, 80), torch.ones(1, 8, 20, 5)))}
        eng._sample_pih3_audio_first(pos, neg, lat, 1, 1, previous_draft=prev, audio_context_length=15, context_length=22)
        self.assertEqual(len(eng.calls.apply), 2)  # positive and negative
        cond, latent, ctx, clen, alen = eng.calls.apply[0]
        v_ctx, a_ctx = ctx["samples"].unbind()
        self.assertEqual(tuple(v_ctx.shape), (1, 4, 11, 4, 8))  # the dummy video has the TARGET's spatial size, previous temporal length
        self.assertIs(a_ctx, prev["samples"].unbind()[1])
        self.assertEqual((clen, alen), ("22", 15))
        for kw in eng.calls.sample[0]["positive"], eng.calls.sample[0]["negative"]:
            self.assertEqual(kw[0][1]["minimax_keyframes"], [{"audio_latent": 2}])

    def test_render_clip_wiring(self):
        rc = SRC[SRC.index("    def render_clip("):]
        self.assertLess(rc.index("a_clean = self._sample_pih3_audio_first("), rc.index("latent_p1 = freeze_audio_in_av_latent(latent_p1, a_clean)"))
        self.assertLess(rc.index("latent_p1 = freeze_audio_in_av_latent"), rc.index("sampled_p1 = self._sample_euler("))
        self.assertLess(rc.index("sampled_p1 = self._sample_euler("), rc.index("NestedTensor((video_after, a_clean.to(video_after.device)))"))
        self.assertIn('progress_cb("audio_first"', rc)
        # initialize_pih3_model: skipped before pass 1 when audio-first is on, called once AFTER the audio pass
        self.assertIn("elif self.pih3_mode and not (self._audio_first_active() and latent_af is not None):", rc)
        self.assertEqual(rc.count("self.initialize_pih3_model(keep_head=not pass2_enabled)"), 2)
        self.assertLess(rc.index("a_clean = self._sample_pih3_audio_first("),
                        rc.index("self.initialize_pih3_model(keep_head=not pass2_enabled)", rc.index("a_clean = self._sample_pih3_audio_first(")))
        self.assertIn('sampler_name="euler", cfg=af["cfg"]', SRC)
        self.assertIn('preencoded.get("pos_af")', rc)
        pre = SRC[SRC.index("    def preencode_clip("):SRC.index("    def render_clip(")]
        for k in ("pos_af", "neg_af", "latent_af"):
            self.assertIn(k, pre)


if __name__ == "__main__":
    unittest.main()
