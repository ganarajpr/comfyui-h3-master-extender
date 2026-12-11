"""pi-H3 audio-post (pih3_adapter_json "audio_post"): parsing, recipes, cache keys, DWD-frame shrink + re-encode, the frozen-video
KV cache + audio refine sampler orchestration (stubs), clip > 0 audio carry, VRAM offload order. CPU only, no ComfyUI, no GPU."""
import importlib.util
import inspect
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


NS = {"contextlib": __import__("contextlib"), "os": os, "re": re, "torch": torch, "json": json, "time": time, "inspect": inspect,
      "_LOG": logging.getLogger("t"), "AUDIO_MOD_TAG": 2,
      "BLOCK_MOD_ORDER": ("shift", "scale", "gate", "shift", "scale", "gate"),
      "comfy": types.SimpleNamespace(nested_tensor=types.SimpleNamespace(NestedTensor=FakeNested))}
exec([l for l in SRC.splitlines() if l.startswith("FINAL_LAYER_PARTS = ")][0], NS)
exec([l for l in SRC.splitlines() if l.startswith("PIH3_CONTEXT_SOURCES = ")][0], NS)
for _prefix in ("PIH3_AUDIO_FIRST_DEFAULTS = ", "PIH3_AUDIO_POST_DEFAULTS = ", "PIH3_AUDIO_POST_PRECISIONS = ", "PIH3_AUDIO_POST_BACKENDS = ", "_AP_KV_D = ", "_AP_KV_BLOCKS = ", "_AP_KV_AUDIO_ROWS = ", "_AP_KV_TEXT_ROWS_FALLBACK = ", "MOD_TAGS = "):
    _i = SRC.index(_prefix)
    _j = SRC.index("\n", _i)
    while SRC[_j - 1] == ",":  # multi-line dict literal
        _j = SRC.index("\n", _j + 1)
    exec(SRC[_i:_j], NS)
for fn in ("_parse_block_set", "_parse_chroma", "parse_chain_overlap_stab", "parse_pih3_adapter_opts", "parse_pih3_audio_first", "parse_pih3_audio_post",
           "_audio_post_kv_bytes_per_row", "_audio_post_cond_text_rows", "_choose_audio_post_kv_backend", "_audio_post_kv_estimate_bytes",
           "freeze_audio_in_av_latent", "strip_video_guides_from_conditioning", "strip_visual_refs_from_conditioning",
           "shrink_frames_area", "_move_nested_to_cpu", "_safe_get_output"):
    if f"def {fn}" not in SRC:
        continue
    s = SRC.index(f"def {fn}")
    e = min(x for x in (SRC.find("\ndef ", s + 5), SRC.find("\nclass ", s + 5)) if x != -1)
    exec(SRC[s:e], NS)
P = NS["parse_pih3_adapter_opts"]
DEFAULTS = {"width": 384, "height": 224, "steps": 12, "cfg": 4.0, "denoise": 1.0, "scheduler": "simple", "negative_prompt": "",
            "cache_precision": "int4", "cache_backend": "auto"}


def ap(value):
    return P(json.dumps({"audio_post": value}))


class Parse(unittest.TestCase):
    def test_true_is_the_defaults(self):
        self.assertEqual(ap(True), {"audio_post": DEFAULTS})

    def test_false_and_null_are_off(self):
        self.assertEqual(ap(False), {})
        self.assertEqual(ap(None), {})

    def test_full_and_partial(self):
        full = {"width": 512, "height": 288, "steps": 20, "cfg": 5.5, "denoise": 0.8, "scheduler": "beta", "negative_prompt": "hiss",
                "cache_precision": "fp8", "cache_backend": "vram"}
        self.assertEqual(ap(full)["audio_post"], full)
        self.assertEqual(ap({"steps": 8, "cfg": 3})["audio_post"], {**DEFAULTS, "steps": 8, "cfg": 3.0})
        self.assertEqual(ap({})["audio_post"], DEFAULTS)
        self.assertEqual(ap({"denoise": 1})["audio_post"]["denoise"], 1.0)

    def test_edges(self):
        o = ap({"width": 32, "height": 640, "steps": 2, "cfg": 1.0, "denoise": 0.01, "cache_precision": "bf16"})["audio_post"]
        self.assertEqual((o["width"], o["height"], o["steps"], o["cfg"], o["denoise"], o["cache_precision"]), (32, 640, 2, 1.0, 0.01, "bf16"))

    def test_rejects(self):
        bad = [{"width": 100}, {"width": 16}, {"width": 672}, {"width": 384.0}, {"width": "384"}, {"width": True}, {"height": 230},
               {"steps": 1}, {"steps": 51}, {"steps": 12.5}, {"steps": True}, {"cfg": 0.5}, {"cfg": 12.5}, {"cfg": "4"}, {"cfg": True},
               {"denoise": 0}, {"denoise": 0.0}, {"denoise": 1.01}, {"denoise": -1}, {"denoise": True}, {"denoise": "1"},
               {"scheduler": ""}, {"scheduler": "  "}, {"scheduler": 3}, {"negative_prompt": 5}, {"cache_precision": "int8"},
               {"cache_precision": 4}, {"cache_backend": "disk"}, {"cache_backend": 1}, {"oops": 1}]
        for b in bad:
            with self.subTest(b=b), self.assertRaises(ValueError):
                ap(b)
        for b in ("yes", 1, [1]):
            with self.subTest(b=b), self.assertRaises(ValueError):
                ap(b)

    def test_mutually_exclusive_with_audio_first(self):
        with self.assertRaisesRegex(ValueError, "audio_first and audio_post cannot both be enabled"):
            P('{"audio_first": true, "audio_post": true}')
        with self.assertRaises(ValueError):
            P('{"audio_first": {"cfg": 3}, "audio_post": {"cfg": 3}}')
        self.assertEqual(P('{"audio_first": true, "audio_post": false}')["audio_first"]["width"], 128)
        self.assertEqual(P('{"audio_first": null, "audio_post": true}')["audio_post"], DEFAULTS)
        self.assertIn("audio_first", P('{"audio_first": true}'))  # still works alone


class Recipes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("pih3_recipes", ROOT / "pih3_recipes.py")
        cls.mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.mod)

    def test_every_recipe_parses(self):
        for name, text in self.mod.PIH3_RECIPES.items():
            with self.subTest(recipe=name):
                P(text)

    def test_new_recipes_sit_above_audio_first(self):
        keys = list(self.mod.PIH3_RECIPES)
        rec = "1.5 DWD 4-step · Audio-Post 384p CFG4 + balanced look (recommended)"
        boost = "1.5 DWD 4-step · Audio-Post 384p CFG4 + balanced look + prompt boost"
        first = "1.5 DWD 4-step · Audio-First CFG4 + balanced look (recommended)"
        self.assertEqual(keys.index(boost), keys.index(rec) + 1)
        fast = "1.5 DWD 4-step · Audio-Post 320p 8-step CFG4 + balanced look (fast)"
        self.assertEqual(keys.index(fast), keys.index(boost) + 1)
        self.assertEqual(keys.index(first), keys.index(fast) + 1)
        o = P(self.mod.PIH3_RECIPES[rec])
        self.assertEqual(o["audio_post"], {**DEFAULTS})
        self.assertNotIn("audio_first", o); self.assertNotIn("text_attn_boost", o)
        b = P(self.mod.PIH3_RECIPES[boost])
        self.assertEqual(b["text_attn_boost"]["k_scale"], 1.25); self.assertEqual(b["audio_post"], DEFAULTS)

    def test_fast_320p_recipe(self):
        fast = "1.5 DWD 4-step · Audio-Post 320p 8-step CFG4 + balanced look (fast)"
        boost = "1.5 DWD 4-step · Audio-Post 384p CFG4 + balanced look + prompt boost"
        keys = list(self.mod.PIH3_RECIPES)
        self.assertEqual(keys.index(fast), keys.index(boost) + 1)
        o = P(self.mod.PIH3_RECIPES[fast])
        self.assertEqual(o["audio_post"], {**DEFAULTS, "width": 320, "height": 192, "steps": 8, "cfg": 4.0})
        self.assertNotIn("audio_first", o)

    def test_old_recipes_kept(self):
        for k in ("stock (adapter as shipped)", "1.5 DWD 4-step clean audio + balanced look (opt_v2, recommended)",
                  "1.5 DWD 4-step · Audio-First CFG4 + balanced look (recommended)",
                  "1.5 DWD 4-step · base audio_out + balanced look (weight-only, no static)"):
            self.assertIn(k, self.mod.PIH3_RECIPES)


class CacheKeys(unittest.TestCase):
    def test_popped_before_the_weight_patch_key(self):
        init = SRC[SRC.index("self.pih3_adapter_opts = parse_pih3_adapter_opts"):]
        init = init[:init.index("self.pih3_refine_model = None")]
        self.assertLess(init.index('pop("audio_post"'), init.index("self.pih3_adapter_key ="))
        self.assertIn("self.pih3_audio_post = _audio_post if self.pih3_mode else None", init)

    def test_key_unchanged_by_audio_post(self):
        base = '{"keep_base_audio_out": true, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}}'
        d = json.loads(base); d["audio_post"] = True
        a = P(base); b = P(json.dumps(d)); self.assertIn("audio_post", b); b.pop("audio_post")
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_pass1_fingerprint_follows_audio_post(self):
        ns = {"json": json, "hashlib": __import__("hashlib"), "_clip_identity": lambda c: c.get("prompt", "")}
        src = (ROOT / "master_projects.py").read_text()
        s = src.index("def _pass1_fingerprint"); e = src.index("\ndef ", s + 5); exec(src[s:e], ns)
        fp = ns["_pass1_fingerprint"]
        off = fp(None, {"prompt": "x"}, 1, {"pih3": ["b", 4]})
        on = fp(None, {"prompt": "x"}, 1, {"pih3": ["b", 4], "audio_post": ap(True)["audio_post"]})
        on2 = fp(None, {"prompt": "x"}, 1, {"pih3": ["b", 4], "audio_post": ap({"cfg": 5})["audio_post"]})
        self.assertEqual(len({off, on, on2}), 3)
        mn = (ROOT / "master_node.py").read_text()
        self.assertIn('p1_settings["audio_post"] = engine.pih3_audio_post', mn)
        self.assertIn("if engine.pih3_audio_post:", mn)


@unittest.skipIf(torch is None, "torch not installed")
class Helpers(unittest.TestCase):
    def test_strip_visual_refs(self):
        cond = [["c", {"minimax_refs": [{"kind": "image", "latent": 1}, {"kind": "video", "latent": 2},
                                        {"kind": "video_audio", "latent": 3, "audio_latent": "A", "ref_audio_t": 7},
                                        {"kind": "audio", "audio_latent": "B", "ref_audio_t": 5}], "x": 1}]]
        out = NS["strip_visual_refs_from_conditioning"](cond)[0][1]
        self.assertEqual(out["minimax_refs"], [{"kind": "audio", "ref_audio_t": 7, "audio_latent": "A"},
                                               {"kind": "audio", "audio_latent": "B", "ref_audio_t": 5}])
        self.assertEqual(out["x"], 1); self.assertEqual(len(cond[0][1]["minimax_refs"]), 4)
        none = NS["strip_visual_refs_from_conditioning"]([["c", {"minimax_refs": [{"kind": "image"}]}]])[0][1]
        self.assertNotIn("minimax_refs", none)

    def test_shrink_frames_area(self):
        f = torch.rand(101, 64, 96, 3)
        out = NS["shrink_frames_area"](f, 32, 32, chunk=40)
        self.assertEqual(tuple(out.shape), (101, 32, 32, 3)); self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(float(out.min()) >= 0 and float(out.max()) <= 1)
        ref = torch.nn.functional.interpolate(f.permute(0, 3, 1, 2), size=(32, 32), mode="area").permute(0, 2, 3, 1)
        self.assertTrue(torch.allclose(out, ref, atol=1e-6))  # chunking changes nothing


def _method_exec(ns, name):
    s = SRC.index(f"    def {name}("); e = SRC.index("\n    def ", s + 5)
    body = SRC[s:e].rstrip()
    if body.splitlines()[-1].strip().startswith("@"):  # the next method's decorator
        body = "\n".join(body.splitlines()[:-1])
    exec(textwrap.dedent(body), ns)
    return ns[name]


@unittest.skipIf(torch is None, "torch not installed")
class Orchestration(unittest.TestCase):
    T = 6  # video latent steps

    def make(self, cfg=4.0, denoise=1.0):
        ev = []
        calls = types.SimpleNamespace(encode=[], refine=[], patch=[], vae_encode=[], vae_decode=[], apply=[])
        eng = types.SimpleNamespace(pih3_mode=True, pih3_model="PIH3", pih3_base_file="base.safetensors", clip="clip", vae=None,
                                    audio_vae="avae", _last_dwd_frames=None, _pih3_ap_neg_cache={},
                                    pih3_audio_post=dict(DEFAULTS, cfg=cfg, denoise=denoise, negative_prompt=""))

        class Ref:
            @staticmethod
            def execute(**kw):
                calls.encode.append(kw)
                return ([["cond:" + kw["prompt"], {"minimax_refs": [{"kind": "image"}]}]], {})

        class Vae:
            @staticmethod
            def encode(x):
                calls.vae_encode.append(tuple(x.shape)); return torch.zeros(1, 4, TT, x.shape[1] // 16, x.shape[2] // 16)

            @staticmethod
            def decode(x):
                calls.vae_decode.append(tuple(x.shape)); return torch.rand(17 * (x.shape[2] - 1) // 4 + 1 if False else 21, 64, 96, 3)
        TT = self.T
        eng.vae = Vae
        base = types.SimpleNamespace(clone=lambda: "base_clone")
        eng.raw_model = base   # audio-post clones the model input (no disk load)

        class Cache:
            def patch(self, model, enabled, cache_contents, backend, precision, refresh_interval, verbose, allow_disk,
                      free_after_pass, vram_margin_gb):
                calls.patch.append(dict(model=model, cache_contents=cache_contents, precision=precision, free_after_pass=free_after_pass,
                                        vram_margin_gb=vram_margin_gb))
                ev.append("patch"); return ("cached_model",)

        class Sampler:
            def refine(self, model, pos, neg, latent, seed, steps, cfg_, sampler, scheduler, denoise_, x):
                calls.refine.append((model, pos, neg, latent, seed, steps, cfg_, sampler, scheduler, denoise_, x)); ev.append("refine")
                return ({"samples": FakeNested((latent["samples"].unbind()[0], torch.full((1, 8, 20, 5), 5.0)))},)
        nodes = types.SimpleNamespace(NODE_CLASS_MAPPINGS={"H3FrozenVideoCache": Cache, "H3AudioRefineSampler": Sampler})
        eng._unload_pass1_model = lambda m, label: ev.append("unload:" + label)
        eng._free_gpu = lambda: ev.append("free")
        eng._release_node_scoped_vram = lambda: ev.append("release")
        eng._finish_model = lambda m, sparse=True, **k: (ev.append("finish"), m)[1]
        eng._apply_sigma_shift = lambda m: m
        eng.motion_ram = types.SimpleNamespace(apply=lambda *a: calls.apply.append(a) or (
            [["ctx", {"minimax_keyframes": [{"latent": 1}, {"audio_latent": 2}]}]],))
        ns = dict(NS); ns["comfy"] = types.SimpleNamespace(nested_tensor=NS["comfy"].nested_tensor,
                                                           model_management=types.SimpleNamespace(
                                                               get_torch_device=lambda: "cpu", get_free_memory=lambda d: 2**30,
                                                               free_memory=lambda n, d, keep_loaded=None: ev.append(("free_memory", keep_loaded)),
                                                               soft_empty_cache=lambda force=False: None))
        ns.update(MiniMaxH3ReferenceToVideo=Ref, nodes=nodes, gc=__import__("gc"), _streams_from_latent=lambda lat, name: lat["samples"].unbind(),
                                 _safe_get_output=lambda out, i, name: out[i])
        for n in ("_audio_post_active", "_encode_audio_post", "_audio_post_small_video_latent", "_initialize_pih3_audio_post_model",
                  "_sample_pih3_audio_post", "_apply_audio_post", "_audio_first_context", "_reclaim_vram_all"):
            setattr(eng, n, types.MethodType(_method_exec(ns, n), eng))
        eng.calls, eng.ev = calls, ev
        return eng

    def sampled(self):
        v = torch.randn(1, 4, self.T, 46, 80)
        return {"samples": FakeNested((v, torch.ones(1, 8, 20, 5))), "keep": 1}, v

    # --- conditioning
    def test_reuse_pos_when_no_refs_and_cache_neg(self):
        eng = self.make()
        base_pos = [["cond:p", {"minimax_refs": [{"kind": "audio", "audio_latent": 1, "ref_audio_t": 2}, {"kind": "image"}]}]]
        pos, neg = eng._encode_audio_post("p", 100, {}, None, None, None, base_pos=base_pos)
        self.assertEqual(pos[0][1]["minimax_refs"], [{"kind": "audio", "audio_latent": 1, "ref_audio_t": 2}])
        self.assertEqual(len(eng.calls.encode), 1)  # only the negative
        kw = eng.calls.encode[0]
        self.assertEqual((kw["prompt"], kw["width"], kw["height"], kw["length"], kw["ref_images"]), ("", 384, 224, 100, {}))
        eng._encode_audio_post("p2", 100, {}, None, None, None, base_pos=base_pos)
        self.assertEqual(len(eng.calls.encode), 1)  # negative cached across clips
        eng._encode_audio_post("p2", 200, {}, None, None, None, base_pos=base_pos)
        self.assertEqual(len(eng.calls.encode), 2)  # different frame count -> new key

    def test_pictures_force_a_text_only_positive(self):
        eng = self.make()
        pos, neg = eng._encode_audio_post("line", 100, {"ref_image_0": "img"}, None, None, None, base_pos=[["cond:line", {}]])
        self.assertEqual([k["prompt"] for k in eng.calls.encode], ["line", ""])
        for k in eng.calls.encode:
            self.assertEqual((k["ref_images"], k["ref_videos"], k["width"], k["height"]), ({}, None, 384, 224))
        self.assertNotIn("minimax_refs", NS["strip_visual_refs_from_conditioning"](pos)[0][1])

    def test_audio_refs_keep_neg_uncached_and_cfg1_has_no_neg(self):
        eng = self.make()
        eng._encode_audio_post("p", 100, {}, None, None, {"ref_audio_1": "A"}, base_pos=[["c", {}]])
        eng._encode_audio_post("p", 100, {}, None, None, {"ref_audio_1": "A"}, base_pos=[["c", {}]])
        self.assertEqual(len(eng.calls.encode), 2); self.assertEqual(eng.calls.encode[0]["ref_audios"], {"ref_audio_1": "A"})
        e1 = self.make(cfg=1.0)
        _, neg = e1._encode_audio_post("p", 100, {}, None, None, None, base_pos=[["c", {}]])
        self.assertIsNone(neg); self.assertEqual(e1.calls.encode, [])

    # --- sampling
    def test_dwd_frames_shrunk_encoded_video_carried_audio_replaced(self):
        eng = self.make()
        sampled, video = self.sampled()
        frames = torch.rand(21, 736, 1280, 3)
        eng._last_dwd_frames = frames
        out = eng._apply_audio_post(sampled, [["p", {}]], [["n", {}]], 42, 0, None, 0, 22)
        self.assertEqual(eng.calls.vae_encode, [(21, 224, 384, 3)])
        self.assertEqual(eng.calls.vae_decode, [])
        self.assertIsNone(eng._last_dwd_frames)  # consumed and cleared
        v, a = out["samples"].unbind()
        self.assertIs(v, video)  # bit-exact, same tensor: DWD fingerprint unchanged
        self.assertTrue(bool((a == 5.0).all()))
        self.assertEqual(out["keep"], 1)
        self.assertTrue(bool((sampled["samples"].unbind()[1] == 1.0).all()))  # input latent untouched

    def test_fallback_decodes_when_no_dwd_frames(self):
        eng = self.make()
        sampled, video = self.sampled()
        eng._sample_pih3_audio_post([["p", {}]], None, sampled, 1, 0)
        self.assertEqual(len(eng.calls.vae_decode), 1)
        self.assertEqual(eng.calls.vae_encode[0][1:], (224, 384, 3))

    def test_kv_cache_and_refine_sampler_arguments(self):
        eng = self.make()
        sampled, _ = self.sampled()
        eng._last_dwd_frames = torch.rand(21, 64, 96, 3)
        pos, neg = [["p", {}]], [["n", {}]]
        a = eng._sample_pih3_audio_post(pos, neg, sampled, 7, 0)
        self.assertTrue(bool((a == 5.0).all()))
        c = eng.calls.patch[0]
        self.assertEqual((c["model"], c["cache_contents"], c["precision"], c["free_after_pass"], c["vram_margin_gb"]),
                         ("base_clone", "kv", "int4", True, 0.5))
        model, p, n, latent, seed, steps, cfg, sampler, sched, den, x = eng.calls.refine[0]
        self.assertEqual((model, p, n, seed, steps, cfg, sampler, sched, den, x), ("cached_model", pos, neg, 7, 12, 4.0, "euler", "simple", 1.0, 0.0))
        v, a_init = latent["samples"].unbind()
        self.assertEqual(tuple(v.shape), (1, 4, self.T, 14, 24))
        self.assertTrue(bool((a_init == 0).all()))  # denoise 1 -> audio starts empty

    def test_partial_denoise_starts_from_pass1_audio_and_cfg1_uses_pos_for_neg(self):
        eng = self.make(cfg=1.0, denoise=0.6)
        sampled, _ = self.sampled()
        eng._last_dwd_frames = torch.rand(21, 64, 96, 3)
        pos = [["p", {}]]
        eng._sample_pih3_audio_post(pos, None, sampled, 1, 0)
        _, p, n, latent, *_ = eng.calls.refine[0]
        self.assertIs(n, p)
        self.assertTrue(bool((latent["samples"].unbind()[1] == 1.0).all()))
        self.assertEqual(eng.calls.refine[0][9], 0.6)

    def test_clip_gt0_carries_audio_tail_only(self):
        eng = self.make()
        sampled, _ = self.sampled()
        prev = {"samples": FakeNested((torch.zeros(1, 4, 11, 46, 80), torch.full((1, 8, 20, 5), 3.0)))}
        eng._last_dwd_frames = torch.rand(21, 64, 96, 3)
        eng._sample_pih3_audio_post([["p", {}]], [["n", {}]], sampled, 1, 1, previous_draft=prev, audio_context_length=15, context_length=22)
        self.assertEqual(len(eng.calls.apply), 2)
        cond, latent, ctx, clen, alen = eng.calls.apply[0]
        v_ctx, a_ctx = ctx["samples"].unbind()
        self.assertEqual(tuple(v_ctx.shape), (1, 4, 11, 14, 24))  # dummy video at the SMALL target's spatial size
        self.assertIs(a_ctx, prev["samples"].unbind()[1]); self.assertEqual((clen, alen), ("22", 15))
        _, p, n, *_ = eng.calls.refine[0]
        self.assertEqual(p[0][1]["minimax_keyframes"], [{"audio_latent": 2}]); self.assertEqual(n[0][1]["minimax_keyframes"], [{"audio_latent": 2}])
        # clip 0: nothing carried
        e0 = self.make(); e0._last_dwd_frames = torch.rand(21, 64, 96, 3)
        e0._sample_pih3_audio_post([["p", {}]], None, sampled, 1, 0, previous_draft=prev)
        self.assertEqual(e0.calls.apply, [])

    def test_vram_offload_order(self):
        eng = self.make()
        sampled, _ = self.sampled()
        eng._last_dwd_frames = torch.rand(21, 64, 96, 3)
        eng._sample_pih3_audio_post([["p", {}]], None, sampled, 1, 0)
        ev = eng.ev
        i = ev.index("unload:pi-H3 (before audio-post)")
        self.assertEqual(ev[i + 1], "free")
        self.assertLess(i, ev.index("finish")); self.assertLess(ev.index("finish"), ev.index("patch"))
        self.assertLess(ev.index("patch"), ev.index("refine"))
        j = ev.index("unload:audio-post")
        self.assertLess(ev.index("refine"), j); self.assertEqual(ev[j + 1:], ["release", "free"])

    def test_full_vram_reclaim_before_the_audio_model_loads(self):
        eng = self.make()
        sampled, _ = self.sampled()
        eng._last_dwd_frames = torch.rand(21, 64, 96, 3)
        eng._sample_pih3_audio_post([["p", {}]], None, sampled, 1, 0)
        ev = eng.ev
        i = ev.index(("free_memory", []))  # keep_loaded=[]: nothing is spared
        self.assertGreater(i, ev.index("unload:pi-H3 (before audio-post)"))
        self.assertEqual(ev[i + 1], "release")
        self.assertLess(i, ev.index("finish")); self.assertLess(i, ev.index("patch"))

    def test_cleanup_runs_when_sampling_fails(self):
        eng = self.make()
        sampled, _ = self.sampled()
        eng._last_dwd_frames = torch.rand(21, 64, 96, 3)
        NS_nodes = eng._sample_pih3_audio_post.__func__.__globals__["nodes"]
        orig = NS_nodes.NODE_CLASS_MAPPINGS["H3AudioRefineSampler"]
        NS_nodes.NODE_CLASS_MAPPINGS["H3AudioRefineSampler"] = lambda: types.SimpleNamespace(refine=lambda *a: 1 / 0)
        with self.assertRaises(ZeroDivisionError):
            eng._sample_pih3_audio_post([["p", {}]], None, sampled, 1, 0)
        NS_nodes.NODE_CLASS_MAPPINGS["H3AudioRefineSampler"] = orig
        self.assertIn("unload:audio-post", eng.ev); self.assertEqual(eng.ev[-1], "free"); self.assertIsNone(eng._last_dwd_frames)

    def test_missing_nodes_raise_a_clear_error(self):
        eng = self.make()
        g = eng._sample_pih3_audio_post.__func__.__globals__
        g["nodes"].NODE_CLASS_MAPPINGS.pop("H3AudioRefineSampler")
        sampled, _ = self.sampled()
        with self.assertRaisesRegex(RuntimeError, "ComfyUI-H3-AudioRefine"):
            eng._sample_pih3_audio_post([["p", {}]], None, sampled, 1, 0)

    # --- wiring in render_clip / preencode_clip / collect
    def test_wiring(self):
        rc = SRC[SRC.index("    def render_clip("):]
        collect = rc.index("self._collect_dwd_pixels(sampled_p1, clip_index)\n                if x0_prev is not None:")
        self.assertLess(collect, rc.index("sampled_p1 = self._apply_audio_post("))
        self.assertLess(rc.index("sampled_p1 = self._apply_audio_post("), rc.index("self.last_draft = None if cached else sampled_p1\n            return sampled_p1"))
        self.assertLess(rc.index("pos_ap, neg_ap = self._encode_audio_post("), rc.index("del out_p1, out_p2"))
        self.assertIn('preencoded.get("pos_ap")', rc)
        pre = SRC[SRC.index("    def preencode_clip("):SRC.index("    def render_clip(")]
        self.assertIn("pos_ap=_move_nested_to_cpu(pos_ap), neg_ap=_move_nested_to_cpu(neg_ap)", pre)
        cd = SRC[SRC.index("    def _collect_dwd_pixels("):SRC.index("    def _pih3_clean_context(")]
        self.assertIn('self._last_dwd_frames = pixels if ok and getattr(self, "pih3_audio_post", None) else None', cd)
        af = SRC[SRC.index("    def _sample_pih3_audio_first("):SRC.index("    # Audio-post (pih3")]
        self.assertIn("del sampled, pos_af, neg_af", af)
        self.assertIn('self._unload_pass1_model(self.pih3_af_model, "audio-first")\n                self._free_gpu()', rc)


class RecipeDropdown(unittest.TestCase):
    """pih3_recipe: the Master node's built-in recipe dropdown (a wired pih3_adapter_json socket overrides it)."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("pih3_recipes", ROOT / "pih3_recipes.py")
        cls.mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.mod)
        cls.AP = "1.5 DWD 4-step · Audio-Post 384p CFG4 + balanced look (recommended)"

    def test_resolution(self):
        r = self.mod.resolve_pih3_adapter_json
        self.assertEqual(r("", self.AP), self.mod.PIH3_RECIPES[self.AP])
        self.assertEqual(r(None, self.AP), self.mod.PIH3_RECIPES[self.AP])
        self.assertEqual(r("   \n", self.AP), self.mod.PIH3_RECIPES[self.AP])
        self.assertEqual(r("", "stock (adapter as shipped)"), "")
        self.assertEqual(r("", ""), ""); self.assertEqual(r("", None), ""); self.assertEqual(r(None, "no such recipe"), "")

    def test_socket_overrides_the_dropdown(self):
        wired = '{"keep_base_audio_out": true}'
        self.assertEqual(self.mod.resolve_pih3_adapter_json(wired, self.AP), wired)
        self.assertNotIn("audio_post", P(self.mod.resolve_pih3_adapter_json(wired, self.AP)))

    def test_every_dropdown_entry_resolves_to_parseable_json(self):
        for name in self.mod.PIH3_RECIPES:
            with self.subTest(recipe=name):
                P(self.mod.resolve_pih3_adapter_json("", name))
        self.assertEqual(P(self.mod.resolve_pih3_adapter_json("", self.AP))["audio_post"], DEFAULTS)

    def test_widget_sits_right_after_pih3_version_before_the_sockets(self):
        mn = (ROOT / "master_node.py").read_text()
        keys = re.findall(r'^                "([a-z0-9_]+)": \(', mn, re.M)
        i = keys.index("pih3_version")
        # render_backend / tela_attn (tela backend) were appended after ref_codec_prune, still before the sockets.
        self.assertEqual(keys[i + 1:i + 10], ["pih3_recipe", "ref_image_size", "ref_codec_prune", "render_backend", "tela_attn", "tela_spectral_trace", "time_gate_json", "pih3_adapter_json", "clips_in"])
        self.assertIn('"default": "stock (adapter as shipped)"', mn[mn.index('"pih3_recipe": ('):][:200])
        self.assertIn("from .pih3_recipes import PIH3_RECIPES, PIH3_RECIPE_ALIASES, resolve_pih3_adapter_json", mn)
        self.assertIn('resolve_pih3_adapter_json(_adapter_socket, kwargs.get("pih3_recipe"))', mn)
        self.assertIn("pih3_adapter_json=effective_pih3_adapter_json,", mn)
        self.assertNotIn('pih3_adapter_json=kwargs.get("pih3_adapter_json")', mn)
        fix = json.loads((ROOT / "tests/fixtures/master_object_info_inputs.json").read_text())
        self.assertEqual(fix["pih3_recipe"]["options"], list(self.mod.PIH3_RECIPES))

    def test_metadata_resolves_recipe_or_socket(self):
        src = (ROOT / "metadata_nodes.py").read_text()
        ns = {"json": json, "Any": object}
        for fn in ("_audio_first_note", "_audio_post_note"):
            s = src.index(f"def {fn}"); e = src.index("\ndef ", s + 5); exec(src[s:e], ns)
        r = self.mod.resolve_pih3_adapter_json
        inputs = {"pih3_recipe": self.AP}  # the dropdown, no socket
        note = ns["_audio_post_note"](r(inputs.get("pih3_adapter_json"), inputs.get("pih3_recipe")))
        self.assertIn("Audio-post", note); self.assertIn("384x224", note)
        self.assertEqual(ns["_audio_first_note"](r(None, self.AP)), "")
        first = "1.5 DWD 4-step · Audio-First CFG4 + balanced look (recommended)"
        self.assertIn("Audio-first", ns["_audio_first_note"](r("", first)))
        wired = {"pih3_adapter_json": '{"audio_first": true}', "pih3_recipe": self.AP}  # the socket wins
        j = r(wired["pih3_adapter_json"], wired["pih3_recipe"])
        self.assertIn("Audio-first", ns["_audio_first_note"](j)); self.assertEqual(ns["_audio_post_note"](j), "")
        self.assertEqual(ns["_audio_post_note"](r(None, "stock (adapter as shipped)")), "")
        self.assertIn("resolve_pih3_adapter_json(inputs.get(\"pih3_adapter_json\"), inputs.get(\"pih3_recipe\"))", src)
        self.assertIn("from .pih3_recipes import resolve_pih3_adapter_json", src)


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(torch is None, "torch not installed")
class AudioPostKvBackend(unittest.TestCase):
    GB = 1024**3
    choose = staticmethod(lambda *a, **k: NS["_choose_audio_post_kv_backend"](*a, **k))

    @staticmethod
    def lat(h, w, t=111):
        return torch.zeros(1, 24, t, h, w)

    @staticmethod
    def cond(rows=1926):
        return [[torch.zeros(1, rows, 1), {}]]

    def test_parse_cache_backend(self):
        for b in ("auto", "vram", "ram"):
            self.assertEqual(ap({"cache_backend": b})["audio_post"]["cache_backend"], b)
        self.assertEqual(ap(True)["audio_post"]["cache_backend"], "auto")
        with self.assertRaisesRegex(ValueError, "cache_backend"):
            ap({"cache_backend": "disk"})

    def test_bytes_per_row(self):
        f = NS["_audio_post_kv_bytes_per_row"]
        self.assertAlmostEqual(f("int4"), 369600, delta=1)
        self.assertEqual(f("bf16"), 50 * 2 * 7168 * 2)
        self.assertAlmostEqual(f("fp8"), 50 * 2 * 7172, delta=1)

    def test_384x224_two_slots_32gb_auto_48gb_vram(self):
        # ~11.6k + ~10.2k rows -> ~8 GB; 32 - 20 - 6 = 6 GB headroom-adjusted budget does not fit, 48 GB does
        self.assertEqual(self.choose("auto", self.lat(14, 24), self.cond(1926), self.cond(800), "int4", 32 * self.GB), "auto")
        self.assertEqual(self.choose("auto", self.lat(14, 24), self.cond(1926), self.cond(800), "int4", 48 * self.GB), "vram")
        est = NS["_audio_post_kv_estimate_bytes"](self.lat(14, 24), self.cond(1926), self.cond(800), "int4") / self.GB
        self.assertTrue(7.0 < est < 9.0, est)

    def test_320x192_two_slots_32gb_auto_selects_vram(self):
        # ~5.0-5.5 GB for both int4 slots: fits 32 - 20 - 6 GiB headroom, so auto -> vram
        self.assertEqual(self.choose("auto", self.lat(12, 20), self.cond(1926), self.cond(800), "int4", 32 * self.GB), "vram")
        est = NS["_audio_post_kv_estimate_bytes"](self.lat(12, 20), self.cond(1926), self.cond(800), "int4") / self.GB
        self.assertTrue(4.5 < est < 6.0, est)

    def test_24gb_gpu_stays_auto(self):
        self.assertEqual(self.choose("auto", self.lat(14, 24), self.cond(), self.cond(), "int4", 24 * self.GB), "auto")

    def test_608x352_two_slots_32gb_auto(self):
        self.assertEqual(self.choose("auto", self.lat(22, 38), self.cond(), self.cond(), "int4", 32 * self.GB), "auto")

    def test_single_slot_counts_once(self):
        # 608x352 one slot ~8.9 GB: no room on 32 GB with 6 GB headroom, fits 48 GB
        self.assertEqual(self.choose("auto", self.lat(22, 38), self.cond(), None, "int4", 32 * self.GB), "auto")
        self.assertEqual(self.choose("auto", self.lat(22, 38), self.cond(), None, "int4", 48 * self.GB), "vram")

    def test_explicit_override(self):
        for req in ("ram", "vram"):
            self.assertEqual(self.choose(req, self.lat(22, 38), self.cond(), self.cond(), "bf16", 0), req)

    def test_text_rows_fallback(self):
        self.assertEqual(NS["_audio_post_cond_text_rows"](None), NS["_AP_KV_TEXT_ROWS_FALLBACK"])
