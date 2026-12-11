"""pi-H3 `context_source` (x0_prev): adapter-json parsing, the x0 registry, the tail splice, the fallback and the probe recipes.
CPU only; helpers are exec'd from the engine / motion_context_disk source (no ComfyUI needed)."""
import ast
import collections
import hashlib
import json
import logging
import re
import threading
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = (ROOT / "pdd_pure_engine.py").read_text(encoding="utf-8")
DISK_SRC = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")

CHAIN = "1.5 DWD 4-step clean audio + chainable (opt_v1_chain)"


def _exec(src, funcs=(), consts=(), ns=None):
    tree = ast.parse(src)
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in funcs)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in consts for t in n.targets))]
    ns = ns if ns is not None else {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), "src", "exec"), ns)
    return ns


def _engine():
    ns = {"torch": torch, "re": re, "json": json, "_LOG": logging.getLogger("t")}
    return _exec(ENGINE_SRC, funcs=("parse_pih3_adapter_opts", "_parse_block_set", "_parse_chroma", "parse_chain_overlap_stab",
                                    "_pih3_context_steps", "splice_video_tail", "capture_x0_at_step_callback"),
                 consts=("PIH3_CONTEXT_SOURCES",), ns=ns)


NS = _engine()


def _recipes():
    tree = ast.parse((ROOT / "pih3_recipes.py").read_text(encoding="utf-8"))
    assign = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PIH3_RECIPES")
    return ast.literal_eval(assign.value)


class Parser(unittest.TestCase):
    def test_default_is_unset(self):
        self.assertNotIn("context_source", NS["parse_pih3_adapter_opts"]('{"keep_base_audio_out": true}'))
        self.assertNotIn("context_source", NS["parse_pih3_adapter_opts"](""))

    def test_accepts_both_values(self):
        for v in ("dwd_pixels", "x0_prev"):
            self.assertEqual(NS["parse_pih3_adapter_opts"](json.dumps({"context_source": v}))["context_source"], v)

    def test_rejects_other_values(self):
        for bad in ("x0", "pixels", "", None, True, 1):
            with self.assertRaises(ValueError, msg=repr(bad)):
                NS["parse_pih3_adapter_opts"](json.dumps({"context_source": bad}))

    def test_engine_pops_it_into_a_bool_before_the_adapter_key(self):
        pop_line = next(l for l in ENGINE_SRC.splitlines() if 'pop("context_source"' in l)
        self.assertIn('== "x0_prev"', pop_line)
        self.assertIn("self.pih3_x0_context", pop_line)
        self.assertLess(ENGINE_SRC.index(pop_line), ENGINE_SRC.index("self.pih3_adapter_key = json.dumps"))
        opts = {"context_source": "dwd_pixels"}
        self.assertFalse(opts.pop("context_source", "dwd_pixels") == "x0_prev")
        self.assertFalse({}.pop("context_source", "dwd_pixels") == "x0_prev")


class Splice(unittest.TestCase):
    def test_replaces_exactly_the_last_k_steps(self):
        g = torch.Generator().manual_seed(0)
        video = torch.randn(1, 4, 20, 3, 3, generator=g)
        x0 = torch.randn(1, 4, 12, 3, 3, generator=g)
        before = video.clone()
        out = NS["splice_video_tail"](video, x0, 7)
        self.assertTrue(torch.equal(video, before), "input untouched")
        self.assertTrue(torch.equal(out[:, :, :13], before[:, :, :13]))
        self.assertTrue(torch.equal(out[:, :, 13:], x0[:, :, -7:]))
        self.assertEqual(tuple(out.shape), tuple(video.shape))

    def test_context_steps_for_22_frames_is_7(self):
        self.assertEqual(NS["_pih3_context_steps"](22), (7, 22))

    def test_audio_is_not_touched_by_the_splice(self):
        video = torch.randn(1, 4, 12, 2, 2)
        audio = torch.randn(1, 8, 2, 30)
        a_before = audio.clone()
        NS["splice_video_tail"](video, torch.randn(1, 4, 12, 2, 2), 7)
        self.assertTrue(torch.equal(audio, a_before))

    def test_none_on_mismatch(self):
        video = torch.randn(1, 4, 20, 3, 3)
        S = NS["splice_video_tail"]
        self.assertIsNone(S(video, torch.randn(1, 5, 12, 3, 3), 7), "channels")
        self.assertIsNone(S(video, torch.randn(1, 4, 12, 4, 3), 7), "height")
        self.assertIsNone(S(video, torch.randn(1, 4, 6, 3, 3), 7), "tail shorter than steps")
        self.assertIsNone(S(video, torch.randn(1, 4, 12, 3, 3), 0))


class Registry(unittest.TestCase):
    def setUp(self):
        ns = {"torch": torch, "collections": collections, "hashlib": hashlib, "threading": threading, "log": logging.getLogger("t"),
              "_DWD_FRAMES": collections.OrderedDict(), "_DWD_LOCK": threading.Lock()}
        _exec(DISK_SRC, funcs=("dwd_latent_key", "register_x0_context", "_x0_context_tail", "clear_dwd_frames"),
              consts=("_DWD_MAX_ENTRIES", "_X0_CONTEXT", "_X0_CONTEXT_TAIL_STEPS"), ns=ns)
        self.n = ns

    def clip(self, t, seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randn(1, 4, t, 2, 2, generator=g), torch.randn(1, 4, t, 2, 2, generator=g)

    def test_register_and_tail_keep_last_12_steps(self):
        video, x0 = self.clip(20, 1)
        self.assertTrue(self.n["register_x0_context"](video, x0))
        tail = self.n["_x0_context_tail"](video)
        self.assertEqual(tuple(tail.shape), (1, 4, 12, 2, 2))
        self.assertTrue(torch.equal(tail, x0[:, :, -12:]))
        self.assertIsNot(tail, x0)
        short_v, short_x = self.clip(8, 2)
        self.n["register_x0_context"](short_v, short_x)
        self.assertEqual(int(self.n["_x0_context_tail"](short_v).shape[2]), 8)

    def test_unknown_video_has_no_tail_and_4d_x0_is_accepted(self):
        video, x0 = self.clip(10, 3)
        self.assertIsNone(self.n["_x0_context_tail"](video))
        self.assertTrue(self.n["register_x0_context"](video, x0[0]))
        self.assertIsNotNone(self.n["_x0_context_tail"](video))

    def test_shape_mismatch_is_not_kept(self):
        video, _ = self.clip(10, 4)
        self.assertFalse(self.n["register_x0_context"](video, torch.randn(1, 4, 9, 2, 2)))
        self.assertIsNone(self.n["_x0_context_tail"](video))

    def test_bounded_and_cleared(self):
        cap = self.n["_DWD_MAX_ENTRIES"]
        clips = [self.clip(10, s) for s in range(cap + 3)]
        for v, x in clips:
            self.n["register_x0_context"](v, x)
        self.assertEqual(len(self.n["_X0_CONTEXT"]), cap)
        self.assertIsNone(self.n["_x0_context_tail"](clips[0][0]))
        self.assertIsNotNone(self.n["_x0_context_tail"](clips[-1][0]))
        self.n["clear_dwd_frames"]()
        self.assertIsNone(self.n["_x0_context_tail"](clips[-1][0]))

    def test_key_survives_an_audio_only_change(self):
        video, x0 = self.clip(10, 5)
        self.n["register_x0_context"](video, x0)
        self.assertIsNotNone(self.n["_x0_context_tail"](video.clone()), "same video tensor values = same key, whatever happens to the audio")


class FallbackAndWiring(unittest.TestCase):
    def test_fallback_when_nothing_registered(self):
        # the engine method returns None (so render_clip uses _pih3_clean_context) when no x0 tail is registered or the splice fails
        body = ENGINE_SRC[ENGINE_SRC.index("def _pih3_x0_context_latent"):ENGINE_SRC.index("def _pih3_clean_context_for_size")]
        self.assertEqual(len(re.findall(r"return None", body)), 2)
        self.assertIn("falling back", body)
        call = ENGINE_SRC[ENGINE_SRC.index("x0_ctx = self._pih3_x0_context_latent"):]
        call = call[:call.index("motion_ram.apply")]
        self.assertIn("else \\\n                    self._pih3_clean_context(previous_draft", call)
        self.assertIn('getattr(self, "pih3_x0_context", False)', call)

    def test_capture_callback_keeps_only_the_requested_step_and_defers(self):
        store, seen = {}, []
        cb = NS["capture_x0_at_step_callback"](lambda *a: seen.append(a[0]), store, 2)
        for step in range(4):
            cb(step, torch.full((1,), float(step)), None, 4)
        self.assertEqual(float(store["x0"]), 2.0)
        self.assertEqual(seen, [0, 1, 2, 3])
        cb2 = NS["capture_x0_at_step_callback"](None, {}, 9)
        self.assertIsNone(cb2(0, torch.zeros(1), None, 4))

    def test_x0_prev_is_popped_before_any_draft_or_cache(self):
        pop = ENGINE_SRC.index('sampled_p1.pop("_x0_prev"')
        self.assertLess(pop, ENGINE_SRC.index("self._collect_dwd_pixels(sampled_p1, clip_index)"))
        self.assertLess(pop, ENGINE_SRC.index("self.last_draft = None if cached else sampled_p1"))

    def test_capture_step_is_second_to_last_model_call(self):
        self.assertIn("x0_capture_step = len(sigmas_p1) - 3", ENGINE_SRC)


class ProductionRecipes(unittest.TestCase):
    def test_no_probe_recipes_in_the_dropdown(self):
        self.assertFalse([n for n in _recipes() if "probe_" in n or n.startswith("PROBE")])

    def test_chain_recipe_parses_with_x0_context(self):
        o = NS["parse_pih3_adapter_opts"](_recipes()[CHAIN])
        self.assertEqual(o["context_source"], "x0_prev")
        self.assertIs(o["split_b46_lora"], True)


if __name__ == "__main__":
    unittest.main()
