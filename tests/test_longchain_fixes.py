"""Long-chain degradation fixes that need neither torch nor ComfyUI: LTX_lora_loader schema, tela feedback stabilizer + capability gating
+ spark warm-up, recipes / chain_overlap_stab parsing, the runaway prompt-length guard and the double-feedback suppression.
(The torch parts - smooth_ycbcr mode, anchors, shadow-crush guard, chroma-only softening - are in test_ultraframe.py.)"""
import ast
import json
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tela_engine as te  # noqa: E402
import prompt_rewriter as pr  # noqa: E402

try:
    import numpy as np
    from PIL import Image
except Exception:  # pragma: no cover
    np = Image = None

ENGINE_SRC = (ROOT / "pdd_pure_engine.py").read_text(encoding="utf-8")
MASTER_SRC = (ROOT / "master_node.py").read_text(encoding="utf-8")


def _recipes():
    tree = ast.parse((ROOT / "pih3_recipes.py").read_text(encoding="utf-8"))
    assign = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PIH3_RECIPES")
    return ast.literal_eval(assign.value)


def _engine_fn(*names, consts=()):
    tree = ast.parse(ENGINE_SRC)
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in consts for t in n.targets))]
    ns = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), "pdd_pure_engine.py", "exec"), ns)
    return ns


class LtxLoraLoaderSchema(unittest.TestCase):
    @staticmethod
    def graph(stack):
        return {"9": {"class_type": "MiniMaxH3MasterExtender", "inputs": {"model": ["1", 0]}},
                "1": {"class_type": "LTX_lora_loader", "inputs": {"model": ["0", 0], "stack_data": json.dumps(stack)}},
                "0": {"class_type": "UNETLoader", "inputs": {}}}

    def active(self, stack):
        return te.has_upstream_active_loras(self.graph(stack), "9")[0]

    def test_real_loader_schema_on_str(self):
        self.assertFalse(self.active([{"on": False, "lora": "a.safetensors", "str": 1.5}]), "switched off in the loader")
        self.assertFalse(self.active([{"on": True, "lora": "a.safetensors", "str": 0}]), "zero strength")
        self.assertFalse(self.active([{"on": True, "lora": "a.safetensors", "str": 0.0}]))
        on, why = te.has_upstream_active_loras(self.graph([{"on": True, "lora": "a.safetensors", "str": 1.5}]), "9")
        self.assertTrue(on)
        self.assertIn("a.safetensors", why)

    def test_legacy_schema_still_honoured(self):
        self.assertFalse(self.active([{"enabled": False, "lora": "a.safetensors"}]))
        self.assertFalse(self.active([{"lora": "a", "strength": 0}]))
        self.assertTrue(self.active([{"lora": "a.safetensors", "strength": 0.8}]))
        self.assertTrue(self.active([{"lora": "a.safetensors"}]), "no flags at all: on at 1.0")

    def test_new_keys_win_and_mixed_stacks(self):
        self.assertFalse(self.active([{"on": False, "enabled": True, "lora": "a"}]))
        self.assertFalse(self.active([{"on": True, "str": 0, "strength": 1.0, "lora": "a"}]))
        self.assertTrue(self.active([{"on": False, "lora": "a", "str": 1}, {"on": True, "lora": "b", "str": 0.3}]))
        self.assertFalse(self.active([{"on": True, "lora": "none", "str": 1}]))
        self.assertTrue(self.active([{"on": True, "lora": "a", "str": "oops"}]), "an unreadable strength counts as 1.0")


class ResolveUpstreamLorasSchema(unittest.TestCase):
    """resolve_upstream_loras (what is FORWARDED to tela) honours the LTX_lora_loader on / str schema too."""
    graph = staticmethod(LtxLoraLoaderSchema.graph)

    def test_disabled_and_zero_rows_are_not_forwarded(self):
        stack = [{"lora": "x.safetensors", "on": False, "str": 1.0}, {"lora": "z.safetensors", "on": True, "str": 0},
                 {"lora": "y.safetensors", "on": True, "str": 0.6}]
        self.assertEqual(te.resolve_upstream_loras(self.graph(stack), "9"), [("y.safetensors", 0.6)])
        self.assertEqual(te.resolve_upstream_loras(self.graph([{"lora": "x.safetensors", "on": False, "str": 1.0}]), "9"), [])

    def test_legacy_schema_and_mixed(self):
        self.assertEqual(te.resolve_upstream_loras(self.graph([{"lora": "a.safetensors", "enabled": False}, {"lora": "b.safetensors", "strength": 0.4}]), "9"),
                         [("b.safetensors", 0.4)])
        self.assertEqual(te.resolve_upstream_loras(self.graph([{"lora": "a.safetensors"}]), "9"), [("a.safetensors", 1.0)])
        self.assertEqual(te.resolve_upstream_loras(self.graph([{"on": False, "enabled": True, "lora": "a.safetensors"}]), "9"), [])

    def test_has_upstream_delegates(self):
        self.assertEqual(te.has_upstream_active_loras(self.graph([{"lora": "y.safetensors", "on": True, "str": 0.6}]), "9"), (True, "y.safetensors"))
        self.assertEqual(te.has_upstream_active_loras(self.graph([{"lora": "y.safetensors", "on": False, "str": 0.6}]), "9"), (False, ""))

    def test_signature_has_both_fold_and_loras(self):
        self.assertEqual(te.backend_signature(True, "fp4", upstream_loras=()), ["tela", "fp4"])
        sig = te.backend_signature(True, "fp4", f1_audio=True, dwd_rgb_fold=(0.96, 0.0, 0.96), upstream_loras=[("y.safetensors", 0.6)])
        self.assertEqual(sig, ["tela", "fp4", "f1", "fold:0.96,0.0,0.96", "loras:y.safetensors:0.6"])
        full = te.backend_signature(True, "fp4", f1_audio=True, dwd_rgb_fold=(0.96, 0.0, 0.96), upstream_loras=[("y.safetensors", 0.6)],
                                    spectral_trace="balanced (1.4x)")
        self.assertEqual(full, sig + ["spectral:balanced (1.4x)"])
        self.assertEqual(te.backend_signature(True, "fp4", spectral_trace="off"), ["tela", "fp4"], "spectral off keeps every old fingerprint")

    def test_spectral_flags_never_reach_the_serve_startup_line(self):
        flags = te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=4) + te.spectral_flags("balanced (1.4x)", te.PIH3_ACCEL_MODE, pih3_steps=4)
        self.assertIn("--spectral-trace", flags)
        cmd = te.build_serve_cmd("tela", 9, "c.safetensors", flags)
        self.assertFalse([c for c in cmd if c.startswith("--spectral")])
        self.assertIn("spectral-trace=fixed", te.flags_to_serve_options(flags))


class TelaFlags(unittest.TestCase):
    def test_spark_warmup(self):
        f = lambda *a: te.spark_flags(*a)
        self.assertEqual(f(True, "spark-attn", 0.9), ["--spark", "on", "--spark-topk", "0.1", "--spark-warmup", "0"])
        self.assertEqual(f(True, "spark-attn", 0.9, -1.0)[-1], "0")
        self.assertEqual(f(True, "spark-attn", 0.9, 0.0)[-1], "0")
        self.assertEqual(f(True, "spark-attn", 0.9, 0.25)[-2:], ["--spark-warmup", "0.25"])
        self.assertEqual(f(True, "spark-attn", 0.9, 3.0)[-1], "1.0", "capped at 1")
        self.assertEqual(f(True, "sla", 0.9, 0.25), ["--spark", "off"])
        self.assertEqual(f(False, "spark-attn", 0.9, 0.25), ["--spark", "off"])

    def test_mode_flags_defaults_are_unchanged(self):
        base = te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=4, f1_audio=True)
        self.assertEqual(base, te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=4, f1_audio=True, video_mlp=False, dwd_rgb_fold=None))
        self.assertNotIn("--pih3-video-mlp", base)
        self.assertNotIn("--dwd-rgb-fold", base)

    def test_mode_flags_new_options(self):
        flags = te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=4, f1_audio=True, video_mlp=True, dwd_rgb_fold=(0.96, 0.0, 0.96))
        self.assertEqual(flags[-4:], ["--pih3-video-mlp", "on", "--dwd-rgb-fold", "0.96,0.0,0.96"])
        turbo = te.mode_flags(te.TURBO_ACCEL_MODE, turbo_lora="a.safetensors", video_mlp=True, dwd_rgb_fold=(0.96, 0.0, 0.96))
        self.assertNotIn("--pih3-video-mlp", turbo)
        self.assertNotIn("--dwd-rgb-fold", turbo)

    def test_video_mlp_enabled(self):
        P = te.PIH3_ACCEL_MODE
        self.assertTrue(te.video_mlp_enabled(P, 4, {"video_token_mlp": {"blocks": "40-49"}}, env={}))
        self.assertFalse(te.video_mlp_enabled(P, 4, {"audio_token_mlp": {}}, env={}))
        self.assertTrue(te.video_mlp_enabled(P, 4, None, env={}), "no recipe known: 4 steps")
        self.assertFalse(te.video_mlp_enabled(P, 2, None, env={}))
        self.assertFalse(te.video_mlp_enabled(te.TURBO_ACCEL_MODE, 4, {"video_token_mlp": {}}, env={"TELA_VIDEO_MLP": "on"}))
        self.assertFalse(te.video_mlp_enabled(P, 4, {"video_token_mlp": {}}, env={"TELA_VIDEO_MLP": "off"}))
        self.assertTrue(te.video_mlp_enabled(P, 2, {}, env={"TELA_VIDEO_MLP": "on"}))

    def test_extract_dwd_rgb_fold(self):
        self.assertEqual(te.extract_dwd_rgb_fold({"dwd_rgb_fold": {"contrast": 0.96, "lift": 0.0, "sat": 0.96}}), (0.96, 0.0, 0.96))
        self.assertEqual(te.extract_dwd_rgb_fold({"dwd_rgb_fold": {"contrast": 1.0, "lift": 0.0, "sat": 1.0}}), None)
        self.assertEqual(te.extract_dwd_rgb_fold({"dwd_rgb_fold": {"lift": 0.05}}), (1.0, 0.05, 1.0))
        for none in (None, {}, {"dwd_rgb_fold": None}, "x"):
            self.assertIsNone(te.extract_dwd_rgb_fold(none))

    def test_backend_signature_fold(self):
        self.assertIsNone(te.backend_signature(False, "fp4", dwd_rgb_fold=(0.96, 0.0, 0.96)))
        self.assertEqual(te.backend_signature(True, "fp4"), ["tela", "fp4"])
        self.assertEqual(te.backend_signature(True, "fp4", f1_audio=True), ["tela", "fp4", "f1"])
        self.assertEqual(te.backend_signature(True, "fp4", f1_audio=True, dwd_rgb_fold=None), ["tela", "fp4", "f1"])
        self.assertEqual(te.backend_signature(True, "fp4", f1_audio=True, dwd_rgb_fold=(0.96, 0.0, 0.96)), ["tela", "fp4", "f1", "fold:0.96,0.0,0.96"])
        self.assertEqual(te.backend_signature(True, "fp8", dwd_rgb_fold=(0.9, 0.1, 1.0)), ["tela", "fp8", "fold:0.9,0.1,1.0"])

    def test_chain_stab_switch(self):
        self.assertTrue(te.tela_chain_stab_enabled(te.PIH3_ACCEL_MODE, env={}))
        self.assertFalse(te.tela_chain_stab_enabled(te.TURBO_ACCEL_MODE, env={}))
        self.assertFalse(te.tela_chain_stab_enabled(te.PIH3_ACCEL_MODE, env={"TELA_CHAIN_STAB": "off"}))
        self.assertTrue(te.tela_chain_stab_enabled(te.TURBO_ACCEL_MODE, env={"TELA_CHAIN_STAB": "on"}))

    def test_filter_unsupported_flags(self):
        flags = te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=4, f1_audio=True, video_mlp=True, dwd_rgb_fold=(0.96, 0.0, 0.96)) + ["--spark", "off"]
        old = te.filter_unsupported_flags(flags, {}, env={})
        self.assertNotIn("--pih3-video-mlp", old)
        self.assertNotIn("--dwd-rgb-fold", old)
        self.assertNotIn("0.96,0.0,0.96", old, "the value goes with the flag")
        self.assertEqual(old, te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=4, f1_audio=True) + ["--spark", "off"], "everything else stays")
        self.assertEqual(te.filter_unsupported_flags(flags, None, env={}), old)
        only_mlp = te.filter_unsupported_flags(flags, {"pih3_video_mlp": True}, env={})
        self.assertIn("--pih3-video-mlp", only_mlp)
        self.assertNotIn("--dwd-rgb-fold", only_mlp)
        both = te.filter_unsupported_flags(flags, {"pih3_video_mlp": True, "dwd_rgb_fold": True}, env={})
        self.assertEqual(both, flags)
        self.assertNotIn("--pih3-video-mlp", te.filter_unsupported_flags(flags, {"pih3_video_mlp": "yes"}, env={}), "only a real True counts")
        forced = te.filter_unsupported_flags(flags, {}, env={"TELA_VIDEO_MLP": "on"})
        self.assertIn("--pih3-video-mlp", forced)
        self.assertNotIn("--dwd-rgb-fold", forced)
        self.assertEqual(te.filter_unsupported_flags(["--pih3-video-mlp"], {}, env={}), [], "a valueless trailing flag")

    def test_serve_startup_line_never_carries_gated_flags(self):
        flags = te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=4, video_mlp=True, dwd_rgb_fold=(0.96, 0.0, 0.96))
        source = (ROOT / "tela_engine.py").read_text(encoding="utf-8")
        self.assertIn("startup_flags = _strip_flags(filter_unsupported_flags(flags, {}), _SERVE_STARTUP_DROPPED_FLAGS)", source)
        self.assertIn("build_serve_cmd(tela_bin, port, checkpoint, startup_flags, text_encoder)", source)
        self.assertIn("_loggable_flags(startup_flags))", source)
        opts = te.flags_to_serve_options(te.filter_unsupported_flags(flags, {"pih3_video_mlp": True, "dwd_rgb_fold": True}))
        self.assertIn("pih3-video-mlp=on", opts)
        self.assertIn("dwd-rgb-fold=0.96,0.0,0.96", opts)

    def test_verify_patched_reads_capabilities(self):
        class Client:
            def __init__(self, status, body):
                self.status, self.body = status, body

            def get(self, path, timeout=5.0):
                return self.status, self.body

        m = te.TelaServeManager()
        self.assertEqual(m.capabilities, {})
        m._verify_patched(Client(200, {"busy": False, "capabilities": {"pih3_video_mlp": True, "dwd_rgb_fold": False}}))
        self.assertEqual(m.capabilities, {"pih3_video_mlp": True, "dwd_rgb_fold": False})
        m._verify_patched(Client(200, {"busy": False}))                               # an older tela build: no key
        self.assertEqual(m.capabilities, {})
        m._verify_patched(Client(200, {"capabilities": ["not", "a", "dict"]}))
        self.assertEqual(m.capabilities, {})
        with self.assertRaises(te.ServeUnavailable):
            m._verify_patched(Client(404, {}))


@unittest.skipUnless(np is not None, "needs numpy + PIL")
class FeedbackStabilizer(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def png(self, name, arr):
        path = self.root / name
        Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(path)
        return path

    @staticmethod
    def scene(h=48, w=64, lo=(0.35, 0.40, 0.55), hi=(0.75, 0.70, 0.85), seed=0):
        x = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        base = (np.array(lo) + (np.array(hi) - np.array(lo)) * x) * (1.0 - 0.15 * y)
        return np.clip(base + 0.01 * np.random.default_rng(seed).random((h, w, 3)), 0, 1).astype(np.float32)

    def test_stats(self):
        st = te.compute_png_ycbcr_stats(self.png("a.png", self.scene()))
        self.assertEqual(set(st), {"ym", "ys", "cb_rms", "cr_rms", "blk_frac", "y_p95"})
        self.assertEqual(st["blk_frac"], 0.0)
        self.assertTrue(0.3 < st["ym"] < 0.8)
        self.assertGreater(st["cb_rms"], 0.0)
        black = te.compute_png_ycbcr_stats(self.png("b.png", np.zeros((16, 16, 3), np.float32)))
        self.assertEqual((black["ym"], black["blk_frac"]), (0.0, 1.0))
        self.assertIsNone(te.compute_png_ycbcr_stats(self.root / "missing.png"))

    def test_never_overwrites_the_source_and_writes_a_new_png(self):
        src = self.png("last.png", self.scene())
        before = src.read_bytes()
        out = te.prepare_tela_feedback_frame(src, self.root / "fb.png")
        self.assertEqual(Path(out), self.root / "fb.png")
        self.assertEqual(src.read_bytes(), before)
        self.assertEqual(Image.open(out).size, Image.open(src).size)
        self.assertEqual(te.prepare_tela_feedback_frame(src, src), str(src), "refuses to write over its own source")
        self.assertEqual(src.read_bytes(), before)

    def test_softening_and_chroma_only_blur(self):
        rng = np.random.default_rng(1)
        y0 = rng.random((40, 48, 1)).astype(np.float32) * 0.4 + 0.3
        blotch = (rng.random((40, 48, 1)).astype(np.float32) - 0.5) * 0.2
        img = np.clip(y0 + np.concatenate([blotch, -blotch, np.zeros_like(blotch)], axis=-1), 0, 1)
        src = self.png("noisy.png", img)
        out = te.prepare_tela_feedback_frame(src, self.root / "o.png", soften_alpha=0.0, chroma_radius=2.0, chroma_alpha=0.5, anchor_pull=0.0)
        a, b = np.asarray(Image.open(src), np.float32) / 255.0, np.asarray(Image.open(out), np.float32) / 255.0
        ya, cba, cra = te._png_ycbcr(a)
        yb, cbb, crb = te._png_ycbcr(b)
        self.assertLess(float(np.abs(ya - yb).max()), 0.02, "luma stays sharp")
        self.assertLess(float(cbb.std()), 0.85 * float(cba.std()))
        self.assertLess(float(crb.std()), 0.85 * float(cra.std()))
        soft = te.prepare_tela_feedback_frame(src, self.root / "s.png", chroma_alpha=0.0, anchor_pull=0.0)
        s = np.asarray(Image.open(soft), np.float32) / 255.0
        lap = lambda x: float(np.abs(np.diff(x[..., 1], axis=0)).mean())
        self.assertLess(lap(s), lap(a), "the sub-pixel softening reduces high-frequency detail")

    def test_anchor_pull_restores_chroma_and_contrast_toward_the_anchor(self):
        healthy = te.compute_png_ycbcr_stats(self.png("h.png", self.scene()))
        washed = self.scene()
        mean = washed.mean(axis=(0, 1), keepdims=True)
        washed = np.clip(mean + (washed - mean) * 0.7, 0, 1)                       # desaturated, flatter
        src = self.png("w.png", washed)
        plain = te.prepare_tela_feedback_frame(src, self.root / "p.png", anchor_pull=0.0)
        pulled = te.prepare_tela_feedback_frame(src, self.root / "q.png", anchor_stats=healthy, anchor_pull=0.5)
        sp, sq = te.compute_png_ycbcr_stats(plain), te.compute_png_ycbcr_stats(pulled)
        self.assertLess(abs(sq["cb_rms"] - healthy["cb_rms"]), abs(sp["cb_rms"] - healthy["cb_rms"]))
        self.assertLess(abs(sq["ys"] - healthy["ys"]), abs(sp["ys"] - healthy["ys"]))

    def test_pull_is_skipped_across_a_lighting_change(self):
        src = self.png("d.png", self.scene(lo=(0.03, 0.03, 0.05), hi=(0.12, 0.1, 0.15)))
        bright_anchor = te.compute_png_ycbcr_stats(self.png("br.png", self.scene(lo=(0.6, 0.6, 0.7), hi=(0.9, 0.9, 0.95))))
        a = te.prepare_tela_feedback_frame(src, self.root / "n1.png", anchor_stats=bright_anchor, anchor_pull=0.5)
        b = te.prepare_tela_feedback_frame(src, self.root / "n2.png", anchor_pull=0.0)
        self.assertEqual(Path(a).read_bytes(), Path(b).read_bytes())

    def test_shadow_crush_guard_never_darkens(self):
        anchor = {"ym": 0.55, "ys": 0.25, "cb_rms": 0.10, "cr_rms": 0.08, "blk_frac": 0.0, "y_p95": 0.9}
        crushed = self.scene(lo=(0.18, 0.18, 0.22), hi=(0.55, 0.5, 0.6))
        crushed[:24] = 0.0                                                          # half the frame is black: blk_frac 0.5
        src = self.png("cr.png", crushed)
        st = te.compute_png_ycbcr_stats(src)
        self.assertGreater(st["blk_frac"], anchor["blk_frac"] + 0.06)
        self.assertLess(st["ym"], anchor["ym"])
        # an anchor that is DARKER than the frame would normally ask for gamma > 1 (darken); the guard only applies when the frame is darker than anchor,
        # so check the guarded case directly: the pull toward a brighter anchor must not lower the mean luma
        out = te.prepare_tela_feedback_frame(src, self.root / "g.png", anchor_stats=anchor, anchor_pull=0.5, soften_alpha=0.0, chroma_alpha=0.0)
        self.assertGreaterEqual(te.compute_png_ycbcr_stats(out)["ym"], st["ym"] - 0.003)

    def test_falls_back_to_the_source_on_error(self):
        bad = self.root / "bad.png"
        bad.write_bytes(b"not a png")
        self.assertEqual(te.prepare_tela_feedback_frame(bad, self.root / "x.png"), str(bad))
        self.assertFalse((self.root / "x.png").exists())

    def test_anchor_update_never_follows_a_crushed_frame(self):
        anchor = {"ym": 0.55, "ys": 0.25, "cb_rms": 0.1, "cr_rms": 0.1, "blk_frac": 0.0, "y_p95": 0.9}
        self.assertIs(te.maybe_update_png_anchor(anchor, {**anchor, "ym": 0.5}), anchor)
        bright = {**anchor, "ym": 0.2, "y_p95": 0.7}
        self.assertIs(te.maybe_update_png_anchor(anchor, bright), bright, "a deliberate lighting change")
        self.assertIs(te.maybe_update_png_anchor(anchor, {**bright, "blk_frac": 0.4}), anchor)
        self.assertIs(te.maybe_update_png_anchor(anchor, {**bright, "y_p95": 0.3}), anchor)
        self.assertEqual(te.maybe_update_png_anchor(None, anchor), anchor)


@unittest.skipUnless(np is not None, "needs numpy + PIL")
class RenderJobsChainStab(unittest.TestCase):
    """TelaServeManager.render_jobs: clip k+1 starts from a stabilized COPY of clip k's last frame; the capability gate filters the flags."""

    def run_chain(self, n, stab, first_frame=None, caps=None, flags=None):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            seen = []
            manager = te.TelaServeManager(idle_free_s=0)
            manager.capabilities = caps or {}
            manager.ensure = lambda *a, **k: object()

            def render_one(client, jobs, frames, idx, settings, work_, first, progress_hook, interrupted, **_kw):
                seen.append({"idx": idx, "first": first, "flags": list(settings["flags"]),
                             "first_bytes": Path(first).read_bytes() if first else None})
                last = work_ / f"clip_{idx:03d}_last.png"
                lo = (0.35, 0.40, 0.55)
                Image.fromarray((np.clip(FeedbackStabilizer.scene(lo=lo, seed=idx), 0, 1) * 255).astype(np.uint8)).save(last)
                return {"mp4": str(work_ / f"clip_{idx:03d}.mp4"), "last_frame_png": str(last), "audio_pcm_f32": None, "media_info": None}

            manager._render_one = render_one
            jobs = [{"prompt": "p", "duration": 1, "seed": i, "refs": None} for i in range(n)]
            settings = {"checkpoint": "c", "width": 64, "height": 48, "flags": flags or ["--sampler", "piflow"], "pictures": [], "chain_stab": stab}
            ff = None
            if first_frame:
                ff = work / "first.png"
                Image.fromarray((FeedbackStabilizer.scene() * 255).astype(np.uint8)).save(ff)
            results = manager.render_jobs("tela", jobs=jobs, frames=[24] * n, settings=settings, work=work, models_root=None, first_frame_png=str(ff) if ff else None,
                                          progress_hook=None, interrupted=lambda: False, prepare=lambda: None)
            names = sorted(p.name for p in work.glob("*_fb.png"))
            return results, seen, names

    def test_chain_feeds_a_stabilized_copy_forward(self):
        results, seen, names = self.run_chain(3, True)
        self.assertIsNone(seen[0]["first"])
        self.assertEqual([Path(s["first"]).name for s in seen[1:]], ["clip_000_fb.png", "clip_001_fb.png"])
        self.assertEqual(names, ["clip_000_fb.png", "clip_001_fb.png"])
        self.assertTrue(all(Path(r["last_frame_png"]).name.endswith("_last.png") for r in results), "the lossless last frames are untouched")

    def test_off_passes_the_raw_last_frame(self):
        _, seen, names = self.run_chain(3, False)
        self.assertEqual([Path(s["first"]).name for s in seen[1:]], ["clip_000_last.png", "clip_001_last.png"])
        self.assertEqual(names, [])

    def test_single_clip_without_a_first_frame_is_untouched(self):
        _, seen, names = self.run_chain(1, True)
        self.assertIsNone(seen[0]["first"])
        self.assertEqual(names, [])

    def test_resume_stabilizes_the_stored_first_frame(self):
        _, seen, names = self.run_chain(1, True, first_frame=True)
        self.assertEqual(Path(seen[0]["first"]).name, "first_frame_fb.png")
        self.assertEqual(names, ["first_frame_fb.png"])

    def test_capability_gate_filters_flags_per_render(self):
        flags = te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=4, video_mlp=True, dwd_rgb_fold=(0.96, 0.0, 0.96))
        _, seen, _ = self.run_chain(2, False, caps={}, flags=flags)
        self.assertTrue(all("--pih3-video-mlp" not in s["flags"] and "--dwd-rgb-fold" not in s["flags"] for s in seen))
        _, seen, _ = self.run_chain(2, False, caps={"pih3_video_mlp": True, "dwd_rgb_fold": True}, flags=flags)
        self.assertTrue(all("--pih3-video-mlp" in s["flags"] and "--dwd-rgb-fold" in s["flags"] for s in seen))


class RecipesAndParsing(unittest.TestCase):
    CHAIN = "1.5 DWD 4-step clean audio + chainable (opt_v1_chain)"
    FOLD = "1.5 DWD 4-step clean audio + chainable NSFW / high-contrast (opt_v1_chain_fold)"

    def test_opt_v1_chain_uses_smooth_ycbcr_with_a_weak_anchor_and_no_fold(self):
        r = _recipes()
        o = json.loads(r[self.CHAIN])
        self.assertEqual(o["chain_overlap_stab"],
                         {"enabled": True, "lut_hf": True, "mode": "smooth_ycbcr", "hf_radius": 0.70, "hf_max": 0.0, "anchor_pull": 0.20, "xfade_frames": 4})
        self.assertNotIn("dwd_rgb_fold", o, "opt_v1_chain is neutral: no fixed fold")

    def test_fold_recipe_is_opt_v1_chain_plus_the_zero_lift_fold(self):
        r = _recipes()
        names = list(r)
        self.assertEqual(names[names.index(self.CHAIN) + 1], self.FOLD, "immediately after opt_v1_chain")
        chain, fold = json.loads(r[self.CHAIN]), json.loads(r[self.FOLD])
        self.assertEqual(fold.pop("dwd_rgb_fold"), {"contrast": 0.96, "lift": 0.0, "sat": 0.96})
        self.assertEqual(fold, chain)

    def test_parse_chain_overlap_stab(self):
        P = _engine_fn("parse_chain_overlap_stab")["parse_chain_overlap_stab"]
        old = P({"hf_max": 0.2})
        self.assertEqual(old, {"enabled": True, "lut_hf": True, "hf_radius": 0.85, "hf_max": 0.2, "xfade_frames": 12}, "no new keys unless set")
        new = P({"mode": "smooth_ycbcr", "anchor_pull": 0.2, "hf_max": 0.0, "hf_radius": 0.7})
        self.assertEqual((new["mode"], new["anchor_pull"]), ("smooth_ycbcr", 0.2))
        self.assertEqual(P({"mode": "legacy_lut"})["mode"], "legacy_lut")
        self.assertNotIn("mode", P({"mode": None}))
        self.assertEqual(P({"anchor_pull": 0})["anchor_pull"], 0.0)
        self.assertEqual(P({"anchor_pull": 0.5})["anchor_pull"], 0.5)
        for bad in ({"mode": "fast"}, {"mode": 1}, {"anchor_pull": -0.01}, {"anchor_pull": 0.51}, {"anchor_pull": "0.2"}, {"anchor_pull": True},
                    {"anchor_pull": [0.2]}):
            with self.assertRaises(ValueError, msg=str(bad)):
                P(bad)
        for text in (self.CHAIN, self.FOLD):
            cfg = P(json.loads(_recipes()[text])["chain_overlap_stab"])
            self.assertEqual((cfg["mode"], cfg["hf_max"], cfg["anchor_pull"], cfg["xfade_frames"]), ("smooth_ycbcr", 0.0, 0.2, 4))

    def test_engine_default_and_init_carry_mode_and_anchor_pull(self):
        ns = _engine_fn(consts=("UF_DEFAULT_CHAIN_STAB",))
        self.assertEqual(ns["UF_DEFAULT_CHAIN_STAB"]["anchor_pull"], 0.20)
        self.assertIn('"mode": _stab.get("mode"),', ENGINE_SRC)
        self.assertIn('"anchor_pull": float(_stab.get("anchor_pull", 0.0))}', ENGINE_SRC)


class PromptLengthGuard(unittest.TestCase):
    SECTIONS = ("subject_definitions:\nSubject 1 is a tall woman in a red coat.\n\nsummary:\nA quiet argument in a kitchen.\n\n"
                "detailed_description:\n{body}\n\nretention_analysis:\nSubject 1 fully_preserved.\n\noverall_soundscape:\nA kettle hisses.\n\n"
                "non_diegetic_music:\nNone.")

    def prompt(self, body):
        return self.SECTIONS.format(body=body)

    def test_constants(self):
        self.assertEqual((pr.REWRITE_WARN_CHARS, pr.REWRITE_MAX_CHARS), (7500, 9000))

    def test_short_text_is_untouched(self):
        text = self.prompt("[Shot 1] She turns.")
        self.assertIs(pr.guard_rewritten_prompt(text, max_chars=9000), text)

    def test_warns_above_warn_chars_without_clamping(self):
        text = self.prompt("[Shot 1] " + "She turns slowly. " * 500)
        with self.assertLogs("minimax_h3_master_extender.rewriter", level="WARNING") as cm:
            out = pr.guard_rewritten_prompt(text, max_chars=0, warn_chars=1000, clip_index=2)
        self.assertEqual(out, text, "0 disables the clamp")
        self.assertTrue(any("Clip 3" in m for m in cm.output))

    def test_repetition_loop_is_collapsed_first(self):
        shots = "\n".join(f"[Shot {i}] She walks to the window and looks out at the rain." for i in (1, 2))
        loop = "\n".join(["She keeps looking at the rain falling on the roof."] * 400)
        text = self.prompt(shots + "\n" + loop)
        self.assertGreater(len(text), 9000)
        out = pr.guard_rewritten_prompt(text, max_chars=9000)
        self.assertLess(len(out), 9000)
        self.assertEqual(out.count("She keeps looking at the rain falling on the roof."), 1)
        self.assertIn("[Shot 2]", out, "nothing but the repeats was removed")
        for label in ("subject_definitions:", "summary:", "retention_analysis:", "overall_soundscape:", "non_diegetic_music:"):
            self.assertIn(label, out)

    def test_duplicate_paragraphs_collapse(self):
        para = "[Shot 1] A long paragraph about the kitchen.\nIt has two lines."
        text = self.prompt(para + ("\n\n" + para) * 5)
        out = pr.guard_rewritten_prompt(text, max_chars=len(text) - 10)
        self.assertEqual(out.count("A long paragraph about the kitchen."), 1)

    def test_detailed_description_interior_is_trimmed_other_sections_verbatim(self):
        sentences = " ".join(f"Beat {i} unfolds with a distinct small gesture number {i}." for i in range(400))
        text = self.prompt("[Shot 1] " + sentences)
        self.assertGreater(len(text), 9000)
        out = pr.guard_rewritten_prompt(text, max_chars=9000)
        self.assertLessEqual(len(out), 9000)
        self.assertGreater(len(out), 8000, "trims only what it must")
        for keep in ("subject_definitions:\nSubject 1 is a tall woman in a red coat.", "summary:\nA quiet argument in a kitchen.",
                     "retention_analysis:\nSubject 1 fully_preserved.", "overall_soundscape:\nA kettle hisses.", "non_diegetic_music:\nNone."):
            self.assertIn(keep, out)
        body = out.split("detailed_description:")[1].split("retention_analysis:")[0].strip()
        self.assertTrue(body.startswith("[Shot 1] Beat 0"))
        self.assertTrue(body.endswith("."), "cut at a sentence end: " + body[-30:])
        self.assertLess(out.index("detailed_description:"), out.index("retention_analysis:"))

    def test_no_sections_cuts_at_a_boundary(self):
        text = "One more sentence goes here. " * 600
        out = pr.guard_rewritten_prompt(text, max_chars=1000)
        self.assertLessEqual(len(out), 1000)
        self.assertTrue(out.endswith("."))
        self.assertGreater(len(out), 900)

    def test_env_override(self):
        text = "Sentence number one is here. " * 100
        old = os.environ.get("H3_REWRITE_MAX_CHARS")
        try:
            os.environ["H3_REWRITE_MAX_CHARS"] = "500"
            self.assertLessEqual(len(pr.guard_rewritten_prompt(text)), 500)
            os.environ["H3_REWRITE_MAX_CHARS"] = "0"
            self.assertEqual(pr.guard_rewritten_prompt(text), text)
            os.environ["H3_REWRITE_MAX_CHARS"] = "junk"
            self.assertEqual(pr.rewrite_max_chars(), 9000)
        finally:
            if old is None:
                os.environ.pop("H3_REWRITE_MAX_CHARS", None)
            else:
                os.environ["H3_REWRITE_MAX_CHARS"] = old

    def test_wired_into_apply(self):
        src = (ROOT / "prompt_rewriter.py").read_text(encoding="utf-8")
        self.assertIn("text = guard_rewritten_prompt(colon_labels(text, names), clip_index=index)", src)
        self.assertLess(src.index("guard_rewritten_prompt(colon_labels"), src.index('clip["prompt"] = text'))


class DoubleFeedbackSuppression(unittest.TestCase):
    def test_last_frame_guide_is_suppressed_when_a_chain_memory_picture_is_injected(self):
        self.assertIn("_lfg_on = bool(identity_continuity and i > 0)", MASTER_SRC)
        self.assertIn("if _lfg_on and cm_picture and memory_frame_tensor is not None:", MASTER_SRC)
        self.assertIn("Clip %d: chain_memory picture active", MASTER_SRC)
        self.assertIn("suppressing redundant identity_continuity last_frame_guide to avoid double feedback", MASTER_SRC)
        self.assertIn("last_frame_guide=last_frame_tensor if _lfg_on else None,", MASTER_SRC)
        self.assertIn("memory_frame=memory_frame_tensor if (cm_picture and i > 0) else None,", MASTER_SRC)

    def test_decision_table(self):
        tree = ast.parse(MASTER_SRC)
        lines = MASTER_SRC.splitlines()
        start = next(i for i, l in enumerate(lines) if "_lfg_on = bool(identity_continuity and i > 0)" in l)
        snippet = "\n".join(l[12:] for l in lines[start:start + 4])        # the 4 lines of the guard, dedented from the loop body
        logs = []
        log = type("L", (), {"info": staticmethod(lambda *a: logs.append(a))})
        for ident, picture, frame, i, want in ((True, True, object(), 1, False), (True, False, None, 1, True), (True, True, None, 1, True),
                                               (False, True, object(), 1, False), (True, True, object(), 0, False), (True, False, object(), 2, True)):
            logs.clear()
            ns = {"identity_continuity": ident, "cm_picture": picture, "memory_frame_tensor": frame, "i": i, "_LOG": log}
            exec(snippet, ns)
            self.assertEqual(ns["_lfg_on"], want, (ident, picture, frame is not None, i))
            self.assertEqual(len(logs), 1 if (ident and i > 0 and picture and frame is not None) else 0)

    def test_tela_wiring(self):
        for needle in ("sparse_start_percent=sparse_start_percent, recipe_json=effective_pih3_adapter_json",
                       "tela_engine.spark_flags(sla_enabled, sparse_method, sla_sparsity, sparse_start_percent)",
                       "tela_engine.spectral_flags(tela_spectral_trace, accel_mode, pih3_steps=pih3_steps, pdd_nfe=pdd_nfe))",
                       "video_mlp=tela_engine.video_mlp_enabled(accel_mode, pih3_steps, recipe_opts)",
                       "dwd_rgb_fold=dwd_fold, split_b46_lora=split_b46_path)",
                       "split_b46_path = tela_engine.split_b46_lora_path(accel_mode, tela_engine.PIH3_VERSION_15, pih3_steps, recipe_opts)",
                       "split_b46=sig_sb46, x0_context=sig_x0)",
                       '"accel_mode": accel_mode, "recipe_opts": recipe_opts',
                       "backend = tela_engine.backend_signature(True, tela_attn, f1_audio=f1_audio, dwd_rgb_fold=dwd_fold, upstream_loras=upstream_loras,\n                                                spectral_trace=eff_spectral, motion_context=sig_mctx,",
                       "progress_hook=progress_hook, context_video_mp4=prev_ctx_mp4, context_audio_pcm=prev_ctx_pcm)",
                       "context_length=context_length, audio_context_length=audio_context_length)",
                       "upstream_loras=tela_engine.resolve_upstream_loras(prompt, unique_id) if use_tela else (),\n                                                      spectral_trace=eff_spectral)",
                       "tela_engine.upstream_lora_flags(upstream_loras, checkpoint_name=checkpoint, resolve_lora=_resolve_lora_path)",
                       "dwd_rgb_fold=tela_engine.extract_dwd_rgb_fold(_fold_opts) if use_tela else None",
                       '"chain_stab": chain_stab'):
            self.assertIn(needle, MASTER_SRC)


if __name__ == "__main__":
    unittest.main()
