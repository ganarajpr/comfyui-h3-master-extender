"""CodecOPSD reference pruning: layout post-filter, condition rows, picture masks.

Needs ComfyUI's comfy.ldm.minimax.model (run with the ComfyUI python and PYTHONPATH on ComfyUI). The
oracle for the layout tests is the third-party port's PrunedPackedLayout (CODECPRUNE_ORACLE_DIR, the
folder holding codecprune_patch.py); its layout class is correct for refs without keyframes.
"""
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

try:
    import comfy.ldm.minimax.model as mm
except Exception:  # noqa: BLE001
    mm = None

PKG = "mcd_codec_prune_test"


def _load():
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [str(ROOT)]
    sys.modules[PKG] = pkg
    spec = importlib.util.spec_from_file_location(PKG + ".codec_prune", ROOT / "codec_prune.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PKG + ".codec_prune"] = mod
    spec.loader.exec_module(mod)
    return mod


cp = _load()


def _oracle_class():
    d = os.environ.get("CODECPRUNE_ORACLE_DIR")
    if not d or mm is None:
        return None
    spec = importlib.util.spec_from_file_location("oracle_codecprune_patch", Path(d) / "codecprune_patch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_pruned_layout_class(mm)


def _rand_keep(n, gen, p=0.5):
    return torch.rand(n, generator=gen) < p


def _image_ref(lh, lw, keep=None):
    blk = {"kind": "image", "latent_h": lh, "latent_w": lw, "latent": torch.randn(1, 24, 1, lh, lw)}
    if keep is not None:
        blk["keep"] = keep
    return blk


def _audio_ref(rt):
    return {"kind": "audio", "ref_audio_t": rt, "audio_latent": torch.randn(1, 32, 2, rt)}


def _strip(refs):
    return [{k: v for k, v in b.items() if k != "keep"} for b in refs]


def _payload(refs, keyframes=None, strip=False):
    refs = _strip(refs) if strip else refs
    kfs = keyframes or []
    return {"refs": refs, "keyframes": kfs, "visual_cond_noise_aug": 1.0, "seed": 1,
            "cond_video_latents": [k["latent"] for k in kfs if k.get("latent") is not None]
            + [r["latent"] for r in refs if "latent" in r]}


LAYOUT_FIELDS = ("position_ids", "img_pos", "img_update", "audio_pos", "audio_update")


@unittest.skipIf(mm is None, "comfy.ldm.minimax.model not importable")
class LayoutFilter(unittest.TestCase):
    def build(self, cls, refs, audio_t, keyframes=None):
        return cls(5, 3, 8, 10, audio_t, keyframes=keyframes, refs=refs)

    def test_matches_the_port_oracle(self):
        oracle = _oracle_class()
        if oracle is None:
            self.skipTest("CODECPRUNE_ORACLE_DIR not set")
        gen = torch.Generator().manual_seed(7)
        for audio_t in (0, 9):
            for order in ("iia", "iai", "aii"):
                for trial in range(6):
                    refs = []
                    for ch in order:
                        if ch == "i":
                            n = (8 // 2) * (12 // 2)
                            p = [0.5, 0.0, 1.0, 0.2, 0.8, 0.5][trial]
                            refs.append(_image_ref(8, 12, _rand_keep(n, gen, p)))
                        else:
                            refs.append(_audio_ref(3))
                    want = self.build(oracle, refs, audio_t)
                    got = self.build(mm.PackedLayout, _strip(refs), audio_t)
                    cp.filter_layout(got, refs)
                    for f in LAYOUT_FIELDS:
                        self.assertTrue(torch.equal(getattr(want, f), getattr(got, f)), f"{f} {order} {audio_t} {trial}")
                    self.assertEqual(want.segments, got.segments)
                    self.assertEqual(want.seq_len, got.seq_len)
                    self.assertEqual(want.signature, got.signature)

    def test_img_update_invariant_and_cond_rows(self):
        gen = torch.Generator().manual_seed(3)
        refs = [_image_ref(8, 12, _rand_keep(24, gen)), _audio_ref(3), _image_ref(6, 6, _rand_keep(9, gen))]
        layout = self.build(mm.PackedLayout, _strip(refs), 9)
        dense_false = int((~layout.img_update).sum())
        cp.filter_layout(layout, refs)
        fake = types.SimpleNamespace(patch_size=(1, 2, 2))
        payload = _payload(refs)
        dense_payload = _payload(refs, strip=True)
        dense = mm.MiniMaxH3Model._cond_video_rows(fake, dense_payload, "cpu")
        self.assertEqual(dense.shape[0], dense_false)

        orig = mm.MiniMaxH3Model._cond_video_rows
        cp._orig_cond_rows = orig
        rows = cp._patched_cond_video_rows(fake, payload, "cpu")
        self.assertEqual(rows.shape[0], int((~layout.img_update).sum()))
        mask = torch.cat([refs[0]["keep"].reshape(-1), refs[2]["keep"].reshape(-1)])
        self.assertTrue(torch.equal(rows, dense[mask]))

    def test_keyframes_only_ref_rows_are_removed(self):
        gen = torch.Generator().manual_seed(11)
        kf_latent = torch.randn(1, 24, 2, 8, 10)
        kfs = [{"resolved_frame_index": 0, "latent": kf_latent}]
        refs = [_image_ref(8, 12, _rand_keep(24, gen)), _audio_ref(2)]
        dense = self.build(mm.PackedLayout, _strip(refs), 9, keyframes=kfs)
        pruned = self.build(mm.PackedLayout, _strip(refs), 9, keyframes=kfs)
        cp.filter_layout(pruned, refs)
        removed = 24 - int(refs[0]["keep"].sum())
        self.assertEqual(dense.seq_len - pruned.seq_len, removed)
        seg_d = {k: (b - a) for a, b, k in dense.segments}
        seg_p = {k: (b - a) for a, b, k in pruned.segments}
        for k in ("text", "cond", "ref_audio", "audio", "video"):
            self.assertEqual(seg_d[k], seg_p[k], k)
        self.assertEqual(seg_p["ref_img"], 24 - removed)
        cond_d = next((a, b) for a, b, k in dense.segments if k == "cond")
        cond_p = next((a, b) for a, b, k in pruned.segments if k == "cond")
        self.assertTrue(torch.equal(dense.position_ids[slice(*cond_d)], pruned.position_ids[slice(*cond_p)]))
        vd = next((a, b) for a, b, k in dense.segments if k == "video")
        vp = next((a, b) for a, b, k in pruned.segments if k == "video")
        self.assertTrue(torch.equal(dense.position_ids[slice(*vd)], pruned.position_ids[slice(*vp)]))

        fake = types.SimpleNamespace(patch_size=(1, 2, 2))
        payload = _payload(refs, kfs)
        cp._orig_cond_rows = mm.MiniMaxH3Model._cond_video_rows
        rows = cp._patched_cond_video_rows(fake, payload, "cpu")
        self.assertEqual(rows.shape[0], int((~pruned.img_update).sum()))

    def test_wrapper_installs_once_and_filters(self):
        orig_init, orig_rows = mm.PackedLayout.__init__, mm.MiniMaxH3Model._cond_video_rows
        try:
            cp.install()
            cp.install()
            self.assertTrue(getattr(mm.PackedLayout.__init__, cp.PATCH_MARKER))
            self.assertIs(cp._orig_layout_init, orig_init)
            gen = torch.Generator().manual_seed(5)
            refs = [_image_ref(8, 12, _rand_keep(24, gen))]
            lay = mm.PackedLayout(5, 3, 8, 10, 0, keyframes=None, refs=refs)
            dense = _DenseLayout(orig_init, refs)
            self.assertEqual(lay.seq_len, dense.seq_len - (24 - int(refs[0]["keep"].sum())))
            plain = mm.PackedLayout(5, 3, 8, 10, 0, keyframes=None, refs=_strip(refs))
            self.assertEqual(plain.seq_len, dense.seq_len)
        finally:
            mm.PackedLayout.__init__, mm.MiniMaxH3Model._cond_video_rows = orig_init, orig_rows

    def test_size_mismatch_raises(self):
        refs = [_image_ref(8, 12, torch.ones(5, dtype=torch.bool))]
        layout = self.build(mm.PackedLayout, _strip(refs), 0)
        with self.assertRaises(ValueError):
            cp.filter_layout(layout, refs)


def _DenseLayout(orig_init, refs):
    obj = mm.PackedLayout.__new__(mm.PackedLayout)
    orig_init(obj, 5, 3, 8, 10, 0, keyframes=None, refs=_strip(refs))
    return obj


@unittest.skipUnless(cp.reader_available(), "no H.264 reader (codecopsd_codec or bin/codec_reader.exe)")
class PictureKeep(unittest.TestCase):
    def test_textured_square_kept_flat_background_mostly_dropped(self):
        gen = torch.Generator().manual_seed(1)
        img = torch.full((1, 256, 256, 3), 0.5)
        img[:, 64:128, 64:128, :] = torch.rand(1, 64, 64, 3, generator=gen)
        keep = cp.picture_keep(img)
        self.assertEqual(tuple(keep.shape), (1, 8, 8))
        self.assertTrue(bool(keep[0, 2:4, 2:4].all()))
        outside = keep.clone()
        outside[0, 2:4, 2:4] = False
        self.assertLess(int(outside.sum()), 0.5 * (64 - 4))


class Ref2vaMaxDecoupling(unittest.TestCase):
    """MasterEngine._ref2va with ref_image_size="max": Qwen3-VL (core) stays at "match", only the VAE image blocks are encoded at "max".
    The method is exec'd from the engine source with a fake core node, VAE and codec_prune (no ComfyUI needed)."""

    class Vae:
        def __init__(self):
            self.encoded = []

        def encode(self, x):
            self.encoded.append(tuple(x.shape))
            return ("latent", tuple(x.shape))

    class Core:
        calls = []
        blocks = []

        @classmethod
        def execute(cls, **kw):
            cls.calls.append(kw)
            return ([[torch.zeros(1), {"minimax_refs": [dict(b) for b in cls.blocks], "other": 1}]], {"samples": "L"})

    def setUp(self):
        import ast
        src = (ROOT / "pdd_pure_engine.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_ref2va")
        self.log = []
        self.Core.calls = []
        self.attached = []
        self.should = True
        fake_cp = types.SimpleNamespace(
            should_prune=lambda *a, **k: self.should,
            ensure_reader=lambda: self.log.append("ensure_reader"),
            install=lambda: self.log.append("install"),
            resized_picture=lambda img, w, h, mode: (torch.zeros(1, 64 if mode == "max" else 32, 96 if mode == "max" else 48, 3),
                                                     96 if mode == "max" else 48, 64 if mode == "max" else 32),
            attach_keep=lambda cond, imgs, w, h, mode, **kw: (self.attached.append((mode, kw)), [[t, {**d, "attached": True}] for t, d in cond])[1])
        ns = {"MiniMaxH3ReferenceToVideo": self.Core, "codec_prune": fake_cp, "torch": torch, "_LOG": __import__("logging").getLogger("t"),
              "_safe_get_output": lambda out, i, name: out[i]}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)
        self.ref2va = ns["_ref2va"]
        self.vae = self.Vae()
        self.img = torch.zeros(1, 1312, 2304, 3)

    def engine(self, mode, prune=False):
        return types.SimpleNamespace(ref_image_size=mode, ref_codec_prune=prune)

    def call(self, eng, ref_videos=None, blocks=()):
        self.Core.blocks = list(blocks)
        return self.ref2va(eng, width=1280, height=720, length=121, ref_images={"ref_image_0": self.img, "ref_image_1": self.img, "ref_image_2": None},
                           ref_videos=ref_videos, vae=self.vae, clip="clip", audio_vae="avae", prompt="p", ref_video_audios=None, ref_audios=None)

    def test_max_without_videos_matches_qwen_skips_core_vae_and_prepends_max_blocks(self):
        audio = {"kind": "audio", "ref_audio_t": 3}
        cond, latent = self.call(self.engine("max"), blocks=[audio])
        kw = self.Core.calls[0]
        self.assertEqual(kw["ref_image_size"], "match")
        self.assertIsNone(kw["vae"])
        self.assertEqual((kw["audio_vae"], kw["clip"], kw["prompt"], kw["width"], kw["height"], kw["length"]), ("avae", "clip", "p", 1280, 720, 121))
        self.assertEqual(self.vae.encoded, [(1, 64, 96, 3)] * 2)                 # two pictures, encoded at max, never at match
        blocks = cond[0][1]["minimax_refs"]
        self.assertEqual([b["kind"] for b in blocks], ["image", "image", "audio"])
        self.assertEqual((blocks[0]["latent_h"], blocks[0]["latent_w"]), (4, 6))
        self.assertEqual(blocks[0]["latent"], ("latent", (1, 64, 96, 3)))
        self.assertEqual(blocks[2], audio)
        self.assertEqual(cond[0][1]["other"], 1)
        self.assertEqual(latent, {"samples": "L"})
        self.assertEqual(self.log, [])                                           # no prune: reader / patch never touched
        self.assertEqual(self.attached, [])

    def test_max_without_videos_with_prune_attaches_masks_at_max(self):
        cond, _ = self.call(self.engine("max", prune=True), blocks=[{"kind": "audio", "ref_audio_t": 3}])
        self.assertEqual(self.log, ["ensure_reader", "install"])
        self.assertEqual(self.attached[0][0], "max")
        self.assertEqual(self.attached[0][1], {"ref_videos": None, "length": 121, "skip_image_indices": None})
        self.assertTrue(cond[0][1]["attached"])
        self.assertEqual([b["kind"] for b in cond[0][1]["minimax_refs"]], ["image", "image", "audio"])
        self.assertEqual(self.Core.calls[0]["ref_image_size"], "match")
        self.assertIsNone(self.Core.calls[0]["vae"])

    def test_max_with_videos_keeps_core_vae_and_replaces_image_blocks_in_place(self):
        match_img = lambda: {"kind": "image", "latent_h": 2, "latent_w": 3, "latent": "match-latent"}
        video = {"kind": "video", "latent_t": 5}
        audio = {"kind": "audio", "ref_audio_t": 3}
        cond, _ = self.call(self.engine("max"), ref_videos={"ref_video_0": torch.zeros(9, 8, 8, 3)}, blocks=[match_img(), match_img(), video, audio])
        kw = self.Core.calls[0]
        self.assertEqual(kw["ref_image_size"], "match")
        self.assertIs(kw["vae"], self.vae)
        blocks = cond[0][1]["minimax_refs"]
        self.assertEqual([b["kind"] for b in blocks], ["image", "image", "video", "audio"])
        self.assertEqual(blocks[0]["latent"], ("latent", (1, 64, 96, 3)))
        self.assertEqual(blocks[1]["latent"], ("latent", (1, 64, 96, 3)))
        self.assertEqual((blocks[2], blocks[3]), (video, audio))
        with self.assertRaises(RuntimeError):                                    # core / reference count mismatch is loud
            self.call(self.engine("max"), ref_videos={"ref_video_0": torch.zeros(9, 8, 8, 3)}, blocks=[match_img(), video])

    def test_conditioning_returned_by_core_is_not_mutated(self):
        shared = [[torch.zeros(1), {"minimax_refs": [{"kind": "audio"}]}]]
        original = self.Core.__dict__["execute"]
        self.Core.execute = classmethod(lambda cls, **kw: (shared, {"samples": "L"}))
        try:
            cond, _ = self.call(self.engine("max"), blocks=[])
        finally:
            self.Core.execute = original
        self.assertEqual([b["kind"] for b in shared[0][1]["minimax_refs"]], ["audio"])
        self.assertEqual([b["kind"] for b in cond[0][1]["minimax_refs"]], ["image", "image", "audio"])

    def test_light_reference_set_never_touches_the_reader_or_the_patch(self):
        self.should = False
        for mode in ("max", "match"):
            self.log.clear()
            self.attached.clear()
            self.call(self.engine(mode, prune=True), blocks=[{"kind": "image", "latent_h": 2, "latent_w": 3, "latent": "m"}] * 2)
            self.assertEqual(self.log, [], mode)
            self.assertEqual(self.attached, [], mode)

    def test_continuity_indices_are_forwarded_to_attach_keep_and_not_to_core(self):
        eng = self.engine("max", prune=True)
        self.Core.blocks = []
        self.ref2va(eng, width=1280, height=720, length=121, ref_images={"ref_image_0": self.img, "ref_image_1": self.img},
                    ref_videos=None, vae=self.vae, skip_image_indices=frozenset({1}), prompt="p")
        self.assertEqual(self.attached[0][1]["skip_image_indices"], frozenset({1}))
        self.assertNotIn("skip_image_indices", self.Core.calls[0])

    def test_match_is_the_unchanged_core_call(self):
        out = self.call(self.engine("match"), blocks=[{"kind": "image", "latent_h": 2, "latent_w": 3, "latent": "m"}])
        kw = self.Core.calls[0]
        self.assertEqual(kw["ref_image_size"], "match")
        self.assertIs(kw["vae"], self.vae)
        self.assertEqual(self.vae.encoded, [])
        self.assertEqual(self.log, [])
        self.assertEqual(out[0][0][1]["minimax_refs"][0]["latent"], "m")

    def test_max_without_pictures_or_vae_is_the_unchanged_path(self):
        self.Core.blocks = []
        self.ref2va(self.engine("max"), width=1280, height=720, length=121, ref_images={}, ref_videos=None, vae=self.vae)
        self.assertEqual(self.Core.calls[0]["ref_image_size"], "max")
        self.assertIs(self.Core.calls[0]["vae"], self.vae)
        self.ref2va(self.engine("max"), width=1280, height=720, length=121, ref_images={"a": self.img}, ref_videos=None, vae=None)
        self.assertEqual(self.Core.calls[1]["ref_image_size"], "max")
        self.assertEqual(self.vae.encoded, [])

    def test_prune_with_match_still_attaches_at_match(self):
        self.call(self.engine("match", prune=True), blocks=[{"kind": "image", "latent_h": 2, "latent_w": 3, "latent": "m"}] * 2)
        self.assertEqual(self.attached[0][0], "match")


class PruneGating(unittest.TestCase):
    """codec_prune.attach_keep / should_prune gating, with the picture sizing and the x264 mask stubbed (no reader, no ComfyUI)."""

    SIZES = {"portrait": (736, 1184), "square": (1024, 1024), "wide": (1280, 736), "mid": (1664, 928), "sheet": (2304, 1312)}

    def setUp(self):
        self.saved = (cp.picture_size, cp.resized_picture, cp.picture_keep)
        self.keep_frac = {}          # image tag -> fraction of tokens the stub mask keeps
        self.masked = []
        cp.picture_size = lambda img, w, h, mode: img.size_tag
        cp.resized_picture = lambda img, w, h, mode: (img, *img.size_tag)

        def fake_keep(resized):
            tw, th = resized.size_tag
            n = (tw // 32) * (th // 32)
            self.masked.append((tw, th))
            frac = self.keep_frac.get(resized.tag, 0.6)
            m = torch.zeros(n, dtype=torch.bool)
            m[: max(1, int(round(n * frac)))] = True
            return m.reshape(1, th // 32, tw // 32)
        cp.picture_keep = fake_keep

    def tearDown(self):
        cp.picture_size, cp.resized_picture, cp.picture_keep = self.saved

    class Img:
        def __init__(self, tag, size):
            self.tag, self.size_tag = tag, size

        def __getitem__(self, _):
            return self

    def img(self, name):
        w, h = self.SIZES[name]
        return self.Img(name, (w, h))

    def refs(self, *names):
        return {f"ref_image_{i}": self.img(n) for i, n in enumerate(names)}

    def cond(self, n_images):
        blocks = [{"kind": "image", "latent_h": 1, "latent_w": 1, "latent": i} for i in range(n_images)]
        return [[torch.zeros(1), {"minimax_refs": blocks}]]

    def kept(self, out):
        return ["keep" in b for b in out[0][1]["minimax_refs"] if b["kind"] == "image"]

    def test_constants(self):
        self.assertEqual((cp.MIN_TOTAL_TOKENS, cp.MIN_PICTURE_TOKENS, cp.MIN_PICTURE_KEEP_FRAC), (5000, 1500, 0.35))
        self.assertEqual([(w // 32) * (h // 32) for w, h in (self.SIZES[k] for k in ("portrait", "square", "wide", "mid", "sheet"))],
                         [851, 1024, 920, 1508, 2952])

    def test_light_set_is_skipped_untouched(self):
        cond = self.cond(3)
        out = cp.attach_keep(cond, self.refs("portrait", "square", "wide"), 1280, 720)
        self.assertIs(out, cond)                                  # 851 + 1024 + 920 = 2795 < 5000
        self.assertEqual(self.masked, [])
        self.assertFalse(cp.should_prune(self.refs("portrait", "square", "wide"), 1280, 720))
        self.assertEqual(cp.total_picture_tokens(self.refs("portrait", "square", "wide"), 1280, 720), 2795)

    def test_heavy_set_prunes_big_pictures_only(self):
        refs = self.refs("sheet", "sheet", "mid", "portrait", "wide")      # 2952 x2 + 1508 + 851 + 920 = 9183
        self.assertTrue(cp.should_prune(refs, 1280, 720))
        out = cp.attach_keep(self.cond(5), refs, 1280, 720)
        self.assertEqual(self.kept(out), [True, True, True, False, False])  # 1508 >= 1500 pruned; 851 and 920 are under the picture floor
        self.assertEqual(self.masked, [(2304, 1312), (2304, 1312), (1664, 928)])

    def test_threshold_is_the_sum(self):
        just_under = self.refs("sheet", "mid")                             # 2952 + 1508 = 4460
        self.assertFalse(cp.should_prune(just_under, 1280, 720))
        self.assertTrue(cp.should_prune(self.refs("sheet", "sheet"), 1280, 720))     # 5904
        self.assertTrue(cp.should_prune(just_under, 1280, 720, min_total_tokens=4000))
        self.assertIsNotNone(cp.attach_keep(self.cond(2), just_under, 1280, 720, min_total_tokens=4000))

    def test_reference_video_always_enables_pruning(self):
        self.assertTrue(cp.should_prune(self.refs("portrait"), 1280, 720, ref_videos={"ref_video_0": object()}))
        self.assertFalse(cp.should_prune({}, 1280, 720))
        self.assertFalse(cp.should_prune({"a": None}, 1280, 720))
        self.assertFalse(cp.should_prune({}, 1280, 720, ref_videos={"v": None}))

    def test_skip_image_indices_protect_continuity_frames_on_heavy_chains(self):
        refs = self.refs("sheet", "sheet", "sheet", "mid")                  # the last is the continuity frame
        out = cp.attach_keep(self.cond(4), refs, 1280, 720, skip_image_indices={3})
        self.assertEqual(self.kept(out), [True, True, True, False])
        self.assertNotIn((1664, 928), self.masked)
        # indices count the NON-None pictures
        refs2 = {"ref_image_0": self.img("sheet"), "ref_image_1": None, "ref_image_2": self.img("sheet"), "ref_image_3": self.img("sheet")}
        out = cp.attach_keep(self.cond(3), refs2, 1280, 720, skip_image_indices=[1])
        self.assertEqual(self.kept(out), [True, False, True])

    def test_smooth_picture_below_the_keep_floor_stays_whole(self):
        refs = self.refs("sheet", "sheet", "mid")
        self.keep_frac = {"sheet": 0.30, "mid": 0.50}
        out = cp.attach_keep(self.cond(3), refs, 1280, 720)
        self.assertEqual(self.kept(out), [False, False, True])
        self.keep_frac = {"sheet": 0.36, "mid": 0.36}                       # just above the floor is pruned
        self.assertEqual(self.kept(cp.attach_keep(self.cond(3), refs, 1280, 720)), [True, True, True])

    def test_explicit_zero_thresholds_restore_the_old_behaviour(self):
        refs = self.refs("portrait", "wide")
        self.keep_frac = {"portrait": 0.1}
        out = cp.attach_keep(self.cond(2), refs, 1280, 720, min_total_tokens=0, min_picture_tokens=0, min_keep_frac=0.0)
        self.assertEqual(self.kept(out), [True, True])

    def test_videos_bypass_the_total_gate_but_not_the_picture_gates(self):
        refs = self.refs("portrait", "sheet")
        cond = self.cond(2)
        cond[0][1]["minimax_refs"].append({"kind": "video", "latent_t": 5})
        saved = (cp._video_frames, cp.video_keep)
        cp._video_frames = lambda vid, n: (torch.zeros(9, 32, 32, 3), 32, 32)
        cp.video_keep = lambda frames, t, drop: torch.ones(t, 1, 1, dtype=torch.bool)
        try:
            import comfy_extras  # noqa: F401
            have = True
        except Exception:      # noqa: BLE001
            have = False
        try:
            if have:
                out = cp.attach_keep(cond, refs, 1280, 720, ref_videos={"v": object()}, length=121)
                self.assertEqual([("keep" in b) for b in out[0][1]["minimax_refs"]], [False, True, True])
        finally:
            cp._video_frames, cp.video_keep = saved


if __name__ == "__main__":
    unittest.main()
