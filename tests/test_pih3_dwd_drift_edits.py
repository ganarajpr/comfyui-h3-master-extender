"""pi-H3 drift probes: split_b46_lora, dwd_norm_shift_scale / dwd_norm_var_scale / dwd_rgb_matrix, PIH3_DUMP_X0_DIR (CPU only, no ComfyUI).
Helpers are exec'd out of the engine source, as in test_pih3_adapter_opts.py."""
import contextlib, json, logging, math, os, re, sys, tempfile, types, unittest
from pathlib import Path
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "pdd_pure_engine.py").read_text()
NS = {}
if torch is not None:
    NS = {"contextlib": contextlib, "os": os, "re": re, "math": math, "torch": torch, "json": json, "_LOG": logging.getLogger("t"),
          "AUDIO_MOD_TAG": 2, "BLOCK_MOD_ORDER": ("shift", "scale", "gate", "shift", "scale", "gate"), "_PIH3_LINEAR_FALLBACK_WARNED": False}
    exec([l for l in SRC.splitlines() if l.startswith("FINAL_LAYER_PARTS = ")][0], NS)
    exec([l for l in SRC.splitlines() if l.startswith("PIH3_CONTEXT_SOURCES = ")][0], NS)
    NS["uf_overlap"] = types.SimpleNamespace(DEFAULT_HF_RADIUS=0.85, DEFAULT_HF_MAX=0.35)
    s0 = SRC.index("PIH3_SPLIT_B46_DEFAULT_LORAS = {"); e0 = SRC.index("\n\n\n", s0); exec(SRC[s0:e0], NS)
    for fn in ("parse_chain_overlap_stab", "_parse_block_set", "_parse_chroma", "parse_pih3_adapter_opts", "_pih3_outside_malloc_graph", "_pih3_get_attr", "_pih3_base_raw", "_pih3_minimax_helpers",
               "_pih3_is_quantized_tensor", "_pih3_mlp_chunk_size", "_pih3_linear_safe", "_pih3_pinned_copy", "_pih3_to_compute_device",
               "edit_pih3_dwd_norm_shift_var", "edit_pih3_dwd_rgb_matrix", "pih3_split_b46_lora_file", "pih3_resolve_split_b46_lora", "_pih3_is_final_step",
               "_pih3_load_b46_lora", "patch_pih3_split_b46_lora"):
        s = SRC.index(f"def {fn}("); e = SRC.index("\ndef ", s + 5); exec(SRC[s:e], NS)
P = NS.get("parse_pih3_adapter_opts")
COLOR_MEAN = (-0.03, -0.088, -0.188)
COLOR_STD = (0.458, 0.448, 0.45)


@unittest.skipIf(torch is None, "torch not installed")
class Parse(unittest.TestCase):
    def test_split_b46_lora(self):
        self.assertEqual(P('{"split_b46_lora": true}'), {"split_b46_lora": True})
        self.assertEqual(P('{"split_b46_lora": "pi-H3\\\\x.safetensors"}'), {"split_b46_lora": "pi-H3\\x.safetensors"})
        self.assertEqual(P('{"split_b46_lora": false}'), {})
        for bad in ('""', '"  "', "1", "[]", "{}"):
            with self.assertRaises(ValueError, msg=bad):
                P('{"split_b46_lora": %s}' % bad)

    def test_norm_scales(self):
        for k in ("dwd_norm_shift_scale", "dwd_norm_var_scale"):
            self.assertEqual(P('{"%s": 0.5}' % k), {k: 0.5})
            self.assertEqual(P('{"%s": 0}' % k), {k: 0.0})
            self.assertEqual(P('{"%s": 2}' % k), {k: 2.0})
            for bad in ("-0.01", "2.01", "true", '"0.5"', "NaN", "Infinity"):
                with self.assertRaises(ValueError, msg=f"{k}={bad}"):
                    P('{"%s": %s}' % (k, bad))

    def test_rgb_matrix(self):
        o = P('{"dwd_rgb_matrix": {"equalize_first_frame": true}}')["dwd_rgb_matrix"]
        self.assertEqual(o, {"M": [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], "d": [0.0, 0.0, 0.0], "equalize_first_frame": True})
        o = P('{"dwd_rgb_matrix": {"M": [[1,0,0],[0,2,0],[0,0,3]], "d": [0.1, 0, -0.1]}}')["dwd_rgb_matrix"]
        self.assertEqual(o["M"][1][1], 2.0); self.assertEqual(o["d"], [0.1, 0.0, -0.1]); self.assertFalse(o["equalize_first_frame"])
        for bad in ('{"M": [[1,0],[0,1]]}', '{"M": [[1,0,0],[0,1,0]]}', '{"M": "I"}', '{"M": [[1,0,0],[0,1,0],[0,0,NaN]]}',
                    '{"d": [0,0]}', '{"d": [0,0,Infinity]}', '{"d": 0}', '{"equalize_first_frame": 1}', '{"nope": 1}', '[]'):
            with self.assertRaises(ValueError, msg=bad):
                P('{"dwd_rgb_matrix": %s}' % bad)

    def test_default_lora_file_per_adapter(self):
        f = NS["pih3_split_b46_lora_file"]
        d15 = "pi_h3_1_5_%dstep_dwd_adapter_int8_convrot.safetensors"
        d10 = "pi_h3_%dstep_dwd_adapter_int8_convrot.safetensors"
        self.assertEqual(f(True, d15 % 4), "pi-H3\\minimax_pi_h3_1_5_4step_fl2va_pruned_rank_64_fp16.safetensors")
        self.assertEqual(f(True, d15 % 2), "pi-H3\\minimax_pi_h3_1_5_2step_fl2va_pruned_rank_64_fp16.safetensors")
        self.assertEqual(f(True, d10 % 4), "pi-H3\\minimax_pi_h3_4step_fl2va_pruned_rank_64_fp16.safetensors")
        self.assertEqual(f(True, d10 % 2), "pi-H3\\minimax_pi_h3_2step_fl2va_pruned_rank_64_fp16.safetensors")
        self.assertEqual(f("my.safetensors", "whatever"), "my.safetensors")
        for other in ("DWD_Ultraframe.safetensors", "something.safetensors", "", None, "pi_h3_1_5_3step_dwd.safetensors"):
            self.assertIsNone(f(True, other), other)


@contextlib.contextmanager
def _folder_paths(installed):
    stub = types.ModuleType("folder_paths")
    def get_full_path(kind, name):
        return "/loras/" + name if name in installed else None
    def get_full_path_or_raise(kind, name):
        p = get_full_path(kind, name)
        if p is None:
            raise FileNotFoundError(name)
        return p
    stub.get_full_path, stub.get_full_path_or_raise = get_full_path, get_full_path_or_raise
    old = sys.modules.get("folder_paths"); sys.modules["folder_paths"] = stub
    try:
        yield
    finally:
        if old is None:
            sys.modules.pop("folder_paths", None)
        else:
            sys.modules["folder_paths"] = old


@unittest.skipIf(torch is None, "torch not installed")
class GracefulSkip(unittest.TestCase):
    ADAPTER = "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"
    LORA = "pi-H3\\minimax_pi_h3_1_5_4step_fl2va_pruned_rank_64_fp16.safetensors"

    def test_installed_lora_is_resolved(self):
        with _folder_paths({self.LORA}):
            self.assertEqual(NS["pih3_resolve_split_b46_lora"](True, self.ADAPTER), "/loras/" + self.LORA)

    def test_missing_default_lora_warns_and_skips(self):
        with _folder_paths(set()), self.assertLogs("t", "WARNING") as cm:
            self.assertIsNone(NS["pih3_resolve_split_b46_lora"](True, self.ADAPTER))
        self.assertIn("minimax_pi_h3_1_5_4step_fl2va_pruned_rank_64_fp16.safetensors", cm.output[0])

    def test_unknown_or_ultraframe_adapter_warns_and_skips(self):
        for adapter in ("DWD_Ultraframe.safetensors", "mystery.safetensors"):
            with _folder_paths({self.LORA}), self.assertLogs("t", "WARNING") as cm:
                self.assertIsNone(NS["pih3_resolve_split_b46_lora"](True, adapter))
            self.assertIn("skipped", cm.output[0])

    def test_explicit_missing_file_still_raises(self):
        with _folder_paths(set()):
            with self.assertRaises(FileNotFoundError):
                NS["pih3_resolve_split_b46_lora"]("my_lora.safetensors", "DWD_Ultraframe.safetensors")
        with _folder_paths({"my_lora.safetensors"}):
            self.assertEqual(NS["pih3_resolve_split_b46_lora"]("my_lora.safetensors", "DWD_Ultraframe.safetensors"), "/loras/my_lora.safetensors")

    def test_apply_post_opts_skips_without_patching(self):
        src = SRC[SRC.index("def _apply_pih3_post_opts"):]
        body = src[:src.index("\ndef ", 5)]
        self.assertIn("pih3_resolve_split_b46_lora(opts[\"split_b46_lora\"], adapter_file)", body)
        self.assertIn("if _sb:", body)


@unittest.skipIf(torch is None, "torch not installed")
class NormShiftVar(unittest.TestCase):
    def test_shift_scaled_scale_mean_preserved_std_scaled(self):
        torch.manual_seed(0)
        H = 64
        sd = {"dwd_norm_out.linear.weight": torch.randn(2 * H, 8), "dwd_norm_out.linear.bias": torch.randn(2 * H)}
        orig = {k: v.clone() for k, v in sd.items()}
        NS["edit_pih3_dwd_norm_shift_var"](sd, 0.5, 0.72)
        W0, B0, W1, B1 = orig["dwd_norm_out.linear.weight"], orig["dwd_norm_out.linear.bias"], sd["dwd_norm_out.linear.weight"], sd["dwd_norm_out.linear.bias"]
        for _ in range(5):
            t = torch.randn(8)
            y0, y1 = W0 @ t + B0, W1 @ t + B1
            torch.testing.assert_close(y1[H:], 0.5 * y0[H:], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(y1[:H].mean(), y0[:H].mean(), rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(y1[:H].std(), 0.72 * y0[:H].std(), rtol=1e-5, atol=1e-6)

    def test_identity_and_missing_key(self):
        W = torch.randn(32, 8); sd = {"dwd_norm_out.linear.weight": W.clone()}
        NS["edit_pih3_dwd_norm_shift_var"](sd, 1.0, 1.0)
        torch.testing.assert_close(sd["dwd_norm_out.linear.weight"], W)       # no bias key: weight-only edit works
        self.assertEqual(NS["edit_pih3_dwd_norm_shift_var"]({}, 0.5, 0.5), {})


def _dwd_sd(K=7, D=12, seed=1, ff_gain=(1.3, 0.8, 1.1)):
    g = torch.Generator().manual_seed(seed)
    Wp = torch.randn(3 * K, D, generator=g)
    Wf = torch.randn(3 * K, D, generator=g).view(3, K, D) * torch.tensor(ff_gain)[:, None, None]
    return {"dwd_pixel_refiner.proj_out.weight": Wp, "dwd_pixel_refiner.proj_out.bias": torch.randn(3 * K, generator=g),
            "dwd_pixel_refiner.first_frame_proj_out.weight": Wf.reshape(3 * K, D).contiguous(),
            "dwd_pixel_refiner.first_frame_proj_out.bias": torch.randn(3 * K, generator=g)}


def _rgb(W, B, f, K):
    y = (W @ f + B).view(3, K)
    a = 0.5 * torch.tensor(COLOR_STD, dtype=torch.float64)[:, None]
    b0 = 0.5 * (torch.tensor(COLOR_MEAN, dtype=torch.float64) + 1.0)[:, None]
    return a * y.double() + b0                      # RGB in [0, 1] before the clamp


@unittest.skipIf(torch is None, "torch not installed")
class RgbMatrix(unittest.TestCase):
    def _check(self, M, d):
        K, D = 7, 12
        sd = _dwd_sd(K, D); orig = {k: v.clone() for k, v in sd.items()}
        NS["edit_pih3_dwd_rgb_matrix"](sd, M, d, False)
        Mt, dt = torch.tensor(M, dtype=torch.float64), torch.tensor(d, dtype=torch.float64)[:, None]
        for p in ("proj_out", "first_frame_proj_out"):
            for _ in range(3):
                f = torch.randn(D)
                before = _rgb(orig[f"dwd_pixel_refiner.{p}.weight"], orig[f"dwd_pixel_refiner.{p}.bias"], f, K)
                after = _rgb(sd[f"dwd_pixel_refiner.{p}.weight"], sd[f"dwd_pixel_refiner.{p}.bias"], f, K)
                torch.testing.assert_close(after, Mt @ before + dt, rtol=1e-4, atol=1e-5)

    def test_general_matrix(self):
        self._check([[0.9, 0.05, 0.0], [0.1, 1.1, -0.05], [0.0, 0.02, 0.8]], [0.03, -0.02, 0.01])

    def test_identity_is_a_noop(self):
        self._check([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0])

    def test_matches_rgb_fold_for_contrast_and_lift(self):
        sd1, sd2 = _dwd_sd(), _dwd_sd()
        NS["edit_pih3_dwd_rgb_matrix"](sd1, [[0.9, 0, 0], [0, 0.9, 0], [0, 0, 0.9]], [0.5 - 0.45 + 0.02] * 3, False)
        s = SRC.index("def edit_pih3_dwd_rgb_fold("); e = SRC.index("\ndef ", s + 5); ns2 = dict(NS); exec(SRC[s:e], ns2)
        ns2["edit_pih3_dwd_rgb_fold"](sd2, contrast=0.9, lift=0.02, sat=1.0)
        for k in sd1:
            torch.testing.assert_close(sd1[k], sd2[k], rtol=1e-4, atol=1e-5)

    def test_equalize_first_frame(self):
        K, D = 7, 12
        sd = _dwd_sd(K, D); orig = {k: v.clone() for k, v in sd.items()}
        norms = lambda W: W.view(3, K, D).norm(dim=-1).mean(dim=-1)
        self.assertGreater(float((norms(sd["dwd_pixel_refiner.first_frame_proj_out.weight"]) / norms(sd["dwd_pixel_refiner.proj_out.weight"]) - 1).abs().max()), 0.1)
        NS["edit_pih3_dwd_rgb_matrix"](sd, None, None, True)       # identity M: only the equalisation acts, on the weight
        torch.testing.assert_close(norms(sd["dwd_pixel_refiner.first_frame_proj_out.weight"]), norms(orig["dwd_pixel_refiner.proj_out.weight"]), rtol=1e-3, atol=1e-5)
        torch.testing.assert_close(sd["dwd_pixel_refiner.proj_out.weight"], orig["dwd_pixel_refiner.proj_out.weight"], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(sd["dwd_pixel_refiner.first_frame_proj_out.bias"], orig["dwd_pixel_refiner.first_frame_proj_out.bias"], rtol=1e-4, atol=1e-5)

    def test_equalize_then_matrix_applies_the_same_affine_to_both(self):
        K, D = 7, 12
        M, d = [[0.95, 0.02, 0], [0, 1.0, 0.03], [0.01, 0, 0.9]], [0.02, 0.0, -0.01]
        sd = _dwd_sd(K, D); ref = {k: v.clone() for k, v in sd.items()}
        NS["edit_pih3_dwd_rgb_matrix"](ref, None, None, True)       # equalised, no colour change
        NS["edit_pih3_dwd_rgb_matrix"](sd, M, d, True)
        Mt, dt = torch.tensor(M, dtype=torch.float64), torch.tensor(d, dtype=torch.float64)[:, None]
        f = torch.randn(D)
        for p in ("proj_out", "first_frame_proj_out"):
            before = _rgb(ref[f"dwd_pixel_refiner.{p}.weight"], ref[f"dwd_pixel_refiner.{p}.bias"], f, K)
            after = _rgb(sd[f"dwd_pixel_refiner.{p}.weight"], sd[f"dwd_pixel_refiner.{p}.bias"], f, K)
            torch.testing.assert_close(after, Mt @ before + dt, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- split_b46_lora
H, FF, R, NB = 16, 24, 4, 50


class Adaln(nn.Module):
    def __init__(self):
        super().__init__() if torch is not None else None
        self.linear = nn.Linear(8, 6 * H)

    def forward(self, t_emb):
        y = self.linear(F.silu(t_emb)).reshape(t_emb.shape[0], 6 * H)
        return y.chunk(6, dim=-1)


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.v = nn.Linear(H, H, bias=False)
        self.out_proj = nn.Linear(H, H, bias=True)

    def forward(self, h, rope_freqs=None, transformer_options=None):
        return self.out_proj(torch.tanh(self.v(h)))


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(H, 2 * FF, bias=False)
        self.fc2 = nn.Linear(FF, H, bias=False)

    def forward(self, h):
        g, u = self.fc1(h).chunk(2, dim=-1)
        return self.fc2(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.adaln_proj, self.attn, self.mlp = Adaln(), Attn(), Mlp()
        self.norm1, self.norm2 = nn.LayerNorm(H, elementwise_affine=False), nn.LayerNorm(H, elementwise_affine=False)

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        attn_fn = self.attn if attention is None else attention
        sm, sc, gm, sm2, sc2, gm2 = self.adaln_proj(t_emb)
        h = self.norm1(x) * (1 + sc[0]) + sm[0]
        x = x + attn_fn(h, rope_freqs=rope_freqs, transformer_options=transformer_options) * gm[0]
        h = self.norm2(x) * (1 + sc2[0]) + sm2[0]
        return x + self.mlp(h) * gm2[0]


class DM(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(NB))


class Patcher:
    def __init__(self, dm):
        self.model = types.SimpleNamespace(diffusion_model=dm)
        self.object_patches = {}

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj

    def apply(self):
        dm = self.model.diffusion_model
        for name, fn in self.object_patches.items():
            parts = name.split(".")[1:]
            cur = dm
            for p in parts[:-1]:
                cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
            setattr(cur, parts[-1], fn)


def _half(t):
    return t.half().float()          # the pinned base copies are fp16: keep every synthetic weight exactly fp16-representable


@unittest.skipIf(torch is None, "torch not installed")
class SplitB46(unittest.TestCase):
    def setUp(self):
        # other test modules leave half-built fake `comfy` modules in sys.modules; the helpers under test must see "no ComfyUI"
        self._comfy = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "comfy" or k.startswith("comfy.")}
        self.addCleanup(sys.modules.update, self._comfy)

    @classmethod
    def setUpClass(cls):
        from safetensors.torch import save_file
        torch.manual_seed(0)
        cls.dm = DM()
        with torch.no_grad():
            for p in cls.dm.parameters():
                p.copy_(_half(torch.randn_like(p) * 0.3))
        cls.base = {k: v.clone() for k, v in cls.dm.state_dict().items()}
        cls.lora = {}
        for n in range(46, 50):
            pre = f"diffusion_model.blocks.{n}." if n % 2 == 0 else f"blocks.{n}."     # both prefixes are exercised
            cls.lora[pre + "adaln_proj.linear.diff"] = _half(torch.randn(6 * H, 8) * 0.1).half()
            for layer, (o, i) in {"attn.out_proj": (H, H), "mlp.fc1": (2 * FF, H), "mlp.fc2": (H, FF)}.items():
                cls.lora[pre + f"{layer}.lora_A.weight"] = _half(torch.randn(R, i) * 0.2).half()
                cls.lora[pre + f"{layer}.lora_B.weight"] = _half(torch.randn(o, R) * 0.2).half()
        cls.lora["diffusion_model.blocks.3.mlp.fc1.lora_A.weight"] = torch.zeros(R, H).half()   # outside 46-49: must be ignored
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.tmp.name, "l.safetensors")
        save_file(cls.lora, cls.path)
        # the "1.5 DWD" weights of blocks 46-49 (full-rank, different from base + LoRA), put in place AFTER the base was captured
        cls.dwd = {}
        for n in range(46, 50):
            for k in ("adaln_proj.linear.weight", "adaln_proj.linear.bias", "attn.out_proj.weight", "attn.out_proj.bias", "mlp.fc1.weight", "mlp.fc2.weight"):
                cls.dwd[f"blocks.{n}.{k}"] = _half(torch.randn_like(cls.base[f"blocks.{n}.{k}"]) * 0.3)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _fresh(self, wrap_prev=None):
        dm = DM(); dm.load_state_dict(self.base)
        p = Patcher(dm)
        if wrap_prev:
            wrap_prev(p)
        NS["patch_pih3_split_b46_lora"](p, self.path)
        with torch.no_grad():                       # ModelPatcher.patch_model: the adapter's weights replace the base's
            dm.load_state_dict({**dm.state_dict(), **self.dwd})
        p.apply()
        return dm, p

    def _reference(self, n):
        """What a block 46-49 must compute on a pre-final step: base weights + the LoRA, in plain torch."""
        ref = Block(); ref.load_state_dict({k[len(f"blocks.{n}."):]: v for k, v in self.base.items() if k.startswith(f"blocks.{n}.")})
        pre = f"diffusion_model.blocks.{n}." if n % 2 == 0 else f"blocks.{n}."
        L = lambda k: self.lora[pre + k].float()
        with torch.no_grad():
            ref.adaln_proj.linear.weight += L("adaln_proj.linear.diff")
            for layer, mod in (("attn.out_proj", ref.attn.out_proj), ("mlp.fc1", ref.mlp.fc1), ("mlp.fc2", ref.mlp.fc2)):
                mod.weight += L(f"{layer}.lora_B.weight") @ L(f"{layer}.lora_A.weight")
        return ref

    def _opts(self, final):
        ss = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
        return {"sigmas": ss[-2:-1].clone() if final else ss[1:2].clone(), "sample_sigmas": ss}

    def _inputs(self):
        torch.manual_seed(5)
        return torch.randn(10, H), torch.randn(1, 8), [(0, 10, 0)]

    def test_is_final_step_logic(self):
        f = NS["_pih3_is_final_step"]
        self.assertTrue(f(self._opts(True))); self.assertFalse(f(self._opts(False)))
        self.assertTrue(f({})); self.assertTrue(f({"sigmas": torch.tensor([0.5])})); self.assertTrue(f(None))

    def test_prefinal_steps_run_base_plus_lora_in_blocks_46_49_only(self):
        dm, _ = self._fresh()
        x, t, seg = self._inputs()
        for n in range(46, 50):
            ref = self._reference(n)
            with torch.no_grad():
                want = ref(x.clone(), t, seg, None)
                for s in (0, 1, 2):   # steps 1-3
                    o = self._opts(False); o["sigmas"] = torch.tensor([[0.9, 0.5, 0.2][s]])
                    got = dm.blocks[n](x.clone(), t, seg, None, transformer_options=o)
                    torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3)
        # blocks 0-45 carry no wrapper at all
        self.assertTrue(all("forward" not in vars(dm.blocks[n]) for n in range(46)))
        self.assertTrue(all("forward" in vars(dm.blocks[n]) for n in range(46, 50)))

    def test_pre_final_differs_from_the_dwd_weights(self):
        dm, _ = self._fresh(); x, t, seg = self._inputs()
        with torch.no_grad():
            pre = dm.blocks[46](x.clone(), t, seg, None, transformer_options=self._opts(False))
            fin = dm.blocks[46](x.clone(), t, seg, None, transformer_options=self._opts(True))
        self.assertGreater(float((pre - fin).abs().max()), 1e-2)

    def test_final_step_is_bit_for_bit_the_dwd_adapter(self):
        dm, _ = self._fresh(); x, t, seg = self._inputs()
        stock = DM(); sd = dict(self.base); sd.update(self.dwd); stock.load_state_dict(sd)
        for n in range(46, 50):
            with torch.no_grad():
                want = stock.blocks[n](x.clone(), t, seg, None, transformer_options=self._opts(True))
                got = dm.blocks[n](x.clone(), t, seg, None, transformer_options=self._opts(True))
                nopts = dm.blocks[n](x.clone(), t, seg, None)   # no sigmas -> DWD
                want_n = stock.blocks[n](x.clone(), t, seg, None)
            self.assertTrue(torch.equal(got, want)); self.assertTrue(torch.equal(nopts, want_n))

    def test_wraps_an_existing_forward_patch_on_the_final_step(self):
        calls = []

        def pre_patch(p):
            blk = p.model.diffusion_model.blocks[47]
            orig = blk.forward

            def token_mlp_forward(x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
                calls.append(1)
                return orig(x, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options) + 1.0
            p.add_object_patch("diffusion_model.blocks.47.forward", token_mlp_forward)
        dm, p = self._fresh(pre_patch); x, t, seg = self._inputs()
        with torch.no_grad():
            fin = dm.blocks[47](x.clone(), t, seg, None, transformer_options=self._opts(True))
            pre = dm.blocks[47](x.clone(), t, seg, None, transformer_options=self._opts(False))
            plain = dm.blocks[46](x.clone(), t, seg, None, transformer_options=self._opts(True))
        self.assertEqual(len(calls), 1)                  # final step goes through the earlier wrapper, pre-final steps do not
        torch.testing.assert_close(pre, self._reference(47)(x.clone(), t, seg, None), rtol=2e-3, atol=2e-3)
        self.assertGreater(float((fin - pre).abs().mean()), 0.5)

    def test_step13_state_is_reset_when_attention_raises(self):
        dm, _ = self._fresh(); x, t, seg = self._inputs()
        blk = dm.blocks[46]

        def boom(h, rope_freqs=None, transformer_options=None):
            self.assertTrue(blk.attn.out_proj.forward.__closure__ is not None)
            raise RuntimeError("attn failed")
        with self.assertRaises(RuntimeError):
            blk(x.clone(), t, seg, None, transformer_options=self._opts(False), attention=boom)
        # afterwards out_proj / adaln_proj behave as the DWD weights again (not LoRA, not base)
        y = torch.randn(3, H)
        torch.testing.assert_close(blk.attn.out_proj(y), F.linear(y, self.dwd["blocks.46.attn.out_proj.weight"], self.dwd["blocks.46.attn.out_proj.bias"]))
        te = torch.randn(1, 8)
        torch.testing.assert_close(blk.adaln_proj.linear(te), F.linear(te, self.dwd["blocks.46.adaln_proj.linear.weight"], self.dwd["blocks.46.adaln_proj.linear.bias"]))

    def test_mlp_chunking_is_equivalent_and_weights_move_once(self):
        dm, _ = self._fresh()
        torch.manual_seed(9)
        n_tok = 1300                                               # 3 chunks at the 512 minimum
        x, t, seg = torch.randn(n_tok, H), torch.randn(1, 8), [(0, n_tok, 0)]
        opts = self._opts(False)
        with torch.no_grad():
            os.environ.pop("PIH3_TOKEN_MLP_CHUNK", None)
            whole = dm.blocks[48](x.clone(), t, seg, None, transformer_options=opts)       # 8192: one chunk
            moved = []
            real = NS["_pih3_to_compute_device"]
            NS["_pih3_to_compute_device"] = lambda tt, dev, cdt: (moved.append(tuple(tt.shape)), real(tt, dev, cdt))[1]
            os.environ["PIH3_TOKEN_MLP_CHUNK"] = "512"
            try:
                chunked = dm.blocks[48](x.clone(), t, seg, None, transformer_options=opts)
            finally:
                os.environ.pop("PIH3_TOKEN_MLP_CHUNK", None); NS["_pih3_to_compute_device"] = real
        torch.testing.assert_close(chunked, whole, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(chunked, self._reference(48)(x.clone(), t, seg, None), rtol=2e-2, atol=1e-2)   # fp16-rounded adaln (base+diff) vs fp32 reference
        self.assertEqual(moved.count((2 * FF, H)), 1)              # fc1 once for 3 chunks
        self.assertEqual(moved.count((H, FF)), 1)                  # fc2 once for 3 chunks

    def test_alpha_scales_by_alpha_over_rank(self):
        from safetensors.torch import save_file
        lora = dict(self.lora)
        lora["diffusion_model.blocks.46.mlp.fc2.alpha"] = torch.tensor(2.0)    # rank 4 -> scale 0.5
        path = os.path.join(self.tmp.name, "alpha.safetensors"); save_file(lora, path)
        loaded = NS["_pih3_load_b46_lora"](path, (46, 47))
        self.assertEqual(loaded[46]["mlp.fc2"][2], 0.5); self.assertEqual(loaded[46]["mlp.fc1"][2], 1.0); self.assertEqual(loaded[47]["mlp.fc2"][2], 1.0)

    def test_missing_tensors_raise(self):
        from safetensors.torch import save_file
        path = os.path.join(self.tmp.name, "bad.safetensors")
        save_file({k: v for k, v in self.lora.items() if "blocks.49.mlp.fc2.lora_B" not in k}, path)
        with self.assertRaises(ValueError):
            NS["_pih3_load_b46_lora"](path, (46, 47, 48, 49))


class Wiring(unittest.TestCase):
    """Source-level checks for the pieces that need ComfyUI to run."""
    def test_dump_x0_is_opt_in_and_guarded(self):
        i = SRC.index('x0_prev = sampled_p1.pop("_x0_prev"')
        seg = SRC[i:i + 1400]
        self.assertIn('os.environ.get("PIH3_DUMP_X0_DIR")', seg)
        self.assertIn('x0_prev.detach().cpu().to(torch.float16)', seg)
        self.assertIn('f"clip_{clip_index + 1:02d}_x0.pt"', seg)
        self.assertIn("except Exception as exc", seg)
        self.assertIn("if x0_prev is not None else None", seg)

    def test_split_is_applied_after_token_mlps_and_inputs_are_hooked(self):
        a = SRC.index("def _apply_pih3_post_opts")
        body = SRC[a:SRC.index("\ndef ", a + 5)]
        self.assertLess(body.index("patch_pih3_token_mlps"), body.index("patch_pih3_split_b46_lora"))
        self.assertIn("edit_pih3_dwd_norm_shift_var(dwd_sd", SRC)
        self.assertIn("edit_pih3_dwd_rgb_matrix(dwd_sd", SRC)

    def test_production_recipes_wire_the_winner(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("pih3_recipes", ROOT / "pih3_recipes.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        self.assertFalse([n for n in m.PIH3_RECIPES if "probe_" in n or n.startswith("PROBE")])
        chain = json.loads(m.PIH3_RECIPES["1.5 DWD 4-step clean audio + chainable (opt_v1_chain)"])
        fold = json.loads(m.PIH3_RECIPES["1.5 DWD 4-step clean audio + chainable NSFW / high-contrast (opt_v1_chain_fold)"])
        for o in (chain, fold):
            self.assertEqual(o["context_source"], "x0_prev"); self.assertIs(o["split_b46_lora"], True)
            if torch is not None:
                P(json.dumps(o))
        self.assertNotIn("dwd_rgb_fold", chain)
        self.assertEqual(fold["dwd_rgb_fold"], {"contrast": 0.96, "lift": 0.0, "sat": 0.96})


if __name__ == "__main__":
    unittest.main()
