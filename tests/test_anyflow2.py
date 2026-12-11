"""AnyFlow 2.0 accel mode (NVlabs/AnyFlow, branch anyflow2-comfyui): accel-mode list, validation, pass-1 preparation, UltraFrame refine isolation.

The modules use package-relative imports, so (like the other tests) the pieces under test are pulled out of the source with `ast`."""
import ast
import contextvars
import collections
import inspect
import os
import json
import logging
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = (ROOT / "pdd_pure_engine.py").read_text(encoding="utf-8")
NODE_SRC = (ROOT / "master_node.py").read_text(encoding="utf-8")
LORA = "h3\\AnyFlow2-H3-Ref2VA-33B-4step.pt"
T2VA = "h3\\AnyFlow2-H3-T2VA-33B-4step.pt"
LOG = logging.getLogger("test_anyflow2")


def _module_names(tree, consts=(), funcs=()):
    return [n for n in tree.body
            if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in consts for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name in funcs)]


def _engine_ns(extra_ns=None):
    tree = ast.parse(ENGINE_SRC)
    ns = {"sys": sys, "_LOG": LOG, "nodes": types.SimpleNamespace(NODE_CLASS_MAPPINGS={}), "PASS2_ENGINE_PIH3": "pi-H3 refine (DWD, no VAE decode)"}
    ns.update(extra_ns or {})
    body = _module_names(tree, ("ANYFLOW2_ACCEL_MODE", "ANYFLOW2_LORA", "ANYFLOW2_SHIFT_AUDIO", "ANYFLOW2_NODES", "ANYFLOW2_INSTALL_HINT"),
                         ("anyflow2_missing_nodes", "anyflow2_mode_for", "_safe_get_output", "_ensure_anyflow2_positional_options_fix", "anyflow2_pass2_sigmas"))
    exec(compile(ast.Module(body=body, type_ignores=[]), "pdd_pure_engine.py", "exec"), ns)
    return ns


def _methods(ns, *names):
    tree = ast.parse(ENGINE_SRC)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {m.name for m in methods} == set(names)
    stub = ast.ClassDef(name="Engine", bases=[], keywords=[], body=methods, decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[stub], type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)
    return ns["Engine"]


class FakeModel:
    def __init__(self, tag="m"):
        self.tag = tag


class Recorder:
    """Stand-ins for the AnyFlow ComfyUI nodes + SigmaShift, recording every call in order."""

    def __init__(self):
        self.calls = []
        rec = self

        class Loader:
            def load(self, model, lora, strength):
                rec.calls.append(("load", model.tag, lora, strength))
                return (FakeModel(model.tag + "+af"),)

        class Sigmas:
            def sigmas(self, steps, mode):
                rec.calls.append(("sigmas", steps, mode))
                return ([1.0, 0.75, 0.5, 0.25, 0.0],)

        self.mappings = {"AnyFlow2LoraLoader": Loader, "AnyFlow2Sigmas": Sigmas}


class AcceleratorModes(unittest.TestCase):
    def test_constants_and_mode_detection(self):
        ns = _engine_ns()
        self.assertEqual(ns["ANYFLOW2_ACCEL_MODE"], "AnyFlow 2.0")
        self.assertEqual(ns["ANYFLOW2_LORA"], LORA)
        self.assertEqual(ns["anyflow2_mode_for"](LORA), "ref2va")
        self.assertEqual(ns["anyflow2_mode_for"](T2VA), "t2va")
        self.assertEqual(ns["anyflow2_mode_for"](T2VA.upper()), "t2va")
        self.assertEqual(ns["anyflow2_mode_for"](None), "ref2va")
        self.assertIn("git clone -b anyflow2-comfyui https://github.com/NVlabs/AnyFlow", ns["ANYFLOW2_INSTALL_HINT"])

    def test_accel_modes_append_only(self):
        tree = ast.parse(NODE_SRC)
        assign = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "ACCEL_MODES")
        ns = {}
        exec(compile(ast.Module(body=[assign], type_ignores=[]), "master_node.py", "exec"), ns)
        modes = ns["ACCEL_MODES"]
        self.assertEqual(modes[:8], ["Turbo LoRA", "HyperFlow Flash (GGUF)", "Pika → Flash hand-off", "Base + CFG (undistilled)",
                                     "CFG → Pika hand-off", "HyperFlow 8-step", "HyperFlow 8-step · dual sampling", "pi-H3 (FL2VA adapter)"])
        self.assertEqual(modes[6], "HyperFlow 8-step · dual sampling", "DUAL_SAMPLING_ACCEL_MODE = ACCEL_MODES[6] must not shift")
        self.assertEqual(modes[-1], "AnyFlow 2.0")
        self.assertEqual(len(modes), 9)
        self.assertIn("DUAL_SAMPLING_ACCEL_MODE = ACCEL_MODES[6]", NODE_SRC)
        self.assertEqual(_engine_ns()["ANYFLOW2_ACCEL_MODE"], modes[-1])

    def test_engine_flags(self):
        self.assertIn("self.anyflow2_mode = self.accel_mode == ANYFLOW2_ACCEL_MODE", ENGINE_SRC)
        self.assertIn("or self.cfg_mode or self.cfg_handoff_mode or self.anyflow2_mode)", ENGINE_SRC)


class ValidateInputs(unittest.TestCase):
    @staticmethod
    def validate():
        tree = ast.parse(NODE_SRC)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and any(isinstance(m, ast.FunctionDef) and m.name == "VALIDATE_INPUTS" for m in n.body))
        fn = next(m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "VALIDATE_INPUTS")
        ns = {"_LOG": LOG, "ANYFLOW2_ACCEL_MODE": "AnyFlow 2.0", "PIH3_RECIPES": {}, "PIH3_RECIPE_ALIASES": {}, "PIH3_VERSIONS": ["1.0 DWD"],
              "PIH3_VERSION_DEFAULT": "1.0 DWD", "pih3_steps_for": lambda v: (2, 4), "HANDOFF_ACCEL_MODE": "Pika → Flash hand-off",
              "CFG_HANDOFF_ACCEL_MODE": "CFG → Pika hand-off", "FLASH_ACCEL_MODE": "HyperFlow Flash (GGUF)", "PIH3_ACCEL_MODE": "pi-H3 (FL2VA adapter)",
              "PASS2_ENGINES": ["LoRA refine"], "PASS2_ENGINE_PIH3": "pi-H3 refine (DWD, no VAE decode)",
              "HYPERFLOW_ACCEL_MODE": "HyperFlow 8-step", "SEMANTIC_BRIDGE_RETIRED": {},
              "folder_paths": types.SimpleNamespace(get_filename_list=lambda kind: ["h3\\pika.safetensors", LORA]),
              "classmethod": classmethod}
        acc = ast.parse(NODE_SRC)
        for n in _module_names(acc, ("ACCEL_MODES",), ("is_legacy_accel_mode", "normalize_accel_mode", "is_hyperflow_accel_mode")):
            exec(compile(ast.Module(body=[n], type_ignores=[]), "master_node.py", "exec"), ns)
        fn.decorator_list = []
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), "master_node.py", "exec"), ns)
        return lambda **kw: ns["VALIDATE_INPUTS"](None, **kw)

    def test_accepts_anyflow2_with_a_lora(self):
        v = self.validate()
        self.assertIs(v(accel_mode="AnyFlow 2.0", turbo_lora=LORA), True)

    def test_rejects_anyflow2_without_a_lora(self):
        v = self.validate()
        self.assertIn("AnyFlow 2.0 needs a turbo_lora", v(accel_mode="AnyFlow 2.0", turbo_lora="none"))
        self.assertIsInstance(v(accel_mode="AnyFlow 2.0", turbo_lora=""), str)      # "" is caught by the generic loras check first

    def test_other_modes_unaffected_and_unknown_mode_rejected(self):
        v = self.validate()
        self.assertIs(v(accel_mode="Turbo LoRA", turbo_lora="none"), True)
        self.assertIsInstance(v(accel_mode="AnyFlow 3.0", turbo_lora=LORA), str)

    def test_execute_requires_lora_and_nodes(self):
        self.assertIn("if accel_mode == ANYFLOW2_ACCEL_MODE:", NODE_SRC)
        self.assertIn("anyflow2_missing_nodes()", NODE_SRC)
        self.assertIn("ANYFLOW2_INSTALL_HINT", NODE_SRC)


class PrepareModel(unittest.TestCase):
    def engine(self, rec, lora=LORA, steps="4", mappings=None):
        ns = _engine_ns({"nodes": types.SimpleNamespace(NODE_CLASS_MAPPINGS=rec.mappings if mappings is None else mappings)})
        ns["MiniMaxH3SigmaShift"] = types.SimpleNamespace(execute=lambda model, shift_video, shift_audio: (
            rec.calls.append(("shift", shift_video, shift_audio)) or (FakeModel(model.tag + "+shift"),)))
        Engine = _methods(ns, "initialize_model", "_prepare_anyflow2_model", "_apply_sigma_shift")
        e = Engine()
        e.prepared_model = None
        e.cfg_mode = e.cfg_handoff_mode = False
        e.turbo_mode = e.anyflow2_mode = True
        e.flash_mode = e.pih3_mode = False
        e.turbo_lora, e.turbo_lora_strength, e.turbo_steps = lora, 1.0, steps
        e.shift_video, e.shift_audio = 12.0, 3.0
        e.sampler_name, e.scheduler_name = "euler", "simple"
        e.raw_model = FakeModel("raw")
        e._finish_model = lambda model, **kw: (rec.calls.append(("finish", model.tag, kw)) or FakeModel(model.tag + "+sparse"))
        return e

    def test_ref2va_prepare_order_shift_loader_sigmas_then_sparse_attention(self):
        rec = Recorder()
        e = self.engine(rec)
        model, sigmas = e.initialize_model()
        self.assertEqual(rec.calls, [
            ("shift", 12.0, 3.0),
            ("load", "raw+shift", LORA, 1.0),
            ("sigmas", 4, "ref2va"),
            ("finish", "raw+shift+af", {"tst": True}),
        ])
        self.assertEqual(model.tag, "raw+shift+af+sparse", "the model that gets Sol-Attn is the AnyFlow-patched one")
        self.assertEqual(len(sigmas), 5)
        self.assertEqual(e.accel_model.tag, "raw+shift+af")

    def test_t2va_checkpoint_selects_t2va_sigmas(self):
        rec = Recorder()
        self.engine(rec, lora=T2VA).initialize_model()
        self.assertIn(("sigmas", 4, "t2va"), rec.calls)

    def test_audio_shift_is_3_even_if_the_engine_shift_differs(self):
        rec = Recorder()
        e = self.engine(rec)
        e.shift_audio = 6.0                                   # an UltraFrame-version engine value must not leak into AnyFlow pass 1
        e.initialize_model()
        self.assertEqual(rec.calls[0], ("shift", 12.0, 3.0))

    def test_missing_nodes_give_an_install_hint(self):
        rec = Recorder()
        e = self.engine(rec, mappings={"AnyFlow2Sigmas": rec.mappings["AnyFlow2Sigmas"]})
        with self.assertRaises(RuntimeError) as cm:
            e._prepare_anyflow2_model(FakeModel())
        self.assertIn("AnyFlow2LoraLoader", str(cm.exception))
        self.assertIn("git clone -b anyflow2-comfyui https://github.com/NVlabs/AnyFlow", str(cm.exception))

    def test_no_lora_is_an_error(self):
        rec = Recorder()
        e = self.engine(rec, lora=None)
        with self.assertRaises(ValueError):
            e._prepare_anyflow2_model(FakeModel())

    def test_dispatch_precedes_the_plain_turbo_branch(self):
        self.assertLess(ENGINE_SRC.index("elif self.anyflow2_mode:\n            accelerated, sigmas_p1"),
                        ENGINE_SRC.index("elif self.turbo_mode:\n            accelerated, sigmas_p1"))


class Pass2Sigmas(unittest.TestCase):
    """AnyFlow 2.0 pass 2 (LoRA refine, no pass-2 LoRA) slices the tail of AnyFlow's own pass-1 grid."""

    GRID = [1.0, 0.9667, 0.9057, 0.7059, 0.0]

    def engine(self, lora=None, refine=False):
        ns = _engine_ns({"pih3_missing_pack_error": lambda: RuntimeError("no pack"),
                         "dual_pass2_sigmas": lambda *a: None, "dual_split_index": lambda *a: 0,
                         "hyperflow_tail_sigmas": lambda *a: "hyperflow", "pih3_tail_sigmas": lambda s, n: [0.5, 0.0],
                         "pih3_sigmas": lambda *a: "grid"})
        ns["nodes"] = types.SimpleNamespace(NODE_CLASS_MAPPINGS={"pi-Flow Scheduler": object})
        Engine = _methods(ns, "_pass2_sigmas", "_pass2_lora_active")
        e = Engine()
        e.anyflow2_mode, e.turbo_mode, e.dual_active = True, True, False
        e.flash_mode = e.hyperflow_mode = e.pih3_mode = False
        e.pih3_refine, e.pih3_refine_steps, e.pih3_refine_tail, e.pih3_version = refine, 4, 1, "UltraFrame DWD (Ref2VA)"
        e.turbo_steps, e.pass1_sigmas, e.shift_video = "4", list(self.GRID), 12.0
        e.pass2_lora, e.pass2_steps, e.pass2_lora_mode = lora, 4, "replace"
        e.delegated = []
        e._pass2_basic_sigmas = lambda model, tail, denoise: e.delegated.append((tail, denoise)) or "basic"
        return e

    def test_quarter_denoise_is_the_last_step(self):
        e = self.engine()
        self.assertEqual(e._pass2_sigmas(None, 0.25), [0.7059, 0.0])
        self.assertEqual(e.delegated, [])

    def test_half_denoise_is_the_last_two_steps(self):
        self.assertEqual(self.engine()._pass2_sigmas(None, 0.50), [0.9057, 0.7059, 0.0])

    def sigmas(self, d, grid=None, steps=4):
        return _engine_ns()["anyflow2_pass2_sigmas"](list(grid or self.GRID), steps, d, shift_video=12.0)

    def test_grid_slices_are_unchanged_at_and_above_one_step(self):
        for d, want in ((0.25, [0.7059, 0.0]), (0.5, [0.9057, 0.7059, 0.0]), (0.75, [0.9667, 0.9057, 0.7059, 0.0]), (1.0, self.GRID)):
            self.assertEqual(self.sigmas(d), want, d)

    def test_continuity_at_the_one_step_boundary(self):
        just_below = self.sigmas(0.2499)
        self.assertEqual(len(just_below), 2)
        self.assertAlmostEqual(just_below[0], 0.7059, delta=2e-3)
        self.assertLess(just_below[0], 0.7059)
        self.assertEqual(self.sigmas(0.25), [0.7059, 0.0])

    def test_sweet_spot_values(self):
        for d, want in ((0.17, 0.6054), (0.12, 0.5106)):
            tail = self.sigmas(d)
            self.assertEqual(len(tail), 2)
            self.assertLess(abs(tail[0] - want), 1e-3, (d, tail))
            self.assertEqual(tail[1], 0.0)

    def test_strictly_monotonic_below_one_step(self):
        firsts = [self.sigmas(d)[0] for d in (0.05, 0.10, 0.15, 0.17, 0.20, 0.25)]
        self.assertEqual(firsts, sorted(set(firsts)), firsts)
        self.assertTrue(all(0.0 < f <= 0.7059 for f in firsts))

    def test_other_step_counts_use_their_own_one_step_boundary(self):
        grid8 = [1.0, 0.99, 0.98, 0.96, 0.92, 0.83, 0.70, 0.47, 0.0]
        self.assertEqual(self.sigmas(0.125, grid8, 8), [0.47, 0.0])          # exactly 1/8: the grid step
        sub = self.sigmas(0.0625, grid8, 8)
        self.assertLess(sub[0], 0.47)

    def test_dtype_and_device_are_kept_for_tensors(self):
        class FakeTensorLike(list):
            dtype, device = "bf16", "cuda:0"
        made = []
        ns = _engine_ns()
        ns["torch"] = types.SimpleNamespace(tensor=lambda v, dtype=None, device=None: made.append((v, dtype, device)) or "tensor")
        out = ns["anyflow2_pass2_sigmas"](FakeTensorLike(self.GRID), 4, 0.17)
        self.assertEqual(out, "tensor")
        self.assertEqual((made[0][1], made[0][2]), ("bf16", "cuda:0"))
        self.assertLess(abs(made[0][0][0] - 0.6054), 1e-3)

    def test_engine_calls_the_helper_and_logs_the_continuous_sub_tail(self):
        e = self.engine()
        with self.assertLogs("test_anyflow2", level="INFO") as logs:
            tail = e._pass2_sigmas(None, 0.17)
        self.assertLess(abs(tail[0] - 0.6054), 1e-3)
        self.assertIn("continuous sub-tail", logs.output[0])
        with self.assertLogs("test_anyflow2", level="INFO") as logs:
            self.assertEqual(e._pass2_sigmas(None, 0.25), [0.7059, 0.0])
        self.assertIn("own grid", logs.output[0])

    @staticmethod
    def preset_block():
        preset = (ROOT / "web" / "presets.js").read_text(encoding="utf-8")
        return preset[preset.index('id: "anyflow2_4p1"'):preset.index('id: "anyflow2_single"')]

    def test_anyflow2_4p1_preset_denoise_is_the_continuous_sweet_spot(self):
        """The anyflow2_4p1 preset (pass2_denoise 0.17, 4 steps) refines on [~0.6054 -> 0]."""
        block = self.preset_block()
        self.assertIn("pass2_denoise: 0.17,", block)
        self.assertIn('pdd_nfe: "4"', block)
        # exact-2x Steppe: 672x384 -> steppe_h3_video_259M_4step -> 1344x768
        for needle in ('pass1_resolution: "672x384 (16:9)"', 'pass2_resolution: "1344x768 (16:9)"',
                       'upscaler_model: "steppe_h3_video_259M_4step.safetensors"', "pass2_steps: 4", 'pass2_engine: "LoRA refine"', 'pass2_lora: "none"'):
            self.assertIn(needle, block)
        fixture = json.loads((ROOT / "tests" / "fixtures" / "master_object_info_inputs.json").read_text(encoding="utf-8"))
        self.assertIn("steppe_h3_video_259M_4step.safetensors", fixture["upscaler_model"]["options"])
        self.assertEqual(ns_steppe()("steppe_h3_video_259M_4step.safetensors"), True)
        e = self.engine()
        e.pass2_lora = None
        tail = e._pass2_sigmas(None, 0.17)
        self.assertLess(abs(tail[0] - 0.6054), 1e-3)
        self.assertEqual(tail[1], 0.0)
        self.assertEqual(e.delegated, [])
        self.assertEqual(e._pass2_sigmas(None, 0.25), [0.7059, 0.0])      # raising it restores the full grid step

    def test_bumping_the_preset_denoise_to_half_gives_the_two_step_refine(self):
        e = self.engine()
        e.pass2_lora = None
        self.assertEqual(e._pass2_sigmas(None, 0.5), [0.9057, 0.7059, 0.0])
        self.assertIn("0.5 for 2-step 4+2", self.preset_block())

    def test_clamped_to_the_grid(self):
        e = self.engine()
        self.assertEqual(e._pass2_sigmas(None, 5.0), self.GRID)
        sub = e._pass2_sigmas(None, 0.01)                           # below one grid step: a continuous sub-tail, not clamped to 0.7059
        self.assertEqual(len(sub), 2)
        self.assertLess(sub[0], 0.1)
        self.assertEqual(sub[1], 0.0)

    def test_pass2_lora_still_delegates_to_basic_sigmas(self):
        e = self.engine(lora="h3\\dmad.safetensors")
        self.assertEqual(e._pass2_sigmas(None, 0.25), "basic")
        self.assertEqual(e.delegated, [(1, 0.25)])

    def test_ultraframe_refine_still_uses_its_own_grid(self):
        e = self.engine(refine=True)
        self.assertEqual(e._pass2_sigmas(None, 0.25), [0.5, 0.0])      # the stubbed pi-H3 tail, not the AnyFlow slice
        self.assertEqual(e.delegated, [])

    def test_pass2_model_is_the_prepared_anyflow_model_without_a_second_load(self):
        ns = _engine_ns()
        Engine = _methods(ns, "initialize_pass2_model", "_pass2_lora_active")
        e = Engine()
        prepared = FakeModel("prepared+af+sparse")
        e.pih3_refine, e.pass2_lora, e.pass2_sla_model = False, None, None
        e.initialize_model = lambda: (prepared, [1.0, 0.0])
        e._pass2_sla_override = lambda: None
        e._tst_active = lambda: False
        e._finish_model = lambda *a, **k: self.fail("no second finish / load for AnyFlow pass 2")
        self.assertIs(e.initialize_pass2_model(), prepared)

    def test_pass2_with_tst_refinishes_the_accel_model_which_keeps_the_head(self):
        ns = _engine_ns()
        Engine = _methods(ns, "initialize_pass2_model", "_pass2_lora_active")
        e = Engine()
        e.pih3_refine, e.pass2_lora, e.pass2_sla_model = False, None, None
        e.accel_model = FakeModel("raw+shift+af")
        e.initialize_model = lambda: (FakeModel("p1"), [1.0, 0.0])
        e._pass2_sla_override = lambda: None
        e._tst_active = lambda: True
        e._finish_model = lambda model, sparsity=None: FakeModel(model.tag + "+sparse")
        self.assertEqual(e.initialize_pass2_model().tag, "raw+shift+af+sparse")


class FakeAnyFlowPackage:
    """Registers fake `anyflow2.patch` / `anyflow2.nodes` modules in sys.modules, as the real branch lays them out."""

    def __init__(self, fixed=False, with_state=True):
        self.names = ("fake_anyflow2_patch", "fake_anyflow2_nodes")
        self.patch = types.ModuleType(self.names[0])
        self.nodes = types.ModuleType(self.names[1])
        if with_state:
            self.patch.ACTIVE_STATE = contextvars.ContextVar("ACTIVE_STATE", default=None)
        self.patch.SHIFT_VIDEO, self.patch.SHIFT_AUDIO = 12.0, 3.0
        mod = self.patch

        def buggy(executor, *args, **kwargs):
            options = kwargs.get("transformer_options") or {}
            head = options.get("anyflow2_head")
            token = mod.ACTIVE_STATE.set(None if head is None else (head, 12.0, 3.0))
            try:
                return executor(*args, **kwargs)
            finally:
                mod.ACTIVE_STATE.reset(token)

        def good(executor, *args, **kwargs):
            options = kwargs.get("transformer_options") or (args[3] if len(args) > 3 else {})
            head = options.get("anyflow2_head")
            token = mod.ACTIVE_STATE.set(None if head is None else (head, 12.0, 3.0))
            try:
                return executor(*args, **kwargs)
            finally:
                mod.ACTIVE_STATE.reset(token)

        fn = good if fixed else buggy
        fn.__module__ = self.names[0]
        self.original = fn
        self.patch.wrapper = fn
        self.nodes.patch_wrapper = fn
        pkg = self

        class Loader:
            def load(self, model, lora, strength):
                pkg.registered = pkg.nodes.patch_wrapper          # what model.add_wrapper(DIFFUSION_MODEL, patch_wrapper) would register
                return (FakeModel(model.tag + "+af"),)

        Loader.__module__ = self.names[1]
        self.Loader = Loader
        self.registered = None

    def __enter__(self):
        sys.modules[self.names[0]], sys.modules[self.names[1]] = self.patch, self.nodes
        return self

    def __exit__(self, *exc):
        for n in self.names:
            sys.modules.pop(n, None)


class PositionalOptionsFix(unittest.TestCase):
    def fix(self, pkg):
        ns = _engine_ns({"nodes": types.SimpleNamespace(NODE_CLASS_MAPPINGS={"AnyFlow2LoraLoader": pkg.Loader})})
        return ns, ns["_ensure_anyflow2_positional_options_fix"]()

    def test_buggy_wrapper_is_detected_and_replaced_on_both_modules(self):
        with FakeAnyFlowPackage() as pkg:
            self.assertIsNone(pkg.original(lambda *a, **k: pkg.patch.ACTIVE_STATE.get(), "x", 0, None, {"anyflow2_head": "h"}),
                              "precondition: the upstream wrapper really ignores positional options")
            with self.assertLogs("test_anyflow2", level="WARNING") as logs:
                ns, installed = self.fix(pkg)
            self.assertTrue(installed)
            self.assertIn("installed a fixed wrapper", logs.output[0])
            self.assertIsNot(pkg.patch.wrapper, pkg.original)
            self.assertIs(pkg.nodes.patch_wrapper, pkg.patch.wrapper)

    def test_positional_options_set_state_with_default_and_overridden_shifts(self):
        with FakeAnyFlowPackage() as pkg:
            self.fix(pkg)
            seen = lambda *a, **k: pkg.patch.ACTIVE_STATE.get()
            head = object()
            self.assertEqual(pkg.nodes.patch_wrapper(seen, "x", 0, None, {"anyflow2_head": head}), (head, 12.0, 3.0))
            self.assertEqual(pkg.nodes.patch_wrapper(seen, "x", 0, None, {"anyflow2_head": head, "minimax_h3_sigma_shift_video": 10,
                                                                          "minimax_h3_sigma_shift_audio": 6}), (head, 10.0, 6.0))
            # dict not in slot 3: found by searching the positional args
            self.assertEqual(pkg.nodes.patch_wrapper(seen, {"anyflow2_head": head}), (head, 12.0, 3.0))

    def test_keyword_options_still_work_and_missing_head_is_none(self):
        with FakeAnyFlowPackage() as pkg:
            self.fix(pkg)
            seen = lambda *a, **k: pkg.patch.ACTIVE_STATE.get()
            head = object()
            self.assertEqual(pkg.nodes.patch_wrapper(seen, "x", transformer_options={"anyflow2_head": head}), (head, 12.0, 3.0))
            self.assertIsNone(pkg.nodes.patch_wrapper(seen, "x", 0, None, {"other": 1}))
            self.assertIsNone(pkg.nodes.patch_wrapper(seen, "x", 0, None, None))
            self.assertIsNone(pkg.nodes.patch_wrapper(seen))

    def test_state_is_reset_even_if_the_executor_raises(self):
        with FakeAnyFlowPackage() as pkg:
            self.fix(pkg)

            def boom(*a, **k):
                self.assertIsNotNone(pkg.patch.ACTIVE_STATE.get())
                raise RuntimeError("boom")
            with self.assertRaises(RuntimeError):
                pkg.nodes.patch_wrapper(boom, "x", 0, None, {"anyflow2_head": object()})
            self.assertIsNone(pkg.patch.ACTIVE_STATE.get())

    def test_already_fixed_wrapper_is_left_alone(self):
        with FakeAnyFlowPackage(fixed=True) as pkg:
            ns, installed = self.fix(pkg)
            self.assertFalse(installed)
            self.assertIs(pkg.patch.wrapper, pkg.original)
            self.assertIs(pkg.nodes.patch_wrapper, pkg.original)

    def test_second_call_is_a_no_op(self):
        with FakeAnyFlowPackage() as pkg:
            ns, first = self.fix(pkg)
            fixed = pkg.nodes.patch_wrapper
            self.assertTrue(first)
            self.assertFalse(ns["_ensure_anyflow2_positional_options_fix"]())
            self.assertIs(pkg.nodes.patch_wrapper, fixed)

    def test_missing_pieces_return_safely(self):
        for kwargs in ({"with_state": False},):
            with FakeAnyFlowPackage(**kwargs) as pkg:
                self.assertFalse(self.fix(pkg)[1])
        with FakeAnyFlowPackage() as pkg:                        # loader module without patch_wrapper (a mocked loader)
            del pkg.nodes.patch_wrapper
            self.assertFalse(self.fix(pkg)[1])
        self.assertFalse(_engine_ns({"nodes": types.SimpleNamespace(NODE_CLASS_MAPPINGS={})})["_ensure_anyflow2_positional_options_fix"]())
        rec = Recorder()                                         # the plain test stubs (module without patch_wrapper)
        self.assertFalse(_engine_ns({"nodes": types.SimpleNamespace(NODE_CLASS_MAPPINGS=rec.mappings)})["_ensure_anyflow2_positional_options_fix"]())

    def test_prepare_installs_the_fix_before_the_loader_registers_the_wrapper(self):
        with FakeAnyFlowPackage() as pkg:
            rec = Recorder()
            maps = dict(rec.mappings, AnyFlow2LoraLoader=pkg.Loader)
            e = PrepareModel().engine(rec, mappings=maps)
            e.initialize_model()
            self.assertIsNotNone(pkg.registered)
            self.assertIsNot(pkg.registered, pkg.original, "the loader registered the fixed wrapper, not upstream's")
            self.assertIs(pkg.registered, pkg.patch.wrapper)
            head = object()
            self.assertEqual(pkg.registered(lambda *a, **k: pkg.patch.ACTIVE_STATE.get(), "x", 0, None, {"anyflow2_head": head}),
                             (head, 12.0, 3.0))

    def test_prepare_calls_the_fix_right_before_the_load(self):
        self.assertLess(ENGINE_SRC.index("        _ensure_anyflow2_positional_options_fix()\n        res = nodes.NODE_CLASS_MAPPINGS[\"AnyFlow2LoraLoader\"]"),
                        ENGINE_SRC.index('"AnyFlow2Sigmas"]().sigmas('))


class AnyFlow2Pass1EarlyStop(unittest.TestCase):
    GRID = [1.0, 0.9689, 0.9057, 0.7059, 0.0]

    @staticmethod
    def engine(anyflow=False, hyperflow=False, turbo=True, dual=False):
        Engine = _methods(_engine_ns(), "configure_pass1_steps")
        e = Engine()
        e.anyflow2_mode, e.hyperflow_mode, e.turbo_mode, e.dual_active = anyflow, hyperflow, turbo, dual
        e.accel_mode = "AnyFlow 2.0" if anyflow else "Turbo LoRA"
        e.pass1_steps = 0
        return e

    def test_anyflow2_accepts_and_zero_disables(self):
        e = self.engine(anyflow=True)
        e.configure_pass1_steps(2)
        self.assertEqual(e.pass1_steps, 2)
        e.configure_pass1_steps(0)
        self.assertEqual(e.pass1_steps, 0)

    def test_hyperflow_still_accepted(self):
        e = self.engine(hyperflow=True, turbo=False)
        e.configure_pass1_steps(3)
        self.assertEqual(e.pass1_steps, 3)

    def test_plain_turbo_is_still_ignored_with_a_warning(self):
        e = self.engine()
        with self.assertLogs("test_anyflow2", level="WARNING") as logs:
            e.configure_pass1_steps(2)
        self.assertEqual(e.pass1_steps, 0)
        self.assertIn("HyperFlow 8-step, AnyFlow 2.0 or a two-pass pi-H3", logs.output[0])

    def test_dual_sampling_still_wins(self):
        e = self.engine(anyflow=True, dual=True)
        e.configure_pass1_steps(2)
        self.assertEqual(e.pass1_steps, 0)

    def helpers(self):
        tree = ast.parse(ENGINE_SRC)
        ns = {}
        body = _module_names(tree, (), ("pass1_steps_sigmas", "with_pass1_steps_p1_settings"))
        exec(compile(ast.Module(body=body, type_ignores=[]), "pdd_pure_engine.py", "exec"), ns)
        return ns

    def test_two_step_cut_ends_where_the_pass2_tail_begins(self):
        ns = self.helpers()
        cut = ns["pass1_steps_sigmas"](self.GRID, 2)
        self.assertEqual(cut, [1.0, 0.9689, 0.9057])
        tail = Pass2Sigmas().engine()._pass2_sigmas(None, 0.5)
        self.assertEqual(tail, [0.9057, 0.7059, 0.0])
        self.assertEqual(cut[-1], tail[0])

    def test_cache_settings_record_pass1_steps_only_when_on(self):
        ns = self.helpers()
        base = {"accel_mode": "AnyFlow 2.0"}
        self.assertEqual(ns["with_pass1_steps_p1_settings"](base, 2), {"accel_mode": "AnyFlow 2.0", "pass1_steps": 2})
        self.assertEqual(ns["with_pass1_steps_p1_settings"](base, 0), base)
        self.assertNotIn("pass1_steps", base, "input not mutated")

    def test_render_clip_wiring(self):
        self.assertIn('"AnyFlow 2.0" if self.anyflow2_mode else "HyperFlow"', ENGINE_SRC)
        self.assertIn("seed=seed + 1000 if (uf_two_pass or (self.anyflow2_mode and self.pass1_steps > 0) or (self.pih3_mode and self.pih3_refine)) else seed", ENGINE_SRC)
        self.assertIn("it needs HyperFlow 8-step, AnyFlow 2.0 or a two-pass pi-H3", ENGINE_SRC)
        self.assertIn("AnyFlow 2.0 and a two-pass pi-H3", NODE_SRC)
        self.assertIn("k >= pih3_steps is an error", NODE_SRC)


class Pih3SharedModelStaysHot(unittest.TestCase):
    """pi-H3 1.5 DWD 4+1: pass 1 and the DWD refine use one cached (base, adapter, keep_dwd, key) model, so it is not unloaded between them."""

    @staticmethod
    def engine(steps, refine_steps, refine, version="1.5 DWD"):
        adapters = {2: "a2.safetensors", 4: "a4.safetensors"}
        ns = _engine_ns({"pih3_adapter_file": lambda s, v: adapters[int(s)]})
        Engine = _methods(ns, "_pih3_pass1_is_the_refine_model")
        e = Engine()
        e.pih3_steps, e.pih3_refine_steps, e.pih3_refine, e.pih3_version = steps, refine_steps, refine, version
        return e

    def test_same_adapter_with_refine_keeps_the_model_hot(self):
        self.assertTrue(self.engine(4, 4, True)._pih3_pass1_is_the_refine_model())

    def test_different_adapter_or_no_refine_still_unloads(self):
        self.assertFalse(self.engine(4, 2, True)._pih3_pass1_is_the_refine_model())
        self.assertFalse(self.engine(4, 4, False)._pih3_pass1_is_the_refine_model())

    def test_render_clip_skips_the_unload_for_it(self):
        self.assertIn("if not uf_two_pass and not self.upscale_only and not self._pih3_pass1_is_the_refine_model():\n", ENGINE_SRC)
        i = ENGINE_SRC.index("if not uf_two_pass and not self.upscale_only and not self._pih3_pass1_is_the_refine_model():")
        self.assertIn("self._unload_pih3()", ENGINE_SRC[i:i + 400])

    def test_cache_keys_match_between_pass1_and_refine(self):
        # initialize_pih3_model: keep_dwd when the refine adapter equals pass 1's; both build (base, adapter, True, adapter_key)
        self.assertIn("keep_dwd = bool(keep_head) or (self.pih3_refine and adapter == pih3_adapter_file(self.pih3_refine_steps, self.pih3_version))",
                      ENGINE_SRC)
        self.assertEqual(ENGINE_SRC.count('key = (pih3_base_key(self.raw_model), adapter, keep_dwd, getattr(self, "pih3_adapter_key", ""))'), 1)
        self.assertEqual(ENGINE_SRC.count('key = (pih3_base_key(self.raw_model), adapter, True, getattr(self, "pih3_adapter_key", ""))'), 1)

    def test_preset_recipe_and_two_pass_shape(self):
        preset = (ROOT / "web" / "presets.js").read_text(encoding="utf-8")
        block = preset[preset.index('id: "pih3_fast_4p1"'):preset.index('id: "standard"')]
        for needle in ("pih3_steps: 4,", "pass1_steps: 3,", "pih3_refine_steps: 4,", "pih3_refine_tail: 1,", 'pih3_version: "1.5 DWD"',
                       "pass2_engine: REFINE", 'upscaler_model: "minimax_h3_bf16_CONSERVATIVE_v5.safetensors"', 'pass2_resolution: "1280x720"',
                       'pass1_resolution: "864x480 (16:9)"',
                       'pih3_recipe: "1.5 DWD 4-step clean audio + chainable (opt_v1_chain)"', 'chain_memory: "picture + context"', "cons5"):
            self.assertIn(needle, block)
        self.assertIn("PASS1_STEPS_RESET = { pass1_steps: 0 }", preset)
        self.assertIn("previous.values.pass1_steps > 0 && !(\"pass1_steps\" in target.values)", preset)
        recipes = (ROOT / "pih3_recipes.py").read_text(encoding="utf-8")
        self.assertIn('"1.5 DWD 4-step clean audio + chainable (opt_v1_chain)":', recipes)
        fixture = json.loads((ROOT / "tests" / "fixtures" / "master_object_info_inputs.json").read_text(encoding="utf-8"))
        self.assertIn("864x480 (16:9)", fixture["pass1_resolution"]["options"])
        self.assertIn("minimax_h3_bf16_CONSERVATIVE_v5.safetensors", fixture["upscaler_model"]["options"])

    def test_the_preset_is_a_valid_3_plus_1_for_the_engine(self):
        # pass1_steps 3 of pih3_steps 4 with refine steps 4 / tail 1: accepted, no mismatch warning, same hot model
        e = Pih3Pass1EarlyStop.engine(steps=4, refine_steps=4, tail=1)
        e.configure_pass1_steps(3)
        self.assertEqual(e.pass1_steps, 3)
        self.assertTrue(self.engine(4, 4, True)._pih3_pass1_is_the_refine_model())


def _render_clip_if(substrings):
    """The first top-level `if` of MasterEngine.render_clip whose test mentions every substring (compiled alone, like the other tests do)."""
    tree = ast.parse(ENGINE_SRC)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "render_clip")
    node = next(n for n in fn.body if isinstance(n, ast.If) and all(s in ast.unparse(n.test) for s in substrings))
    return node


class Pih3TwoPassChaining(unittest.TestCase):
    """Two-pass pi-H3 1.0 / 1.5 DWD (4+1, uf_two_pass False): chaining safeguards that used to be UltraFrame-only."""

    def test_pass1_context_is_the_clean_dwd_context_for_every_two_pass_pih3_refine(self):
        node = _render_clip_if(["clip_index > 0", "previous_draft is not None"])
        calls = []
        me = types.SimpleNamespace(pih3_mode=True, pih3_refine=True, pih3_raw_context=False, handover_steps=0)
        me._pih3_clean_context_for_size = lambda latent, hw, idx, ctx, template=None: (calls.append(("size", latent, hw, idx, ctx, template)), "clean")[1]
        me._pih3_clean_context = lambda *a, **k: (calls.append(("native", a)), "native")[1]

        def run(**over):
            calls.clear()
            for k, v in over.items():
                setattr(me, k, v)
            ns = {"self": me, "cached": False, "clip_index": 1, "previous_draft": "draft", "previous_latent": "latent", "uf_two_pass": False,
                  "pass2_enabled": True, "h1": 352, "w1": 608, "context_length": "22", "_LOG": LOG,
                  "motion_ram_stub": None}
            body = ast.Module(body=[ast.If(test=node.test, body=[node.body[0]], orelse=[]), ], type_ignores=[])
            exec(compile(ast.fix_missing_locations(body), "pdd_pure_engine.py", "exec"), ns)
            return ns["previous_draft"]

        self.assertEqual(run(), "clean")                                   # 1.5 DWD 4+1: uf_two_pass is False, still the clean context
        self.assertEqual(calls, [("size", "latent", (352, 608), 1, 22, "draft")])
        self.assertEqual(run(pih3_raw_context=True), "draft")              # raw_context opts out
        self.assertEqual(calls, [])
        self.assertEqual(run(pih3_raw_context=False, pih3_refine=False), "draft")     # pi-H3 pass 1 without a DWD refine: unchanged branch
        src = ENGINE_SRC
        self.assertIn("(uf_two_pass or (self.pih3_mode and pass2_enabled and self.pih3_refine)) and not self.pih3_raw_context and previous_latent is not None", src)

    def test_chain_memory_truncated_context_takes_the_same_path(self):
        # master_node hands render_clip a truncated previous_latent (DWD tail registered under it) and a truncated previous_draft; the
        # clean-context call is made on exactly those two, so no separate chain-memory branch is needed
        master = (ROOT / "master_node.py").read_text(encoding="utf-8")
        self.assertIn("previous_latent=ctx_latent,", master)
        self.assertIn("previous_draft=ctx_draft,", master)
        self.assertIn("register_dwd_truncated_tail(", master)
        self.assertIn("self._pih3_clean_context_for_size(previous_latent, (h1, w1), clip_index, int(context_length),\n"
                      "                                                                   template=previous_draft)", ENGINE_SRC)

    def run_soften(self, version, stab, pih3=True, refine=True):
        node = _render_clip_if(["self.pih3_refine", "chain_overlap_stab"])
        seen = []
        uf = types.SimpleNamespace(soften_feedback_ref=lambda t, radius, alpha, chroma_radius=0.0, chroma_alpha=0.0: (seen.append((t, radius, alpha, chroma_radius, chroma_alpha)), "soft(" + t + ")")[1])
        me = types.SimpleNamespace(pih3_mode=pih3, pih3_refine=refine, pih3_version=version, chain_overlap_stab=stab)
        ns = {"self": me, "uf_overlap": uf, "memory_frame": "mem", "last_frame_guide": "last"}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)
        return ns["memory_frame"], ns["last_frame_guide"], seen

    def test_feedback_refs_are_softened_for_pih3_15_dwd_under_the_stabilizer(self):
        for version in ("1.0 DWD", "1.5 DWD", "UltraFrame DWD (Ref2VA)"):
            mem, last, seen = self.run_soften(version, {"lut_hf": True, "xfade_frames": 4})
            self.assertEqual((mem, last), ("soft(mem)", "soft(last)"), version)
            self.assertEqual([(r, a, cr, ca) for _, r, a, cr, ca in seen], [(0.6, 0.25, 2.0, 0.35)] * 2)   # luma softening + chroma-only blur
        mem, last, _ = self.run_soften("1.5 DWD", {"xfade_frames": 4})                 # lut_hf defaults to True
        self.assertEqual((mem, last), ("soft(mem)", "soft(last)"))

    def test_feedback_refs_stay_untouched_without_the_stabilizer_or_a_pih3_pass(self):
        for stab, pih3, refine in ((None, True, True), ({"lut_hf": False}, True, True), ({"lut_hf": True}, False, False)):
            mem, last, seen = self.run_soften("1.5 DWD", stab, pih3, refine)
            self.assertEqual((mem, last, seen), ("mem", "last", []), (stab, pih3, refine))

    def test_pass2_seed_is_decorrelated_for_every_pih3_refine(self):
        self.assertIn("(self.pih3_mode and self.pih3_refine)) else seed", ENGINE_SRC)


class Pih3Pass1EarlyStop(unittest.TestCase):
    """pass1_steps for a two-pass (non-UltraFrame) pi-H3: 4 steps, pass1_steps 3 -> a 3+1 early stop."""
    GRID = [1.0, 0.9496, 0.8667, 0.667, 0.0]              # a 4-step pi-H3 1.5 grid: pass 2's one step is [0.667 -> 0]

    @staticmethod
    def engine(version="1.5 DWD", steps=4, refine_steps=4, tail=1, refine=True, pih3=True, dual=False, handover=0):
        ns = _engine_ns({"pih3_is_ultraframe": lambda v: v == "UltraFrame DWD (Ref2VA)"})
        Engine = _methods(ns, "configure_pass1_steps")
        e = Engine()
        e.pih3_mode, e.pih3_refine, e.pih3_version = pih3, refine, version
        e.pih3_steps, e.pih3_refine_steps, e.pih3_refine_tail = steps, refine_steps, tail
        e.hyperflow_mode = e.anyflow2_mode = False
        e.dual_active, e.handover_steps, e.pass1_steps = dual, handover, 0
        e.accel_mode = "pi-H3 (FL2VA adapter)"
        return e

    def test_three_plus_one_is_accepted_and_zero_is_the_unchanged_full_pass1(self):
        e = self.engine()
        e.configure_pass1_steps(3)
        self.assertEqual(e.pass1_steps, 3)
        e.configure_pass1_steps(0)
        self.assertEqual(e.pass1_steps, 0)

    def test_pass1_steps_at_or_above_pih3_steps_is_a_clear_error(self):
        for k in (4, 5):
            with self.assertRaises(ValueError) as cm:
                self.engine().configure_pass1_steps(k)
            self.assertIn("must be below pih3_steps (4)", str(cm.exception))
            self.assertIn("3+1", str(cm.exception))
        self.assertEqual(self.engine(steps=2, refine_steps=2).pass1_steps, 0)
        e = self.engine(steps=2, refine_steps=2)
        e.configure_pass1_steps(1)
        self.assertEqual(e.pass1_steps, 1)

    def test_ignored_where_it_does_not_apply(self):
        for kw in ({"refine": False}, {"pih3": False}, {"version": "UltraFrame DWD (Ref2VA)"}, {"dual": True}, {"handover": 2}):
            e = self.engine(**kw)
            with self.assertLogs("test_anyflow2", level="WARNING"):
                e.configure_pass1_steps(3)
            self.assertEqual(e.pass1_steps, 0, kw)

    def test_mismatched_refine_warns_but_runs(self):
        e = self.engine(tail=2)
        with self.assertLogs("test_anyflow2", level="WARNING") as logs:
            e.configure_pass1_steps(3)
        self.assertEqual(e.pass1_steps, 3)
        self.assertIn("hand over cleanly", logs.output[0])

    def test_three_step_cut_of_the_four_step_grid(self):
        ns = AnyFlow2Pass1EarlyStop().helpers()
        cut = ns["pass1_steps_sigmas"](self.GRID, 3)
        self.assertEqual(cut, [1.0, 0.9496, 0.8667, 0.667])
        self.assertEqual(len(cut) - 1, 3)
        # pass 2's one-step tail starts exactly where it stopped
        self.assertEqual(self.GRID[-2:], [cut[-1], 0.0])

    def test_render_clip_applies_the_cut_with_return_denoised_and_the_pih3_log(self):
        i = ENGINE_SRC.index("    def render_clip(")
        body = ENGINE_SRC[i:]
        self.assertIn("early_stop = True\n                if self.pih3_mode:\n                    _LOG.info(\"Clip %d: pi-H3 %d+%d early-stop: pass 1 runs grid[:%d] (%d steps) %s, x0 estimate -> upscale -> pass 2 finishes\"", body)
        self.assertIn("return_denoised=early_stop", body)
        self.assertIn("if early_stop and self.pih3_mode and not uf_two_pass and self.pass1_steps > 0 and pass2_enabled:", body)
        # the generic early-stop block needs no pi-H3 exclusion, and sits after the pi-H3 model sets pass-1 sigmas
        self.assertLess(body.index("model = self.initialize_pih3_model(keep_head=not pass2_enabled)\n                sigmas_p1 = self.pass1_sigmas"),
                        body.index("self.pass1_steps > 0 and not self.dual_active and pass2_enabled"))

    def test_shared_model_and_clean_context_paths_are_untouched(self):
        self.assertIn("if not uf_two_pass and not self.upscale_only and not self._pih3_pass1_is_the_refine_model():", ENGINE_SRC)
        self.assertIn("(uf_two_pass or (self.pih3_mode and pass2_enabled and self.pih3_refine)) and not self.pih3_raw_context", ENGINE_SRC)
        self.assertIn("(self.pih3_mode and self.pih3_refine)) else seed", ENGINE_SRC)

    def test_cache_key_distinguishes_pass1_steps_in_pih3_mode(self):
        ns = AnyFlow2Pass1EarlyStop().helpers()
        base = {"accel_mode": "pi-H3 (FL2VA adapter)", "pih3": ["base.safetensors", 4]}
        full, cut = ns["with_pass1_steps_p1_settings"](base, 0), ns["with_pass1_steps_p1_settings"](base, 3)
        self.assertNotEqual(full, cut)
        self.assertNotIn("pass1_steps", full)
        self.assertEqual(cut["pass1_steps"], 3)
        # master_node adds it after the pi-H3 block, for every accel mode
        node = NODE_SRC
        self.assertLess(node.index("if accel_mode == PIH3_ACCEL_MODE:\n            # Only in pi-H3 mode"),
                        node.index("p1_settings = with_pass1_steps_p1_settings(p1_settings, engine.pass1_steps)"))


class OptV1ChainRecipe(unittest.TestCase):
    KEY = "1.5 DWD 4-step clean audio + chainable (opt_v1_chain)"

    @staticmethod
    def recipes():
        tree = ast.parse((ROOT / "pih3_recipes.py").read_text(encoding="utf-8"))
        assign = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PIH3_RECIPES")
        return ast.literal_eval(assign.value)

    def test_recipe_exists_and_old_ones_are_intact(self):
        r = self.recipes()
        self.assertIn(self.KEY, r)
        for old in ("1.5 DWD 4-step clean audio + trunk only (opt_v1, no RGB fold)", "1.5 DWD 4-step clean audio + balanced look (opt_v2, recommended)",
                    "1.5 DWD 4-step clean audio + balanced look + prompt boost (opt_v2_prompt)"):
            self.assertIn(old, r)
        self.assertEqual(next(iter(r)), "stock (adapter as shipped)")

    def test_recipe_json_and_parse_through_parse_pih3_adapter_opts(self):
        text = self.recipes()[self.KEY]
        self.assertEqual(json.loads(text), {
            "keep_base_audio_out": True, "audio_token_mlp": {"blocks": "46-49", "mix": 0.0},
            "audio_final_adaln": {"mix": 0.45, "parts": ["shift", "scale"]}, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7},
            "chain_overlap_stab": {"enabled": True, "lut_hf": True, "mode": "smooth_ycbcr", "hf_radius": 0.70, "hf_max": 0.0,
                                   "anchor_pull": 0.20, "xfade_frames": 4},
            "dwd_rgb_fold": {"contrast": 0.96, "lift": 0.0, "sat": 0.96}})
        ns = _engine_ns()
        tree = ast.parse(ENGINE_SRC)
        wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith(("parse_", "_parse_", "_check_", "_norm"))
                  or (isinstance(n, ast.Assign) and any(getattr(t, "id", "").startswith(("PIH3_", "UF_", "_PIH3", "_ADAPTER", "_OPT")) for t in n.targets))]
        ns.update({"re": __import__("re"), "json": json, "uf_overlap": types.SimpleNamespace(DEFAULT_HF_RADIUS=0.85, DEFAULT_HF_MAX=0.35), "torch": None})
        try:
            exec(compile(ast.Module(body=wanted, type_ignores=[]), "pdd_pure_engine.py", "exec"), ns)
            opts = ns["parse_pih3_adapter_opts"](text)
        except Exception as exc:                                    # pragma: no cover - the full pytest of test_pih3_audio_token_gate covers it
            self.skipTest(f"parser needs the engine namespace ({exc!r})")
        self.assertEqual(opts["chain_overlap_stab"], {"enabled": True, "lut_hf": True, "mode": "smooth_ycbcr", "hf_radius": 0.70, "hf_max": 0.0,
                                                      "anchor_pull": 0.20, "xfade_frames": 4})
        self.assertEqual(opts["audio_token_mlp"]["mix"], 0.0)

    def test_preset_uses_it_with_the_hyb25_base_and_the_node_lists_it(self):
        preset = (ROOT / "web" / "presets.js").read_text(encoding="utf-8")
        block = preset[preset.index('id: "pih3_opt_v1_clean"'):preset.index('id: "pih3_fast_4p1"')]
        for needle in (f'pih3_recipe: "{self.KEY}"',
                       'chain_memory: "picture + context"', "pass1_steps: 0,", 'pass1_resolution: "1280x720 (16:9)"',
                       'pass2_resolution: "off (pass 1 only)"', "opt_v1_chain"):
            self.assertIn(needle, block)
        fixture = json.loads((ROOT / "tests" / "fixtures" / "master_object_info_inputs.json").read_text(encoding="utf-8"))
        self.assertEqual(fixture["pih3_recipe"]["options"], list(self.recipes()))


class FakeTensor(list):
    """A flat tensor stand-in for the torch-free tests."""


class FakeNested:
    is_nested = True

    def __init__(self, parts):
        self.parts = tuple(parts)

    def unbind(self):
        return self.parts


class ContinuousAudioHandover(unittest.TestCase):
    """Early-stop two-pass pi-H3 (3+1): pass 2 re-noises the VIDEO only; the audio carries pass 1's noisy Euler state un-re-noised."""

    @staticmethod
    def noise_cls():
        ns = _engine_ns({"torch": types.SimpleNamespace(zeros_like=lambda t: FakeTensor([0.0] * len(t)))})
        exec(compile(ast.Module(body=_module_names(ast.parse(ENGINE_SRC), (), ()) + [
            n for n in ast.parse(ENGINE_SRC).body if isinstance(n, ast.ClassDef) and n.name == "VideoOnlyRandomNoise"], type_ignores=[]),
            "pdd_pure_engine.py", "exec"), ns)
        return ns["VideoOnlyRandomNoise"]

    class Base:
        def __init__(self, seed):
            self.seed = seed

        def generate_noise(self, latent):
            return FakeNested((FakeTensor([self.seed + 0.1, self.seed + 0.2]), FakeTensor([9.0, 9.0, 9.0])))

    def test_video_noise_is_the_base_noise_and_audio_noise_is_exactly_zero(self):
        noise = self.noise_cls()(42, self.Base).generate_noise(None)
        base = self.Base(42).generate_noise(None)
        self.assertEqual(list(noise.unbind()[0]), list(base.unbind()[0]))
        self.assertNotEqual(sum(abs(v) for v in noise.unbind()[0]), 0.0)
        self.assertEqual(list(noise.unbind()[1]), [0.0, 0.0, 0.0])
        self.assertIsInstance(noise, FakeNested)

    def test_non_nested_noise_is_passed_through(self):
        class Plain:
            def __init__(self, seed):
                pass

            def generate_noise(self, latent):
                return "plain"
        self.assertEqual(self.noise_cls()(1, Plain).generate_noise(None), "plain")

    def test_const_flow_round_trip_keeps_the_audio_bit_for_bit_and_renoises_the_video(self):
        # ComfyUI CONST: inverse_noise_scaling(s, x) = x / (1 - s); noise_scaling(s, n, latent) = s * n + (1 - s) * latent
        inverse = lambda s, x: x / (1.0 - s)
        scaling = lambda s, n, latent: s * n + (1.0 - s) * latent
        for sigma in (0.6667, 0.727, 0.9):
            for x_noisy in (-1.7, 0.0, 0.31, 2.5):
                carried = scaling(sigma, 0.0, inverse(sigma, x_noisy))
                self.assertAlmostEqual(carried, x_noisy, delta=1e-12 + abs(x_noisy) * 2.4e-7)     # within float32 eps
                self.assertNotAlmostEqual(scaling(sigma, 0.8, inverse(sigma, x_noisy)), x_noisy, delta=1e-3)   # fresh noise would change it

    def activation(self, **over):
        tree = ast.parse(ENGINE_SRC)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "render_clip")
        node = next(n for n in ast.walk(fn) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "audio_handover")
        me = types.SimpleNamespace(pih3_mode=True, pih3_refine=True, pass2_audio_from_p1=False)
        me._audio_first_active = lambda: over.pop("audio_first", False)
        me._pih3_pass1_is_the_refine_model = lambda: over.pop("same_model", True)
        ns = {"self": me, "audio_noisy": FakeTensor([1.0]), "p1_end_sigma": 0.6667, "handover": False, "uf_two_pass": False,
              "sigmas_p2": [0.6667, 0.0]}
        for k in ("pih3_mode", "pih3_refine", "pass2_audio_from_p1"):
            if k in over:
                setattr(me, k, over.pop(k))
        ns.update(over)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)
        return ns["audio_handover"]

    def test_active_for_pih3_480p_3_plus_1_and_ultraframe_3_plus_1(self):
        self.assertTrue(self.activation())                                              # pi-H3 1.5: uf_two_pass False, same hot model
        self.assertTrue(self.activation(uf_two_pass=True, p1_end_sigma=0.727, sigmas_p2=[0.727, 0.0]))     # UltraFrame 3+1

    def test_skipped_when_it_cannot_be_exact(self):
        for over in ({"pass2_audio_from_p1": True}, {"audio_first": True}, {"p1_end_sigma": 0.6}, {"p1_end_sigma": None},   # None = no early stop (4+1)
                     {"audio_noisy": None}, {"handover": True}, {"pih3_refine": False}, {"pih3_mode": False}, {"same_model": False}):
            self.assertFalse(self.activation(**over), over)

    def test_wiring(self):
        i = ENGINE_SRC.index("    def render_clip(")
        body = ENGINE_SRC[i:]
        self.assertIn("zero_audio_noise=audio_handover,", body)
        self.assertIn("pass-2 continuous audio handover (video re-noised at sigma %.4f, audio carried un-re-noised from pass 1)", body)
        # the internal key is popped before anything stores or returns the pass-1 latent
        self.assertLess(body.index('sampled_p1.pop("_audio_noisy", None)'), body.index("self.last_draft = None if cached else sampled_p1\n            return"))
        self.assertLess(body.index('sampled_p1.pop("_audio_noisy", None)'), body.index("self.last_draft = None if cached else sampled_p1\n        # Separate AV latent"))
        # the sampler keeps the noisy audio only when it returns x0, and only as an internal key
        self.assertIn('out["_audio_noisy"] = audio_noisy', ENGINE_SRC)
        self.assertIn("audio_noisy = list(samples.unbind())[1]", ENGINE_SRC)
        self.assertIn("noise_obj = VideoOnlyRandomNoise(seed, Noise_RandomNoise)", ENGINE_SRC)
        # the clean x0 stays the draft / chain context
        self.assertIn("self.last_draft = None if cached else sampled_p1", body)


class FakeShape:
    """Torch-free tensor stand-in with just the shape ops the Steppe path uses."""

    def __init__(self, *shape, dtype="bf16"):
        self.shape, self.dtype, self.ndim = tuple(shape), dtype, len(shape)

    def permute(self, *dims):
        return FakeShape(*[self.shape[d] for d in dims], dtype=self.dtype)

    def reshape(self, *shape):
        return FakeShape(*shape, dtype=self.dtype)

    def contiguous(self):
        return self

    def to(self, dtype):
        return FakeShape(*self.shape, dtype=dtype)

    def unsqueeze(self, dim):
        return FakeShape(1, *self.shape, dtype=self.dtype)


def ns_steppe():
    tree = ast.parse(ENGINE_SRC)
    ns = {"os": __import__("os")}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_is_steppe_upscaler"], type_ignores=[]),
                 "pdd_pure_engine.py", "exec"), ns)
    return ns["_is_steppe_upscaler"]


class SteppeUpscalerRouting(unittest.TestCase):
    LOAD_KW = dict(model_name="steppe_h3_video_259M_4step.safetensors", dtype="bfloat16", compile=False, h3_tiling="full")
    ADV_KW = dict(negative_hff=-1.0, shift=0.0, noise_scale=0.0, temporal_context=2)

    def setup(self, model="steppe_h3_video_259M_4step.safetensors", out_hw=(46, 80), smart_offload=False, have_nodes=True, advanced=True):
        log = {"load": [], "upscale": [], "interp": [], "free": 0}

        class Loader:
            def load(self_inner, **kw):
                log["load"].append(kw)
                return ("steppe_model",)

        class Upscale:
            def upscale(self_inner, **kw):
                log["upscale"].append(kw)
                b, c, t, h, w = kw["latent"]["samples"].shape
                return ({"samples": FakeShape(b, c, t, out_hw[0], out_hw[1])},)

        def interpolate(frames, size, mode, align_corners):
            log["interp"].append((frames.shape, size, mode, align_corners))
            return FakeShape(frames.shape[0], frames.shape[1], size[0], size[1], dtype=frames.dtype)

        mappings = {"SteppeLoadUpscaler": Loader, "SteppeUpscaleLatent": Upscale} if have_nodes else {}
        if have_nodes and advanced:
            mappings["SteppeUpscaleLatentAdvanced"] = type("Adv", (Upscale,), {"__call_marker__": "advanced"})
        torch_stub = types.SimpleNamespace(nn=types.SimpleNamespace(functional=types.SimpleNamespace(interpolate=interpolate)),
                                           cuda=types.SimpleNamespace(is_available=lambda: False))
        ns = _engine_ns({"nodes": types.SimpleNamespace(NODE_CLASS_MAPPINGS=mappings), "torch": torch_stub, "time": __import__("time"),
                         "os": __import__("os")})
        tree = ast.parse(ENGINE_SRC)
        ns["_is_steppe_upscaler"] = None
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_is_steppe_upscaler"], type_ignores=[]),
                     "pdd_pure_engine.py", "exec"), ns)
        Engine = _methods(ns, "_run_steppe_upscaler", "_run_3d_upscaler")
        e = Engine()
        e.upscaler_model, e.smart_offload = model, smart_offload
        e._free_gpu = lambda: log.__setitem__("free", log["free"] + 1)
        return e, log, ns

    def test_detection(self):
        f = self.setup()[2]["_is_steppe_upscaler"]
        for yes in ("steppe_h3_video_259M_4step.safetensors", "sub/steppe_h3_video_259M_base.safetensors", "steppe\\steppe_h3_video_259M_4step.safetensors",
                    "STEPPE_x.safetensors"):
            self.assertTrue(f(yes), yes)
        for no in ("minimax_h3_bf16_CONSERVATIVE_v5.safetensors", "h3_upscaler_lms_v0.1.safetensors", "", None, "mysteppe_x.safetensors"):
            self.assertFalse(f(no), no)

    def test_routes_to_steppe_with_exact_kwargs_and_skips_interpolation_on_exact_2x(self):
        e, log, _ = self.setup(out_hw=(46, 80))
        v = FakeShape(1, 128, 5, 23, 40)                                    # 640x368 pass 1 -> 1280x736 pass 2
        out = e._run_3d_upscaler(v, 1280, 736, seed=123)
        self.assertEqual(log["load"], [self.LOAD_KW])
        self.assertEqual(len(log["upscale"]), 1)
        kw = log["upscale"][0]
        self.assertEqual({k: kw[k] for k in ("spatial", "temporal", "hff", "guidance", "steps", "seed")},
                         {"spatial": True, "temporal": False, "hff": -1.0, "guidance": 1.0, "steps": 2, "seed": 123})   # distilled 4step: 2 steps
        self.assertEqual({k: kw[k] for k in self.ADV_KW}, self.ADV_KW)
        self.assertEqual(kw["noise_scale"], 0.0, "deterministic conditional flow, not Steppe's stochastic default (-1.0 -> 1.0)")
        self.assertIsNot(kw["noise_scale"], -1.0)
        self.assertEqual(kw["temporal_window"], 0, "T = 5 latent steps: no temporal window")
        self.assertEqual(kw["upscaler"], "steppe_model")
        self.assertIs(kw["latent"]["samples"], v)
        self.assertEqual(log["interp"], [])
        self.assertEqual(out.shape, (1, 128, 5, 46, 80))

    def test_advanced_node_windows_long_clips_only(self):
        for t, tw in ((5, 0), (22, 0), (23, 15), (91, 15)):                 # 91 latent steps = a 15 s clip
            e, log, _ = self.setup(out_hw=(46, 80))
            e._run_3d_upscaler(FakeShape(1, 128, t, 23, 40), 1280, 736)
            self.assertEqual(log["upscale"][0]["temporal_window"], tw, t)
            self.assertEqual(log["upscale"][0]["temporal_context"], 2)
            self.assertEqual(log["load"][0]["h3_tiling"], "full")

    def test_the_advanced_node_is_the_one_called(self):
        e, log, ns = self.setup(out_hw=(46, 80))
        called = []
        adv = ns["nodes"].NODE_CLASS_MAPPINGS["SteppeUpscaleLatentAdvanced"]
        ns["nodes"].NODE_CLASS_MAPPINGS["SteppeUpscaleLatent"] = type("Basic", (), {"upscale": lambda self, **kw: called.append("basic")})
        e._run_3d_upscaler(FakeShape(1, 128, 30, 23, 40), 1280, 736)
        self.assertEqual(called, [])
        self.assertEqual(len(log["upscale"]), 1)
        self.assertIsNotNone(adv)

    def test_falls_back_to_the_basic_node_without_advanced_kwargs(self):
        e, log, _ = self.setup(out_hw=(46, 80), advanced=False)
        e._run_3d_upscaler(FakeShape(1, 128, 91, 23, 40), 1280, 736, seed=7)
        kw = log["upscale"][0]
        self.assertEqual(set(kw), {"upscaler", "latent", "spatial", "temporal", "hff", "guidance", "steps", "seed"})
        self.assertEqual(kw["seed"], 7)
        self.assertEqual(log["load"], [self.LOAD_KW])

    def test_steps_2_for_the_distilled_4step_model_and_default_for_base(self):
        for model, want in (("steppe_h3_video_259M_4step.safetensors", 2), ("sub/Steppe_H3_Video_259M_4STEP.safetensors", 2),
                            ("steppe_h3_video_259M_base.safetensors", 0), ("steppe_other.safetensors", 0)):
            for advanced in (True, False):                                  # Advanced and the basic fallback node
                e, log, _ = self.setup(model=model, out_hw=(46, 80), advanced=advanced)
                e._run_3d_upscaler(FakeShape(1, 128, 5, 23, 40), 1280, 736)
                self.assertEqual(log["upscale"][0]["steps"], want, (model, advanced))

    def test_basic_fallback_node_has_no_noise_scale_argument(self):
        e, log, _ = self.setup(out_hw=(46, 80), advanced=False)
        e._run_3d_upscaler(FakeShape(1, 128, 5, 23, 40), 1280, 736)
        self.assertNotIn("noise_scale", log["upscale"][0])

    def test_log_line_carries_tw(self):
        self.assertIn('"Steppe 2x upscale %s -> %s tw=%d in %.2f s (%s)"', ENGINE_SRC)

    def test_exact_2x_h3_grid_pairs_need_no_resize_and_no_warning(self):
        for pass1, pass2, lat1, lat2 in (((672, 384), (1344, 768), (24, 42), (48, 84)), ((640, 384), (1280, 768), (24, 40), (48, 80))):
            e, log, _ = self.setup(out_hw=lat2)
            records = []
            handler = logging.Handler()
            handler.emit = records.append
            LOG.addHandler(handler)
            try:
                out = e._run_3d_upscaler(FakeShape(1, 128, 5, *lat1), *pass2)
            finally:
                LOG.removeHandler(handler)
            self.assertEqual([r for r in records if r.levelno >= logging.WARNING], [], "no resampling warning on an exact 2x pair")
            self.assertEqual(log["interp"], [], pass1)
            self.assertEqual(out.shape[-2:], (pass2[1] // 16, pass2[0] // 16))
            self.assertEqual(tuple(2 * v for v in pass1), pass2)

    def test_a_4d_latent_is_made_5d_before_the_call(self):
        e, log, _ = self.setup(out_hw=(46, 80))
        e._run_3d_upscaler(FakeShape(128, 5, 23, 40), 1280, 736)
        self.assertEqual(log["upscale"][0]["latent"]["samples"].shape, (1, 128, 5, 23, 40))

    def test_non_2x_target_is_bilinear_resized_per_frame_with_a_warning(self):
        e, log, _ = self.setup(out_hw=(44, 76))                              # 608x352 -> Steppe 2x = 1216x704, target 1280x736
        with self.assertLogs("test_anyflow2", level="WARNING") as logs:
            out = e._run_3d_upscaler(FakeShape(1, 128, 5, 22, 38), 1280, 736)
        self.assertEqual(log["interp"], [((5, 128, 44, 76), (46, 80), "bilinear", False)])
        self.assertIn("672x384 -> 1344x768", logs.output[0])
        self.assertIn("640x384 -> 1280x768", logs.output[0])
        self.assertEqual(out.shape, (1, 128, 5, 46, 80))
        self.assertEqual(out.dtype, "bf16")

    def test_the_loaded_model_is_cached_across_clips_and_keyed_by_file(self):
        e, log, _ = self.setup(out_hw=(46, 80))
        for _ in range(3):
            e._run_3d_upscaler(FakeShape(1, 128, 5, 23, 40), 1280, 736)
        self.assertEqual(len(log["load"]), 1)
        self.assertEqual(len(log["upscale"]), 3)
        self.assertEqual(list(e._steppe_upscaler_cache), [("steppe_h3_video_259M_4step.safetensors", "bfloat16", "full")])
        e.upscaler_model = "steppe_h3_video_259M_base.safetensors"
        e._run_3d_upscaler(FakeShape(1, 128, 5, 23, 40), 1280, 736)
        self.assertEqual([k["model_name"] for k in log["load"]], ["steppe_h3_video_259M_4step.safetensors", "steppe_h3_video_259M_base.safetensors"])

    def test_smart_offload_frees_the_gpu_after_upscaling(self):
        e, log, _ = self.setup(out_hw=(46, 80), smart_offload=True)
        e._run_3d_upscaler(FakeShape(1, 128, 5, 23, 40), 1280, 736)
        self.assertEqual(log["free"], 1)
        e2, log2, _ = self.setup(out_hw=(46, 80), smart_offload=False)
        e2._run_3d_upscaler(FakeShape(1, 128, 5, 23, 40), 1280, 736)
        self.assertEqual(log2["free"], 0)

    def test_missing_node_pack_is_a_clear_error(self):
        e, _, _ = self.setup(have_nodes=False)
        with self.assertRaises(RuntimeError) as cm:
            e._run_3d_upscaler(FakeShape(1, 128, 5, 23, 40), 1280, 736)
        self.assertIn("ComfyUI-Steppe", str(cm.exception))

    def test_other_upscalers_do_not_touch_steppe(self):
        self.assertIn("if _is_steppe_upscaler(self.upscaler_model):", ENGINE_SRC)
        self.assertIn("video_upscaled = self._run_3d_upscaler(video_p1, w2, h2, seed=seed)", ENGINE_SRC)
        e, log, _ = self.setup(model="minimax_h3_bf16_CONSERVATIVE_v5.safetensors")
        with self.assertRaises(RuntimeError) as cm:                           # falls through to the MinimaxH3LatentUpscaler3D path
            e._run_3d_upscaler(FakeShape(1, 128, 5, 23, 40), 1280, 736)
        self.assertIn("MinimaxH3LatentUpscaler3D", str(cm.exception))
        self.assertEqual(log["load"], [])

    def test_exact_2x_resolution_pairs_are_options_and_parse_on_the_32px_grid(self):
        tree = ast.parse(ENGINE_SRC)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_resolution")
        ns = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "pdd_pure_engine.py", "exec"), ns)
        parse = ns["parse_resolution"]
        fixture = json.loads((ROOT / "tests" / "fixtures" / "master_object_info_inputs.json").read_text(encoding="utf-8"))
        snap = lambda v: ((v + 31) // 32) * 32            # master_node's 32-px grid snap
        for p1, p2, w1h1, w2h2 in (("672x384 (16:9)", "1344x768 (16:9)", (672, 384), (1344, 768)),
                                   ("384x672 (9:16)", "768x1344 (9:16)", (384, 672), (768, 1344)),
                                   ("640x384 (16:9)", "1280x768 (16:9)", (640, 384), (1280, 768)),
                                   ("384x640 (9:16)", "768x1280 (9:16)", (384, 640), (768, 1280))):
            self.assertEqual(parse(p1, 608, 352), w1h1)
            self.assertEqual(parse(p2, 1344, 768), w2h2)
            self.assertEqual(tuple(snap(v) for v in w1h1), w1h1, "pass 1 is already on the 32-px grid: nothing snaps")
            self.assertEqual(tuple(snap(v) for v in w2h2), w2h2)
            self.assertEqual(tuple(2 * v for v in w1h1), w2h2, "exact 2x, which is what Steppe outputs")
            self.assertIn(p1, fixture["pass1_resolution"]["options"])
            self.assertIn(p2, fixture["pass2_resolution"]["options"])
            self.assertIn(f'"{p1}"', NODE_SRC)
            self.assertIn(f'"{p2}"', NODE_SRC)
        self.assertNotIn("640x368", NODE_SRC)
        self.assertNotIn("368x640", NODE_SRC)
        self.assertEqual(parse("1344x768 (16:9)", 1, 1), (1344, 768))


class UpscaleOnlyPass2Engine(unittest.TestCase):
    """pass2_engine "upscale only (no Pass 2)": pass 1 to sigma 0, upscaler, direct VAE decode; never any pass-2 sampling."""
    NAME = "upscale only (no Pass 2)"

    @staticmethod
    def render_clip_fn():
        tree = ast.parse(ENGINE_SRC)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MasterEngine")
        return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "render_clip")

    def test_constants(self):
        tree = ast.parse(ENGINE_SRC)
        ns = {}
        wanted = [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in
                  ("PASS2_ENGINE_LORA", "PASS2_ENGINE_PIH3", "PASS2_ENGINE_UPSCALE_ONLY", "PASS2_ENGINES")]
        exec(compile(ast.Module(body=wanted, type_ignores=[]), "pdd_pure_engine.py", "exec"), ns)
        self.assertEqual(ns["PASS2_ENGINE_UPSCALE_ONLY"], self.NAME)
        self.assertEqual(ns["PASS2_ENGINES"], [ns["PASS2_ENGINE_LORA"], ns["PASS2_ENGINE_PIH3"], self.NAME])      # appended last
        self.assertIn("self.upscale_only = str(pass2_engine) == PASS2_ENGINE_UPSCALE_ONLY", ENGINE_SRC)
        fixture = json.loads((ROOT / "tests" / "fixtures" / "master_object_info_inputs.json").read_text(encoding="utf-8"))
        self.assertEqual(fixture["pass2_engine"]["options"], ns["PASS2_ENGINES"])

    def configure(self, name, **attrs):
        ns = _engine_ns({"pih3_is_ultraframe": lambda v: False, "PASS2_ENGINE_UPSCALE_ONLY": self.NAME, "clamp_diversity_steps": lambda s, n: s})
        Engine = _methods(ns, name)
        e = Engine()
        e.upscale_only = True
        e.hyperflow_mode = e.anyflow2_mode = e.pih3_mode = e.pih3_refine = False
        e.dual_active, e.handover_steps, e.pass1_steps, e.accel_mode = False, 0, 0, "AnyFlow 2.0"
        for k, v in attrs.items():
            setattr(e, k, v)
        return e

    def test_invalid_combinations_are_a_clear_value_error(self):
        e = self.configure("configure_handover", accel_mode="Turbo LoRA")
        with self.assertRaises(ValueError) as cm:
            e.configure_handover(2, True)
        self.assertIn("cannot be combined with pass2_engine 'upscale only (no Pass 2)'", str(cm.exception))
        for kw in ({"anyflow2_mode": True}, {"hyperflow_mode": True}):
            with self.assertRaises(ValueError) as cm:
                self.configure("configure_pass1_steps", **kw).configure_pass1_steps(3)
            self.assertIn("pass1_steps=3", str(cm.exception))
        with self.assertRaises(ValueError):
            self.configure("configure_dual_sampling", hyperflow_mode=True, pass2_lora=None).configure_dual_sampling(True, 2, False)
        # zero / off is always fine
        self.configure("configure_handover").configure_handover(0, True)
        self.configure("configure_pass1_steps").configure_pass1_steps(0)
        self.configure("configure_dual_sampling", pass2_lora=None).configure_dual_sampling(False)

    def test_other_engines_are_unaffected(self):
        e = self.configure("configure_pass1_steps", anyflow2_mode=True, upscale_only=False)
        e.configure_pass1_steps(2)
        self.assertEqual(e.pass1_steps, 2)

    def test_pass2_conditioning_encodes_and_motion_context_are_skipped(self):
        body = ENGINE_SRC[ENGINE_SRC.index("    def preencode_clip("):]
        self.assertIn('if getattr(self, "single_text_encode", False) and not self.upscale_only:', body)
        self.assertEqual(ENGINE_SRC.count("if pass2_enabled and out_p2 is None and not self.upscale_only:"), 2)
        self.assertEqual(ENGINE_SRC.count('elif getattr(self, "single_text_encode", False) and not self.upscale_only:'), 1)
        self.assertIn("        if pass2_enabled and not self.upscale_only:\n            pos_p2 = self._bridge(", ENGINE_SRC)
        # the pass-1 trim feeds the join when there is no pass 2 (the existing elif / else of that block)
        i = ENGINE_SRC.index("        if pass2_enabled and not self.upscale_only:\n            pos_p2 = self._bridge(")
        self.assertIn("elif cached:\n            self.last_trim_frames = int(cached_trim)\n        else:\n            self.last_trim_frames = int(trim_p1)",
                      ENGINE_SRC[i:i + 1600])

    def test_pass1_pih3_model_stays_hot_and_keeps_no_dwd_head(self):
        fn = self.render_clip_fn()
        node = next(n for n in ast.walk(fn) if isinstance(n, ast.If) and ast.unparse(n.test) == "self.pih3_mode and pass2_enabled")
        for upscale_only, shared, uf, want in ((True, False, False, 0), (False, False, False, 1), (False, True, False, 0), (False, False, True, 0)):
            calls = []
            me = types.SimpleNamespace(pih3_mode=True, pih3_refine=False, upscale_only=upscale_only)
            me._unload_pih3 = lambda: calls.append("unload")
            me._discard_dwd_stash = lambda: calls.append("discard")
            me._pih3_pass1_is_the_refine_model = lambda shared=shared: shared
            ns = {"self": me, "pass2_enabled": True, "uf_two_pass": uf}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)
            self.assertEqual(calls.count("unload"), want, (upscale_only, shared, uf))
        # pass 1 asks for no DWD head when pass 2 is on (keep_head=not pass2_enabled), which upscale-only still is
        self.assertIn("self.initialize_pih3_model(keep_head=not pass2_enabled)", ENGINE_SRC)
        self.assertIn("keep_dwd = bool(keep_head) or (self.pih3_refine and adapter ==", ENGINE_SRC)       # pih3_refine False: not kept

    def run_skip_block(self, **over):
        fn = self.render_clip_fn()
        node = next(n for n in fn.body if isinstance(n, ast.If) and ast.unparse(n.test) == "self.upscale_only")
        wrapper = ast.FunctionDef(name="f", args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
                                  body=[node], decorator_list=[])
        calls = []
        me = types.SimpleNamespace(upscale_only=True, audio_refine_steps=over.get("audio_refine_steps", 0))
        me._audio_post_active = lambda: over.get("audio_post", False)
        me._apply_audio_post = lambda lat, *a, **k: (calls.append("audio_post"), ("post", lat))[1]
        me._refine_audio = lambda lat, pos, seed, idx: (calls.append(("refine", pos)), ("refined", lat))[1]
        me.initialize_pass2_model = lambda: calls.append("PASS2_MODEL")
        me._pass2_sigmas = lambda *a: calls.append("PASS2_SIGMAS")
        me._sample_euler = lambda **k: calls.append("PASS2_SAMPLE")
        me._sample_pass2_chunked = lambda **k: calls.append("PASS2_CHUNKED")
        ns = {"self": me, "_LOG": LOG, "clip_index": 0, "rejoined_latent": "REJOINED", "pos_ap": over.get("pos_ap"), "neg_ap": None, "seed": 5,
              "previous_draft": None, "audio_context_length": 0, "context_length": 22, "progress_cb": None, "pos_p1": "POS_P1"}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])), "pdd_pure_engine.py", "exec"), ns)
        with self.assertLogs("test_anyflow2", level="INFO") as logs:
            out = ns["f"]()
        return out, calls, logs.output

    def test_upscale_only_returns_the_rejoined_latent_without_any_pass2_work(self):
        (latent, extra), calls, logs = self.run_skip_block()
        self.assertEqual((latent, extra), ("REJOINED", None))
        self.assertEqual(calls, [])
        self.assertTrue(any("upscale only (no Pass 2) \u2014 skipping Pass-2 sampling" in line for line in logs))

    def test_audio_post_and_audio_refine_still_apply_with_pass1_conditioning(self):
        (latent, _), calls, _ = self.run_skip_block(audio_post=True, pos_ap="AP", audio_refine_steps=2)
        self.assertEqual(calls, ["audio_post", ("refine", "POS_P1")])
        self.assertEqual(latent, ("refined", ("post", "REJOINED")))
        self.assertNotIn("PASS2_MODEL", calls)

    def test_skip_sits_after_the_upscale_and_before_every_pass2_step(self):
        fn_src = ENGINE_SRC[ENGINE_SRC.index("    def render_clip("):]
        skip = fn_src.index('"Clip %d: upscale only (no Pass 2)')
        self.assertLess(fn_src.index("video_upscaled = self._run_3d_upscaler(video_p1, w2, h2, seed=seed)"), skip)
        self.assertLess(fn_src.index('"samples": comfy.nested_tensor.NestedTensor((video_upscaled, audio_p1))'), skip)
        for later in ("model_p2 = self.initialize_pass2_model()", "sigmas_p2 = self._pass2_sigmas(model_p2, pass2_denoise)",
                      "final_sampled = self._sample_pass2_chunked(", "final_sampled = self._sample_euler("):
            self.assertGreater(fn_src.index(later), skip, later)

    def test_master_node_wiring_and_handover_rejection(self):
        self.assertIn("    PASS2_ENGINE_UPSCALE_ONLY,\n", NODE_SRC)
        self.assertIn("upscale only (no Pass 2): pass 1 runs to sigma 0", NODE_SRC)
        self.assertIn("if _ho > 0 and pass2_engine == PASS2_ENGINE_UPSCALE_ONLY and pass2_enabled:", NODE_SRC)
        self.assertLess(NODE_SRC.index("if _ho > 0 and pass2_engine == PASS2_ENGINE_UPSCALE_ONLY and pass2_enabled:"),
                        NODE_SRC.index("engine.configure_handover(_ho, pass2_enabled)"))

    def test_presets_use_it_with_steppe(self):
        preset = (ROOT / "web" / "presets.js").read_text(encoding="utf-8")
        for pid, nxt in (("anyflow2_steppe_fast", 'id: "anyflow2_single"'), ("pih3_steppe_fast", 'id: "standard"')):
            block = preset[preset.index(f'id: "{pid}"'):preset.index(nxt)]
            for needle in ("pass2_engine: UPSCALE_ONLY", 'upscaler_model: "steppe_h3_video_259M_4step.safetensors"', 'pass1_resolution: "672x384 (16:9)"',
                           'pass2_resolution: "1344x768 (16:9)"', "~45 s"):
                self.assertIn(needle, block, pid)
        self.assertIn('const UPSCALE_ONLY = "upscale only (no Pass 2)";', preset)


class NativeSparkAttention(unittest.TestCase):
    """sparse_method spark-attn on core >= 0.48's BlockSparseAttention; falls back to ComfyUI-Spark-H3, then dense."""
    MOD = "fake_core_nodes_sparse_attention"

    def setUp(self):
        self._env = {k: os.environ.pop(k, None) for k in ("H3_SPARK_SCOPE", "H3_SPARK_TAIL_GRANULARITY")}
        self.addCleanup(self._restore)

    def _restore(self):
        for k, v in self._env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
        sys.modules.pop(self.MOD, None)

    def make(self, spark=True, with_custom=False, raises=False, ret="native"):
        calls = []
        mod = types.ModuleType(self.MOD)
        if spark:
            mod.apply_block_sparse_attention = lambda model, selection, spark_attn=None: model
        else:
            mod.apply_block_sparse_attention = lambda model, selection: model
        sys.modules[self.MOD] = mod

        class Native:
            @classmethod
            def execute(cls, model, **kw):
                calls.append((model, kw))
                if raises:
                    raise RuntimeError("boom")
                return (ret,)
        Native.__module__ = self.MOD
        custom_calls = []
        mappings = {"BlockSparseAttention": Native}
        if with_custom:
            mappings["MiniMaxH3SparkAttentionSM120"] = type("C", (), {"patch": lambda s_, model, **kw: (custom_calls.append(kw), ("custom",))[1]})
        torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda: (12, 0)))
        ns = _engine_ns({"nodes": types.SimpleNamespace(NODE_CLASS_MAPPINGS=mappings), "torch": torch_stub, "os": os, "inspect": inspect})
        tree = ast.parse(ENGINE_SRC)
        wanted = [n for n in tree.body if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("SPARK_NODES_BY_CAPABILITY", "SPARK_SPEED_SETTINGS"))
                  or (isinstance(n, ast.FunctionDef) and n.name in ("_resolve_spark_node", "_spark_dense_layers", "_core_supports_spark_attn"))]
        exec(compile(ast.Module(body=wanted, type_ignores=[]), "pdd_pure_engine.py", "exec"), ns)
        return ns, calls, custom_calls

    def engine(self, ns, **attrs):
        Engine = _methods(ns, "_apply_spark_attention", "_apply_native_spark_attention", "_apply_spark_custom_node", "_apply_sla", "_pass2_sla_override")
        e = Engine()
        e.SPARSE_MIN_TOKENS, e.attention_backend, e.sparse_sink = 12288, "comfy kitchen attention", None
        e.sla_enabled, e.sparse_method, e.sparse_start_percent, e.sparse_dense_blocks = True, "spark-attn", -1.0, "auto"
        e.pass2_sla_sparsity, e.sla_sparsity = 0.0, 0.9
        for k, v in attrs.items():
            setattr(e, k, v)
        return e

    def test_exact_call_and_log_line(self):
        ns, calls, _ = self.make()
        with self.assertLogs("test_anyflow2", level="INFO") as logs:
            out = self.engine(ns, sla_sparsity=0.95)._apply_sla("MODEL")
        self.assertEqual(out, "native")
        model, kw = calls[0]
        self.assertEqual(model, "MODEL")
        self.assertEqual(kw["selection"]["selection"], "spark-attn")
        self.assertEqual({k: v for k, v in kw.items() if k != "selection"},
                         dict(start_percent=0.0, end_percent=1.0, dense_blocks="", min_tokens=12288, extra_tokens=0,
                              sink_conditioning="exact_kv_and_rows", verbose=False))
        self.assertAlmostEqual(kw["selection"]["keep_percent"], 5.0)
        self.assertEqual(logs.output[-1].split(":", 2)[2],
                         "Sparse attention (core BlockSparseAttention, spark-attn): keep=5.0% (sparsity 0.95), dense before 0%, dense_blocks '', "
                         "sink exact_kv_and_rows, min_tokens 12288, dense fall-through = comfy kitchen attention")

    def test_keep_percent_mapping_and_pass2_override(self):
        for sparsity, keep in ((0.90, 10.0), (0.95, 5.0), (0.8, 20.0), (0.999, 0.5), (0.0, 95.0), (-1.0, 95.0)):
            ns, calls, _ = self.make()
            self.engine(ns, sla_sparsity=sparsity)._apply_sla("M")
            self.assertAlmostEqual(calls[0][1]["selection"]["keep_percent"], keep, msg=str(sparsity))
        ns, calls, _ = self.make()
        e = self.engine(ns, sla_sparsity=0.95, pass2_sla_sparsity=0.9)
        e._apply_sla("P2", sparsity=e._pass2_sla_override())
        self.assertAlmostEqual(calls[0][1]["selection"]["keep_percent"], 10.0)

    def test_start_percent_dense_blocks_and_sink(self):
        ns, calls, _ = self.make()
        self.engine(ns, sparse_start_percent=0.25, sparse_dense_blocks="0, 1", sparse_sink="text_and_audio")._apply_sla("M")
        kw = calls[0][1]
        self.assertEqual((kw["start_percent"], kw["dense_blocks"], kw["sink_conditioning"], kw["extra_tokens"]), (0.25, "0, 1", "text_and_audio", 0))
        for start in (-1.0, 0.0, None):
            ns, calls, _ = self.make()
            self.engine(ns, sparse_start_percent=start, sparse_dense_blocks="AUTO", sparse_sink="auto")._apply_sla("M")
            self.assertEqual((calls[0][1]["start_percent"], calls[0][1]["dense_blocks"], calls[0][1]["sink_conditioning"]), (0.0, "", "exact_kv_and_rows"))

    def test_scope_env_hook_and_ignored_tail_granularity(self):
        for env, want in (("joint-video", "text_and_audio"), ("target-video", "exact_kv_and_rows"), (" JOINT-VIDEO ", "text_and_audio")):
            os.environ["H3_SPARK_SCOPE"] = env
            ns, calls, _ = self.make()
            self.engine(ns)._apply_sla("M")
            self.assertEqual(calls[0][1]["sink_conditioning"], want, env)
        os.environ["H3_SPARK_SCOPE"] = "target-video"
        ns, calls, _ = self.make()
        self.engine(ns, sparse_sink="text_and_audio")._apply_sla("M")
        self.assertEqual(calls[0][1]["sink_conditioning"], "exact_kv_and_rows")
        os.environ["H3_SPARK_SCOPE"] = "nonsense"
        ns, calls, _ = self.make()
        with self.assertLogs("test_anyflow2", level="WARNING") as logs:
            self.engine(ns)._apply_sla("M")
        self.assertIn("H3_SPARK_SCOPE='nonsense' ignored", logs.output[0])
        self.assertEqual(calls[0][1]["sink_conditioning"], "exact_kv_and_rows")
        os.environ.pop("H3_SPARK_SCOPE")
        os.environ["H3_SPARK_TAIL_GRANULARITY"] = "block"
        ns, calls, _ = self.make()
        with self.assertLogs("test_anyflow2", level="WARNING") as logs:
            self.engine(ns)._apply_sla("M")
        self.assertIn("H3_SPARK_TAIL_GRANULARITY ignored", logs.output[0])
        self.assertEqual(len(calls), 1)

    def test_native_is_preferred_over_the_custom_node(self):
        ns, calls, custom = self.make(with_custom=True)
        self.assertEqual(self.engine(ns)._apply_sla("M"), "native")
        self.assertEqual((len(calls), len(custom)), (1, 0))

    def test_core_without_spark_falls_back_to_the_custom_node(self):
        ns, calls, custom = self.make(spark=False, with_custom=True)
        with self.assertLogs("test_anyflow2", level="INFO") as logs:
            self.assertEqual(self.engine(ns)._apply_sla("M"), "custom")
        self.assertEqual((len(calls), len(custom)), (0, 1))
        self.assertEqual(custom[0]["topk_ratio"], 0.1)
        self.assertIn("Sparse attention (Spark-H3 MiniMaxH3SparkAttentionSM120)", logs.output[-1])

    def test_dense_when_neither_is_available(self):
        ns, calls, _ = self.make(spark=False)
        with self.assertLogs("test_anyflow2", level="WARNING") as logs:
            self.assertEqual(self.engine(ns)._apply_sla("MODEL"), "MODEL")
        self.assertIn("ComfyUI-Spark-H3", logs.output[0])
        self.assertEqual(calls, [])

    def test_native_errors_continue_dense(self):
        ns, _, custom = self.make(raises=True, with_custom=True)
        with self.assertLogs("test_anyflow2", level="WARNING") as logs:
            self.assertEqual(self.engine(ns)._apply_sla("MODEL"), "MODEL")
        self.assertIn("continuing dense", logs.output[0])
        self.assertEqual(custom, [])
        ns, _, _ = self.make(ret=None)
        with self.assertLogs("test_anyflow2", level="WARNING"):
            self.assertEqual(self.engine(ns)._apply_sla("MODEL"), "MODEL")

    def test_tooltip_mentions_native_core(self):
        self.assertIn("core's native BlockSparseAttention (ComfyUI >= 0.48", NODE_SRC)
        self.assertIn("falls back to the ComfyUI-Spark-H3 custom node", NODE_SRC)


class SparkAttention(unittest.TestCase):
    """sparse_method spark-attn: the custom-node fallback (core without spark-attn): ComfyUI-Spark-H3, one node per GPU SM, Lakonik's speed settings, dense when unavailable."""
    EXPECTED = dict(steps=20, warmup_mode="warmup_ratio", warmup_ratio=0.0, warmup_steps=0, topk_mode="topk_ratio", topk_ratio=0.1, topk_blocks=228,
                    dense_layers=0, min_tokens=12288, strict=False, dense_backend="inherit", tail_granularity="query", reblock_layout="q_reuse_k",
                    sparse_scope="target-video", producer_chunk=16384, chunk_path="none", mode="speed")

    def ns(self, registered=("MiniMaxH3SparkAttentionSM120", "MiniMaxH3SparkAttentionSM89", "MiniMaxH3SparkAttentionSM86"), cap=(12, 0), cuda=True,
           raises=False, ret="patched"):
        calls = []
        mappings = {}
        for name in registered:
            def patch(self_inner, model, _n=name, **kw):
                calls.append((_n, model, kw))
                if raises:
                    raise RuntimeError("kernel build failed")
                return (ret,)
            mappings[name] = type(name, (), {"patch": patch})
        torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda, get_device_capability=lambda: cap))
        ns = _engine_ns({"nodes": types.SimpleNamespace(NODE_CLASS_MAPPINGS=mappings), "torch": torch_stub, "os": os, "inspect": inspect})
        tree = ast.parse(ENGINE_SRC)
        wanted = [n for n in tree.body if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("SPARK_NODES_BY_CAPABILITY", "SPARK_SPEED_SETTINGS"))
                  or (isinstance(n, ast.FunctionDef) and n.name in ("_resolve_spark_node", "_spark_dense_layers", "_core_supports_spark_attn"))]
        exec(compile(ast.Module(body=wanted, type_ignores=[]), "pdd_pure_engine.py", "exec"), ns)
        return ns, calls

    def engine(self, ns, **attrs):
        Engine = _methods(ns, "_apply_spark_attention", "_apply_native_spark_attention", "_apply_spark_custom_node", "_apply_sla", "_pass2_sla_override")
        e = Engine()
        e.SPARSE_MIN_TOKENS, e.attention_backend, e.sparse_sink = 12288, "comfy kitchen attention", None
        e.sla_enabled, e.sparse_method, e.sparse_start_percent, e.sparse_dense_blocks = True, "spark-attn", -1.0, "auto"
        e.pass2_sla_sparsity = 0.0
        e.sla_sparsity = 0.9                                                    # the node default: 90% sparse
        for k, v in attrs.items():
            setattr(e, k, v)
        return e

    def test_node_selected_by_sm_and_never_a_mismatched_one(self):
        for cap, name in (((12, 0), "MiniMaxH3SparkAttentionSM120"), ((8, 9), "MiniMaxH3SparkAttentionSM89"), ((8, 6), "MiniMaxH3SparkAttentionSM86")):
            ns, _ = self.ns(cap=cap)
            got, cls = ns["_resolve_spark_node"]()
            self.assertEqual((got, cls.__name__), (name, name), cap)
        ns, _ = self.ns(registered=("MiniMaxH3SparkAttentionSM89",), cap=(12, 0))          # only the wrong architecture is installed
        self.assertEqual(ns["_resolve_spark_node"](), (None, None))
        ns, _ = self.ns(cap=(9, 0))                                                         # an architecture Spark has no node for
        self.assertEqual(ns["_resolve_spark_node"](), (None, None))
        ns, _ = self.ns(cuda=False)
        self.assertEqual(ns["_resolve_spark_node"](), (None, None))
        self.assertEqual(ns["_resolve_spark_node"]((8, 6))[0], "MiniMaxH3SparkAttentionSM86")      # explicit capability override

    def test_exact_kwargs_for_speed_mode(self):
        ns, calls = self.ns()
        e = self.engine(ns)
        with self.assertLogs("test_anyflow2", level="INFO") as logs:
            out = e._apply_sla("MODEL")
        self.assertEqual(out, "patched")
        self.assertEqual(len(calls), 1)
        name, model, kw = calls[0]
        self.assertEqual((name, model), ("MiniMaxH3SparkAttentionSM120", "MODEL"))
        self.assertEqual(kw, self.EXPECTED)
        self.assertIn("Sparse attention (Spark-H3 MiniMaxH3SparkAttentionSM120): mode=speed, topk_ratio=0.10 (sparsity 0.90), warmup_ratio=0.00, dense_layers=0, "
                      "min_tokens=12288, dense_backend=inherit", logs.output[-1])

    def test_topk_ratio_follows_sla_sparsity(self):
        for sparsity, topk in ((0.9, 0.1), (0.85, 0.15), (0.8, 0.2), (0.7, 0.3), (0.95, 0.05), (0.0, 1.0), (0.995, 0.01), (1.5, 0.01)):
            ns, calls = self.ns()
            self.engine(ns, sla_sparsity=sparsity)._apply_sla("M")
            self.assertEqual(calls[0][2]["topk_ratio"], topk, sparsity)
            self.assertEqual(calls[0][2]["mode"], "speed")
        ns, calls = self.ns()
        with self.assertLogs("test_anyflow2", level="INFO") as logs:
            self.engine(ns, sla_sparsity=0.8)._apply_sla("M")
        self.assertIn("topk_ratio=0.20 (sparsity 0.80)", logs.output[-1])

    def test_default_is_90_percent_sparse_and_an_explicit_override_wins(self):
        ns, calls = self.ns()
        self.engine(ns)._apply_sla("M")
        self.assertEqual(calls[0][2]["topk_ratio"], 0.1)                          # sla_sparsity 0.9 -> 90% sparse
        ns, calls = self.ns()
        self.engine(ns, sla_sparsity=0.9)._apply_sla("M", sparsity=0.8)           # pass-2 override
        self.assertEqual(calls[0][2]["topk_ratio"], 0.2)
        ns, calls = self.ns()
        self.engine(ns, sla_sparsity=0.9)._apply_sla("M", sparsity=0.85)
        self.assertEqual(calls[0][2]["topk_ratio"], 0.15)

    def test_pass2_sla_sparsity_is_honored_for_spark_and_ignored_for_sol_attn(self):
        ns, _ = self.ns()
        e = self.engine(ns, pass2_sla_sparsity=0.8)
        self.assertEqual(e._pass2_sla_override(), 0.8)
        self.assertEqual(self.engine(ns, pass2_sla_sparsity=0.0)._pass2_sla_override(), None)
        self.assertEqual(self.engine(ns, pass2_sla_sparsity=0.8, sla_enabled=False)._pass2_sla_override(), None)
        with self.assertLogs("test_anyflow2", level="INFO"):
            self.assertIsNone(self.engine(ns, pass2_sla_sparsity=0.8, sparse_method="sol-attn")._pass2_sla_override())
        self.assertEqual(self.engine(ns, pass2_sla_sparsity=0.8, sparse_method="sla")._pass2_sla_override(), 0.8)
        # the pass-2 model builder hands that override to _finish_model -> _apply_sla -> Spark
        ns2, calls = self.ns()
        e2 = self.engine(ns2, pass2_sla_sparsity=0.8)
        e2._apply_sla("P2", sparsity=e2._pass2_sla_override())
        self.assertEqual(calls[0][2]["topk_ratio"], 0.2)

    def test_tooltips_document_spark_topk(self):
        self.assertIn("spark-attn: topk_ratio = 1 - sla_sparsity", NODE_SRC)
        self.assertIn("sla / vsa / spark-attn methods when sla_enabled is on (spark-attn: topk_ratio = 1 - this)", NODE_SRC)
        self.assertIn("topk_ratio = 1 - sla_sparsity: 0.90 -> 0.10 fastest, 0.80 -> 0.20 balanced", NODE_SRC)
        self.assertIn('settings["topk_ratio"] = round(max(0.01, min(1.0, 1.0 - sp)), 4)', ENGINE_SRC)
        self.assertIn("return self._apply_spark_attention(model, sparsity)", ENGINE_SRC)
        # sla_sparsity 0.95 (topk_ratio 0.05) lives in SPARK_SPARSE only: no other preset sets it, and the node default stays 0.9
        presets = (ROOT / "web" / "presets.js").read_text(encoding="utf-8")
        self.assertEqual(presets.count("sla_sparsity: 0.95"), 1)
        # ... except the opt_v1_clean family (720p / 1080p / 2-step inherit it), which runs "Spark w1": 90 % sparse (topk 0.10), dense first step
        self.assertEqual(presets.replace("sla_sparsity: 0.95", "").count("sla_sparsity: 0.9,"), 1)
        self.assertIn("sla_sparsity: 0.9, sparse_start_percent: 0.25,", presets)
        self.assertIn('"sla_sparsity": ("FLOAT", {"default": 0.9,', NODE_SRC)
        self.assertEqual(round(max(0.01, min(1.0, 1.0 - 0.95)), 4), 0.05)

    def test_dense_layers_parsing(self):
        ns, _ = self.ns()
        f = ns["_spark_dense_layers"]
        for text, want in (("auto", 0), ("", 0), (None, 0), ("AUTO", 0), ("0, 1", 2), ("0,1,2,3", 4), ("2", 2), ("0", 0), ("1, 2", 0), ("a,b", 0)):
            self.assertEqual(f(text), want, text)
        ns, calls = self.ns()
        self.engine(ns, sparse_dense_blocks="0, 1")._apply_sla("M")
        self.assertEqual(calls[0][2]["dense_layers"], 2)

    def test_explicit_sparse_start_percent_switches_to_custom_warmup(self):
        ns, calls = self.ns()
        self.engine(ns, sparse_start_percent=0.25)._apply_sla("M")
        kw = calls[0][2]
        self.assertEqual((kw["mode"], kw["warmup_ratio"]), ("custom", 0.25))
        self.assertEqual({k: v for k, v in kw.items() if k not in ("mode", "warmup_ratio")},
                         {k: v for k, v in self.EXPECTED.items() if k not in ("mode", "warmup_ratio")})
        ns, calls = self.ns()
        self.engine(ns, sparse_start_percent=1.7)._apply_sla("M")
        self.assertEqual(calls[0][2]["warmup_ratio"], 1.0)                                    # clamped
        for start in (-1.0, 0.0, None):
            ns, calls = self.ns()
            self.engine(ns, sparse_start_percent=start)._apply_sla("M")
            self.assertEqual((calls[0][2]["mode"], calls[0][2]["warmup_ratio"]), ("speed", 0.0), start)

    def run_env(self, env, patch_cls=None):
        ns, calls = self.ns()
        if patch_cls is not None:
            ns["nodes"].NODE_CLASS_MAPPINGS["MiniMaxH3SparkAttentionSM120"] = patch_cls(calls)
        old = {k: os.environ.pop(k, None) for k in ("H3_SPARK_TAIL_GRANULARITY", "H3_SPARK_SCOPE")}
        os.environ.update(env)
        try:
            with self.assertLogs("test_anyflow2", level="INFO") as logs:
                self.engine(ns)._apply_sla("M")
        finally:
            for k in ("H3_SPARK_TAIL_GRANULARITY", "H3_SPARK_SCOPE"):
                os.environ.pop(k, None)
                if old[k] is not None:
                    os.environ[k] = old[k]
        return calls[0][2], logs.output

    def test_env_overrides_for_tail_granularity_and_scope(self):
        kw, logs = self.run_env({})
        self.assertEqual((kw["tail_granularity"], kw["sparse_scope"]), ("query", "target-video"))          # unset: Lakonik's defaults
        self.assertNotIn("tail_granularity=", logs[-1])
        kw, logs = self.run_env({"H3_SPARK_TAIL_GRANULARITY": "block", "H3_SPARK_SCOPE": "joint-video"})
        self.assertEqual((kw["tail_granularity"], kw["sparse_scope"]), ("block", "joint-video"))
        self.assertTrue(logs[-1].endswith("dense_backend=inherit, tail_granularity=block, sparse_scope=joint-video"), logs[-1])
        kw, logs = self.run_env({"H3_SPARK_TAIL_GRANULARITY": " BLOCK "})
        self.assertEqual((kw["tail_granularity"], kw["sparse_scope"]), ("block", "target-video"))
        self.assertIn("tail_granularity=block", logs[-1])
        self.assertNotIn("sparse_scope=", logs[-1])
        kw, logs = self.run_env({"H3_SPARK_SCOPE": "target-video", "H3_SPARK_TAIL_GRANULARITY": "query"})   # explicitly the default: not logged
        self.assertNotIn("tail_granularity=", logs[-1])
        kw, logs = self.run_env({"H3_SPARK_SCOPE": "nonsense"})
        self.assertEqual(kw["sparse_scope"], "target-video")
        self.assertTrue(any("H3_SPARK_SCOPE='nonsense' ignored" in line for line in logs))
        self.assertEqual(kw["topk_ratio"], 0.1)                                                           # everything else untouched

    def test_env_override_is_only_passed_when_the_patch_signature_takes_it(self):
        def strict_cls(calls):
            def patch(self_inner, model, mode, steps, topk_ratio, dense_layers, min_tokens, strict, dense_backend, warmup_mode, warmup_ratio,
                      warmup_steps, topk_mode, topk_blocks, tail_granularity, reblock_layout, sparse_scope, producer_chunk, chunk_path):
                calls.append(("strict", model, dict(mode=mode, tail_granularity=tail_granularity, sparse_scope=sparse_scope)))
                return ("patched",)
            return type("Strict", (), {"patch": patch})
        kw, _ = self.run_env({"H3_SPARK_TAIL_GRANULARITY": "block"}, strict_cls)
        self.assertEqual(kw["tail_granularity"], "block")

        def old_cls(calls):                                    # an older Spark build without sparse_scope
            def patch(self_inner, model, mode, steps, topk_ratio, dense_layers, min_tokens, strict, dense_backend, warmup_mode, warmup_ratio,
                      warmup_steps, topk_mode, topk_blocks, tail_granularity, reblock_layout, producer_chunk, chunk_path, sparse_scope="target-video"):
                calls.append(("old", model, dict(sparse_scope=sparse_scope)))
                return ("patched",)
            return type("Old", (), {"patch": patch})
        kw, _ = self.run_env({"H3_SPARK_SCOPE": "joint-video"}, old_cls)
        self.assertEqual(kw["sparse_scope"], "joint-video")

        def too_old(calls):
            def patch(self_inner, model, mode, steps, topk_ratio, dense_layers, min_tokens, strict, dense_backend, warmup_mode, warmup_ratio,
                      warmup_steps, topk_mode, topk_blocks, tail_granularity, reblock_layout, producer_chunk, chunk_path):
                calls.append(("too_old", model, {}))
                return ("patched",)
            return type("TooOld", (), {"patch": patch})
        ns, calls = self.ns()
        ns["nodes"].NODE_CLASS_MAPPINGS["MiniMaxH3SparkAttentionSM120"] = too_old(calls)
        os.environ["H3_SPARK_SCOPE"] = "joint-video"
        try:
            # sparse_scope is part of the default settings, so a build without it simply fails to patch and falls back to dense
            with self.assertLogs("test_anyflow2", level="WARNING"):
                self.assertEqual(self.engine(ns)._apply_sla("MODEL"), "MODEL")
        finally:
            os.environ.pop("H3_SPARK_SCOPE", None)

    def test_graceful_dense_fallbacks(self):
        ns, calls = self.ns(registered=())
        with self.assertLogs("test_anyflow2", level="WARNING") as logs:
            self.assertEqual(self.engine(ns)._apply_sla("MODEL"), "MODEL")
        self.assertIn("ComfyUI-Spark-H3", logs.output[0])
        ns, calls = self.ns(raises=True)
        with self.assertLogs("test_anyflow2", level="WARNING") as logs:
            self.assertEqual(self.engine(ns)._apply_sla("MODEL"), "MODEL")
        self.assertIn("continuing dense", logs.output[0])
        ns, calls = self.ns(ret=None)
        with self.assertLogs("test_anyflow2", level="WARNING"):
            self.assertEqual(self.engine(ns)._apply_sla("MODEL"), "MODEL")
        ns, calls = self.ns()
        self.assertEqual(self.engine(ns, sla_enabled=False)._apply_sla("MODEL"), "MODEL")         # sparse attention off: untouched
        self.assertEqual(calls, [])

    def test_spark_never_reaches_core_block_sparse_attention(self):
        ns, calls = self.ns()
        ns["nodes"].NODE_CLASS_MAPPINGS["BlockSparseAttention"] = type("B", (), {"execute": staticmethod(lambda *a, **k: self.fail("core node used"))})
        self.engine(ns)._apply_sla("M")
        self.assertEqual(len(calls), 1)
        ns, _ = self.ns()
        self.assertEqual(self.engine(ns, pass2_sla_sparsity=0.5)._pass2_sla_override(), 0.5)         # spark honors the pass-2 override (topk 1 - 0.5)

    def test_presets_default_to_spark_attn_or_dense(self):
        preset = (ROOT / "web" / "presets.js").read_text(encoding="utf-8")
        self.assertIn('const SPARK_SPARSE = { sla_enabled: true, sparse_method: "spark-attn", sla_sparsity: 0.95, sparse_tau: 1, '
                      'sparse_start_percent: -1, sparse_dense_blocks: "auto", sparse_sink: "auto" };', preset)
        self.assertIn("export const SPARK_EXIT_RESETS = { sla_sparsity: 0.9 };", preset)

        def block(pid):
            i = preset.index(f'id: "{pid}"')
            return preset[i:preset.index("\n    },\n", i)]
        for pid in ("pih3_opt_v1_clean", "pih3_fast_4p1", "anyflow2_4p1", "anyflow2_single"):
            self.assertIn("...SPARK_SPARSE,", block(pid), pid)
            self.assertNotIn("UF_SPARSE", block(pid), pid)
        for pid in ("anyflow2_steppe_fast", "pih3_steppe_fast"):
            self.assertIn("sla_enabled: false,", block(pid), pid)
            self.assertNotIn("sparse_method", block(pid), pid)
        for pid in ("uf_best_2p2_dense10", "uf_allrounder_2p2", "uf_fast_3p1", "pika_uf_refine", "anyflow2_uf_refine"):
            self.assertNotIn("SPARK_SPARSE", block(pid), pid)
        self.assertNotIn("SPARK_SPARSE", block("standard"))
        self.assertIn('"spark-attn"', NODE_SRC)

    def test_other_methods_are_unchanged_and_the_option_is_appended_last(self):
        self.assertIn('"sparse_method": (["sla", "sol-attn", "vsa", "spark-attn"]', NODE_SRC)
        fixture = json.loads((ROOT / "tests" / "fixtures" / "master_object_info_inputs.json").read_text(encoding="utf-8"))
        self.assertEqual(fixture["sparse_method"]["options"], ["sla", "sol-attn", "vsa", "spark-attn"])
        self.assertIn('if str(getattr(self, "sparse_method", "sla") or "sla") == "spark-attn":\n            return self._apply_spark_attention(model, sparsity)', ENGINE_SRC)
        # spark is dispatched before core's BlockSparseAttention is even looked up
        self.assertLess(ENGINE_SRC.index("return self._apply_spark_attention(model, sparsity)"), ENGINE_SRC.index('native = nodes.NODE_CLASS_MAPPINGS.get("BlockSparseAttention")'))

    def test_method_is_part_of_the_pass1_cache_key_and_applied_to_a_clone_after_the_pih3_model_cache(self):
        # the cached pi-H3 patcher carries no sparse patch: _finish_model clones, then applies the method, so spark and sol-attn never share one
        self.assertIn('"sparse": [str(sparse_method), float(sparse_tau), float(sparse_start_percent), str(sparse_dense_blocks), str(sparse_sink)]', NODE_SRC)
        i = ENGINE_SRC.index("    def _finish_model(")
        body = ENGINE_SRC[i:i + 1800]
        self.assertLess(body.index("model = model.clone()"), body.index("self._apply_sla(model, sparsity, pih3=pih3)"))
        self.assertIn("self.pih3_model = self._finish_model(shifted, tst=True, pih3=True)", ENGINE_SRC)
        self.assertLess(ENGINE_SRC.index("patcher, hit = cache_pih3_model(key, lambda: load_pih3_model("),
                        ENGINE_SRC.index("self.pih3_model = self._finish_model(shifted, tst=True, pih3=True)"))
        key_line = 'key = (pih3_base_key(self.raw_model), adapter, keep_dwd, getattr(self, "pih3_adapter_key", ""))'
        self.assertIn(key_line, ENGINE_SRC)                                                # (no sparse state in it, by design: the patch is on the clone)


class FakeLoadedModel:
    def __init__(self, model):
        self.model = model


class FakePatcher:
    def __init__(self, base, extras=()):
        self.base, self._extras = base, list(extras)

    def is_clone(self, other):
        return hasattr(other, "base") and self.base is other.base

    def get_additional_models(self):
        return list(self._extras)


class Phase2Overhead(unittest.TestCase):
    """Zero-quality-loss pipeline overhead fixes: no wasted 8-bit copy, no needless 20 GB eviction."""

    def keep(self, loaded, patcher):
        ns = _engine_ns()
        tree = ast.parse(ENGINE_SRC)
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "vram_keep_models"], type_ignores=[]),
                     "pdd_pure_engine.py", "exec"), ns)
        return ns["vram_keep_models"](loaded, patcher)

    def test_reclaim_keeps_clones_and_the_dwd_head_but_evicts_everything_else(self):
        base, other_base = object(), object()
        dwd = FakePatcher(object())
        p1 = FakePatcher(base, extras=[dwd])
        p2 = p1                                             # model_patcher handed to the sampler
        clone = FakePatcher(base, extras=[dwd])             # pass 1's patcher: a different object over the same MiniMaxH3
        te, vae, unet2 = FakeLoadedModel(types.SimpleNamespace(name="te")), FakeLoadedModel(types.SimpleNamespace(name="vae")), \
            FakeLoadedModel(FakePatcher(other_base))
        loaded = [FakeLoadedModel(clone), FakeLoadedModel(dwd), te, vae, unet2, FakeLoadedModel(None)]
        kept = self.keep(loaded, p2)
        self.assertEqual([lm.model for lm in kept], [clone, dwd], "the clone and the DWD head stay")
        self.assertNotIn(te, kept)
        self.assertNotIn(vae, kept)
        self.assertNotIn(unet2, kept, "a DIFFERENT base model is evicted")
        exact = FakeLoadedModel(p2)                         # the identity case still works
        self.assertEqual(self.keep([exact, te], p2), [exact])

    def test_reclaim_with_no_patcher_keeps_nothing(self):
        self.assertEqual(self.keep([FakeLoadedModel(FakePatcher(object()))], None), [])
        self.assertIn("keep = vram_keep_models(mm.current_loaded_models, model_patcher)", ENGINE_SRC)
        self.assertNotIn('getattr(lm, "model", None) is model_patcher', ENGINE_SRC)

    def test_reclaim_is_robust_to_patchers_without_the_optional_api(self):
        plain = types.SimpleNamespace()
        self.assertEqual([lm.model for lm in self.keep([FakeLoadedModel(plain)], plain)], [plain])
        bad = types.SimpleNamespace(get_additional_models=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        self.assertEqual([lm.model for lm in self.keep([FakeLoadedModel(bad)], bad)], [bad])

    @staticmethod
    def register_fn():
        tree = ast.parse((ROOT / "motion_context_disk.py").read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "register_dwd_frames")
        calls = {"u8": 0}

        class Pixels:
            ndim = 4
            shape = (21, 4, 4, 3)

            def __getitem__(self, item):
                return self

            def clone(self):
                return self
        frames = collections.OrderedDict()
        ns = {"_video_t": lambda v: 6, "_frames_from_video_t": lambda t: 21, "_pair_previous_tail_frames": lambda t: 5, "log": LOG,
              "_pixels_to_u8_chunked": lambda p: (calls.__setitem__("u8", calls["u8"] + 1), "U8")[1],
              "_DWD_LOCK": __import__("threading").Lock(), "_DWD_FRAMES": frames, "_DWD_MAX_ENTRIES": 2, "dwd_latent_key": lambda v: id(v)}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), "motion_context_disk.py", "exec"), ns)
        return ns["register_dwd_frames"], Pixels, calls, frames

    def test_register_dwd_frames_skips_the_8bit_copy_on_request_and_keeps_it_by_default(self):
        register, Pixels, calls, frames = self.register_fn()
        a, b, c = object(), object(), object()
        self.assertTrue(register(a, Pixels()))                                           # default: the copy is made (old behaviour)
        self.assertEqual((calls["u8"], frames[id(a)]["full_u8"]), (1, "U8"))
        self.assertTrue(register(b, Pixels(), keep_full_u8=False))
        self.assertEqual(calls["u8"], 1, "no conversion at all")
        self.assertIsNone(frames[id(b)]["full_u8"])
        self.assertIsNone(frames[id(a)]["full_u8"], "older entries still lose theirs")
        self.assertIn("full", frames[id(b)])
        self.assertTrue(register(c, Pixels(), keep_full_u8=True))
        self.assertEqual(calls["u8"], 2)
        self.assertEqual(inspect.signature(register).parameters["keep_full_u8"].default, True)       # backwards compatible

    def test_chunked_conversion_is_bit_identical_to_the_old_formula_when_torch_is_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed on this host (runs on the render box)")
        tree = ast.parse((ROOT / "motion_context_disk.py").read_text(encoding="utf-8"))
        wanted = [n for n in tree.body if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_FULL_U8_CHUNK_FRAMES")
                  or (isinstance(n, ast.FunctionDef) and n.name == "_pixels_to_u8_chunked")]
        ns = {"torch": torch}
        exec(compile(ast.Module(body=wanted, type_ignores=[]), "motion_context_disk.py", "exec"), ns)
        g = torch.Generator().manual_seed(1)
        pixels = torch.rand(70, 6, 8, 3, generator=g) * 1.4 - 0.2                              # out-of-range values exercise the clamp
        old = pixels.detach().float().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu()
        before = pixels.clone()
        for chunk in (1, 7, 32, 70, 1000):
            new = ns["_pixels_to_u8_chunked"](pixels, chunk)
            self.assertTrue(torch.equal(new, old), chunk)
            self.assertEqual(new.dtype, torch.uint8)
        self.assertTrue(torch.equal(pixels, before), "the input is never modified")

    def test_chunked_conversion_never_builds_a_full_clip_float_temporary(self):
        src = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        self.assertIn("full_u8 = _pixels_to_u8_chunked(pixels) if keep_full_u8 else None", src)
        i = src.index("def _pixels_to_u8_chunked(")
        body = src[i:src.index("def register_dwd_frames(")]
        self.assertIn("pixels[a:a + int(chunk_frames)]", body)
        self.assertNotIn("pixels.detach().float()", body)             # the whole-clip form is gone; only per-chunk slices are converted

    def test_engine_only_passes_keep_full_u8_to_sinks_that_take_it(self):
        self.assertIn('if not getattr(self, "keep_dwd_full_u8", True):', ENGINE_SRC)
        self.assertIn('if "keep_full_u8" in inspect.signature(sink).parameters:', ENGINE_SRC)
        self.assertIn('extra["keep_full_u8"] = False', ENGINE_SRC)

    def test_master_keeps_the_copy_only_when_a_later_clip_can_truncate_a_context(self):
        line = "engine.keep_dwd_full_u8 = bool(cm_context and str(run_mode) != \"clip_by_clip\" and i < len(clips) - 1)"
        self.assertIn(line, NODE_SRC)
        # the only reader is the context-truncation branch, which runs for a later clip of the SAME execute()
        self.assertIn("if cm_context and i > 0:", NODE_SRC)
        self.assertEqual(NODE_SRC.count("register_dwd_truncated_tail("), 1)
        self.assertGreaterEqual(NODE_SRC.count("motion_context_disk.clear_dwd_frames()"), 2)             # registry is wiped at the start and end of execute()
        self.assertLess(NODE_SRC.index(line), NODE_SRC.index("engine.chain_memory_pick = chain_memory_on and i < len(clips) - 1"))
        # truth table of that expression
        for cm, mode, i, n, want in ((True, "full_batch", 0, 3, True), (True, "full_batch", 2, 3, False), (False, "full_batch", 0, 3, False),
                                     (True, "clip_by_clip", 0, 3, False), (True, "full_batch", 0, 1, False)):
            self.assertEqual(bool(cm and str(mode) != "clip_by_clip" and i < n - 1), want, (cm, mode, i, n))

    def test_the_final_segment_encode_path_was_already_batched_and_is_untouched(self):
        src = (ROOT / "motion_context_disk.py").read_text(encoding="utf-8")
        self.assertIn("def _write_image_frames(proc, images, batch_frames=8):", src)        # frames reach ffmpeg 8 at a time, as uint8
        self.assertIn("video = pixels.float().clamp_(0.0, 1.0)", src)                       # no-copy for fp32 DWD pixels


class UltraFrameRefineIsolation(unittest.TestCase):
    """AnyFlow 2.0 pass 1 + UltraFrame refine: the refine model is the model input + the UltraFrame adapter at audio shift 6.0 and never sees the AnyFlow head."""

    UF = "UltraFrame DWD (Ref2VA)"

    def test_refine_model_is_built_from_the_uf_base_not_the_anyflow_model(self):
        rec = Recorder()
        ns = _engine_ns()
        pih3_ns = {"pih3_shift_audio_for": lambda v: 6.0 if v == self.UF else 3.0}
        ns.update(pih3_ns)
        ns.update({"_pih3_pack": lambda: types.SimpleNamespace(LakonLabAdapterLoader=object, get_dwd_pixels=lambda *a: None),
                   "cache_pih3_model": lambda key, loader: (("patched", key), True), "load_pih3_model": lambda *a, **k: None,
                   "pih3_base_key": lambda m: ("input", id(m), ""), "pih3_missing_pack_error": lambda: RuntimeError("no pack"),
                   "pih3_adapter_file": lambda s, v: "adapter.safetensors"})
        Engine = _methods(ns, "initialize_pih3_refine_model")
        e = Engine()
        e.pih3_refine_model = None
        e.anyflow2_mode = True
        e.initialize_model = lambda: None
        e.pih3_base_file, e.pih3_refine_steps, e.pih3_version, e.pih3_refine_tail = "uf_base.safetensors", 4, self.UF, 1
        e.raw_model = object()
        e.shift_audio, e.pih3_adapter_key, e.pih3_adapter_opts = 3.0, "", None
        shifts = []
        e._apply_sigma_shift = lambda model, shift_audio=None: (shifts.append(shift_audio), model)[1]
        e._finish_model = lambda model, pih3=False: ("finished", model, pih3)
        out = e.initialize_pih3_refine_model()
        self.assertEqual(shifts, [6.0], "UltraFrame refine runs at its trained audio shift, not AnyFlow's 3.0")
        self.assertEqual(out[0], "finished")
        self.assertTrue(out[2], "finished as a pi-H3 model")
        self.assertFalse(any(c[0] == "load" for c in rec.calls), "AnyFlow2LoraLoader is never applied to the refine model")
        self.assertNotIn("anyflow2", str(out[1]).lower())

    def test_chain_stabilizer_follows_the_refine_for_anyflow_pass1(self):
        # d94ba9e: (pih3_mode or pih3_refine) gates the UltraFrame stabilizer, so an AnyFlow pass 1 + UltraFrame refine gets it
        self.assertIn("(self.pih3_mode or self.pih3_refine) and _stab.get(\"enabled\") is None and _stab_on", ENGINE_SRC)
        self.assertIn("(self.pih3_mode or self.pih3_refine) and getattr(self, \"chain_overlap_stab\", None) is not None", ENGINE_SRC)

    def test_diversity_lora_is_ignored_outside_plain_turbo(self):
        ns = _engine_ns({"TURBO_ACCEL_MODE": "Turbo LoRA", "clamp_diversity_steps": lambda s, n: s})
        Engine = _methods(ns, "configure_diversity")
        e = Engine()
        e.accel_mode, e.turbo_lora, e.turbo_steps = "AnyFlow 2.0", LORA, "4"
        e.configure_diversity("h3\\rediverse.safetensors", 1.0, 1)
        self.assertIsNone(e.diversity_lora)


if __name__ == "__main__":
    unittest.main()
