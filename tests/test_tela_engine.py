"""Tests for the tela render backend: tela_engine (pure parts), the pre-decoded MP4 segment cache and Final Decode over it."""

import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tela_engine as te  # noqa: E402

FFMPEG = shutil.which("ffmpeg")
try:
    import numpy as np
    import torch
except Exception:  # the cache tests need torch
    np = torch = None


def _functions_from(path, names, extra=None):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    chosen = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {"json": json, "hashlib": hashlib, **(extra or {})}
    exec(compile(ast.Module(body=chosen, type_ignores=[]), str(path), "exec"), ns)
    return ns


PI = dict(accel_mode=te.PIH3_ACCEL_MODE, pass2_enabled=False, pass2_engine="LoRA refine", pih3_version="1.5 DWD", pass1_steps=0)
CLIPS = [{"prompt": "a", "duration": 15, "seed": 1}]


def ok(**over):
    args = {**PI, "clips": CLIPS, "tela_bin": "/bin/tela", **over}
    return te.can_use_tela(args.pop("accel_mode"), args.pop("pass2_enabled"), args.pop("pass2_engine"), args.pop("pih3_version"),
                           args.pop("pass1_steps"), args.pop("clips"), **args)


class Discovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def touch(self, *parts):
        path = self.root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        return str(path)

    def test_find_tela_bin_order(self):
        env_bin = self.touch("env", "tela")
        path_bin = self.touch("path", "tela")
        local_bin = self.touch("local", "tela", "bin", "tela.exe")
        home_bin = self.touch("home", ".local", "bin", "tela")
        base = {"HOME": str(self.root / "home"), "USERPROFILE": str(self.root / "home")}
        with mock.patch.dict(os.environ, {**base, "TELA_BIN": env_bin, "LOCALAPPDATA": str(self.root / "local")}, clear=True), \
                mock.patch("shutil.which", return_value=path_bin):
            self.assertEqual(te.find_tela_bin(), env_bin)
        with mock.patch.dict(os.environ, {**base, "LOCALAPPDATA": str(self.root / "local")}, clear=True), mock.patch("shutil.which", return_value=path_bin):
            self.assertEqual(te.find_tela_bin(), path_bin)
        with mock.patch.dict(os.environ, {**base, "LOCALAPPDATA": str(self.root / "local")}, clear=True), mock.patch("shutil.which", return_value=None):
            self.assertEqual(te.find_tela_bin(), local_bin)
        with mock.patch.dict(os.environ, base, clear=True), mock.patch("shutil.which", return_value=None):
            self.assertEqual(te.find_tela_bin(), home_bin)
        with mock.patch.dict(os.environ, {"HOME": str(self.root / "nothing"), "TELA_BIN": str(self.root / "missing")}, clear=True), \
                mock.patch("shutil.which", return_value=None):
            self.assertIsNone(te.find_tela_bin())

    def test_models_root_from_folder_paths_then_env(self):
        fp = types.ModuleType("folder_paths")
        fp.get_folder_paths = lambda kind: [str(self.root / "ComfyUI-Shared" / "models" / "diffusion_models")]
        with mock.patch.dict(sys.modules, {"folder_paths": fp}):
            self.assertEqual(te.resolve_comfyui_models_root(), str(self.root / "ComfyUI-Shared" / "models"))
        fp.get_folder_paths = lambda kind: [str(self.root / "extra" / "unet"), str(self.root / "m" / "diffusion_models")]
        with mock.patch.dict(sys.modules, {"folder_paths": fp}):
            self.assertEqual(te.resolve_comfyui_models_root(), str(self.root / "m"))
        broken = types.ModuleType("folder_paths")
        with mock.patch.dict(sys.modules, {"folder_paths": broken}), mock.patch.dict(os.environ, {"COMFYUI_MODELS": "/env/models"}):
            self.assertEqual(te.resolve_comfyui_models_root(), "/env/models")
        with mock.patch.dict(sys.modules, {"folder_paths": broken}), mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(te.resolve_comfyui_models_root())

    def test_resolve_checkpoint_walks_the_model_link(self):
        graph = {
            "7": {"class_type": "MiniMaxH3MasterExtender", "inputs": {"model": ["6", 0], "clip": ["2", 0]}},
            "6": {"class_type": "LTX_lora_loader", "inputs": {"model": ["5", 0], "lora_name": "x.safetensors"}},
            "5": {"class_type": "LoraLoader", "inputs": {"model": ["4", 0], "clip": ["2", 0]}},
            "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["3", 0]}},
            "3": {"class_type": "UNETLoader", "inputs": {"unet_name": "h3\\hyb25-nvfp4.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen.safetensors"}},
        }
        self.assertEqual(te.resolve_checkpoint_name(graph, 7), "h3\\hyb25-nvfp4.safetensors")
        graph["3"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ck.safetensors"}}
        self.assertEqual(te.resolve_checkpoint_name(graph, "7"), "ck.safetensors")

    def test_resolve_checkpoint_through_a_switch_and_fallbacks(self):
        graph = {
            "9": {"class_type": "MiniMaxH3MasterExtender", "inputs": {"model": ["8", 0]}},
            "8": {"class_type": "ComfySwitchNode", "inputs": {"switch": False, "on_true": ["1", 0], "on_false": ["2", 0]}},
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "true.safetensors"}},
            "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "false.safetensors"}},
        }
        self.assertEqual(te.resolve_checkpoint_name(graph, "9"), "false.safetensors")
        graph["8"]["inputs"]["switch"] = True
        self.assertEqual(te.resolve_checkpoint_name(graph, "9"), "true.safetensors")
        graph["8"]["inputs"]["switch"] = ["5", 0]            # linked switch: either branch will do, on_true first
        self.assertEqual(te.resolve_checkpoint_name(graph, "9"), "true.safetensors")
        self.assertEqual(te.resolve_checkpoint_name({}, "9"), te.FALLBACK_CHECKPOINT)
        self.assertEqual(te.resolve_checkpoint_name(None, "9", "mine.safetensors"), "mine.safetensors")
        loop = {"1": {"inputs": {"model": ["2", 0]}}, "2": {"inputs": {"model": ["1", 0]}}}
        self.assertEqual(te.resolve_checkpoint_name(loop, "1", "fb"), "fb")

    def test_text_encoder_resolution(self):
        graph = {
            "9": {"class_type": "MiniMaxH3MasterExtender", "inputs": {"clip": ["8", 0]}},
            "8": {"class_type": "ComfySwitchNode", "inputs": {"switch": True, "on_true": ["1", 0], "on_false": ["2", 0]}},
            "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": "Qwen3VL-Heretic-NVFP4.safetensors"}},
            "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name": "other.safetensors"}},
        }
        self.assertEqual(te.resolve_text_encoder_name(graph, "9"), "Qwen3VL-Heretic-NVFP4.safetensors")
        graph["8"]["inputs"]["switch"] = False
        self.assertEqual(te.resolve_text_encoder_name(graph, 9), "other.safetensors")
        graph["9"]["inputs"]["clip"] = ["3", 0]
        graph["3"] = {"class_type": "MolmoH3EncoderLoader", "inputs": {"model": "molmo"}}
        self.assertIsNone(te.resolve_text_encoder_name(graph, "9"))
        self.assertIsNone(te.resolve_text_encoder_name({}, "9"))

    def test_text_quant_from_the_encoder_name(self):
        for name, want in (("Q-Heretic-NVFP4.safetensors", "nvfp4a8"), ("q-int4.safetensors", "w4a8"), ("q-W4A8.safetensors", "w4a8"),
                           ("q-int8.safetensors", "int8"), ("q-bf16.safetensors", "auto")):
            self.assertEqual(te.text_quant(None, name), want, name)
        self.touch("text_encoders", te.NVFP4_AWQ_TEXT_ENCODER)
        self.assertEqual(te.text_quant(str(self.root), "q-bf16.safetensors"), "auto", "a named encoder beats the installed-file guess")
        self.assertEqual(te.text_quant(str(self.root), None), "nvfp4a8")

    def test_upstream_active_loras(self):
        def graph(node):
            return {"9": {"class_type": "MiniMaxH3MasterExtender", "inputs": {"model": ["1", 0]}},
                    "1": node, "0": {"class_type": "UNETLoader", "inputs": {"unet_name": "u"}}}
        ltx = lambda stack: {"class_type": "LTX_lora_loader", "inputs": {"model": ["0", 0], "stack_data": json.dumps(stack)}}
        self.assertEqual(te.has_upstream_active_loras(graph({"class_type": "UNETLoader", "inputs": {}}), "9"), (False, ""))
        self.assertEqual(te.has_upstream_active_loras(graph(ltx([])), "9"), (False, ""))
        self.assertEqual(te.has_upstream_active_loras(graph(ltx([{"lora": "a.safetensors", "enabled": False}])), "9"), (False, ""))
        self.assertEqual(te.has_upstream_active_loras(graph(ltx([{"lora": "none"}, {"lora": "a", "strength": 0}])), "9"), (False, ""))
        on, why = te.has_upstream_active_loras(graph(ltx([{"lora": "a.safetensors", "strength": 0.8}])), "9")
        self.assertTrue(on)
        self.assertIn("a.safetensors", why)
        self.assertTrue(te.has_upstream_active_loras(graph(ltx([{"lora": "a.safetensors"}])), "9")[0], "enabled and strength default to on / 1.0")
        self.assertTrue(te.has_upstream_active_loras(graph({"class_type": "LoraLoader", "inputs": {"model": ["0", 0], "lora_name": "x", "strength_model": 1.0}}), "9")[0])
        self.assertFalse(te.has_upstream_active_loras(graph({"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["0", 0], "lora_name": "x", "strength_model": 0}}), "9")[0])
        self.assertFalse(te.has_upstream_active_loras(graph({"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["0", 0], "lora_name": "none", "strength_model": 1}}), "9")[0])

    def test_resolve_upstream_loras(self):
        def g(*nodes):
            """a chain UNET(0) -> nodes[0] (id 1) -> nodes[1] (id 2) ... -> Master Extender (id 9)"""
            graph = {"0": {"class_type": "UNETLoader", "inputs": {"unet_name": "u"}}}
            previous = "0"
            for n, node in enumerate(nodes, 1):
                graph[str(n)] = {"class_type": node[0], "inputs": {"model": [previous, 0], **node[1]}}
                previous = str(n)
            graph["9"] = {"class_type": "MiniMaxH3MasterExtender", "inputs": {"model": [previous, 0]}}
            return graph
        ltx = lambda stack, as_str=True: ("LTX_lora_loader", {"stack_data": json.dumps(stack) if as_str else stack})
        loader = lambda name, m=1.0, c=0.0: ("LoraLoader", {"lora_name": name, "strength_model": m, "strength_clip": c})
        only = lambda name, m=1.0: ("LoraLoaderModelOnly", {"lora_name": name, "strength_model": m})
        resolve = te.resolve_upstream_loras
        self.assertEqual(resolve(g(), "9"), [])
        self.assertEqual(resolve({}, "9"), [])
        # LTX_lora_loader: stack order, enabled / zero strength / none dropped, strength defaults 1.0, list or JSON string
        stack = [{"lora": "a.safetensors", "strength": 0.8}, {"lora": "off.safetensors", "enabled": False}, {"lora": "none"},
                 {"lora": "zero.safetensors", "strength": 0}, {"lora": "b.safetensors"}, {"lora": "c.safetensors", "strength": -0.5, "enabled": True}]
        want = [("a.safetensors", 0.8), ("b.safetensors", 1.0), ("c.safetensors", -0.5)]
        self.assertEqual(resolve(g(ltx(stack)), "9"), want)
        self.assertEqual(resolve(g(ltx(stack, as_str=False)), "9"), want)
        self.assertEqual(resolve(g(("LTX_lora_loader", {"stack_data": "not json"})), "9"), [])
        # LoraLoader / LoraLoaderModelOnly
        self.assertEqual(resolve(g(loader("x.safetensors", 0.7)), "9"), [("x.safetensors", 0.7)])
        self.assertEqual(resolve(g(only("y.safetensors")), "9"), [("y.safetensors", 1.0)])
        self.assertEqual(resolve(g(only("y.safetensors", 0), loader("none")), "9"), [])
        # chained loaders: nearest the UNET first, the loader next to the Master Extender last
        self.assertEqual(resolve(g(only("first.safetensors", 0.5), ltx([{"lora": "s1.safetensors", "strength": 0.1}, {"lora": "s2.safetensors", "strength": 0.2}]),
                                   loader("last.safetensors", 0.9)), "9"),
                         [("first.safetensors", 0.5), ("s1.safetensors", 0.1), ("s2.safetensors", 0.2), ("last.safetensors", 0.9)])
        # strength_clip is reported, not forwarded
        notes = []
        self.assertEqual(resolve(g(loader("x.safetensors", 1.0, 0.6), only("z.safetensors")), "9", notes=notes), [("x.safetensors", 1.0), ("z.safetensors", 1.0)])
        self.assertEqual(len(notes), 1)
        self.assertIn("strength_clip", notes[0])
        self.assertIn("x.safetensors", notes[0])
        # switches: a boolean switch follows its active branch only
        graph = g(only("base.safetensors"))
        graph["7"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "true.safetensors", "strength_model": 1}}
        graph["8"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "false.safetensors", "strength_model": 1}}
        graph["6"] = {"class_type": "ComfySwitchNode", "inputs": {"switch": True, "on_true": ["7", 0], "on_false": ["8", 0]}}
        graph["9"]["inputs"]["model"] = ["6", 0]
        self.assertEqual(resolve(graph, "9"), [("base.safetensors", 1.0), ("true.safetensors", 1.0)])
        graph["6"]["inputs"]["switch"] = False
        self.assertEqual(resolve(graph, "9"), [("base.safetensors", 1.0), ("false.safetensors", 1.0)])
        # the legacy helpers delegate
        self.assertEqual(te.has_upstream_active_loras(g(only("a.safetensors"), only("b.safetensors")), "9"), (True, "a.safetensors, b.safetensors"))
        self.assertEqual(te.unsupported_upstream_loras(g(only("a.safetensors"), only("b.safetensors")), "9"), (False, ""))
        self.assertEqual(te.unsupported_upstream_loras(g(only("a.safetensors"), only("old.PT")), "9"), (True, "old.PT"))
        self.assertEqual(te.unsupported_upstream_loras(g(only("old.ckpt", 0)), "9"), (False, ""), "an inactive LoRA never blocks")

    def test_quant_detection(self):
        self.assertEqual(te.checkpoint_dit_quant("a-nvfp4.safetensors"), "nvfp4")
        self.assertEqual(te.checkpoint_dit_quant("h3\\a-int4.safetensors"), "w4a8")
        self.assertEqual(te.checkpoint_dit_quant("a-int8.safetensors"), "int8")
        self.assertEqual(te.checkpoint_dit_quant("plain.safetensors"), "int8")
        self.assertEqual(te.lora_apply_mode("a-nvfp4.safetensors"), "branch")
        self.assertEqual(te.lora_apply_mode("a-int4.safetensors"), "branch")
        self.assertEqual(te.lora_apply_mode("a-int8.safetensors"), "fold")
        self.assertEqual(te.text_quant(str(self.root)), "auto")
        self.touch("text_encoders", te.NVFP4_AWQ_TEXT_ENCODER)
        self.assertEqual(te.text_quant(str(self.root)), "nvfp4a8")
        self.assertEqual(te.text_quant(None), "auto")


class Compatibility(unittest.TestCase):
    def test_pih3_15_dwd_single_pass_4_and_2_step(self):
        for steps in (2, 4):
            self.assertTrue(ok(pih3_steps=steps)[0], steps)
        self.assertFalse(ok(pih3_steps=3)[0])

    def test_presets_settings_never_block_tela(self):
        # every Spark preset: ref_codec_prune, chain_memory picture + context, the opt_v1_chain recipe, TST, identity continuity
        verdict, reason = ok(pih3_steps=4, final_decode="standard", diversity_lora="none", pass1_cfg=1.0, semantic_bridge="none",
                             audio_refine_steps=0, time_gate="", pih3_adapter_json="")
        self.assertTrue(verdict, reason)

    def test_unsupported_phase_1_cases_say_why(self):
        cases = {
            "pass 2": dict(pass2_enabled=True),
            "ultraframe": dict(pih3_version="UltraFrame DWD (Ref2VA)"),
            "1.0 dwd": dict(pih3_version="1.0 DWD"),
            "pass1_steps": dict(pass1_steps=3),
            "diversity": dict(diversity_lora="h3\\ReDiverse.safetensors"),
            "x2": dict(final_decode="MiniMax-H3-X2-Detail-v1.safetensors"),
            "time gate": dict(time_gate='{"lora": "x"}'),
            "adapter json": dict(pih3_adapter_json='{"strength": 0.8}'),
            "audio refine": dict(audio_refine_steps=2),
            "upstream loras": dict(upstream_loras="LoraLoader: x.safetensors"),
            "cfg": dict(pass1_cfg=4.5),
            "other mode": dict(accel_mode="HyperFlow 8-step"),
            "per clip lora": dict(clips=[{"prompt": "a", "duration": 5, "loras": [["x.safetensors", 1.0]]}]),
            "no binary": dict(tela_bin=None),
        }
        for name, over in cases.items():
            verdict, reason = ok(**over)
            self.assertFalse(verdict, name)
            self.assertTrue(reason and isinstance(reason, str), name)

    def test_semantic_bridge_never_blocks(self):
        for bridge in ("none", "BUNNY_H3_ActionLogic_Bridge_V2.safetensors"):
            self.assertTrue(ok(semantic_bridge=bridge, pih3_steps=4)[0], bridge)
        verdict, reason = ok(upstream_loras="LoraLoader: x.safetensors")
        self.assertFalse(verdict)
        self.assertIn("upstream LoRA stack is not forwarded to tela", reason)

    def test_upstream_safetensors_loras_are_accepted_and_other_formats_refused(self):
        for loras in ([], [("a.safetensors", 0.8)], [("h3\\a.safetensors", 0.8), ("B.SAFETENSORS", 0.5)], (("a.safetensors", 1.0),), ""):
            for kw in (dict(), dict(pih3_steps=4), dict(accel_mode="Turbo LoRA", turbo_lora="h3\\pika.safetensors"),
                       dict(accel_mode=te.ANYFLOW2_ACCEL_MODE, turbo_lora="h3\\anyflow.safetensors")):
                self.assertTrue(ok(upstream_loras=loras, **kw)[0], f"{loras} {kw}")
        verdict, reason = ok(upstream_loras=[("a.safetensors", 1.0), ("old.pt", 1.0)])
        self.assertFalse(verdict)
        self.assertIn("old.pt", reason)
        self.assertIn(".safetensors", reason)
        self.assertFalse(ok(upstream_loras=[("x.ckpt", 1.0)])[0])

    def test_pass2_variants_are_all_refused(self):
        for engine in ("LoRA refine", "pi-H3 refine (DWD, no VAE decode)", "upscale only (no Pass 2)"):
            self.assertFalse(ok(pass2_enabled=True, pass2_engine=engine)[0], engine)
        self.assertFalse(ok(accel_mode="Turbo LoRA", pass2_enabled=True, turbo_lora="h3\\pika.safetensors", pass1_steps=3)[0])

    def test_turbo_lora_and_anyflow(self):
        turbo = dict(accel_mode="Turbo LoRA", pih3_version="1.0 DWD")
        self.assertTrue(ok(**turbo, turbo_lora="h3\\minimax_h3_DMAD_4step.safetensors")[0])
        self.assertFalse(ok(**turbo, turbo_lora="none")[0])
        self.assertFalse(ok(**turbo, turbo_lora="x.safetensors", turbo_sampler="dpmpp_2m")[0])
        self.assertFalse(ok(**turbo, turbo_lora="x.safetensors", turbo_scheduler="beta")[0])
        anyflow = dict(accel_mode="AnyFlow 2.0", pih3_version="1.0 DWD")
        self.assertTrue(ok(**anyflow, turbo_lora="h3\\AnyFlow2-4step.safetensors")[0])
        verdict, reason = ok(**anyflow, turbo_lora="h3\\AnyFlow2-H3-Ref2VA-33B-4step.pt")
        self.assertFalse(verdict)
        self.assertIn(".pt", reason)

    def test_binary_lookup_is_the_default(self):
        with mock.patch.object(te, "find_tela_bin", return_value=None):
            verdict, reason = te.can_use_tela(PI["accel_mode"], False, "LoRA refine", "1.5 DWD", 0, CLIPS)
        self.assertFalse(verdict)
        self.assertIn("not found", reason)

    def test_backend_choice(self):
        self.assertTrue(te.use_tela("auto (tela)", True, "ok"))
        self.assertFalse(te.use_tela("auto (tela)", False, "why"))
        self.assertTrue(te.use_tela("tela", True, "ok"))
        self.assertFalse(te.use_tela("comfyui", True, "ok"))
        with self.assertRaisesRegex(ValueError, "cannot render this run: because"):
            te.use_tela("tela", False, "because")
        self.assertFalse(te.use_tela("", False, "x"))            # an unknown value behaves as auto
        self.assertTrue(te.use_tela(None, True, "x"))

    def test_constants_match_the_engine(self):
        source = (ROOT / "pdd_pure_engine.py").read_text(encoding="utf-8")
        self.assertIn(f'PIH3_ACCEL_MODE = "{te.PIH3_ACCEL_MODE}"', source)
        self.assertIn(f'ANYFLOW2_ACCEL_MODE = "{te.ANYFLOW2_ACCEL_MODE}"', source)
        self.assertIn('"1.5 DWD": ({2: "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors", 4: "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"}', source)
        self.assertIn('"Turbo LoRA"', (ROOT / "master_node.py").read_text(encoding="utf-8"))
        ns = _functions_from(ROOT / "pdd_pure_engine.py", {"duration_to_h3_frames"})
        for seconds in (0.1, 1, 4.9, 5, 10, 15, 29.5, 60):
            self.assertEqual(te.h3_frame_count(seconds), ns["duration_to_h3_frames"](seconds), seconds)

    def test_frame_counts_follow_h3_17k_plus_5(self):
        self.assertEqual([te.h3_frame_count(s) for s in (15, 5, 10)], [362, 124, 243])


class CommandLine(unittest.TestCase):
    def test_pih3_flags(self):
        for steps in (2, 4):
            flags = te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=steps)
            self.assertEqual(flags, ["--dwd-adapter", f"pi_h3_1_5_{steps}step_dwd_adapter_int8_convrot.safetensors", "--sampler", "piflow",
                                     "--steps", str(steps), "--shift", "12/3", "--cfg", "1.0", "--lora", "none"])

    def test_turbo_flags_fold_or_branch(self):
        kw = dict(turbo_lora="h3\\dmad.safetensors", turbo_lora_strength=0.8, pdd_nfe="4", resolve_lora=lambda n: "/loras/" + n.replace("\\", "/"))
        fold = te.mode_flags("Turbo LoRA", checkpoint_name="a-int8.safetensors", **kw)
        self.assertEqual(fold, ["--lora", "/loras/h3/dmad.safetensors:0.8:fold", "--sampler", "euler", "--steps", "4", "--cfg", "1.0"])
        for name in ("a-nvfp4.safetensors", "a-int4.safetensors"):
            self.assertTrue(te.mode_flags("Turbo LoRA", checkpoint_name=name, **kw)[1].endswith(":0.8:branch"), name)

    def test_quant_and_spark_flags(self):
        with mock.patch.object(te, "text_quant", return_value="nvfp4a8"):
            flags = te.quant_flags("x-nvfp4.safetensors", "/m", "fp8")
        self.assertEqual(flags, ["--quant", "dit=nvfp4", "--quant", "text=nvfp4a8", "--quant", "attn=fp8"])
        self.assertEqual(te.quant_flags("x-int4.safetensors", None, "int8")[1], "dit=w4a8")
        self.assertEqual(te.quant_flags("x.safetensors", None, "bogus")[-1], "attn=fp4")
        self.assertEqual(te.spark_flags(True, "spark-attn", 0.95), ["--spark", "on", "--spark-topk", "0.05", "--spark-warmup", "0"])
        self.assertEqual(te.spark_flags(True, "spark-attn", 0.9)[3], "0.1")
        self.assertEqual(te.spark_flags(True, "spark-attn", 0.999)[3], "0.01")      # at least 1 %
        self.assertEqual(te.spark_flags(True, "spark-attn", -5)[3], "1.0")          # at most everything
        self.assertEqual(te.spark_flags(True, "sla", 0.9), ["--spark", "off"])
        self.assertEqual(te.spark_flags(False, "spark-attn", 0.9), ["--spark", "off"])

    def test_fp4_steps_down_on_pre_blackwell(self):
        torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda: (8, 9)))
        with mock.patch.dict(sys.modules, {"torch": torch_stub}):
            self.assertEqual(te.effective_attn("fp4"), "fp8")
            self.assertEqual(te.effective_attn("int8"), "int8")
        torch_stub.cuda.get_device_capability = lambda: (12, 0)
        with mock.patch.dict(sys.modules, {"torch": torch_stub}):
            self.assertEqual(te.effective_attn("fp4"), "fp4")

    def test_single_clip_command(self):
        cmd = te.build_render_cmd("/bin/tela", checkpoint_name="c.safetensors", width=1280, height=736, out_path="/o/clip.mp4", flags=["--cfg", "1.0"],
                                  pictures=["/i/a.png", "/i/b.png"], media_refs=["/i/v.mp4"], prompt_file="/w/p.txt", seed=7, frames=362,
                                  first_frame="/w/ff.png")
        self.assertEqual(cmd[:2], ["/bin/tela", "render"])
        self.assertEqual(cmd[cmd.index("--width") + 1], "1280")
        self.assertEqual(cmd[cmd.index("--height") + 1], "736")
        self.assertEqual(cmd[cmd.index("--frames") + 1], "362")
        self.assertEqual(cmd[cmd.index("--first-frame") + 1], "/w/ff.png")
        self.assertEqual([cmd[i + 1] for i, a in enumerate(cmd) if a == "--ref"], ["/i/a.png", "/i/b.png", "/i/v.mp4"])
        self.assertEqual(cmd[-2:], ["-o", "/o/clip.mp4"])
        self.assertNotIn("--text-encoder", cmd)
        self.assertNotIn("--fps", cmd)                                    # tela v0.5.18 has no --fps (H3 is always 24 fps)
        self.assertEqual(cmd[cmd.index("--audio") + 1], "generate")
        self.assertEqual(cmd[cmd.index("--preview") + 1], "off")        # no Kitty preview art in ComfyUI's pipe
        self.assertNotIn("--shots", cmd)
        self.assertEqual(cmd[cmd.index("--prompt") + 1], "@/w/p.txt")       # the prompt never travels on the command line

    def test_text_encoder_flag(self):
        for kwargs in (dict(prompt_file="/w/p.txt", frames=10), dict(shots_file="/w/s.json")):
            cmd = te.build_render_cmd("tela", checkpoint_name="c", width=64, height=64, out_path="o.mp4", flags=[], text_encoder="enc-nvfp4.safetensors", **kwargs)
            self.assertEqual(cmd[cmd.index("--text-encoder") + 1], "enc-nvfp4.safetensors")

    def test_storyboard_chain_and_per_clip_refs(self):
        shots = [{"prompt": "p1", "frames": 362, "seed": 1}, {"prompt": "p2", "frames": 124, "seed": 2},
                 {"prompt": "p3", "frames": 243, "seed": 3, "refs": ["/i/c.png"]}, {"prompt": "p4", "frames": 124, "seed": 4, "refs": ["/i/a.png"]}]
        board = te.build_storyboard(shots, pictures=["/i/a.png"])
        self.assertEqual([s["first_frame"] for s in board["shots"][1:]], ["prev"] * 3)
        self.assertNotIn("first_frame", board["shots"][0])
        self.assertEqual(board["shots"][2]["ref"], ["/i/c.png"])
        self.assertNotIn("ref", board["shots"][3])                # same as the global pictures: no override
        self.assertEqual([s["frames"] for s in board["shots"]], [362, 124, 243, 124])
        resumed = te.build_storyboard(shots[:2], first_frame="/w/last_of_clip_1.png", pictures=[])
        self.assertEqual(resumed["shots"][0]["first_frame"], "/w/last_of_clip_1.png")
        self.assertEqual(resumed["shots"][1]["first_frame"], "prev")
        cmd = te.build_render_cmd("tela", checkpoint_name="c", width=64, height=64, out_path="o.mp4", flags=[], shots_file="/w/storyboard.json")
        self.assertEqual(cmd[cmd.index("--shots") + 1], "@/w/storyboard.json")
        self.assertNotIn("--prompt", cmd)

    def test_picture_list_follows_clip_refs(self):
        paths = {"ref_image_0": "/a", "ref_image_1": "/b", "ref_image_2": "/c"}
        self.assertEqual(te.picture_list(paths, {}), ["/a", "/b", "/c"])
        self.assertEqual(te.picture_list(paths, {"refs": [3, 1]}), ["/c", "/a"])

    def test_progress_lines(self):
        self.assertEqual(te.parse_progress("encode text 1.2s")[0], "encode")
        stage, message, pct = te.parse_progress("  step 3/4 (0.8 s/it)")
        self.assertEqual((stage, message), ("sample", "step 3/4"))
        self.assertTrue(0 < pct < 0.95)
        self.assertEqual(te.parse_progress("decode video")[0], "decode")
        self.assertEqual(te.parse_progress("shot 2/3")[:2], ("shot", "shot 2/3"))
        self.assertEqual(te.parse_progress("shot i=2/3 frames=362 seed=5")[:2], ("shot", "shot 2/3"))
        self.assertIsNone(te.parse_progress("loading weights"))
        self.assertIn("shot 2/3", te.parse_progress("step 1/4", shot=(2, 3))[1])

    def test_env(self):
        env = te.tela_env("/models", {"PATH": "p"})
        self.assertEqual((env["COMFYUI_MODELS"], env["TELA_OVERWRITE"], env["PATH"]), ("/models", "1", "p"))


class UpstreamLoraFlags(unittest.TestCase):
    LORAS = [("h3\\style.safetensors", 0.8), ("detail.safetensors", 0.5)]

    def test_modes_by_checkpoint(self):
        resolve = lambda name: "C:\\loras\\" + name
        for checkpoint, mode in (("hyb25-int8.safetensors", "fold"), ("hyb25-bf16.safetensors", "fold"),
                                 ("hyb25-nvfp4.safetensors", "branch"), ("hyb25-int4.safetensors", "branch")):
            flags = te.upstream_lora_flags(self.LORAS, checkpoint_name=checkpoint, resolve_lora=resolve)
            self.assertEqual(flags, ["--lora", f"C:\\loras\\h3\\style.safetensors:0.8:{mode}", "--lora", f"C:\\loras\\detail.safetensors:0.5:{mode}"], checkpoint)
        self.assertEqual(te.upstream_lora_flags([], checkpoint_name="x-int8.safetensors"), [])
        self.assertEqual(te.upstream_lora_flags([("a.safetensors", 1)]), ["--lora", f"a.safetensors:1.0:{te.lora_apply_mode(te.FALLBACK_CHECKPOINT)}"])

    def test_pih3_clears_first_then_stacks_the_user_loras(self):
        mode = te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=4, checkpoint_name="c-int8.safetensors")
        flags = mode + te.upstream_lora_flags(self.LORAS, checkpoint_name="c-int8.safetensors")
        loras = [flags[i + 1] for i, f in enumerate(flags) if f == "--lora"]
        self.assertEqual(loras, ["none", "h3\\style.safetensors:0.8:fold", "detail.safetensors:0.5:fold"])
        self.assertLess(flags.index("--dwd-adapter"), flags.index("--lora"))

    def test_turbo_lora_stays_first_and_the_user_loras_stack_after_it(self):
        mode = te.mode_flags("Turbo LoRA", turbo_lora="h3\\pika.safetensors", turbo_lora_strength=1.0, checkpoint_name="c-nvfp4.safetensors")
        flags = mode + te.upstream_lora_flags(self.LORAS, checkpoint_name="c-nvfp4.safetensors")
        loras = [flags[i + 1] for i, f in enumerate(flags) if f == "--lora"]
        self.assertEqual(loras, ["h3\\pika.safetensors:1.0:branch", "h3\\style.safetensors:0.8:branch", "detail.safetensors:0.5:branch"])

    def test_serve_options_keep_every_lora_in_order(self):
        flags = te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=2, checkpoint_name="c-int8.safetensors") + \
            te.upstream_lora_flags([("/l/p1.safetensors", 0.8), ("/l/p2.safetensors", 0.5)], checkpoint_name="c-int8.safetensors") + \
            te.quant_flags("c-int8.safetensors", None, "fp8")
        options = te.flags_to_serve_options(flags, checkpoint_name="c-int8.safetensors")
        self.assertEqual([o for o in options if o.startswith("lora=")], ["lora=none", "lora=/l/p1.safetensors:0.8:fold", "lora=/l/p2.safetensors:0.5:fold"])
        self.assertEqual([o for o in options if o.startswith("quant=")], ["quant=dit=int8", "quant=text=auto", "quant=attn=fp8"])

    def test_loggable_flags_show_lora_file_names_only(self):
        flags = ["--lora", "none", "--lora", "C:\\ComfyUI\\models\\loras\\h3\\style.safetensors:0.8:fold", "--lora", "/m/loras/detail.safetensors:0.5:branch"]
        logged = te._loggable_flags(flags)
        self.assertIn("style.safetensors:0.8:fold", logged)
        self.assertIn("detail.safetensors:0.5:branch", logged)
        self.assertNotIn("models", logged)
        self.assertNotIn("/m/", logged)

    def test_signature_only_changes_when_loras_are_forwarded(self):
        base = te.backend_signature(True, "fp8")
        self.assertEqual(te.backend_signature(True, "fp8", upstream_loras=[]), base)
        self.assertEqual(base, ["tela", "fp8"])
        one = te.backend_signature(True, "fp8", upstream_loras=[("a.safetensors", 0.8)])
        self.assertEqual(one, ["tela", "fp8", "loras:a.safetensors:0.8"])
        self.assertNotEqual(one, te.backend_signature(True, "fp8", upstream_loras=[("a.safetensors", 0.7)]))
        self.assertNotEqual(one, te.backend_signature(True, "fp8", upstream_loras=[("a.safetensors", 0.8), ("b.safetensors", 1.0)]))
        self.assertIsNone(te.backend_signature(False, "fp8", upstream_loras=[("a.safetensors", 0.8)]))


class RunProcess(unittest.TestCase):
    def test_progress_perf_and_failure(self):
        script = "print('encode', flush=True)\nprint('step 1/2', flush=True)\nprint('step 2/2', flush=True)\nprint('[tela:perf] total 1.0s peak 20 GB', flush=True)\nprint('decode')"
        events = []
        with self.assertLogs("minimax_h3_master_extender.tela", level="INFO") as logs:
            perf = te.run_tela([sys.executable, "-c", script], dict(os.environ), progress_hook=lambda *a: events.append(a), interrupted=lambda: False)
        self.assertEqual([e[0] for e in events], ["encode", "sample", "sample", "decode"])
        self.assertEqual(len(perf), 1)
        self.assertTrue(any("[tela:perf]" in line for line in logs.output))
        fail = "print('boom: the secret prompt text')\nraise SystemExit(3)"
        with self.assertRaisesRegex(RuntimeError, "code 3"):
            te.run_tela([sys.executable, "-c", fail], dict(os.environ), interrupted=lambda: False)

    def test_cancel_terminates_the_child_promptly(self):
        script = "import time\nprint('step 1/4', flush=True)\ntime.sleep(60)"
        state = {"seen": False}
        started = time.time()
        procs = []

        def popen(*a, **k):
            procs.append(subprocess.Popen(*a, **k))
            return procs[0]

        with self.assertRaises(Exception) as ctx:
            te.run_tela([sys.executable, "-c", script], dict(os.environ), progress_hook=lambda *a: state.update(seen=True),
                        interrupted=lambda: state["seen"], popen=popen)
        self.assertLess(time.time() - started, 20)
        self.assertIsNotNone(procs[0].poll(), "tela child still running after Cancel")
        self.assertNotIn("exited with code", str(ctx.exception))

    def test_prompt_text_is_not_logged(self):
        # run_tela keeps only [tela:perf] lines in the log; ordinary output never reaches it
        script = "print('the secret prompt text', flush=True)"
        with self.assertLogs("minimax_h3_master_extender.tela", level="DEBUG") as logs:
            te._LOG.info("sentinel")
            te.run_tela([sys.executable, "-c", script], dict(os.environ), interrupted=lambda: False)
        self.assertFalse(any("secret prompt" in line for line in logs.output))


@unittest.skipUnless(FFMPEG, "ffmpeg is required")
class MediaTools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def make_video(self, name, frames, color="testsrc", sr=48000, audio=True, size="128x96", fps=24):
        path = self.root / name
        cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"{color}=size={size}:rate={fps}"]
        if audio:
            cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={sr}"]
        cmd += ["-frames:v", str(frames)]
        if audio:
            cmd += ["-t", f"{frames / fps:.6f}", "-ac", "2", "-c:a", "aac"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "12", str(path)]
        subprocess.run(cmd, check=True)
        return str(path)

    def test_probe(self):
        path = self.make_video("a.mp4", 48)
        info = te.probe_media(FFMPEG, path)
        self.assertEqual((info["frames"], info["width"], info["height"], info["sample_rate"], info["channels"]), (48, 128, 96, 48000, 2))
        self.assertTrue(info["has_audio"])
        self.assertFalse(te.probe_media(FFMPEG, self.make_video("n.mp4", 10, audio=False))["has_audio"])

    def test_split_is_frame_exact_with_matching_audio(self):
        counts = [124, 36, 53]                       # deliberately not on keyframe boundaries (-g 12)
        batch = self.make_video("batch.mp4", sum(counts))
        paths = te.split_batch_mp4(FFMPEG, batch, counts, self.root / "split")
        self.assertEqual(len(paths), 3)
        total_audio = 0
        for path, count in zip(paths, counts):
            info = te.probe_media(FFMPEG, path)
            self.assertEqual(info["frames"], count)
            samples = len(subprocess.run([FFMPEG, "-v", "error", "-i", path, "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"],
                                         capture_output=True, check=True).stdout) // 8
            self.assertLessEqual(abs(samples - round(count / 24 * 48000)), 2, "audio slice length")
            total_audio += samples
        self.assertLessEqual(abs(total_audio - round(sum(counts) / 24 * 48000)), 6, "no audio drift across the cuts")

    def test_split_content_starts_at_the_right_frame(self):
        # the first frame of slice 2 is frame 40 of the batch (testsrc draws a frame counter)
        batch = self.make_video("batch.mp4", 80, audio=False)
        paths = te.split_batch_mp4(FFMPEG, batch, [40, 40], self.root / "split")
        want = subprocess.run([FFMPEG, "-v", "error", "-i", batch, "-vf", "select=eq(n\\,40)", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                              capture_output=True, check=True).stdout
        got = subprocess.run([FFMPEG, "-v", "error", "-i", paths[1], "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        self.assertEqual(len(want), len(got))
        diff = sum(abs(a - b) for a, b in zip(want, got)) / len(want)
        self.assertLess(diff, 6.0)
        wrong = subprocess.run([FFMPEG, "-v", "error", "-i", batch, "-vf", "select=eq(n\\,0)", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                               capture_output=True, check=True).stdout
        self.assertGreater(sum(abs(a - b) for a, b in zip(wrong, got)) / len(wrong), diff)

    def test_split_rejects_a_short_batch(self):
        batch = self.make_video("short.mp4", 30)
        with self.assertRaisesRegex(RuntimeError, "30 frames for a storyboard of 60"):
            te.split_batch_mp4(FFMPEG, batch, [30, 30], self.root / "split")

    def test_split_silent_batch(self):
        batch = self.make_video("silent.mp4", 20, audio=False)
        paths = te.split_batch_mp4(FFMPEG, batch, [8, 12], self.root / "split")
        self.assertEqual([te.probe_media(FFMPEG, p)["frames"] for p in paths], [8, 12])

    def test_last_frame_png(self):
        path = self.make_video("a.mp4", 30, audio=False)
        png = te.extract_last_frame_png(FFMPEG, path, self.root / "last.png", 30)
        self.assertTrue(Path(png).stat().st_size > 100)

    @unittest.skipIf(torch is None, "torch is required")
    def test_socket_video_and_audio_references_are_written_as_files(self):
        frames = torch.rand(12, 64, 96, 3)
        audio = {"waveform": torch.zeros(1, 2, 24000), "sample_rate": 48000}
        paths = te.resolve_media_refs({"videos": [], "audios": []}, {"ref_video_0": frames, "ref_video_1": frames}, {"ref_video_audio_0": audio},
                                      {"ref_audio_0": audio}, self.root / "media", FFMPEG)
        self.assertEqual([Path(p).name for p in paths], ["ref_video_0.mp4", "ref_video_1.mp4", "ref_audio_0.wav"])
        first = te.probe_media(FFMPEG, paths[0])
        self.assertEqual((first["frames"], first["width"], first["height"], first["has_audio"]), (12, 96, 64, True))
        self.assertFalse(te.probe_media(FFMPEG, paths[1])["has_audio"])
        self.assertGreater(Path(paths[2]).stat().st_size, 1000)

    def test_render_pending_batch_runs_one_process_and_splits(self):
        """A fake tela that writes a 3-shot batch: one process, a storyboard file, exact per-clip files."""
        counts = [te.h3_frame_count(d) for d in (5, 5, 5)]
        batch_src = self.make_video("batch_src.mp4", sum(counts))
        fake = self.root / "fake_tela.py"
        fake.write_text(
            "import sys, shutil, json\n"
            "a = sys.argv\n"
            "out = a[a.index('-o') + 1]\n"
            "board = json.load(open(a[a.index('--shots') + 1][1:]))\n"
            "assert [s['frames'] for s in board['shots']] == %r\n"
            "assert 'first_frame' not in board['shots'][0] and board['shots'][1]['first_frame'] == 'prev'\n"
            "print('shot 1/3'); print('step 1/4'); print('[tela:perf] ok')\n"
            "shutil.copy(%r, out)\n" % (counts, batch_src))
        calls = []

        def popen(cmd, **kw):
            calls.append(cmd)
            return subprocess.Popen([sys.executable, str(fake)] + cmd[2:], **kw)

        events = []
        jobs = [{"prompt": f"p{i}", "duration": 5, "seed": i, "refs": None} for i in range(3)]
        paths = te.render_pending("tela", FFMPEG, jobs=jobs, work_dir=self.root / "w", models_root="/m",
                                  settings={"checkpoint": "c", "width": 128, "height": 96, "flags": [], "pictures": []},
                                  progress_hook=lambda *a: events.append(a), interrupted=lambda: False, popen=popen, prepare=lambda: None)
        self.assertEqual(len(calls), 1)
        self.assertEqual([te.probe_media(FFMPEG, p)["frames"] for p in paths], counts)
        self.assertIn("shot", [e[0] for e in events])


class Fingerprints(unittest.TestCase):
    def setUp(self):
        self.ns = _functions_from(ROOT / "master_projects.py", {"_clip_identity", "_clip_fingerprint"})

    def fp(self, **kw):
        return self.ns["_clip_fingerprint"](None, {"prompt": "x", "duration": 15}, 42, **kw)

    def test_comfyui_fingerprints_are_unchanged(self):
        self.assertEqual(self.fp(), self.fp(backend=te.backend_signature(False, "fp4")))
        self.assertEqual(self.fp(single_te=True), self.fp(single_te=True, backend=None))

    def test_backend_and_attention_invalidate(self):
        comfy = self.fp()
        fp4 = self.fp(backend=te.backend_signature(True, "fp4"))
        fp8 = self.fp(backend=te.backend_signature(True, "fp8"))
        self.assertEqual(len({comfy, fp4, fp8}), 3)
        self.assertEqual(fp4, self.fp(backend=te.backend_signature(True, "fp4")))
        self.assertEqual(te.backend_signature(True, "weird"), ["tela", "fp4"])

    def test_panel_cache_states_compare_like_with_like(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        manifest_path = Path(tmp.name) / "chain.json"
        clips = [{"prompt": "a", "duration": 5, "seed": 3}, {"prompt": "b", "duration": 5, "seed": 4}]
        ns = _functions_from(ROOT / "master_projects.py", {"_clip_identity", "_clip_fingerprint", "clip_cache_states", "_chain_key"},
                             {"_chain_paths": lambda owner: (Path(tmp.name) / "d.h3cache", manifest_path), "_clip_videos": lambda data, count: [None] * count})
        backend = te.backend_signature(True, "fp8")
        previous, stored = None, []
        for clip in clips:
            previous = ns["_clip_fingerprint"](previous, clip, clip["seed"], None, True, backend=backend)
            stored.append(previous)
        manifest_path.write_text(json.dumps({"segments": [{}, {}], "clip_fingerprints": stored, "render_backend": backend}))
        self.assertEqual(ns["clip_cache_states"](clips, None, True)[0], ["cached", "cached"])
        manifest_path.write_text(json.dumps({"segments": [{}, {}], "clip_fingerprints": stored}))     # the same chain, but recorded as ComfyUI's
        self.assertEqual(ns["clip_cache_states"](clips, None, True)[0], ["stale", "stale"])

    def test_master_node_wires_the_new_inputs(self):
        source = (ROOT / "master_node.py").read_text(encoding="utf-8")
        order = [source.index(f'"{name}": (') for name in ("ref_codec_prune", "render_backend", "tela_attn", "tela_spectral_trace", "time_gate_json")]
        self.assertEqual(order, sorted(order), "new inputs sit after ref_codec_prune, before the time_gate_json socket")
        self.assertIn('"default": tela_engine.BACKEND_AUTO', source)
        self.assertIn("backend=backend", source)
        self.assertEqual(te.RENDER_BACKENDS, ["auto (tela)", "tela", "comfyui"])
        self.assertEqual(te.TELA_ATTN_MODES, ["fp4", "fp8", "int8"])
        js = (ROOT / "web" / "widget_migration.js").read_text(encoding="utf-8")
        self.assertIn('RENDER_BACKENDS = ["auto (tela)", "tela", "comfyui"]', js)
        self.assertIn('TELA_ATTN_MODES = ["fp4", "fp8", "int8"]', js)


# ---------------------------------------------------------------------------------------------------------------------
# The decoded-segment cache and Final Decode, with ComfyUI stubbed
# ---------------------------------------------------------------------------------------------------------------------

def _load_disk_module(output_dir):
    """motion_context_disk imported as a member of a bare package, with only ComfyUI's modules stubbed."""
    for name in list(sys.modules):
        if name == "h3ext" or name.startswith("h3ext."):
            del sys.modules[name]
    package = types.ModuleType("h3ext")
    package.__path__ = [str(ROOT)]
    sys.modules["h3ext"] = package

    def stub(name, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module
        return module

    class ProgressBar:
        def __init__(self, total, node_id=None):
            pass

        def update_absolute(self, *a, **k):
            pass

        def update(self, *a, **k):
            pass

    comfy = stub("comfy")
    comfy.nested_tensor = stub("comfy.nested_tensor")
    comfy.utils = stub("comfy.utils", ProgressBar=ProgressBar)
    stub("folder_paths", get_output_directory=lambda: str(output_dir), get_temp_directory=lambda: str(Path(output_dir) / "temp"))
    stub("comfy_api")
    stub("comfy_api.latest")
    stub("comfy_api.latest._input_impl")
    stub("comfy_api.latest._input_impl.video_types", VideoFromFile=lambda path: types.SimpleNamespace(path=path))
    stub("h3ext.motion_context_ram", FPS=24.0, _audio_exact_frames=None, _audio_t_for_frames=None, _auto_early_seam_shift=None,
         _frames_from_video_t=lambda t: t, _luma_map=None, _luma_stats=None, _pixel_frames=None, _steps_for_frames=lambda n: n,
         _streams_from_latent=None)
    spec = importlib.util.spec_from_file_location("h3ext.motion_context_disk", ROOT / "motion_context_disk.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["h3ext.motion_context_disk"] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(FFMPEG and torch is not None, "ffmpeg and torch are required")
class PredecodedSegments(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.saved_modules = dict(sys.modules)
        self.addCleanup(self.restore_modules)
        self.disk = _load_disk_module(self.root / "output")
        self.data_path, self.manifest_path, _ = self.disk._manifest_for_first("tela_test", 24.0)

    def restore_modules(self):
        for name in list(sys.modules):
            if name not in self.saved_modules:
                del sys.modules[name]
        sys.modules.update(self.saved_modules)

    def clip(self, name, frames, source="testsrc", sr=48000, audio=True):
        path = self.root / name
        cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"{source}=size=128x96:rate=24"]
        if audio:
            cmd += ["-f", "lavfi", "-i", f"sine=frequency={440 if name.startswith('a') else 660}:sample_rate={sr}", "-t", f"{frames / 24:.6f}", "-c:a", "aac", "-ac", "2"]
        cmd += ["-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
        subprocess.run(cmd, check=True)
        return str(path)

    def store(self, index, path, **kw):
        return self.disk.store_predecoded_mp4_segment(self.data_path, self.manifest_path, index, path, 24.0, **kw)

    def test_segment_descriptor_audio_and_guide_frame(self):
        mp4 = self.clip("a0.mp4", 36)
        manifest, info = self.store(0, mp4)
        self.assertEqual(info["frames"], 36)
        desc = manifest["segments"][0]
        self.assertEqual((desc["source"], desc["frames"], desc["trim_frames"], desc["index"]), ("tela", 36, 0, 0))
        self.assertEqual(manifest["final_frame_count"], 36)
        self.assertTrue(desc["decoded_mp4_blob"]["nbytes"] > 0)
        # the cached decoded video is real H.264 video-only
        blob = self.root / "blob.mp4"
        self.disk._copy_blob_to_file(self.data_path, desc["decoded_mp4_blob"], blob)
        probe = te.probe_media(FFMPEG, blob)
        self.assertEqual((probe["frames"], probe["has_audio"]), (36, False))
        # audio: (1, 2, N) float32, N = frames / fps * sr
        audio = self.disk._load_cached_decoded_audio(self.data_path, desc)
        wave = audio["waveform"]
        self.assertEqual((audio["sample_rate"], tuple(wave.shape[:2])), (48000, (1, 2)))
        self.assertEqual(int(wave.shape[2]), 72000)                  # exactly frames / fps of audio (AAC padding cut)
        self.assertGreater(float(wave.abs().max()), 0.05)
        # guide frame = the exact (1, H, W, 3) float32 last frame
        guide = self.disk._load_guide_frame(self.data_path, desc)
        self.assertEqual((tuple(guide.shape), guide.dtype), ((1, 96, 128, 3), torch.float32))
        want = subprocess.run([FFMPEG, "-v", "error", "-i", mp4, "-vf", "select=eq(n\\,35)", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                              capture_output=True, check=True).stdout
        want = torch.from_numpy(np.frombuffer(want, dtype=np.uint8).astype(np.float32) / 255.0).reshape(1, 96, 128, 3)
        self.assertLess(float((guide - want).abs().mean()), 0.01)
        first = subprocess.run([FFMPEG, "-v", "error", "-i", mp4, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                               capture_output=True, check=True).stdout
        first = torch.from_numpy(np.frombuffer(first, dtype=np.uint8).astype(np.float32) / 255.0).reshape(1, 96, 128, 3)
        self.assertGreater(float((guide - first).abs().mean()), float((guide - want).abs().mean()))

    def sidecars(self, mp4, name, sr=48000, last_index=None):
        """What tela serve writes next to a clip: the lossless last frame PNG and the raw interleaved float32 PCM."""
        from PIL import Image
        probe = te.probe_media(FFMPEG, mp4)
        raw = subprocess.run([FFMPEG, "-v", "error", "-i", mp4, "-vf", f"select=eq(n\\,{probe['frames'] - 1})", "-frames:v", "1", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(probe["height"], probe["width"], 3)
        png = self.root / f"{name}.png"
        Image.fromarray(arr).save(png)
        pcm = self.root / f"{name}.f32"
        pcm.write_bytes(subprocess.run([FFMPEG, "-v", "error", "-i", mp4, "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"],
                                       capture_output=True, check=True).stdout)
        return str(png), str(pcm), probe

    def test_sidecars_skip_every_ffmpeg_pass_and_match_the_slow_path(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("PIL is required")
        mp4 = self.clip("a0.mp4", 36)
        png, pcm, probe = self.sidecars(mp4, "a0")
        slow_manifest, slow_info = self.store(0, mp4)
        slow_desc = slow_manifest["segments"][0]
        slow_audio = self.disk._load_cached_decoded_audio(self.data_path, slow_desc)["waveform"]
        slow_guide = self.disk._load_guide_frame(self.data_path, slow_desc)

        data2, manifest2, _ = self.disk._manifest_for_first("tela_test_fast", 24.0)
        media_info = {"frames": 36, "width": 128, "height": 96, "sample_rate": 48000, "has_audio": True}
        boom = mock.Mock(side_effect=AssertionError("ffmpeg pass that the sidecars should have replaced"))
        with mock.patch.object(self.disk, "_probe_media", boom), mock.patch.object(self.disk, "_read_last_frame_tensor", boom), \
                mock.patch.object(self.disk, "_read_segment_pcm", boom):
            fast_manifest, fast_info = self.disk.store_predecoded_mp4_segment(
                data2, manifest2, 0, mp4, 24.0, video_passthrough=True, media_info=media_info, last_frame_png=png, audio_pcm_f32=pcm, audio_pcm_rate=48000)
        boom.assert_not_called()
        fast_desc = fast_manifest["segments"][0]
        for key in ("source", "frames", "trim_frames", "index", "width", "height"):
            self.assertEqual(fast_desc[key], slow_desc[key], key)
        self.assertEqual(fast_manifest["final_frame_count"], slow_manifest["final_frame_count"])
        self.assertEqual((fast_info["frames"], fast_info["sample_rate"]), (36, 48000))
        # the guide frame is the PNG exactly (lossless), equal to the ffmpeg-decoded one
        fast_guide = self.disk._load_guide_frame(data2, fast_desc)
        self.assertEqual((tuple(fast_guide.shape), fast_guide.dtype), ((1, 96, 128, 3), torch.float32))
        self.assertLess(float((fast_guide - slow_guide).abs().max()), 1.5 / 255)
        # the audio is the raw PCM, exactly frames / fps long, equal to the ffmpeg-decoded one
        fast_audio = self.disk._load_cached_decoded_audio(data2, fast_desc)
        self.assertEqual((fast_audio["sample_rate"], tuple(fast_audio["waveform"].shape)), (48000, tuple(slow_audio.shape)))
        self.assertLess(float((fast_audio["waveform"] - slow_audio).abs().max()), 1e-3)
        # video_passthrough kept the stream as it was: a real H.264 blob with all frames
        blob = self.root / "fast_blob.mp4"
        self.disk._copy_blob_to_file(data2, fast_desc["decoded_mp4_blob"], blob)
        self.assertEqual(te.probe_media(FFMPEG, blob)["frames"], 36)

    def test_unusable_sidecars_fall_back_to_ffmpeg(self):
        mp4 = self.clip("a0.mp4", 36)
        calls = {"pcm": 0, "frame": 0}
        real_pcm, real_frame = self.disk._read_segment_pcm, self.disk._read_last_frame_tensor

        def pcm(*a, **k):
            calls["pcm"] += 1
            return real_pcm(*a, **k)

        def frame(*a, **k):
            calls["frame"] += 1
            return real_frame(*a, **k)

        wrong_rate = self.root / "wrong.f32"
        wrong_rate.write_bytes(np.zeros(1000, dtype="<f4").tobytes())
        with mock.patch.object(self.disk, "_read_segment_pcm", pcm), mock.patch.object(self.disk, "_read_last_frame_tensor", frame):
            manifest, _ = self.store(0, mp4, media_info={"frames": 0, "width": 128, "height": 96},          # invalid info: probed instead
                                     last_frame_png=str(self.root / "missing.png"), audio_pcm_f32=str(wrong_rate), audio_pcm_rate=44100)
        self.assertEqual(calls, {"pcm": 1, "frame": 1})
        self.assertEqual(manifest["segments"][0]["frames"], 36)
        self.assertEqual(manifest["segments"][0]["decoded_audio"]["sample_rate"], 48000)

    def test_pcm_sidecar_is_cut_or_padded_to_the_exact_length(self):
        short = self.root / "short.f32"
        short.write_bytes(np.ones(2 * 1000, dtype="<f4").tobytes())
        wave = self.disk._read_pcm_f32_file(short, 2, 24, 24.0, 48000)           # 1 s = 48000 samples wanted
        self.assertEqual(tuple(wave.shape), (1, 2, 48000))
        self.assertEqual(float(wave[0, 0, 999]), 1.0)
        self.assertEqual(float(wave[0, 0, 1000]), 0.0)
        long = self.root / "long.f32"
        long.write_bytes(np.ones(2 * 60000, dtype="<f4").tobytes())
        self.assertEqual(tuple(self.disk._read_pcm_f32_file(long, 2, 24, 24.0, 48000).shape), (1, 2, 48000))
        self.assertIsNone(self.disk._read_pcm_f32_file(self.root / "none.f32", 2, 24, 24.0, 48000))

    def test_tail_seek_returns_the_exact_last_frame(self):
        mp4 = self.clip("a0.mp4", 120)
        got = self.disk._read_last_frame_tensor(FFMPEG, mp4, 128, 96, 120)
        want = subprocess.run([FFMPEG, "-v", "error", "-i", mp4, "-vf", "select=eq(n\\,119)", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                              capture_output=True, check=True).stdout
        want = torch.from_numpy(np.frombuffer(want, dtype=np.uint8).astype(np.float32) / 255.0).reshape(1, 96, 128, 3)
        self.assertLess(float((got - want).abs().max()), 1.5 / 255)
        with mock.patch.object(self.disk, "_read_last_frame_tail", return_value=None) as tail:
            self.disk._read_last_frame_tensor(FFMPEG, mp4, 128, 96, 120)
            tail.assert_called_once()
        with mock.patch.object(self.disk, "_read_last_frame_tail") as tail:
            self.disk._read_last_frame_tensor(FFMPEG, self.clip("b0.mp4", 24), 128, 96, 24)
            tail.assert_not_called()                                             # short clips decode directly

    def test_manifest_survives_reload_and_recovery(self):
        self.store(0, self.clip("a0.mp4", 24))
        self.store(1, self.clip("b1.mp4", 24))
        again = self.disk._load_manifest_from_paths(self.data_path, self.manifest_path)
        self.assertEqual([s["index"] for s in again["segments"]], [0, 1])
        self.assertEqual(again["segments"][1]["video"]["offset"] > again["segments"][0]["segment_end"] - 1, True)
        with self.assertRaises(IndexError):
            self.store(5, self.clip("a2.mp4", 24))

    def test_restoring_a_clip_replaces_it_and_drops_the_tail(self):
        self.store(0, self.clip("a0.mp4", 24))
        self.store(1, self.clip("b1.mp4", 24))
        manifest, _ = self.store(0, self.clip("a0b.mp4", 36))
        self.assertEqual(len(manifest["segments"]), 1)
        self.assertEqual(manifest["final_frame_count"], 36)
        self.assertIsNone(self.disk._load_guide_frame(self.data_path, {"index": 1, "guide_frame_cached": True}))

    def test_trim_frames_count_toward_the_final_length(self):
        self.store(0, self.clip("a0.mp4", 36))
        manifest, _ = self.store(1, self.clip("b1.mp4", 36), trim_frames=5)
        self.assertEqual(manifest["final_frame_count"], 36 + 36 - 5)
        with self.assertRaises(ValueError):
            self.store(1, self.clip("b2.mp4", 24), trim_frames=24)

    def test_audio_format_follows_the_first_clip(self):
        self.store(0, self.clip("a0.mp4", 24, sr=48000))
        manifest, info = self.store(1, self.clip("b1.mp4", 24, sr=44100))
        self.assertEqual(info["sample_rate"], 48000)
        audio = self.disk._load_cached_decoded_audio(self.data_path, manifest["segments"][1])
        self.assertEqual(audio["sample_rate"], 48000)

    def test_silent_clip_gets_silence_of_its_length(self):
        manifest, _ = self.store(0, self.clip("a0.mp4", 24, audio=False))
        audio = self.disk._load_cached_decoded_audio(self.data_path, manifest["segments"][0])
        self.assertEqual(int(audio["waveform"].shape[2]), 48000 if audio["sample_rate"] == 48000 else int(audio["sample_rate"]))
        self.assertEqual(float(audio["waveform"].abs().max()), 0.0)

    def decode(self, handle, **kw):
        node = self.disk.MiniMaxH3MotionContextDiskFinalDecode()
        args = dict(cache=handle, vae=None, audio_vae=object(), fps=24.0, filename_prefix="tela_out", output_directory=str(self.root / "out"),
                    codec="H.264", crf=18, preset="ultrafast", audio_bitrate="128k", autoplay=False, unique_id="77", save_output=True)
        args.update(kw)
        return node.export(**args)

    def handle(self, mode="full_batch", stop=False):
        manifest = self.disk._load_manifest_from_paths(self.data_path, self.manifest_path)
        return self.disk._make_handle(self.data_path, self.manifest_path, manifest, mode, stop=stop, next_index=len(manifest["segments"]))

    def test_final_decode_full_batch_joins_two_chained_clips(self):
        self.store(0, self.clip("a0.mp4", 48), validated=True)
        self.store(1, self.clip("b1.mp4", 36), validated=True)
        result = self.decode(self.handle())
        out = Path(result["result"][0].path)
        self.assertTrue(out.is_file())
        info = te.probe_media(FFMPEG, out)
        self.assertEqual(info["frames"], 84)
        self.assertTrue(info["has_audio"])
        self.assertEqual(info["channels"], 2)
        duration = len(subprocess.run([FFMPEG, "-v", "error", "-i", str(out), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"],
                                      capture_output=True, check=True).stdout) / 8 / 48000
        self.assertAlmostEqual(duration, 84 / 24, delta=0.05)
        preview = result["ui"]["h3_preview_info"][0]
        self.assertEqual((preview["mode"], preview["clip"], preview["preview_frames"]), ("full_batch_incremental", 2, 84))
        # exact-final sidecars exist and were tagged: a second decode builds nothing new
        sidecars = sorted((self.data_path.with_suffix(".final.video")).glob("ref2va_*.mp4"))
        self.assertEqual(len(sidecars), 2)
        stamp = [p.stat().st_mtime_ns for p in sidecars]
        self.decode(self.handle())
        self.assertEqual(stamp, [p.stat().st_mtime_ns for p in sidecars])

    def test_final_decode_mixes_cached_and_new_segments(self):
        self.store(0, self.clip("a0.mp4", 48), validated=True)
        self.decode(self.handle())
        self.store(1, self.clip("b1.mp4", 36))
        result = self.decode(self.handle())
        self.assertEqual(te.probe_media(FFMPEG, Path(result["result"][0].path))["frames"], 84)

    def test_final_decode_with_a_different_codec_transcodes_the_sidecars(self):
        self.store(0, self.clip("a0.mp4", 24), validated=True)
        self.store(1, self.clip("b1.mp4", 24), validated=True)
        result = self.decode(self.handle(), codec="H.265 / HEVC", crf=28, preset="ultrafast")
        out = Path(result["result"][0].path)
        self.assertEqual(out.suffix.lower(), ".mp4")
        self.assertEqual(te.probe_media(FFMPEG, out)["frames"], 48)

    def test_x2_final_decode_is_refused_with_a_reason(self):
        self.store(0, self.clip("a0.mp4", 24), validated=True)
        manifest = self.disk._load_manifest_from_paths(self.data_path, self.manifest_path)
        profile = self.disk._apply_final_decode_record(
            self.disk.normalize_full_batch_export_profile({"codec": "H.264", "crf": 17, "preset": "fast"}),
            self.disk._final_decode_record(self.disk.FINAL_DECODE_X2, "MiniMax-H3-X2-Detail-v1.safetensors"))
        with self.assertRaisesRegex(ValueError, "tela"):
            self.disk._ensure_ref2va_final_segment_cache(self.data_path, self.manifest_path, manifest, 0, None, 24.0, FFMPEG, profile)

    def test_final_decode_clip_by_clip_candidate_preview(self):
        self.store(0, self.clip("a0.mp4", 24), validated=True)
        self.store(1, self.clip("b1.mp4", 36))             # the unvalidated candidate
        result = self.decode(self.handle("clip_by_clip", stop=True))
        info = result["ui"]["h3_preview_info"][0]
        self.assertEqual((info["mode"], info["total_clips"], info["cache_mode"]), ("clip_by_clip", 2, "full_cached_prefix_plus_candidate"))
        autosave = Path(info["autosave_path"])
        self.assertEqual(te.probe_media(FFMPEG, autosave)["frames"], 60)

    def test_final_decode_clip_by_clip_all_validated_uses_the_committed_preview(self):
        self.store(0, self.clip("a0.mp4", 24), validated=True)
        self.store(1, self.clip("b1.mp4", 24), validated=True)
        result = self.decode(self.handle("clip_by_clip"))
        self.assertEqual(result["ui"]["h3_preview_info"][0]["cache_mode"], "committed_full_cache")
        self.assertEqual(te.probe_media(FFMPEG, Path(result["ui"]["h3_preview_info"][0]["autosave_path"]))["frames"], 48)

    def test_missing_audio_cache_is_a_clear_error_not_a_latent_decode(self):
        manifest, _ = self.store(0, self.clip("a0.mp4", 24), validated=True)
        segments = [dict(s) for s in manifest["segments"]]
        segments[0].pop("decoded_audio")
        manifest = dict(manifest, segments=segments)
        self.disk._write_json_atomic(self.manifest_path, manifest)
        with self.assertRaisesRegex(RuntimeError, "no cached audio"):
            self.decode(self.handle())

    def test_export_profile_builds_the_sidecar_immediately(self):
        _, info = self.store(0, self.clip("a0.mp4", 24), export_profile={"codec": "H.264", "crf": 17, "preset": "fast"})
        self.assertEqual(len(list(self.data_path.with_suffix(".final.video").glob("ref2va_*.mp4"))), 1)
        self.assertEqual(info["frames"], 24)


# ---------------------------------------------------------------------------------------------------------------------
# MiniMaxH3MasterExtender.extend() with a fake tela binary
# ---------------------------------------------------------------------------------------------------------------------

class _LazyStub(types.ModuleType):
    """A module that answers any attribute with a placeholder (the engine pack the Master node imports names from)."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = mock.MagicMock(name=name)
        setattr(self, name, value)
        return value


def _load_master_module(output_dir, input_dir):
    disk = _load_disk_module(output_dir)

    class LoadImage:
        def load_image(self, path):
            from PIL import Image
            arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
            return (torch.from_numpy(arr).unsqueeze(0), None)

    def stub(name, **attrs):
        module = sys.modules.get(name) or types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module
        return module

    fp = sys.modules["folder_paths"]
    fp.get_input_directory = lambda: str(input_dir)
    fp.get_annotated_filepath = lambda name: str(Path(input_dir) / name)
    fp.get_filename_list = lambda kind: ["h3\\minimax_h3_DMAD_4step.safetensors"]
    fp.get_full_path = lambda kind, name: str(Path(input_dir) / "loras" / name.replace("\\", "/"))
    fp.folder_names_and_paths = {}
    fp.get_folder_paths = lambda kind: [str(Path(input_dir).parent / "models" / "diffusion_models")]
    stub("nodes", LoadImage=LoadImage, NODE_CLASS_MAPPINGS={})
    stub("server", PromptServer=types.SimpleNamespace(instance=mock.MagicMock()))
    stub("aiohttp", web=mock.MagicMock())
    stub("comfy.samplers", KSampler=types.SimpleNamespace(SAMPLERS=["euler", "dpmpp_2m"], SCHEDULERS=["simple", "beta"]))
    sys.modules["comfy"].samplers = sys.modules["comfy.samplers"]
    sys.modules["comfy"].model_management = stub("comfy.model_management", unload_all_models=mock.MagicMock(), soft_empty_cache=mock.MagicMock(),
                                                  processing_interrupted=lambda: False)
    sys.modules["h3ext.pdd_pure_engine"] = _LazyStub("h3ext.pdd_pure_engine")
    pdd = sys.modules["h3ext.pdd_pure_engine"]
    pdd.PIH3_ACCEL_MODE = te.PIH3_ACCEL_MODE
    pdd.ANYFLOW2_ACCEL_MODE = te.ANYFLOW2_ACCEL_MODE
    pdd.HYPERFLOW_ACCEL_MODE = "HyperFlow 8-step"
    pdd.PASS2_ENGINES = ["LoRA refine", "pi-H3 refine (DWD, no VAE decode)", "upscale only (no Pass 2)"]
    pdd.PASS2_ENGINE_LORA = "LoRA refine"
    pdd.PASS2_ENGINE_UPSCALE_ONLY = "upscale only (no Pass 2)"
    pdd.PIH3_VERSIONS = {"1.0 DWD": ({2: "a", 4: "b"}, None), "1.5 DWD": ({2: "c", 4: "d"}, None), "UltraFrame DWD (Ref2VA)": ({2: "e", 3: "f", 4: "g"}, None)}
    pdd.PIH3_VERSION_DEFAULT = "1.0 DWD"
    pdd.PIH3_BASE_DEFAULT = "model input"
    pdd.PASS1_CFG_DEFAULT, pdd.CFG_STEPS_DEFAULT, pdd.CFG_HANDOFF_STEPS_DEFAULT = 4.5, 24, 8
    pdd.CFG_ACCEL_MODE, pdd.CFG_HANDOFF_ACCEL_MODE = "Base + CFG (undistilled)", "CFG \u2192 Pika hand-off"
    pdd.FLASH_ACCEL_MODE, pdd.HANDOFF_ACCEL_MODE = "HyperFlow Flash (GGUF)", "Pika \u2192 Flash hand-off"
    pdd.parse_resolution = lambda text, w, h: tuple(int(v) for v in str(text).split()[0].split("x"))
    pdd.duration_to_h3_frames = te.h3_frame_count
    pdd.resolve_accel_mode = None
    pdd.pih3_pack_module = lambda: None                     # the piFlow pack is NOT installed: tela must not need it
    pdd.pih3_missing_pack_error = lambda: RuntimeError("piFlow pack missing")
    pdd.pih3_base_name = lambda model: "model input"
    pdd.check_pih3_version = lambda v: v
    pdd.check_pih3_steps = lambda n, v=None: int(n)
    pdd.pih3_steps_for = lambda v: (2, 4)
    pdd.pih3_shift_audio_for = lambda v: 3.0
    pdd.anyflow2_missing_nodes = lambda: ["AnyFlow2LoraLoader"]
    pdd.normalize_final_decode = lambda v: "standard"
    spec = importlib.util.spec_from_file_location("h3ext.master_node", ROOT / "master_node.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["h3ext.master_node"] = module
    spec.loader.exec_module(module)
    module.resolve_accel_mode = lambda accel, frames: (accel, False, frames)
    module.normalize_final_decode = lambda v: "standard" if v in (None, "", "standard") else v
    return module, disk


FAKE_TELA = r"""
import json, os, subprocess, sys
a = sys.argv[1:]
ffmpeg = os.environ["FAKE_TELA_FFMPEG"]
log = os.environ["FAKE_TELA_LOG"]
out = a[a.index("-o") + 1]
if "--shots" in a:
    board = json.load(open(a[a.index("--shots") + 1][1:]))
    frames = [s["frames"] for s in board["shots"]]
    firsts = [s.get("first_frame") for s in board["shots"]]
    first_exists = bool(firsts[0]) and firsts[0] != "prev" and os.path.isfile(firsts[0])
    prompts = [s["prompt"] for s in board["shots"]]
    shot_refs = [s.get("ref") for s in board["shots"]]
    seeds = [s["seed"] for s in board["shots"]]
else:
    frames = [int(a[a.index("--frames") + 1])]
    firsts = [a[a.index("--first-frame") + 1] if "--first-frame" in a else None]
    first_exists = bool(firsts[0]) and os.path.isfile(firsts[0])
    prompts = [open(a[a.index("--prompt") + 1][1:]).read()]
    shot_refs = [None]
    seeds = [int(a[a.index("--seed") + 1])]
with open(log, "a") as f:
    f.write(json.dumps({"argv": a, "frames": frames, "firsts": firsts, "first_exists": first_exists, "prompts": prompts, "seeds": seeds, "shot_refs": shot_refs,
                        "env": {k: os.environ.get(k) for k in ("COMFYUI_MODELS", "TELA_OVERWRITE")}}) + chr(10))
print("encode", flush=True)
for i in range(len(frames)):
    print(f"shot {i + 1}/{len(frames)}", flush=True)
    print("step 1/2", flush=True)
total = sum(frames)
subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=128x96:rate=24", "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=48000",
                "-frames:v", str(total), "-t", str(total / 24), "-ac", "2", "-c:a", "aac", "-c:v", "libx264", "-pix_fmt", "yuv420p", out], check=True)
print("[tela:perf] total 1.0s vram 20.0 GB", flush=True)
"""


@unittest.skipUnless(FFMPEG and torch is not None, "ffmpeg and torch are required")
class MasterNodeWithTela(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.saved_modules = dict(sys.modules)
        self.addCleanup(self.restore_modules)
        (self.root / "input").mkdir()
        Image.fromarray(np.full((64, 48, 3), 120, dtype=np.uint8)).save(self.root / "input" / "ref_a.png")
        Image.fromarray(np.full((64, 48, 3), 200, dtype=np.uint8)).save(self.root / "input" / "ref_b.png")
        self.master, self.disk = _load_master_module(self.root / "output", self.root / "input")
        (self.root / "fake_tela.py").write_text(FAKE_TELA)
        wrapper = self.root / "tela"
        wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {self.root / 'fake_tela.py'} \"$@\"\n")
        wrapper.chmod(0o755)
        self.log = self.root / "tela_calls.jsonl"
        env = {"TELA_BIN": str(wrapper), "FAKE_TELA_LOG": str(self.log), "FAKE_TELA_FFMPEG": FFMPEG, "TELA_SERVE": "0"}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.node = self.master.MiniMaxH3MasterExtender()
        self.graph = {
            "5": {"class_type": "MiniMaxH3MasterExtender", "inputs": {"model": ["3", 0]}},
            "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0]}},
            "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "hyb25-nvfp4.safetensors"}},
        }

    def restore_modules(self):
        for name in list(sys.modules):
            if name not in self.saved_modules:
                del sys.modules[name]
        sys.modules.update(self.saved_modules)

    def clips(self, n=3, **over):
        return [{"prompt": f"prompt number {i} with <Picture 1>", "duration": 5, "seed": 10 + i, "validated": False, "seed_mode": "fixed", **over} for i in range(n)]

    def run_extend(self, clips, run_mode="full_batch", **over):
        kw = dict(
            model=object(), clip=object(), vae=object(), audio_vae=object(), upscaler_model="u", run_mode=run_mode,
            pass1_resolution="608x352 (16:9)", pass2_resolution="off (pass 1 only)", pass2_denoise=0.25, context_length="auto",
            audio_context_length=0, identity_continuity=False, smart_offload=False, clips_json=json.dumps(clips),
            refs_json=json.dumps({"images": ["ref_a.png", "ref_b.png"]}), unique_id="5", prompt=self.graph, extra_pnginfo=None,
            accel_mode=te.PIH3_ACCEL_MODE, pdd_nfe="4", sla_enabled=True, sla_sparsity=0.95, sparse_method="spark-attn",
            cache_clips=True, rewrite_mode="off", pih3_version="1.5 DWD", pih3_steps=2, chain_memory="picture + context",
            ref_codec_prune=True, ref_image_size="max", pih3_recipe="1.5 DWD 4-step clean audio + chainable (opt_v1_chain)",
            tst_enabled=True, render_backend="auto (tela)", tela_attn="fp8", final_decode="standard",
        )
        kw.update(over)
        return self.node.extend(**kw)

    def calls(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def cache_manifest(self, handle):
        return json.loads(Path(handle["manifest_path"]).read_text())

    def test_four_step_pih3_gets_the_f1_audio_flag_and_a_new_chain_signature(self):
        handle, *_ = self.run_extend(self.clips(1), pih3_steps=4)
        argv = self.calls()[0]["argv"]
        self.assertEqual(argv[argv.index("--pih3-f1-audio") + 1], "on")
        self.assertEqual((argv[argv.index("--crf") + 1], argv[argv.index("--pix-fmt") + 1]), ("16", "yuv420p"))
        self.assertEqual(self.cache_manifest(handle)["render_backend"], ["tela", "fp8", "f1", "fold:0.96,0.0,0.96"])
        self.assertEqual(self.cache_manifest(handle)["segments"][0]["frames"], 124)

    def test_two_step_pih3_has_no_f1_flag_and_the_old_signature(self):
        handle, *_ = self.run_extend(self.clips(1), pih3_steps=2)
        self.assertNotIn("--pih3-f1-audio", self.calls()[0]["argv"])
        self.assertEqual(self.cache_manifest(handle)["render_backend"], ["tela", "fp8", "fold:0.96,0.0,0.96"])

    def test_serve_is_used_when_enabled_and_the_cli_when_it_cannot_start(self):
        with mock.patch.dict(os.environ, {"TELA_SERVE": "1", "TELA_SERVE_URL": "http://127.0.0.1:1"}), \
                mock.patch.object(self.master.tela_engine, "_MANAGER", None), \
                mock.patch.object(self.master.tela_engine.TelaServeManager, "ensure", side_effect=self.master.tela_engine.ServeUnavailable("down")):
            handle, count, validated, status, last = self.run_extend(self.clips(1))
        self.assertEqual(len(self.calls()), 1, "serve was unavailable: the CLI rendered the clip")
        self.assertEqual(self.cache_manifest(handle)["segments"][0]["source"], "tela")

    def test_full_batch_runs_one_warm_process_and_caches_every_clip(self):
        clips = self.clips(3)
        handle, count, validated, status, last = self.run_extend(clips)
        calls = self.calls()
        self.assertEqual(len(calls), 1, "one warm tela process for the whole batch")
        call = calls[0]
        argv = call["argv"]
        self.assertEqual(call["frames"], [124, 124, 124])
        self.assertEqual(call["firsts"], [None, "prev", "prev"])
        self.assertEqual(call["env"], {"COMFYUI_MODELS": str(self.root / "models"), "TELA_OVERWRITE": "1"})
        self.assertEqual(argv[argv.index("--checkpoint") + 1], "hyb25-nvfp4.safetensors")
        self.assertIn("pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors", argv)
        self.assertEqual([argv[i + 1] for i, v in enumerate(argv) if v == "--quant"], ["dit=nvfp4", "text=auto", "attn=fp8"])
        self.assertEqual(argv[argv.index("--spark-topk") + 1], "0.05")
        self.assertEqual((argv[argv.index("--width") + 1], argv[argv.index("--height") + 1]), ("608", "352"))
        self.assertEqual(len([v for v in argv if v == "--ref"]), 2)
        self.assertEqual([Path(argv[i + 1]).name for i, v in enumerate(argv) if v == "--ref"], ["ref_a.png", "ref_b.png"], "input-folder files are passed as they are")
        self.assertEqual((count, validated), (3, 0))
        self.assertIn("Rendered 3 clip(s) via tela (fp8)", status)
        self.assertEqual(tuple(last.shape), (1, 96, 128, 3), "the last frame of the last clip (the fake tela always draws 128x96)")
        self.assertEqual(last.dtype, torch.float32)
        manifest = self.cache_manifest(handle)
        self.assertEqual([s["source"] for s in manifest["segments"]], ["tela"] * 3)
        self.assertEqual([s["frames"] for s in manifest["segments"]], [124, 124, 124])
        self.assertEqual(manifest["render_backend"], ["tela", "fp8", "fold:0.96,0.0,0.96"])
        self.assertEqual(len([f for f in manifest["clip_fingerprints"] if f]), 3)
        self.assertFalse(handle["stop"])
        self.assertEqual(handle["run_mode"], "full_batch")
        self.assertEqual(handle["next_index"], 3)
        sys.modules["comfy"].model_management.unload_all_models.assert_called()
        # ...and Final Decode joins them with audio
        out = self.disk.MiniMaxH3MotionContextDiskFinalDecode().export(
            cache=handle, vae=None, audio_vae=object(), fps=24.0, filename_prefix="m", output_directory=str(self.root / "out"), codec="H.264", crf=20,
            preset="ultrafast", audio_bitrate="128k", unique_id="9", save_output=True)
        info = te.probe_media(FFMPEG, Path(out["result"][0].path))
        self.assertEqual(info["frames"], 372)
        self.assertTrue(info["has_audio"])

    def test_the_prompt_text_never_reaches_the_log(self):
        with self.assertLogs("minimax_h3_master_extender", level="DEBUG") as logs:
            self.run_extend(self.clips(2))
        self.assertFalse(any("prompt number" in line for line in logs.output))

    def test_second_run_reuses_everything_without_starting_tela(self):
        clips = self.clips(2)
        self.run_extend(clips)
        handle, count, validated, status, last = self.run_extend(clips)
        self.assertEqual(len(self.calls()), 1)
        self.assertEqual((count, validated), (2, 2))
        self.assertIn("Rendered 0 clip(s) via tela (fp8), reused 2/2", status)
        self.assertEqual(tuple(last.shape), (1, 96, 128, 3), "last_frame comes from the cached clip")

    def test_changed_clip_resumes_from_the_cached_last_frame(self):
        clips = self.clips(3)
        self.run_extend(clips)
        clips[1]["prompt"] = "a different second clip"
        handle, _, validated, _, _ = self.run_extend(clips)
        calls = self.calls()
        self.assertEqual(len(calls), 2)
        resume = calls[1]
        self.assertEqual(resume["frames"], [124, 124], "clips 2 and 3 re-render together")
        self.assertTrue(resume["first_exists"], "shot 1 starts from the PNG of clip 1's last frame")
        self.assertEqual(resume["firsts"][1], "prev")
        self.assertEqual(validated, 1)
        self.assertEqual(len(self.cache_manifest(handle)["segments"]), 3)

    def test_clip_by_clip_renders_one_clip_then_pauses(self):
        clips = self.clips(3)
        handle, count, validated, status, _ = self.run_extend(clips, run_mode="clip_by_clip")
        self.assertEqual(self.calls()[0]["frames"], [124])
        self.assertTrue(handle["stop"])
        self.assertEqual(len(self.cache_manifest(handle)["segments"]), 1)
        # validate clip 1 and continue: clip 2 starts from clip 1's last frame
        clips[0]["validated"] = True
        handle, _, validated, _, _ = self.run_extend(clips, run_mode="clip_by_clip")
        calls = self.calls()
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[1]["first_exists"])
        self.assertEqual(calls[1]["frames"], [124])
        self.assertEqual(validated, 1)
        manifest = self.cache_manifest(handle)
        self.assertEqual([s["validated"] for s in manifest["segments"]], [True, False])
        preview = self.disk.MiniMaxH3MotionContextDiskFinalDecode().export(
            cache=handle, vae=None, audio_vae=object(), fps=24.0, filename_prefix="cbc", output_directory=str(self.root / "out"), codec="H.264", crf=20,
            preset="ultrafast", audio_bitrate="128k", unique_id="9", save_output=True)
        self.assertEqual(preview["ui"]["h3_preview_info"][0]["total_clips"], 2)

    def test_per_clip_refs_become_a_shot_override(self):
        clips = self.clips(2)
        clips[1]["refs"] = [2]
        self.run_extend(clips)
        call = self.calls()[0]
        self.assertEqual(len([v for v in call["argv"] if v == "--ref"]), 2, "the job pictures stay on the command line")
        self.assertIsNone(call["shot_refs"][0])
        self.assertEqual([Path(p).name for p in call["shot_refs"][1]], ["ref_b.png"], "clip 2 lists only its own picture")

    def test_changing_the_attention_or_backend_re_renders(self):
        clips = self.clips(2)
        self.run_extend(clips, tela_attn="fp8")
        self.run_extend(clips, tela_attn="int8")
        self.assertEqual(len(self.calls()), 2, "tela_attn is part of the cache key")
        self.run_extend(clips, tela_attn="int8")
        self.assertEqual(len(self.calls()), 2)

    def test_changing_spectral_tracing_re_renders(self):
        clips = self.clips(2)
        # spectral tracing is off under 3 steps (effective_spectral_trace), so this needs a 4-step run
        self.run_extend(clips, tela_spectral_trace="off", pih3_steps=4)
        self.run_extend(clips, tela_spectral_trace="balanced (1.4x)", pih3_steps=4)
        self.assertEqual(len(self.calls()), 2, "tela_spectral_trace is part of the cache key")
        self.run_extend(clips, tela_spectral_trace="balanced (1.4x)", pih3_steps=4)
        self.assertEqual(len(self.calls()), 2)
        argv = self.calls()[-1]["argv"]
        self.assertEqual(argv[argv.index("--spectral-schedule") + 1], "0.65@0,1.0@2")

    def test_turbo_lora_uses_fold_or_branch_and_the_resolved_lora(self):
        self.graph["2"]["inputs"]["unet_name"] = "plain-int8.safetensors"
        self.run_extend(self.clips(1), accel_mode="Turbo LoRA", turbo_lora="h3\\minimax_h3_DMAD_4step.safetensors", turbo_lora_strength=1.0,
                        turbo_sampler="euler", turbo_scheduler="simple", pdd_nfe="4", pih3_version="1.0 DWD")
        argv = self.calls()[0]["argv"]
        lora = argv[argv.index("--lora") + 1]
        self.assertTrue(lora.endswith("minimax_h3_DMAD_4step.safetensors:1.0:fold"), lora)
        self.assertEqual(argv[argv.index("--steps") + 1], "4")

    def test_explicit_tela_refuses_an_unsupported_run_with_the_reason(self):
        with self.assertRaisesRegex(ValueError, "pass 2 is on"):
            self.run_extend(self.clips(1), render_backend="tela", pass2_resolution="1280x720 (16:9)")
        self.assertEqual(self.calls(), [])

    def test_auto_and_comfyui_fall_through_to_the_comfyui_engine(self):
        class Reached(Exception):
            pass

        self.master.MasterEngine = mock.Mock(side_effect=Reached)
        self.master.pih3_pack_module = lambda: object()                    # the piFlow pack is installed for these two
        with self.assertRaises(Reached):                                   # pass 2 on: tela cannot, auto hands it to ComfyUI
            self.run_extend(self.clips(1), pass2_resolution="1280x720 (16:9)", pih3_steps=2)
        with self.assertRaises(Reached):                                   # supported run, but the user chose comfyui
            self.run_extend(self.clips(1), render_backend="comfyui", accel_mode="Turbo LoRA", turbo_lora="x.safetensors", pih3_version="1.0 DWD")
        self.assertEqual(self.calls(), [])
        # the ComfyUI path still needs its node pack: the error tela made unnecessary comes back when ComfyUI has to render
        self.master.pih3_pack_module = lambda: None
        with self.assertRaisesRegex(RuntimeError, "piFlow pack missing"):
            self.run_extend(self.clips(1), render_backend="comfyui")
        # ...and an old chain written by ComfyUI is not reused by tela (the backend is part of the key)
        self.assertEqual(self.calls(), [])

    def test_switching_backend_drops_the_cached_chain(self):
        clips = self.clips(2)
        self.run_extend(clips)
        self.master.MasterEngine = mock.Mock(side_effect=RuntimeError("engine reached"))
        with self.assertRaisesRegex(RuntimeError, "engine reached"):
            self.run_extend(clips, render_backend="comfyui", accel_mode="Turbo LoRA", turbo_lora="x.safetensors", pih3_version="1.0 DWD")
        data_path, manifest_path = self.disk._chain_paths("master_v2_" + self.master._chain_key(clips))
        manifest = json.loads(Path(manifest_path).read_text())
        self.assertEqual(manifest["segments"], [])
        self.assertNotIn("render_backend", manifest)

    def test_text_encoder_is_forwarded_and_the_bridge_does_not_block(self):
        self.graph["5"]["inputs"]["clip"] = ["4", 0]
        self.graph["4"] = {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen-heretic-nvfp4.safetensors"}}
        self.run_extend(self.clips(1), semantic_bridge="BUNNY_H3_ActionLogic_Bridge_V2.safetensors")
        argv = self.calls()[0]["argv"]
        self.assertEqual(argv[argv.index("--text-encoder") + 1], "qwen-heretic-nvfp4.safetensors")
        self.assertIn("text=nvfp4a8", argv)

    def test_safetensors_upstream_loras_are_forwarded_to_tela(self):
        self.graph["3"]["inputs"].update({"lora_name": "h3\\style.safetensors", "strength_model": 0.8})
        self.graph["4"] = {"class_type": "LTX_lora_loader", "inputs": {"model": ["3", 0], "stack_data": json.dumps(
            [{"lora": "a.safetensors", "strength": 0.5}, {"lora": "off.safetensors", "enabled": False}])}}
        self.graph["5"]["inputs"]["model"] = ["4", 0]
        with mock.patch.object(self.master, "_resolve_lora_path", side_effect=lambda n: "/models/loras/" + n.replace("\\", "/")), \
                self.assertLogs(self.master._LOG, "INFO") as logs:
            handle, *_ = self.run_extend(self.clips(1))
        argv = self.calls()[0]["argv"]
        loras = [argv[i + 1] for i, v in enumerate(argv) if v == "--lora"]
        self.assertEqual(loras, ["none", "/models/loras/h3/style.safetensors:0.8:branch", "/models/loras/a.safetensors:0.5:branch"])
        self.assertLess(argv.index("--lora"), argv.index("--quant"), "LoRAs go right after the mode flags, before quant / spark")
        self.assertEqual(self.cache_manifest(handle)["render_backend"], ["tela", "fp8", "fold:0.96,0.0,0.96", "loras:h3\\style.safetensors:0.8,a.safetensors:0.5"])
        self.assertTrue(any("forwarding 2 upstream LoRA(s)" in line and "style.safetensors" in line for line in logs.output))

    def test_the_serve_request_carries_the_upstream_loras_in_order(self):
        self.graph["3"]["inputs"].update({"lora_name": "p1.safetensors", "strength_model": 0.8})
        self.graph["4"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["3", 0], "lora_name": "p2.safetensors", "strength_model": 0.5}}
        self.graph["5"]["inputs"]["model"] = ["4", 0]
        seen = []
        real = self.master.tela_engine.render_pending_rich
        def spy(*args, **kwargs):
            seen.append(kwargs["settings"])
            return real(*args, **kwargs)
        with mock.patch.object(self.master, "_resolve_lora_path", side_effect=lambda n: "/l/" + n), \
                mock.patch.object(self.master.tela_engine, "render_pending_rich", side_effect=spy):
            self.run_extend(self.clips(1))
        options = self.master.tela_engine.flags_to_serve_options(seen[0]["flags"], checkpoint_name=seen[0]["checkpoint"])
        self.assertEqual([o for o in options if o.startswith("lora=")], ["lora=none", "lora=/l/p1.safetensors:0.8:branch", "lora=/l/p2.safetensors:0.5:branch"])

    def test_changing_the_upstream_loras_changes_the_clip_fingerprints_and_none_keeps_them(self):
        def fingerprints(graph_lora):
            self.graph["3"]["inputs"].pop("lora_name", None)
            if graph_lora:
                self.graph["3"]["inputs"].update({"lora_name": graph_lora[0], "strength_model": graph_lora[1]})
            handle, *_ = self.run_extend(self.clips(2), cache_clips=False)
            return self.cache_manifest(handle)["clip_fingerprints"]
        plain = fingerprints(None)
        a = fingerprints(("a.safetensors", 0.8))
        self.assertNotEqual(plain, a, "adding a LoRA re-renders")
        self.assertNotEqual(a, fingerprints(("a.safetensors", 0.7)), "a strength change re-renders")
        self.assertNotEqual(a, fingerprints(("b.safetensors", 0.8)), "another LoRA re-renders")
        self.assertEqual(plain, fingerprints(None), "removing it gives the original fingerprints back")
        self.assertEqual(plain, fingerprints(("none", 1.0)), "an unset / zero-strength loader changes nothing")

    def test_unsupported_upstream_lora_format_sends_auto_to_comfyui_and_explicit_tela_errors(self):
        self.graph["3"]["inputs"].update({"lora_name": "style.pt", "strength_model": 1.0})
        with self.assertRaisesRegex(ValueError, "not a .safetensors file"):
            self.run_extend(self.clips(1), render_backend="tela")
        self.master.MasterEngine = mock.Mock(side_effect=RuntimeError("engine reached"))
        self.master.pih3_pack_module = lambda: object()
        with self.assertRaisesRegex(RuntimeError, "engine reached"):
            self.run_extend(self.clips(1))
        self.assertEqual(self.calls(), [])

    def test_explicit_tela_without_a_binary_says_so(self):
        with mock.patch.dict(os.environ, {"TELA_BIN": str(self.root / "missing"), "HOME": str(self.root / "nowhere")}), \
                mock.patch("shutil.which", return_value=None):
            with self.assertRaisesRegex(ValueError, "tela binary not found"):
                self.run_extend(self.clips(1), render_backend="tela")

    def test_a_failing_tela_leaves_no_half_written_clip(self):
        (self.root / "fake_tela.py").write_text("import sys\nprint('boom')\nsys.exit(2)\n")
        with self.assertRaisesRegex(RuntimeError, "code 2"):
            self.run_extend(self.clips(2))
        data_path, manifest_path = self.disk._chain_paths("master_v2_" + self.master._chain_key(self.clips(2)))
        manifest = json.loads(Path(manifest_path).read_text())
        self.assertEqual(manifest["segments"], [])

    def test_workflow_without_the_new_inputs_defaults_to_tela_fp4(self):
        handle, *_ = self.run_extend(self.clips(1), render_backend=None, tela_attn=None)
        self.assertEqual(self.cache_manifest(handle)["render_backend"], ["tela", "fp4", "fold:0.96,0.0,0.96"])
        handle, *_ = self.run_extend(self.clips(1), render_backend="", tela_attn="")
        self.assertEqual(self.cache_manifest(handle)["render_backend"], ["tela", "fp4", "fold:0.96,0.0,0.96"])
        self.assertEqual(self.master.MiniMaxH3MasterExtender.VALIDATE_INPUTS(render_backend="", tela_attn=""), True)
        self.assertIn("render_backend", self.master.MiniMaxH3MasterExtender.VALIDATE_INPUTS(render_backend="gpu"))
        self.assertIn("tela_attn", self.master.MiniMaxH3MasterExtender.VALIDATE_INPUTS(tela_attn="fp16"))

    def test_spectral_trace_validation_and_default(self):
        validate = self.master.MiniMaxH3MasterExtender.VALIDATE_INPUTS
        for ok in (None, "", *te.TELA_SPECTRAL_MODES):
            self.assertIs(validate(tela_spectral_trace=ok), True, repr(ok))
        self.assertIn("tela_spectral_trace", validate(tela_spectral_trace="turbo"))
        handle, *_ = self.run_extend(self.clips(1), tela_spectral_trace=None)
        self.assertEqual(self.cache_manifest(handle)["render_backend"], ["tela", "fp8", "fold:0.96,0.0,0.96"])
        handle, *_ = self.run_extend(self.clips(1), tela_spectral_trace="")
        self.assertEqual(self.cache_manifest(handle)["render_backend"], ["tela", "fp8", "fold:0.96,0.0,0.96"])

    def test_spectral_trace_input_order(self):
        keys = list(self.master.MiniMaxH3MasterExtender.INPUT_TYPES()["optional"])
        i = keys.index("ref_codec_prune")
        self.assertEqual(keys[i + 1:i + 5], ["render_backend", "tela_attn", "tela_spectral_trace", "time_gate_json"])


# ---------------------------------------------------------------------------------------------------------------------
# --pih3-f1-audio, serve options, and the persistent tela serve (against a local mock server)
# ---------------------------------------------------------------------------------------------------------------------

class SpectralTracing(unittest.TestCase):
    P = te.PIH3_ACCEL_MODE

    def test_native_1080p_pass1_resolution(self):
        source = (ROOT / "master_node.py").read_text(encoding="utf-8")
        block = source[source.index('"pass1_resolution": ('):source.index('"pass2_resolution": (')]
        options = re.search(r"\[(.*?)\],\s*\{", block, re.S).group(1)
        self.assertEqual(re.findall(r'"([^"]+)"', options)[-2:], ["1920x1088 (16:9)", "1088x1920 (9:16)"], "appended at the end, no index moves")
        fixture = json.loads((ROOT / "tests" / "fixtures" / "master_object_info_inputs.json").read_text(encoding="utf-8"))
        self.assertEqual(fixture["pass1_resolution"]["options"][-2:], ["1920x1088 (16:9)", "1088x1920 (9:16)"])
        pdd = (ROOT / "pdd_pure_engine.py").read_text(encoding="utf-8")
        ns = {}
        exec(pdd[pdd.index("def parse_resolution"):pdd.index("\n\n\n", pdd.index("def parse_resolution"))], ns)
        self.assertEqual(ns["parse_resolution"]("1920x1088 (16:9)", 1, 1), (1920, 1088))
        self.assertEqual(ns["parse_resolution"]("1088x1920 (9:16)", 1, 1), (1088, 1920))
        self.assertIn('id: "pih3_opt_v1_clean_1080p"', (ROOT / "web" / "presets.js").read_text(encoding="utf-8"))

    def test_effective_mode(self):
        for mode in te.TELA_SPECTRAL_MODES:
            self.assertEqual(te.effective_spectral_trace(mode, self.P, pih3_steps=4), mode)
            self.assertEqual(te.effective_spectral_trace(mode, self.P, pih3_steps=3), mode)
            self.assertEqual(te.effective_spectral_trace(mode, self.P, pih3_steps=2), te.TELA_SPECTRAL_OFF, "2-step forces off")
            self.assertEqual(te.effective_spectral_trace(mode, te.TURBO_ACCEL_MODE, pdd_nfe=2), te.TELA_SPECTRAL_OFF)
            self.assertEqual(te.effective_spectral_trace(mode, te.TURBO_ACCEL_MODE, pdd_nfe=6.0), mode)
        for bad in (None, "", "bogus", 3):
            self.assertEqual(te.effective_spectral_trace(bad, self.P, pih3_steps=4), "off")
        self.assertEqual(te.DEFAULT_TELA_SPECTRAL, "off")

    def test_flags(self):
        f = lambda mode, **kw: te.spectral_flags(mode, kw.pop("accel", self.P), **kw)
        sched = lambda flags: flags[flags.index("--spectral-schedule") + 1]
        self.assertEqual(f("off"), ["--spectral-trace", "off"])
        self.assertEqual(f("balanced (1.4x)", pih3_steps=2), ["--spectral-trace", "off"])
        self.assertEqual(f("fast (1.75x)", pih3_steps=2), ["--spectral-trace", "off"])
        self.assertEqual(f("balanced (1.4x)", pih3_steps=4), ["--spectral-trace", "fixed", "--spectral-schedule", "0.65@0,1.0@2"])
        self.assertEqual(f("fast (1.75x)", pih3_steps=4), ["--spectral-trace", "fixed", "--spectral-schedule", "0.65@0,1.0@3"])
        self.assertEqual(sched(f("balanced (1.4x)", pih3_steps=3)), "0.65@0,1.0@1")
        self.assertEqual(sched(f("fast (1.75x)", pih3_steps=3)), "0.65@0,1.0@2")
        self.assertEqual(sched(f("balanced (1.4x)", accel=te.TURBO_ACCEL_MODE, pdd_nfe=12)), "0.65@0,0.82@4,1.0@6")
        self.assertEqual(sched(f("fast (1.75x)", accel=te.TURBO_ACCEL_MODE, pdd_nfe=12)), "0.65@0,1.0@9")
        online = f("online (auto)", pih3_steps=4)
        self.assertEqual(online, ["--spectral-trace", "on", "--spectral-delta", "0.01"])
        self.assertNotIn("--spectral-calib", online)

    def test_serve_options_round_trip(self):
        for mode in te.TELA_SPECTRAL_MODES:
            opts = te.flags_to_serve_options(te.spectral_flags(mode, self.P, pih3_steps=4))
            if mode == "off":
                self.assertEqual(opts, ["spectral-trace=off"])
            elif mode == "online (auto)":
                self.assertEqual(opts, ["spectral-trace=on", "spectral-delta=0.01"])
            else:
                self.assertEqual(opts[0], "spectral-trace=fixed")
                self.assertTrue(opts[1].startswith("spectral-schedule=0.65@0,1.0@"))

    def test_signature(self):
        base = te.backend_signature(True, "fp4")
        self.assertEqual(te.backend_signature(True, "fp4", spectral_trace="off"), base)
        self.assertEqual(te.backend_signature(True, "fp4", spectral_trace=None), base)
        self.assertEqual(te.backend_signature(True, "fp4", spectral_trace=""), base)
        self.assertEqual(base, ["tela", "fp4"])
        sigs = [repr(te.backend_signature(True, "fp4", spectral_trace=m)) for m in te.TELA_SPECTRAL_MODES]
        self.assertEqual(len(set(sigs)), 4)
        self.assertEqual(te.backend_signature(True, "fp4", f1_audio=True, spectral_trace="balanced (1.4x)"), ["tela", "fp4", "f1", "spectral:balanced (1.4x)"])
        self.assertIsNone(te.backend_signature(False, "fp4", spectral_trace="balanced (1.4x)"))


class F1Audio(unittest.TestCase):
    def test_enabled_for_pih3_four_step_by_default(self):
        self.assertTrue(te.f1_audio_enabled(te.PIH3_ACCEL_MODE, 4, env={}))
        self.assertTrue(te.f1_audio_enabled(te.PIH3_ACCEL_MODE, "4", env={}))
        self.assertFalse(te.f1_audio_enabled(te.PIH3_ACCEL_MODE, 2, env={}))
        self.assertFalse(te.f1_audio_enabled(te.PIH3_ACCEL_MODE, None, env={}))

    def test_env_override(self):
        for off in ("off", "0", "False", " NO "):
            self.assertFalse(te.f1_audio_enabled(te.PIH3_ACCEL_MODE, 4, env={"TELA_F1_AUDIO": off}), off)
        self.assertTrue(te.f1_audio_enabled(te.PIH3_ACCEL_MODE, 2, env={"TELA_F1_AUDIO": "on"}))

    def test_other_modes_never_use_it(self):
        for mode in (te.TURBO_ACCEL_MODE, te.ANYFLOW2_ACCEL_MODE):
            self.assertFalse(te.f1_audio_enabled(mode, 4, env={}))
            self.assertFalse(te.f1_audio_enabled(mode, 4, env={"TELA_F1_AUDIO": "on"}))

    def test_mode_flags_and_signature(self):
        base = te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=4)
        self.assertNotIn("--pih3-f1-audio", base)
        self.assertEqual(te.mode_flags(te.PIH3_ACCEL_MODE, pih3_steps=4, f1_audio=True), base + ["--pih3-f1-audio", "on"])
        self.assertNotIn("--pih3-f1-audio", te.mode_flags(te.TURBO_ACCEL_MODE, f1_audio=True))
        self.assertEqual(te.backend_signature(True, "fp8"), ["tela", "fp8"])
        self.assertEqual(te.backend_signature(True, "fp8", f1_audio=True), ["tela", "fp8", "f1"])
        self.assertIsNone(te.backend_signature(False, "fp8", f1_audio=True))

    def test_cli_and_env_carry_the_cache_format(self):
        cmd = te.build_render_cmd("/bin/tela", checkpoint_name="c", width=608, height=352, out_path="o.mp4", flags=[], prompt_file="p", frames=10)
        self.assertEqual(cmd[cmd.index("--crf") + 1], "16")
        self.assertEqual(cmd[cmd.index("--pix-fmt") + 1], "yuv420p")
        self.assertEqual(te.tela_env("/m", base={})["TELA_X264_PRESET"], "fast")
        self.assertEqual(te.tela_env("/m", base={"TELA_X264_PRESET": "slow"})["TELA_X264_PRESET"], "slow")


class ServeOptions(unittest.TestCase):
    def test_flags_become_key_value_options(self):
        flags = ["--dwd-adapter", "a.safetensors", "--sampler", "piflow", "--steps", "4", "--cfg", "1.0", "--quant", "dit=int8", "--quant", "text=auto",
                 "--spark", "on", "--pih3-f1-audio", "on", "--flag-only"]
        opts = te.flags_to_serve_options(flags, checkpoint_name="ck.safetensors", text_encoder="te.safetensors", first_frame="/w/f.png")
        self.assertEqual(opts[:3], ["checkpoint=ck.safetensors", "text-encoder=te.safetensors", "first-frame=/w/f.png"])
        self.assertIn("dwd-adapter=a.safetensors", opts)
        self.assertEqual([o for o in opts if o.startswith("quant=")], ["quant=dit=int8", "quant=text=auto"])
        self.assertIn("pih3-f1-audio=on", opts)
        self.assertIn("flag-only", opts)
        self.assertFalse(any(o.startswith("cfg") for o in opts), "cfg is a top-level request field")
        self.assertEqual(te.flags_to_serve_options([]), [])

    def test_spectral_flags_are_per_request_not_serve_startup(self):
        flags = ["--steps", "4", "--spectral-trace", "fixed", "--spectral-schedule", "0.65@0,1.0@2", "--spectral-delta", "0.01",
                 "--spectral-min-scale", "0.5", "--spectral-calib", "c.json", "--spark", "on"]
        cmd = te.build_serve_cmd("/bin/tela", 8788, "ck.safetensors", flags)
        self.assertFalse(any(c.startswith("--spectral") for c in cmd))
        for value in ("fixed", "0.65@0,1.0@2", "0.01", "0.5", "c.json"):
            self.assertNotIn(value, cmd)
        self.assertEqual(cmd[cmd.index("--steps"):cmd.index("--steps") + 2], ["--steps", "4"])
        self.assertEqual(cmd[cmd.index("--spark"):cmd.index("--spark") + 2], ["--spark", "on"])
        for mode in te.TELA_SPECTRAL_MODES:
            sf = te.spectral_flags(mode, te.PIH3_ACCEL_MODE, pih3_steps=4)
            self.assertFalse(any(c.startswith("--spectral") for c in te.build_serve_cmd("/bin/tela", 1, "ck", ["--steps", "4"] + sf)))
            opts = te.flags_to_serve_options(["--steps", "4"] + sf)
            self.assertTrue(all(any(o.startswith(f[2:] + "=") for o in opts) for f in sf if f.startswith("--")), mode)
        self.assertIn("spectral-schedule=0.65@0,1.0@2", te.flags_to_serve_options(flags))

    def test_env_switches_and_port(self):
        self.assertTrue(te.serve_enabled({}))
        for off in ("0", "off", "False", "no"):
            self.assertFalse(te.serve_enabled({"TELA_SERVE": off}))
        self.assertEqual(te.serve_idle_free_s({}), 600.0)
        self.assertEqual(te.serve_idle_free_s({"TELA_SERVE_IDLE_FREE_S": "0"}), 0.0)
        self.assertEqual(te.serve_idle_free_s({"TELA_SERVE_IDLE_FREE_S": "x"}), 600.0)
        import socket
        busy = socket.socket()
        busy.bind(("127.0.0.1", 0))
        try:
            port = te.pick_port(busy.getsockname()[1])
            self.assertNotEqual(port, busy.getsockname()[1])
            self.assertGreater(port, 0)
        finally:
            busy.close()

    def test_serve_command(self):
        cmd = te.build_serve_cmd("/bin/tela", 8788, "ck.safetensors", ["--steps", "4"], text_encoder="te.safetensors")
        self.assertEqual(cmd[:2], ["/bin/tela", "serve"])
        self.assertEqual(cmd[cmd.index("--listen") + 1], "127.0.0.1:8788")
        self.assertIn("--allow-legacy-render", cmd)
        self.assertIn("--allow-local-paths", cmd)
        self.assertEqual(cmd[cmd.index("--checkpoint") + 1], "ck.safetensors")
        self.assertEqual(cmd[cmd.index("--text-encoder") + 1], "te.safetensors")
        self.assertEqual(cmd[-4:], ["--audio", "generate", "--preview", "off"])
        self.assertLess(cmd.index("--steps"), cmd.index("--audio"))

    def test_progress_mapping(self):
        self.assertEqual(te.serve_progress({"stage": "denoise", "step": 2, "steps": 4}, 1, 2)[:2], ("sample", "step 2/4 (shot 2/2)"))
        self.assertAlmostEqual(te.serve_progress({"stage": "denoise", "step": 4, "steps": 4}, 0, 2)[2], 0.45)
        self.assertEqual(te.serve_progress({"stage": "encode"}, 0, 1)[0], "encode")
        self.assertEqual(te.serve_progress({"stage": "decode"}, 0, 1)[0], "decode")
        self.assertIsNone(te.serve_progress({"stage": "idle"}, 0, 1))


def write_media(mp4, pcm, frames, width, height, rate=32000, fps=24):
    """A real video-only H.264 MP4 of ``frames`` frames and a raw interleaved stereo float32 PCM of the same duration; returns the sample count."""
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={fps}",
                    "-frames:v", str(int(frames)), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4)], check=True)
    n = int(round(frames / float(fps) * rate))
    wave = np.stack([np.linspace(-0.5, 0.5, n, dtype=np.float32), np.linspace(0.5, -0.5, n, dtype=np.float32)], axis=1)
    wave.astype("<f4").tofile(str(pcm))
    return n


class MockServe:
    """A real ThreadingHTTPServer speaking the tela serve protocol; records every request."""

    def __init__(self, status_code=200, render_delay=0.0, drop_renders=0, capabilities=None, real_media=False):
        self.requests = []
        self.capabilities = capabilities
        self.real_media = real_media
        self.status_code = status_code
        self.render_delay = render_delay
        self.drop_renders = drop_renders
        self.render_active = False
        self.cancelled = threading.Event()
        self.status_calls = 0
        mock_self = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def body(self):
                length = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(length) or b"{}")

            def do_GET(self):
                mock_self.requests.append(("GET", self.path, None))
                if self.path == "/readyz":
                    return self.reply(200, {"ready": True})
                if self.path == "/status":
                    mock_self.status_calls += 1
                    if mock_self.status_code != 200:
                        return self.reply(mock_self.status_code, {"error": "not found"})
                    n = mock_self.status_calls
                    body = {"ok": True, "busy": mock_self.render_active, "stage": "denoise", "step": min(4, n), "steps": 4,
                            "block": 0, "blocks": 0, "pct": 10 * n}
                    if mock_self.capabilities is not None:
                        body["capabilities"] = mock_self.capabilities
                    return self.reply(200, body)
                self.reply(404, {"ok": False})

            def do_POST(self):
                payload = self.body()
                mock_self.requests.append(("POST", self.path, payload))
                if self.path == "/cancel":
                    mock_self.cancelled.set()
                    return self.reply(200, {"ok": True, "cancelled": True})
                if self.path == "/free":
                    return self.reply(200, {"ok": True, "vram_free_mb": 30000, "vram_total_mb": 32000})
                if self.path == "/render":
                    if mock_self.drop_renders > 0:
                        mock_self.drop_renders -= 1
                        self.connection.close()
                        return
                    mock_self.render_active = True
                    try:
                        if mock_self.render_delay and mock_self.cancelled.wait(mock_self.render_delay):
                            return self.reply(499, {"ok": False, "error": "cancelled"})
                    finally:
                        mock_self.render_active = False
                    for opt in payload.get("options", ()):
                        if opt.startswith("save-x0-tail="):
                            Path(opt.split("=", 1)[1]).write_bytes(b"x0")
                    if mock_self.real_media:
                        samples = write_media(payload["out"], payload["audio_pcm_out"], payload["frames"], payload["width"], payload["height"])
                        Path(payload["last_frame_out"]).write_bytes(b"png")
                    else:
                        samples = 4
                        Path(payload["out"]).write_bytes(b"mp4")
                        Path(payload["last_frame_out"]).write_bytes(b"png")
                        Path(payload["audio_pcm_out"]).write_bytes(b"\0" * 32)
                    return self.reply(200, {"ok": True, "out": payload["out"], "frames": payload["frames"], "width": payload["width"],
                                            "height": payload["height"], "wall_ms": 1.0, "dit_ms": 1.0, "encode_ms": 1.0, "decode_ms": 1.0,
                                            "io_ms": 1.0, "cache_hit": False, "audio_samples": samples, "audio_rate": 32000,
                                            "last_frame_out": payload["last_frame_out"], "audio_pcm_out": payload["audio_pcm_out"]})
                self.reply(404, {"ok": False})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    def posts(self, path):
        return [r[2] for r in self.requests if r[0] == "POST" and r[1] == path]


SETTINGS = {"checkpoint": "ck.safetensors", "width": 608, "height": 352, "flags": ["--steps", "4", "--cfg", "1.0", "--quant", "dit=int8"],
            "pictures": ["/p/a.png"], "media_refs": [], "text_encoder": None}


class TelaServe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.mock = MockServe()
        self.addCleanup(self.mock.stop)
        self.manager = te.TelaServeManager(env={"TELA_SERVE_URL": self.mock.url}, startup_timeout=5, poll_interval=0.02, status_interval=0.02,
                                           idle_free_s=0)
        self.addCleanup(self.manager.shutdown)
        self.events = []

    def jobs(self, n):
        return [{"prompt": f"SECRET prompt {i}", "duration": 5, "seed": 10 + i, "refs": None} for i in range(n)]

    def render(self, n=1, **kw):
        kw.setdefault("interrupted", lambda: False)
        return te.render_pending_rich("/bin/tela", "ffmpeg", jobs=self.jobs(n), settings=SETTINGS, work_dir=self.work, models_root="/m",
                                      progress_hook=lambda *a: self.events.append(a), prepare=lambda: None, serve=self.manager, **kw)

    def test_single_clip_request_and_rich_result(self):
        (result,) = self.render(1)
        req = self.mock.posts("/render")[0]
        self.assertEqual(req["prompt"], "SECRET prompt 0")
        self.assertEqual((req["width"], req["height"], req["frames"], req["seed"]), (608, 352, 124, 10))
        self.assertEqual((req["cfg"], req["crf"], req["pix_fmt"]), (1.0, 16, "yuv420p"))
        self.assertEqual(req["refs"], ["/p/a.png"])
        self.assertEqual(Path(req["out"]).name, "clip_000.mp4")
        self.assertEqual(Path(req["last_frame_out"]).name, "clip_000_last.png")
        self.assertEqual(Path(req["audio_pcm_out"]).name, "clip_000.f32")
        self.assertIn("checkpoint=ck.safetensors", req["options"])
        self.assertIn("quant=dit=int8", req["options"])
        self.assertFalse(any(o.startswith("first-frame=") for o in req["options"]))
        self.assertEqual(result["mp4"], req["out"])
        self.assertEqual(result["last_frame_png"], req["last_frame_out"])
        self.assertEqual(result["audio_pcm_f32"], req["audio_pcm_out"])
        self.assertEqual(result["media_info"], {"frames": 124, "width": 608, "height": 352, "fps": 24.0, "sample_rate": 32000, "channels": 2, "has_audio": True})
        self.assertTrue(self.manager.vram_resident)
        self.assertIn("/readyz", [r[1] for r in self.mock.requests])

    def test_resume_first_frame_goes_to_the_first_clip(self):
        self.render(1, first_frame_png="/w/resume.png")
        self.assertIn("first-frame=/w/resume.png", self.mock.posts("/render")[0]["options"])

    def test_multi_clip_chains_through_the_last_frame_png(self):
        results = self.render(3)
        reqs = self.mock.posts("/render")
        self.assertEqual([Path(r["out"]).name for r in reqs], ["clip_000.mp4", "clip_001.mp4", "clip_002.mp4"])
        self.assertFalse(any(o.startswith("first-frame=") for o in reqs[0]["options"]))
        for k in (1, 2):
            self.assertIn(f"first-frame={reqs[k - 1]['last_frame_out']}", reqs[k]["options"])
        self.assertEqual([r["mp4"] for r in results], [r["out"] for r in reqs])
        self.assertEqual(len(self.manager.output_tail), 0)

    def test_progress_is_forwarded_and_scaled_across_clips(self):
        slow = MockServe(render_delay=0.3)       # the render takes 0.3 s, so /status is polled while it runs
        self.addCleanup(slow.stop)
        manager = te.TelaServeManager(env={"TELA_SERVE_URL": slow.url}, startup_timeout=5, poll_interval=0.02, status_interval=0.02, idle_free_s=0)
        self.addCleanup(manager.shutdown)
        te.render_pending_rich("/bin/tela", "ffmpeg", jobs=self.jobs(2), settings=SETTINGS, work_dir=self.work, models_root="/m",
                               progress_hook=lambda *a: self.events.append(a), interrupted=lambda: False, prepare=lambda: None, serve=manager)
        stages = [e[0] for e in self.events]
        self.assertEqual(stages.count("shot"), 2)
        self.assertEqual([e[1] for e in self.events if e[0] == "shot"], ["shot 1/2", "shot 2/2"])
        self.assertIn("load", stages)
        samples = [e for e in self.events if e[0] == "sample"]
        self.assertTrue(samples)
        self.assertTrue(all(0.0 <= e[2] <= 0.95 for e in self.events))
        self.assertTrue(any("(shot 2/2)" in e[1] for e in samples))
        self.assertFalse(any("SECRET" in str(e) for e in self.events))

    def test_cancel_posts_cancel_and_raises(self):
        slow = MockServe(render_delay=30)
        self.addCleanup(slow.stop)
        manager = te.TelaServeManager(env={"TELA_SERVE_URL": slow.url}, startup_timeout=5, poll_interval=0.02, status_interval=0.02, idle_free_s=0)
        self.addCleanup(manager.shutdown)
        state = {"n": 0}

        def interrupted():
            state["n"] += 1
            return state["n"] > 6

        started = time.time()
        with self.assertRaises(Exception) as ctx:
            te.render_pending_rich("/bin/tela", "ffmpeg", jobs=self.jobs(1), settings=SETTINGS, work_dir=self.work, models_root="/m",
                                   interrupted=interrupted, prepare=lambda: None, serve=manager)
        self.assertLess(time.time() - started, 15)
        self.assertEqual(len(slow.posts("/cancel")), 1)
        self.assertNotIsInstance(ctx.exception, te.ServeUnavailable)

    def test_free_vram_posts_free_once(self):
        self.render(1)
        self.assertTrue(self.manager.vram_resident)
        self.assertTrue(self.manager.free_vram())
        self.assertFalse(self.manager.vram_resident)
        self.assertFalse(self.manager.free_vram(), "not resident: nothing to free")
        self.assertEqual(len(self.mock.posts("/free")), 1)
        self.render(1)
        self.assertTrue(self.manager.vram_resident, "a render makes it resident again")

    def test_module_free_serve_vram_uses_the_singleton(self):
        self.assertFalse(te.free_serve_vram() if te._MANAGER is None else False)
        with mock.patch.object(te, "_MANAGER", self.manager):
            self.render(1)
            self.assertTrue(te.free_serve_vram())
        self.assertEqual(len(self.mock.posts("/free")), 1)

    def test_idle_timer_frees_vram(self):
        manager = te.TelaServeManager(env={"TELA_SERVE_URL": self.mock.url}, startup_timeout=5, poll_interval=0.02, status_interval=0.02, idle_free_s=0.2)
        self.addCleanup(manager.shutdown)
        te.render_pending_rich("/bin/tela", "ffmpeg", jobs=self.jobs(1), settings=SETTINGS, work_dir=self.work, models_root="/m",
                               interrupted=lambda: False, prepare=lambda: None, serve=manager)
        deadline = time.time() + 5
        while manager.vram_resident and time.time() < deadline:
            time.sleep(0.05)
        self.assertFalse(manager.vram_resident)
        self.assertEqual(len(self.mock.posts("/free")), 1)

    def test_unpatched_tela_without_status_falls_back_to_the_cli(self):
        self.mock.status_code = 404
        cli = [{"mp4": "/cli/clip.mp4", "last_frame_png": None, "audio_pcm_f32": None, "media_info": None}]
        with mock.patch.object(te, "_render_cli", return_value=cli) as render_cli, self.assertLogs("minimax_h3_master_extender.tela", "WARNING") as logs:
            results = self.render(1)
        self.assertEqual(results, cli)
        render_cli.assert_called_once()
        self.assertEqual(self.mock.posts("/render"), [])
        self.assertTrue(any("no /status endpoint" in line for line in logs.output))
        self.assertFalse(any("SECRET" in line for line in logs.output))
        before = len(self.mock.requests)
        with mock.patch.object(te, "_render_cli", return_value=cli):
            self.render(1)
        self.assertEqual(len(self.mock.requests), before, "an unsupported build is not probed again")

    def test_server_dying_once_restarts_it_and_retries_the_clip(self):
        self.mock.drop_renders = 1
        with self.assertLogs("minimax_h3_master_extender.tela", "WARNING") as logs:
            results = self.render(2)
        self.assertEqual(len(results), 2)
        self.assertEqual(len(self.mock.posts("/render")), 3)         # dropped, retried, second clip
        self.assertTrue(any("restarting" in line for line in logs.output))

    def test_server_dying_twice_finishes_the_rest_with_the_cli(self):
        self.mock.drop_renders = 5
        cli = [{"mp4": "/cli/clip.mp4", "last_frame_png": None, "audio_pcm_f32": None, "media_info": None}]
        with mock.patch.object(te, "_render_cli", return_value=cli) as render_cli, self.assertLogs("minimax_h3_master_extender.tela", "WARNING"):
            results = self.render(1)
        self.assertEqual(results, cli)
        render_cli.assert_called_once()

    def test_a_failed_render_is_an_error_not_a_fallback(self):
        def failing(handler):
            handler.body()
            handler.reply(500, {"ok": False, "error": "CUDA out of memory"})

        with mock.patch.object(self.mock.server.RequestHandlerClass, "do_POST", failing):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                self.render(1)

    def test_free_memory_hook_frees_serve_first_and_skips_inside_prepare(self):
        calls = []
        mm = types.ModuleType("comfy.model_management")
        mm.free_memory = lambda *a, **k: calls.append(("comfy", a))
        comfy = types.ModuleType("comfy")
        comfy.model_management = mm
        with mock.patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm}), \
                mock.patch.object(te, "_HOOK_INSTALLED", False), mock.patch.object(te, "free_serve_vram", side_effect=lambda: calls.append(("free",))):
            te.install_free_memory_hook()
            te.install_free_memory_hook()                       # idempotent: wraps once
            self.assertTrue(mm.free_memory._tela_hook)
            self.assertFalse(getattr(mm.free_memory.__wrapped__, "_tela_hook", False))
            mm.free_memory(123)
            self.assertEqual(calls, [("free",), ("comfy", (123,))])
            calls.clear()
            with mock.patch.object(te, "_PREPARE_DEPTH", 1):
                mm.free_memory(5)
            self.assertEqual(calls, [("comfy", (5,))])

    def test_free_memory_hook_survives_errors(self):
        mm = types.ModuleType("comfy.model_management")
        mm.free_memory = lambda *a, **k: "ok"
        comfy = types.ModuleType("comfy")
        comfy.model_management = mm
        with mock.patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm}), mock.patch.object(te, "_HOOK_INSTALLED", False), \
                mock.patch.object(te, "free_serve_vram", side_effect=RuntimeError("boom")):
            te.install_free_memory_hook()
            self.assertEqual(mm.free_memory(1), "ok")
        with mock.patch.dict(sys.modules, {"comfy": None, "comfy.model_management": None}), mock.patch.object(te, "_HOOK_INSTALLED", False):
            te.install_free_memory_hook()                       # no comfy: silently nothing

    def test_prepare_gpu_marks_itself(self):
        seen = []
        mm = types.ModuleType("comfy.model_management")
        mm.unload_all_models = lambda: seen.append(te._PREPARE_DEPTH)
        mm.soft_empty_cache = lambda: None
        comfy = types.ModuleType("comfy")
        comfy.model_management = mm
        with mock.patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm}):
            te.prepare_gpu()
        self.assertEqual(seen, [1])
        self.assertEqual(te._PREPARE_DEPTH, 0)


FAKE_SERVE = r"""
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
a = sys.argv[1:]
open(os.environ["FAKE_SERVE_LOG"], "w").write(json.dumps({"argv": a, "env": {k: os.environ.get(k) for k in ("COMFYUI_MODELS", "TELA_X264_PRESET", "TELA_OVERWRITE")}}))
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def reply(self, code, body):
        d = json.dumps(body).encode(); self.send_response(code); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_GET(self):
        if self.path == "/readyz": return self.reply(200, {"ready": True})
        if self.path == "/status": return self.reply(200, {"ok": True, "busy": False})
        self.reply(404, {})
    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/render":
            open(p["out"], "wb").write(b"mp4"); open(p["last_frame_out"], "wb").write(b"png")
            return self.reply(200, {"ok": True, "frames": p["frames"], "width": p["width"], "height": p["height"], "audio_samples": 0, "audio_rate": 0})
        self.reply(200, {"ok": True})
host, port = a[a.index("--listen") + 1].rsplit(":", 1)
print("[tela:perf] serve ready f1_audio=on", flush=True)
ThreadingHTTPServer((host, int(port)), H).serve_forever()
"""


class ManagedServeProcess(unittest.TestCase):
    def test_spawns_a_child_warm_and_stops_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "fake_serve.py").write_text(FAKE_SERVE)
            wrapper = root / "tela"
            wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {root / 'fake_serve.py'} \"$@\"\n")
            wrapper.chmod(0o755)
            env = {"FAKE_SERVE_LOG": str(root / "serve.json"), "PATH": os.environ.get("PATH", ""), "TELA_SERVE_PORT": "0"}
            manager = te.TelaServeManager(env=env, startup_timeout=20, poll_interval=0.05, status_interval=0.02, idle_free_s=0)
            self.addCleanup(manager.shutdown)
            settings = {**SETTINGS, "text_encoder": "te.safetensors", "flags": SETTINGS["flags"] + ["--pih3-f1-audio", "on"]}
            events = []
            with self.assertLogs("minimax_h3_master_extender.tela", "INFO") as logs:
                results = te.render_pending_rich(str(wrapper), "ffmpeg", jobs=[{"prompt": "SECRET", "duration": 5, "seed": 1, "refs": None}],
                                                 settings=settings, work_dir=root / "w", models_root="/models", interrupted=lambda: False,
                                                 prepare=lambda: None, serve=manager, progress_hook=lambda *a: events.append(a))
                deadline = time.time() + 5
                while time.time() < deadline and not any("[tela:perf]" in line for line in logs.output):
                    time.sleep(0.05)
            self.assertTrue(Path(results[0]["mp4"]).is_file())
            self.assertFalse(results[0]["media_info"]["has_audio"])
            self.assertIsNone(results[0]["audio_pcm_f32"])
            started = json.loads((root / "serve.json").read_text())
            argv = started["argv"]
            self.assertEqual(argv[0], "serve")
            self.assertEqual(argv[argv.index("--checkpoint") + 1], "ck.safetensors")
            self.assertEqual(argv[argv.index("--text-encoder") + 1], "te.safetensors")
            self.assertEqual(argv[argv.index("--pih3-f1-audio") + 1], "on")
            self.assertEqual(argv[-4:], ["--audio", "generate", "--preview", "off"])
            self.assertEqual(started["env"], {"COMFYUI_MODELS": "/models", "TELA_X264_PRESET": "fast", "TELA_OVERWRITE": "1"})
            self.assertIn("starting tela server...", [e[1] for e in events if e[0] == "load"])
            self.assertTrue(any("f1_audio" in line for line in logs.output))
            self.assertFalse(any("SECRET" in line for line in logs.output))
            proc = manager._proc
            self.assertIsNone(proc.poll())
            second = te.render_pending_rich(str(wrapper), "ffmpeg", jobs=[{"prompt": "x", "duration": 5, "seed": 2, "refs": None}], settings=settings,
                                            work_dir=root / "w2", models_root="/models", interrupted=lambda: False, prepare=lambda: None, serve=manager)
            self.assertIs(manager._proc, proc, "the warm server is reused, not restarted")
            self.assertTrue(Path(second[0]["mp4"]).is_file())
            manager.shutdown()
            self.assertIsNotNone(proc.poll())


class MotionContextGating(unittest.TestCase):
    def test_normalize_frames(self):
        n = te.normalize_motion_context_frames
        self.assertEqual([n(v) for v in ("22", 22, 5, "39", "56")], [22, 22, 5, 39, 56])
        self.assertEqual([n(v) for v in (0, None, "auto", "", "x", 4, -3)], [0] * 7)
        self.assertEqual((n(20), n(30), n(100)), (22, 22, 56))
        self.assertEqual(te.VALID_MOTION_CONTEXT_FRAMES, (5, 22, 39, 56))
        self.assertEqual(te.DEFAULT_MOTION_CONTEXT_FRAMES, 22)

    def test_wanted_follows_env_and_length(self):
        self.assertEqual(te.motion_context_wanted("22", env={}), 22)
        self.assertEqual(te.motion_context_wanted("22", env={"TELA_MOTION_CONTEXT": "off"}), 0)
        self.assertEqual(te.motion_context_wanted("22", env={"TELA_MOTION_CONTEXT": "on"}), 22)
        self.assertEqual(te.motion_context_wanted(0, env={}), 0)
        self.assertEqual(te.motion_context_wanted("auto", env={}), 0)

    def test_enabled_needs_the_capability_unless_forced(self):
        caps = {"motion_context": True}
        self.assertEqual(te.motion_context_enabled("22", caps, env={}), 22)
        self.assertEqual(te.motion_context_enabled("22", {}, env={}), 0)
        self.assertEqual(te.motion_context_enabled("22", None, env={}), 0)
        self.assertEqual(te.motion_context_enabled("22", {"motion_context": "yes"}, env={}), 0)
        self.assertEqual(te.motion_context_enabled("22", {"motion_context": False}, env={"TELA_MOTION_CONTEXT": "on"}), 22)
        self.assertEqual(te.motion_context_enabled("22", caps, env={"TELA_MOTION_CONTEXT": "off"}), 0)
        self.assertEqual(te.motion_context_enabled(3, caps, env={}), 0)

    def test_backend_signature_is_unchanged_without_motion_context(self):
        base = te.backend_signature(True, "fp8", f1_audio=True)
        self.assertEqual(te.backend_signature(True, "fp8", f1_audio=True, motion_context=0, audio_context=8), base)
        self.assertEqual(te.backend_signature(True, "fp8", f1_audio=True, motion_context=22), base + ["mctx:22"])
        self.assertEqual(te.backend_signature(True, "fp8", motion_context=22, audio_context=22), ["tela", "fp8", "mctx:22"])
        self.assertEqual(te.backend_signature(True, "fp8", motion_context=22, audio_context=8), ["tela", "fp8", "mctx:22", "actx:8"])
        self.assertIsNone(te.backend_signature(False, "fp8", motion_context=22))

    def test_serve_options_context_supersedes_first_frame(self):
        opts = te.flags_to_serve_options(["--steps", "4"], checkpoint_name="ck", first_frame="/w/f.png", context_video="/w/t.mp4:22",
                                         context_audio="/w/t.f32")
        self.assertEqual(opts[:3], ["checkpoint=ck", "context-video=/w/t.mp4:22", "context-audio=/w/t.f32"])
        self.assertFalse(any(o.startswith("first-frame=") for o in opts))
        auto = te.flags_to_serve_options([], context_video="/w/t.mp4:22")
        self.assertEqual(auto, ["context-video=/w/t.mp4:22", "context-audio=auto"])
        self.assertEqual(te.flags_to_serve_options([], first_frame="/w/f.png"), ["first-frame=/w/f.png"])


@unittest.skipUnless(FFMPEG and np is not None, "needs ffmpeg and numpy")
class MotionContextMedia(unittest.TestCase):
    W, H = 64, 48

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.raw = self.dir / "raw.mp4"
        self.pcm = self.dir / "raw.f32"
        self.samples = write_media(self.raw, self.pcm, 60, self.W, self.H)
        self.info = {"frames": 60, "width": self.W, "height": self.H, "fps": 24.0, "sample_rate": 32000, "channels": 2, "has_audio": True}

    def test_extract_tail_cuts_video_and_pcm(self):
        mp4, pcm = te.extract_tail_context(FFMPEG, self.raw, 60, 22, self.dir / "t.mp4", audio_pcm_f32=self.pcm, audio_rate=32000, out_pcm=self.dir / "t.f32")
        self.assertEqual(te.probe_media(FFMPEG, mp4)["frames"], 22)
        tail = np.fromfile(pcm, dtype="<f4").reshape(-1, 2)
        full = np.fromfile(self.pcm, dtype="<f4").reshape(-1, 2)
        self.assertEqual(tail.shape[0], 37 * 800)
        np.testing.assert_array_equal(tail, full[-tail.shape[0]:])

    def test_extract_tail_without_pcm_is_video_only_here(self):
        mp4, pcm = te.extract_tail_context(FFMPEG, self.raw, 60, 5, self.dir / "t5.mp4")
        self.assertIsNone(pcm)
        self.assertEqual(te.probe_media(FFMPEG, mp4)["frames"], 5)
        with self.assertRaises(ValueError):
            te.extract_tail_context(FFMPEG, self.raw, 10, 22, self.dir / "x.mp4")

    def finalize(self, **kw):
        tail, _ = te.extract_tail_context(FFMPEG, self.raw, 60, 22, self.dir / "prev.mp4")
        return te.finalize_motion_context_clip(
            FFMPEG, self.raw, self.pcm, prev_tail_mp4=tail, overlap_frames=22, out_mp4=self.dir / "o.mp4", out_pcm=self.dir / "o.f32",
            out_last_png=self.dir / "o.png", media_info=dict(self.info), **kw)

    def check_trimmed(self, out):
        self.assertEqual(out["media_info"]["frames"], 38)
        self.assertEqual(self.info["frames"], 60, "the caller's media_info is not modified")
        self.assertEqual(te.probe_media(FFMPEG, out["mp4"])["frames"], 38)
        pcm = np.fromfile(out["audio_pcm_f32"], dtype="<f4").reshape(-1, 2)
        self.assertEqual(pcm.shape[0], self.samples - int(round(22 / 24 * 32000)))
        self.assertTrue(Path(out["last_frame_png"]).is_file())
        return pcm

    def test_trim_without_chain_stab_is_exact_with_a_fade_in(self):
        out = self.finalize(chain_stab=False)
        pcm = self.check_trimmed(out)
        full = np.fromfile(self.pcm, dtype="<f4").reshape(-1, 2)
        cut = int(round(22 / 24 * 32000))
        self.assertEqual(float(pcm[0, 0]), 0.0)
        fade = int(round(0.010 * 32000))
        np.testing.assert_allclose(pcm[fade:], full[cut + fade:], atol=0)
        self.assertLess(abs(float(pcm[fade // 2, 0])), abs(float(full[cut + fade // 2, 0])) + 1e-6)
        self.assertFalse(out["stab_info"]["applied"])
        self.assertIsNone(out["clip_stats"])
        self.assertFalse(te.probe_media(FFMPEG, out["mp4"])["has_audio"], "the cached blob is video-only")

    def test_tail_pcm_aligns_up_to_the_audio_latent_grid(self):
        _, pcm = te.extract_tail_context(FFMPEG, self.raw, 60, 22, self.dir / "g.mp4", audio_pcm_f32=self.pcm, audio_rate=32000, out_pcm=self.dir / "g.f32")
        self.assertEqual(np.fromfile(pcm, dtype="<f4").size // 2, 37 * 800)
        _, pcm = te.extract_tail_context(FFMPEG, self.raw, 60, 22, self.dir / "g2.mp4", audio_pcm_f32=self.pcm, audio_rate=32000,
                                         out_pcm=self.dir / "g2.f32", audio_tail_frames=39)
        self.assertEqual(np.fromfile(pcm, dtype="<f4").size // 2, int(round(39 * 5 / 3)) * 800)

    def test_stabilizer_and_stats_never_use_cuda(self):
        try:
            import uf_overlap
        except Exception:
            self.skipTest("needs torch + uf_overlap")
        seen = []
        real = uf_overlap._device
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(real().type, "cuda")
            with uf_overlap.cpu_only():
                with uf_overlap.cpu_only():
                    self.assertEqual(real().type, "cpu")
                self.assertEqual(real().type, "cpu")
            self.assertEqual(real().type, "cuda", "restored after the block")
            other = []
            with uf_overlap.cpu_only():
                t = threading.Thread(target=lambda: other.append(real().type))
                t.start()
                t.join()
            self.assertEqual(other, ["cuda"], "thread-local: other threads are unaffected")

            def spy():
                seen.append(real().type)
                return real()
            with mock.patch.object(uf_overlap, "_device", spy):
                self.assertIsNotNone(te.compute_mp4_body_stats(FFMPEG, self.raw))
                tail, _ = te.extract_tail_context(FFMPEG, self.raw, 60, 22, self.dir / "c.mp4")
                te.finalize_motion_context_clip(FFMPEG, self.raw, self.pcm, prev_tail_mp4=tail, overlap_frames=22, out_mp4=self.dir / "c_o.mp4",
                                                out_pcm=self.dir / "c_o.f32", out_last_png=self.dir / "c_o.png", media_info=dict(self.info), chain_stab=True)
        self.assertTrue(seen and set(seen) == {"cpu"}, seen)

    def test_tail_and_trim_use_exact_cfr_and_verify_the_frame_count(self):
        cmds = []
        real = subprocess.run

        def spy(cmd, *a, **kw):
            if "-vf" in cmd:
                cmds.append(list(cmd))
            return real(cmd, *a, **kw)
        with mock.patch.object(te.subprocess, "run", spy):
            te.extract_tail_context(FFMPEG, self.raw, 60, 22, self.dir / "cfr.mp4")
            self.finalize(chain_stab=False)
        for cmd in cmds:
            vf = cmd[cmd.index("-vf") + 1]
            if vf.startswith("trim=start_frame="):
                self.assertTrue(vf.endswith("setpts=N/(24*TB)"), vf)
                self.assertEqual(cmd[cmd.index("-r") + 1], "24")
        self.assertEqual(sum(1 for c in cmds if "trim=start_frame=22," in c[c.index("-vf") + 1]), 1, "the overlap trim")
        self.assertEqual(sum(1 for c in cmds if "trim=start_frame=38," in c[c.index("-vf") + 1]), 2, "the two tail cuts")
        self.assertEqual(te.probe_media(FFMPEG, self.dir / "cfr.mp4")["frames"], 22)
        short = {"frames": 21}
        with mock.patch.object(te, "probe_media", return_value=short):
            with self.assertRaisesRegex(RuntimeError, "cut to 21 frames, expected 22"):
                te.extract_tail_context(FFMPEG, self.raw, 60, 22, self.dir / "cfr2.mp4")

    def test_raw_last_frame_png_is_kept_when_given(self):
        raw_png = self.dir / "raw_last.png"
        raw_png.write_bytes(b"lossless")
        out = self.finalize(chain_stab=False, raw_last_png=raw_png)
        self.assertEqual(Path(out["last_frame_png"]).read_bytes(), b"lossless")

    def test_chain_stab_stabilizes_and_trims(self):
        try:
            import uf_overlap  # noqa: F401
        except Exception:
            self.skipTest("needs torch + uf_overlap")
        anchor = te.compute_mp4_body_stats(FFMPEG, self.raw)
        self.assertIsNotNone(anchor)
        out = self.finalize(chain_stab=True, anchor_stats=anchor)
        self.check_trimmed(out)
        self.assertIn("applied", out["stab_info"])
        self.assertIsNotNone(out["clip_stats"])
        self.assertIsNotNone(te.update_uf_anchor(anchor, out["clip_stats"]))

    def test_chain_stab_falls_back_to_the_plain_trim(self):
        with mock.patch.object(te, "_load_uf_overlap", return_value=None):
            out = self.finalize(chain_stab=True)
        self.check_trimmed(out)
        self.assertFalse(out["stab_info"]["applied"])
        self.assertIsNone(out["clip_stats"])

    def test_overlap_that_swallows_the_clip_is_refused(self):
        with self.assertRaises(ValueError):
            te.finalize_motion_context_clip(FFMPEG, self.raw, self.pcm, prev_tail_mp4=None, overlap_frames=60, out_mp4=self.dir / "o.mp4",
                                            out_pcm=self.dir / "o.f32", out_last_png=self.dir / "o.png", media_info=dict(self.info))


@unittest.skipUnless(FFMPEG and np is not None, "needs ffmpeg and numpy")
class MotionContextServe(unittest.TestCase):
    SET = {"checkpoint": "ck.safetensors", "width": 64, "height": 48, "flags": ["--steps", "4"], "pictures": ["/p/a.png"], "media_refs": [],
           "text_encoder": None, "context_length": 22}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.mocks = []

    def serve(self, capabilities, env=None):
        mock_serve = MockServe(capabilities=capabilities, real_media=True)
        self.addCleanup(mock_serve.stop)
        manager = te.TelaServeManager(env={"TELA_SERVE_URL": mock_serve.url, **(env or {})}, startup_timeout=5, poll_interval=0.02,
                                      status_interval=0.02, idle_free_s=0)
        self.addCleanup(manager.shutdown)
        return mock_serve, manager

    def render(self, manager, n=2, settings=None, **kw):
        jobs = [{"prompt": f"SECRET prompt {i}", "duration": 5, "seed": 10 + i, "refs": None} for i in range(n)]
        return te.render_pending_rich("/bin/tela", FFMPEG, jobs=jobs, settings={**self.SET, **(settings or {})}, work_dir=self.work, models_root="/m",
                                      progress_hook=None, prepare=lambda: None, serve=manager, interrupted=lambda: False, **kw)

    def opt(self, req, key):
        return next((o.split("=", 1)[1] for o in req["options"] if o.startswith(key + "=")), None)

    def test_clip_1_continues_from_the_trimmed_tail_of_clip_0(self):
        mock_serve, manager = self.serve({"motion_context": True})
        r0, r1 = self.render(manager, 2)
        q0, q1 = mock_serve.posts("/render")
        self.assertIsNone(self.opt(q0, "context-video"))
        self.assertEqual(q0["frames"], 124)
        video = self.opt(q1, "context-video")
        tail_mp4, count = video.rsplit(":", 1)
        self.assertEqual(count, "22")
        self.assertIsNone(self.opt(q1, "first-frame"))
        self.assertEqual(self.opt(q1, "context-audio"), str(Path(tail_mp4).with_suffix(".f32")))
        self.assertEqual(te.probe_media(FFMPEG, tail_mp4)["frames"], 22)
        self.assertEqual(Path(self.opt(q1, "context-audio")).stat().st_size, 37 * 800 * 2 * 4)
        # clip 0 is untouched, clip 1 is trimmed of the 22 frames tela re-rendered
        self.assertEqual((r0["media_info"]["frames"], r0["used_motion_context"]), (124, 0))
        self.assertEqual((r1["media_info"]["frames"], r1["used_motion_context"]), (102, 22))
        self.assertEqual(te.probe_media(FFMPEG, r1["mp4"])["frames"], 102)
        self.assertEqual(np.fromfile(r1["audio_pcm_f32"], dtype="<f4").size // 2, 102 * 32000 // 24)
        self.assertNotEqual(r1["mp4"], q1["out"])
        self.assertTrue(Path(r1["last_frame_png"]).is_file())

    def test_three_clips_chain_from_the_trimmed_previous_clip(self):
        mock_serve, manager = self.serve({"motion_context": True})
        results = self.render(manager, 3)
        q = mock_serve.posts("/render")
        self.assertEqual([r["media_info"]["frames"] for r in results], [124, 102, 102])
        tail2 = self.opt(q[2], "context-video").rsplit(":", 1)[0]
        self.assertEqual(te.probe_media(FFMPEG, tail2)["frames"], 22)
        self.assertIn("clip_002_ctx", tail2)

    def test_audio_context_length_rides_on_the_audio_option(self):
        mock_serve, manager = self.serve({"motion_context": True})
        self.render(manager, 2, settings={"audio_context_length": 8})
        audio = self.opt(mock_serve.posts("/render")[1], "context-audio")
        self.assertTrue(audio.endswith(".f32:8"), audio)

    def test_legacy_first_frame_chaining_when_the_capability_is_missing(self):
        for caps in (None, {"pih3_video_mlp": True}, {"motion_context": False}):
            with self.subTest(caps=caps):
                mock_serve, manager = self.serve(caps)
                r0, r1 = self.render(manager, 2)
                q0, q1 = mock_serve.posts("/render")
                self.assertEqual(self.opt(q1, "first-frame"), q0["last_frame_out"])
                self.assertIsNone(self.opt(q1, "context-video"))
                self.assertIsNone(self.opt(q1, "context-audio"))
                self.assertEqual((r1["media_info"]["frames"], r1["used_motion_context"]), (124, 0))
                self.assertEqual(r1["mp4"], q1["out"])

    def test_env_forces_or_disables_motion_context(self):
        mock_serve, manager = self.serve(None, env={"TELA_MOTION_CONTEXT": "on"})
        self.render(manager, 2)
        self.assertIsNotNone(self.opt(mock_serve.posts("/render")[1], "context-video"))
        mock_serve, manager = self.serve({"motion_context": True}, env={"TELA_MOTION_CONTEXT": "off"})
        self.render(manager, 2)
        self.assertIsNone(self.opt(mock_serve.posts("/render")[1], "context-video"))

    def test_context_length_zero_keeps_first_frame(self):
        mock_serve, manager = self.serve({"motion_context": True})
        self.render(manager, 2, settings={"context_length": 0})
        q1 = mock_serve.posts("/render")[1]
        self.assertIsNone(self.opt(q1, "context-video"))
        self.assertIsNotNone(self.opt(q1, "first-frame"))

    def test_resume_clip_0_continues_from_the_cached_clip_before_it(self):
        prev_mp4, prev_pcm = self.work / "prev_ctx.mp4", self.work / "prev_ctx.f32"
        write_media(prev_mp4, prev_pcm, 102, 64, 48)
        mock_serve, manager = self.serve({"motion_context": True})
        (r0,) = self.render(manager, 1, first_frame_png="/w/resume.png", context_video_mp4=str(prev_mp4), context_audio_pcm=str(prev_pcm))
        (q0,) = mock_serve.posts("/render")
        tail_mp4 = self.opt(q0, "context-video").rsplit(":", 1)[0]
        self.assertTrue(self.opt(q0, "context-video").endswith(":22"))
        self.assertEqual(te.probe_media(FFMPEG, tail_mp4)["frames"], 22)
        self.assertIsNone(self.opt(q0, "first-frame"))
        self.assertTrue(self.opt(q0, "context-audio").endswith("clip_000_ctx.f32"))
        self.assertEqual((r0["media_info"]["frames"], r0["used_motion_context"]), (102, 22))
        self.assertEqual(te.probe_media(FFMPEG, r0["mp4"])["frames"], 102)

    def test_resume_without_cached_audio_uses_auto(self):
        prev_mp4 = self.work / "prev_ctx.mp4"
        write_media(prev_mp4, self.work / "unused.f32", 102, 64, 48)
        mock_serve, manager = self.serve({"motion_context": True})
        self.render(manager, 1, context_video_mp4=str(prev_mp4))
        self.assertEqual(self.opt(mock_serve.posts("/render")[0], "context-audio"), "auto")

    def test_resume_falls_back_to_first_frame_without_the_capability(self):
        prev_mp4 = self.work / "prev_ctx.mp4"
        write_media(prev_mp4, self.work / "unused.f32", 102, 64, 48)
        mock_serve, manager = self.serve({})
        (r0,) = self.render(manager, 1, first_frame_png="/w/resume.png", context_video_mp4=str(prev_mp4))
        q0 = mock_serve.posts("/render")[0]
        self.assertEqual(self.opt(q0, "first-frame"), "/w/resume.png")
        self.assertIsNone(self.opt(q0, "context-video"))
        self.assertEqual(r0["media_info"]["frames"], 124)

    def test_chain_stab_runs_the_overlap_stabilizer_on_the_context_clip(self):
        try:
            import uf_overlap  # noqa: F401
        except Exception:
            self.skipTest("needs torch + uf_overlap")
        mock_serve, manager = self.serve({"motion_context": True})
        r0, r1 = self.render(manager, 2, settings={"chain_stab": True})
        self.assertEqual((r1["media_info"]["frames"], r1["used_motion_context"]), (102, 22))
        self.assertEqual(te.probe_media(FFMPEG, r1["mp4"])["frames"], 102)
        self.assertIsNone(self.opt(mock_serve.posts("/render")[1], "first-frame"))

    def test_prompts_are_never_logged(self):
        mock_serve, manager = self.serve({"motion_context": True})
        with self.assertLogs("minimax_h3_master_extender.tela", level="DEBUG") as cm:
            self.render(manager, 2)
        self.assertNotIn("SECRET", "\n".join(cm.output))


PIH3 = te.PIH3_ACCEL_MODE
OPT_V1_CHAIN = {"context_source": "x0_prev", "split_b46_lora": True, "video_token_mlp": {"blocks": "40-49", "mix": 0.5}}


class SplitB46Flag(unittest.TestCase):
    def test_gated_flag_registered(self):
        self.assertEqual(te.GATED_FLAGS["--pih3-split-b46-lora"], "pih3_split_b46")

    def test_flag_sent_only_when_capability_reported(self):
        flags = ["--steps", "4", "--pih3-split-b46-lora", "/l/b46.safetensors", "--cfg", "1.0"]
        self.assertEqual(te.filter_unsupported_flags(flags, {"pih3_split_b46": True}), flags)
        for caps in ({}, None, {"pih3_split_b46": False}, {"x0_context": True}):
            self.assertEqual(te.filter_unsupported_flags(flags, caps), ["--steps", "4", "--cfg", "1.0"])

    def test_mode_flags_adds_the_flag_for_pih3_only(self):
        self.assertEqual(te.mode_flags(PIH3, pih3_steps=4, split_b46_lora="/l/x.safetensors")[-2:], ["--pih3-split-b46-lora", "/l/x.safetensors"])
        self.assertNotIn("--pih3-split-b46-lora", te.mode_flags(PIH3, pih3_steps=4))

    def test_startup_line_never_carries_the_flag(self):
        flags = te.mode_flags(PIH3, pih3_steps=4, split_b46_lora="/l/x.safetensors")
        startup = te._strip_flags(te.filter_unsupported_flags(flags, {}), te._SERVE_STARTUP_DROPPED_FLAGS)
        self.assertNotIn("--pih3-split-b46-lora", startup)

    def test_per_request_options_carry_the_flag_and_a_changed_recipe_changes_them(self):
        with_b46 = te.flags_to_serve_options(te.mode_flags(PIH3, pih3_steps=4, split_b46_lora="/l/a.safetensors"))
        without = te.flags_to_serve_options(te.mode_flags(PIH3, pih3_steps=4))
        self.assertIn("pih3-split-b46-lora=/l/a.safetensors", with_b46)
        self.assertNotIn("pih3-split-b46-lora=/l/a.safetensors", without)
        steps2 = te.flags_to_serve_options(te.mode_flags(PIH3, pih3_steps=2, split_b46_lora="/l/b.safetensors"))
        self.assertIn("pih3-split-b46-lora=/l/b.safetensors", steps2)

    def test_backend_signature_changes_with_split_b46_and_x0(self):
        base = te.backend_signature(True, "fp4")
        self.assertNotEqual(base, te.backend_signature(True, "fp4", split_b46=True))
        self.assertNotEqual(te.backend_signature(True, "fp4", split_b46=True), te.backend_signature(True, "fp4", split_b46=True, x0_context=True))
        self.assertEqual(base, te.backend_signature(True, "fp4", split_b46=False, x0_context=False))


class SplitB46LoraPath(unittest.TestCase):
    def resolve_ok(self, rel):
        return "/loras/" + rel.replace("\\", "/")

    def call(self, **kw):
        args = dict(accel_mode=PIH3, pih3_version="1.5 DWD", pih3_steps=4, recipe_opts=OPT_V1_CHAIN, env={}, resolve=self.resolve_ok)
        args.update(kw)
        return te.split_b46_lora_path(**args)

    def test_default_lora_per_version_and_steps(self):
        self.assertEqual(self.call(), "/loras/pi-H3/minimax_pi_h3_1_5_4step_fl2va_pruned_rank_64_fp16.safetensors")
        self.assertEqual(self.call(pih3_steps=2), "/loras/pi-H3/minimax_pi_h3_1_5_2step_fl2va_pruned_rank_64_fp16.safetensors")
        self.assertEqual(self.call(pih3_version="1.0 DWD"), "/loras/pi-H3/minimax_pi_h3_4step_fl2va_pruned_rank_64_fp16.safetensors")
        self.assertEqual(self.call(pih3_version="1.0 DWD", pih3_steps=2), "/loras/pi-H3/minimax_pi_h3_2step_fl2va_pruned_rank_64_fp16.safetensors")

    def test_explicit_file_name(self):
        self.assertEqual(self.call(recipe_opts={"split_b46_lora": "mine\\x.safetensors"}), "/loras/mine/x.safetensors")

    def test_none_without_recipe_flag_or_for_other_modes(self):
        self.assertIsNone(self.call(recipe_opts=None))
        self.assertIsNone(self.call(recipe_opts={"split_b46_lora": False}))
        self.assertIsNone(self.call(recipe_opts={"video_token_mlp": {}}))
        self.assertIsNone(self.call(accel_mode=te.TURBO_ACCEL_MODE))

    def test_none_for_ultraframe_and_unknown_steps(self):
        with self.assertLogs("minimax_h3_master_extender.tela", level="WARNING"):
            self.assertIsNone(self.call(pih3_version="UltraFrame DWD (Ref2VA)"))
        with self.assertLogs("minimax_h3_master_extender.tela", level="WARNING"):
            self.assertIsNone(self.call(pih3_steps=3))

    def test_none_when_lora_not_installed(self):
        with self.assertLogs("minimax_h3_master_extender.tela", level="WARNING"):
            self.assertIsNone(self.call(resolve=lambda rel: None))

    def test_env_override(self):
        self.assertIsNone(self.call(env={"TELA_SPLIT_B46": "off"}))
        self.assertIsNotNone(self.call(recipe_opts=None, env={"TELA_SPLIT_B46": "on"}))
        self.assertIsNone(self.call(accel_mode=te.TURBO_ACCEL_MODE, recipe_opts=None, env={"TELA_SPLIT_B46": "on"}))


class X0ContextEnabled(unittest.TestCase):
    CAPS = {"x0_context": True}

    def test_requires_capability_recipe_and_pih3(self):
        self.assertTrue(te.x0_context_enabled(PIH3, OPT_V1_CHAIN, self.CAPS, env={}))
        for caps in (None, {}, {"x0_context": False}, {"motion_context": True}):
            self.assertFalse(te.x0_context_enabled(PIH3, OPT_V1_CHAIN, caps, env={}))
        self.assertFalse(te.x0_context_enabled(PIH3, {"context_source": "dwd_pixels"}, self.CAPS, env={}))
        self.assertFalse(te.x0_context_enabled(PIH3, None, self.CAPS, env={}))
        self.assertFalse(te.x0_context_enabled(te.TURBO_ACCEL_MODE, OPT_V1_CHAIN, self.CAPS, env={}))

    def test_env_override(self):
        self.assertFalse(te.x0_context_enabled(PIH3, OPT_V1_CHAIN, self.CAPS, env={"TELA_X0_CONTEXT": "off"}))
        self.assertTrue(te.x0_context_enabled(PIH3, None, self.CAPS, env={"TELA_X0_CONTEXT": "on"}))
        self.assertFalse(te.x0_context_enabled(PIH3, None, {}, env={"TELA_X0_CONTEXT": "on"}))      # capability is never waived


class X0ContextServe(unittest.TestCase):
    SET = {**MotionContextServe.SET, "accel_mode": PIH3, "recipe_opts": OPT_V1_CHAIN}
    setUp, serve, render, opt = (MotionContextServe.__dict__[n] for n in ("setUp", "serve", "render", "opt"))
    CAPS = {"motion_context": True, "x0_context": True}

    def test_x0_saved_on_every_clip_but_the_last_and_read_by_the_next(self):
        mock_serve, manager = self.serve(self.CAPS)
        self.render(manager, 3)
        q0, q1, q2 = mock_serve.posts("/render")
        self.assertTrue(self.opt(q0, "save-x0-tail").endswith("clip_000.x0_tail.safetensors"))
        self.assertIsNone(self.opt(q0, "context-x0"))
        self.assertEqual(self.opt(q1, "context-x0"), self.opt(q0, "save-x0-tail"))
        self.assertTrue(self.opt(q1, "save-x0-tail").endswith("clip_001.x0_tail.safetensors"))
        self.assertEqual(self.opt(q2, "context-x0"), self.opt(q1, "save-x0-tail"))
        self.assertIsNone(self.opt(q2, "save-x0-tail"))
        self.assertNotIn("save_x0_tail", q0)
        # pixel context still rides along (audio context + overlap stabilizer tail)
        self.assertTrue(self.opt(q1, "context-video").endswith(":22"))
        self.assertIsNotNone(self.opt(q1, "context-audio"))
        self.assertIsNone(self.opt(q1, "first-frame"))

    def test_clip_is_still_trimmed_of_the_overlap(self):
        _, manager = self.serve(self.CAPS)
        r0, r1 = self.render(manager, 2)
        self.assertEqual((r1["media_info"]["frames"], r1["used_motion_context"]), (102, 22))

    def test_no_x0_without_the_capability(self):
        mock_serve, manager = self.serve({"motion_context": True})
        self.render(manager, 2)
        for q in mock_serve.posts("/render"):
            self.assertIsNone(self.opt(q, "save-x0-tail"))
            self.assertIsNone(self.opt(q, "context-x0"))
        self.assertIsNotNone(self.opt(mock_serve.posts("/render")[1], "context-video"))

    def test_no_x0_without_the_recipe(self):
        mock_serve, manager = self.serve(self.CAPS)
        self.render(manager, 2, settings={"recipe_opts": {"split_b46_lora": True}})
        for q in mock_serve.posts("/render"):
            self.assertIsNone(self.opt(q, "save-x0-tail"))
            self.assertIsNone(self.opt(q, "context-x0"))

    def test_env_off_disables_x0_but_keeps_pixel_context(self):
        mock_serve, manager = self.serve(self.CAPS, env={"TELA_X0_CONTEXT": "off"})
        self.render(manager, 2)
        q1 = mock_serve.posts("/render")[1]
        self.assertIsNone(self.opt(q1, "context-x0"))
        self.assertIsNotNone(self.opt(q1, "context-video"))

    def test_missing_previous_tail_falls_back_to_context_video(self):
        mock_serve, manager = self.serve(self.CAPS)
        real_post = te.TelaServeClient.post

        def post(client, path, payload=None, timeout=5.0):
            if path == "/render" and payload and payload.get("frames"):
                payload = {**payload, "options": [o + ".elsewhere" if o.startswith("save-x0-tail=") else o for o in payload["options"]]}
            return real_post(client, path, payload, timeout)
        with mock.patch.object(te.TelaServeClient, "post", post):
            self.render(manager, 2)
        q1 = mock_serve.posts("/render")[1]
        self.assertIsNone(self.opt(q1, "context-x0"))
        self.assertIsNotNone(self.opt(q1, "context-video"))

    def test_no_x0_without_motion_context(self):
        mock_serve, manager = self.serve({"x0_context": True})
        self.render(manager, 2)
        for q in mock_serve.posts("/render"):
            self.assertIsNone(self.opt(q, "save-x0-tail"))
            self.assertIsNone(self.opt(q, "context-x0"))

    def test_opt_v1_chain_is_never_blocked_by_can_use_tela(self):
        # a recipe picked in the dropdown never reaches can_use_tela (only a WIRED pih3_adapter_json does), so it cannot block tela
        for steps in (2, 4):
            ok, why = te.can_use_tela(PIH3, False, "none", te.PIH3_VERSION_15, 0, [{}], pih3_steps=steps, tela_bin="/bin/tela")
            self.assertTrue(ok, why)


if __name__ == "__main__":
    unittest.main()
