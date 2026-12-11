"""
tela render backend for the MiniMax H3 Master Extender.

``tela`` is Sfumato's C++/CUDA inference CLI. This module owns everything about it that is not
ComfyUI node plumbing: finding the binary and the model folders, reading the checkpoint name off the
workflow graph, deciding whether a given Master Extender run is one tela can do, building the command
line and the multi-shot storyboard, running the child process with live progress and Cancel, and
cutting a multi-shot render back into one exact clip per Master Extender clip.

Nothing here imports torch or ComfyUI at module level (ComfyUI and torch are imported inside the
functions that need them), so the pure parts are unit-testable anywhere.

The prompt text of a clip is never logged: logs carry clip index, duration, size, checkpoint and the
quant / attention flags only.
"""

from __future__ import annotations

import atexit
import collections
import json
import logging
import os
import queue
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

_LOG = logging.getLogger("minimax_h3_master_extender.tela")

BACKEND_AUTO = "auto (tela)"
BACKEND_TELA = "tela"
BACKEND_COMFYUI = "comfyui"
RENDER_BACKENDS = [BACKEND_AUTO, BACKEND_TELA, BACKEND_COMFYUI]
TELA_ATTN_MODES = ["fp4", "fp8", "int8"]
DEFAULT_TELA_ATTN = "fp4"
TELA_SPECTRAL_OFF = "off"
TELA_SPECTRAL_BALANCED = "balanced (1.4x)"
TELA_SPECTRAL_FAST = "fast (1.75x)"
TELA_SPECTRAL_ONLINE = "online (auto)"
TELA_SPECTRAL_MODES = [TELA_SPECTRAL_OFF, TELA_SPECTRAL_BALANCED, TELA_SPECTRAL_FAST, TELA_SPECTRAL_ONLINE]
DEFAULT_TELA_SPECTRAL = TELA_SPECTRAL_OFF

# Accel-mode / pi-H3 names, repeated here so this module needs no engine import (tests assert they match pdd_pure_engine).
PIH3_ACCEL_MODE = "pi-H3 (FL2VA adapter)"
ANYFLOW2_ACCEL_MODE = "AnyFlow 2.0"
TURBO_ACCEL_MODE = "Turbo LoRA"
PIH3_VERSION_15 = "1.5 DWD"
PIH3_ADAPTER_FILE = "pi_h3_1_5_{steps}step_dwd_adapter_int8_convrot.safetensors"
PIH3_STEPS_SUPPORTED = (2, 4)

FALLBACK_CHECKPOINT = "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors"
NVFP4_AWQ_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"

# ComfyUI turbo_sampler -> tela sampler name. Only samplers with a known tela equivalent are listed: any other sampler
# sends the run to ComfyUI (reason given) instead of guessing.
SAMPLER_MAP = {"euler": "euler"}
SUPPORTED_SCHEDULERS = ("simple",)

FPS = 24
CLIP_VIDEO_CRF = 16
CLIP_VIDEO_PRESET = "fast"
_TAIL_LINES = 20
_TAIL_LINE_CHARS = 240


# ---------------------------------------------------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------------------------------------------------

def find_tela_bin():
    """Path of the tela executable, or None: $TELA_BIN, PATH, %LOCALAPPDATA%\\tela\\bin\\tela.exe, ~/.local/bin/tela."""
    candidates = []
    env = os.environ.get("TELA_BIN")
    if env:
        candidates.append(env)
    found = shutil.which("tela")
    if found:
        candidates.append(found)
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(os.path.join(local, "tela", "bin", "tela.exe"))
    candidates.append(os.path.join(os.path.expanduser("~"), ".local", "bin", "tela"))
    for path in candidates:
        if path and os.path.isfile(path):
            return str(path)
    return None


def resolve_comfyui_models_root():
    """ComfyUI's models folder (the parent of diffusion_models), else $COMFYUI_MODELS, else None."""
    try:
        import folder_paths
        paths = [str(p) for p in folder_paths.get_folder_paths("diffusion_models")]
    except Exception:
        paths = []
    for wanted in ("diffusion_models", "unet"):
        for path in paths:
            if Path(path).name.lower() == wanted:
                return str(Path(path).parent)
    if paths:
        return str(Path(paths[0]).parent)
    env = os.environ.get("COMFYUI_MODELS")
    return env or None


def _is_link(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[1], int) and not isinstance(value[0], (dict, list))


def resolve_checkpoint_name(prompt_graph, unique_id, fallback_name=FALLBACK_CHECKPOINT):
    """The diffusion model file the Master Extender's ``model`` input comes from.

    Walks upstream from the node's ``model`` link through LoRA loaders, patch nodes and switches until a loader with a
    ``unet_name`` (UNETLoader) or ``ckpt_name`` (checkpoint loader) is found. Falls back to ``fallback_name``.
    """
    graph = prompt_graph if isinstance(prompt_graph, dict) else {}
    start = (graph.get(str(unique_id)) or {}).get("inputs", {}).get("model")
    seen = set()

    def walk(link):
        if not _is_link(link):
            return None
        node_id = str(link[0])
        if node_id in seen:
            return None
        seen.add(node_id)
        node = graph.get(node_id)
        if not isinstance(node, dict):
            return None
        inputs = node.get("inputs") or {}
        for key in ("unet_name", "ckpt_name"):
            if isinstance(inputs.get(key), str) and inputs[key]:
                return inputs[key]
        order = []
        if "switch" in inputs and not _is_link(inputs["switch"]) and isinstance(inputs["switch"], bool):
            order = ["on_true", "on_false"] if inputs["switch"] else ["on_false", "on_true"]
        order += [k for k in ("model", "on_true", "on_false", "input", "inputs") if k not in order]
        order += [k for k in inputs if k not in order]
        for key in order:
            found = walk(inputs.get(key))
            if found:
                return found
        return None

    return walk(start) or fallback_name


def checkpoint_dit_quant(checkpoint_name):
    """tela's ``--quant dit=`` value for a checkpoint file: nvfp4 / w4a8 / int8, by file name."""
    name = str(checkpoint_name or "").lower()
    if name.endswith("-nvfp4.safetensors"):
        return "nvfp4"
    if name.endswith("-int4.safetensors"):
        return "w4a8"
    return "int8"


def lora_apply_mode(checkpoint_name):
    """``fold`` for dense (int8) checkpoints, ``branch`` for 4-bit ones (a fold would be re-quantised)."""
    return "branch" if checkpoint_dit_quant(checkpoint_name) in ("nvfp4", "w4a8") else "fold"


def _upstream_nodes(prompt_graph, unique_id, input_name):
    """Every node upstream of the Master Extender's ``input_name`` link, nearest first (switches: the active branch first)."""
    graph = prompt_graph if isinstance(prompt_graph, dict) else {}
    start = (graph.get(str(unique_id)) or {}).get("inputs", {}).get(input_name)
    seen, found = set(), []

    def walk(link):
        if not _is_link(link) or str(link[0]) in seen:
            return
        seen.add(str(link[0]))
        node = graph.get(str(link[0]))
        if not isinstance(node, dict):
            return
        found.append(node)
        inputs = node.get("inputs") or {}
        order = []
        if isinstance(inputs.get("switch"), bool):
            order = ["on_true", "on_false"] if inputs["switch"] else ["on_false", "on_true"]
        order += [k for k in ("model", "clip", "on_true", "on_false", "input", "inputs") if k not in order]
        order += [k for k in inputs if k not in order]
        for key in order:
            walk(inputs.get(key))

    walk(start)
    return found


def resolve_text_encoder_name(prompt_graph, unique_id):
    """The text encoder file behind the Master Extender's ``clip`` input (CLIPLoader / DualCLIPLoader ``clip_name``), else None.

    Loaders without a ``clip_name`` (MolmoH3EncoderLoader) give None: tela then uses its own text-encoder default.
    """
    for node in _upstream_nodes(prompt_graph, unique_id, "clip"):
        inputs = node.get("inputs") or {}
        for key in ("clip_name", "clip_name1"):
            if isinstance(inputs.get(key), str) and inputs[key]:
                return inputs[key]
    return None


def _lora_is_set(name):
    return isinstance(name, str) and name.strip() not in ("", "none", "None")


def _strength(value, default=1.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _ltx_stack(inputs):
    stack = inputs.get("stack_data")
    if isinstance(stack, str):
        try:
            stack = json.loads(stack)
        except ValueError:
            stack = []
    return [item for item in stack if isinstance(item, dict)] if isinstance(stack, list) else []


def resolve_upstream_loras(prompt_graph, unique_id, notes=None):
    """The active LoRAs stacked upstream of the Master Extender's ``model`` input, as ``[(lora_name, strength), ...]`` in application order.

    Application order = nearest the UNETLoader first, then each downstream loader toward the Master Extender, and top to bottom
    inside one LTX_lora_loader ``stack_data``. Kept: LTX_lora_loader entries that are enabled (default on), name a LoRA and have a
    non-zero strength; LoraLoader / LoraLoaderModelOnly with a LoRA and a non-zero ``strength_model``. A switch with a boolean
    ``switch`` follows only its active branch. ``notes`` (a list) collects one line per LoraLoader whose ``strength_clip`` is
    non-zero: tela applies a LoRA to the DiT only.
    """
    graph = prompt_graph if isinstance(prompt_graph, dict) else {}
    start = (graph.get(str(unique_id)) or {}).get("inputs", {}).get("model")
    seen, found = set(), []

    def walk(link):
        if not _is_link(link) or str(link[0]) in seen:
            return
        seen.add(str(link[0]))
        node = graph.get(str(link[0]))
        if not isinstance(node, dict):
            return
        inputs = node.get("inputs") or {}
        kind = node.get("class_type")
        if kind in ("LTX_lora_loader", "LoraLoader", "LoraLoaderModelOnly"):
            walk(inputs.get("model"))
            if kind == "LTX_lora_loader":
                for item in _ltx_stack(inputs):
                    if item.get("enabled", True) and _lora_is_set(item.get("lora")) and _strength(item.get("strength")) != 0.0:
                        found.append((item["lora"], _strength(item.get("strength"))))
            elif _lora_is_set(inputs.get("lora_name")) and _strength(inputs.get("strength_model")) != 0.0:
                found.append((inputs["lora_name"], _strength(inputs.get("strength_model"))))
                if kind == "LoraLoader" and notes is not None and _strength(inputs.get("strength_clip"), 0.0) != 0.0:
                    notes.append(f"LoraLoader {inputs['lora_name']}: strength_clip {_strength(inputs.get('strength_clip'), 0.0)} is ignored, "
                                 "tela applies LoRAs to the diffusion model only")
            return
        if isinstance(inputs.get("switch"), bool):
            order = ["on_true" if inputs["switch"] else "on_false"]       # a known switch: the active branch only
        else:
            order = [k for k in ("model", "on_true", "on_false", "input", "inputs") if k in inputs]
            order += [k for k in inputs if k not in order and k != "clip"]
        for key in order:
            walk(inputs.get(key))

    walk(start)
    return found


def unsupported_upstream_loras(prompt_graph, unique_id):
    """``(True, description)`` when an active upstream LoRA is not a ``.safetensors`` file (tela cannot load a .pt / .ckpt), else ``(False, "")``."""
    bad = [name for name, _ in resolve_upstream_loras(prompt_graph, unique_id) if not str(name).lower().endswith(".safetensors")]
    return (True, ", ".join(bad)) if bad else (False, "")


def has_upstream_active_loras(prompt_graph, unique_id):
    """``(True, description)`` when any active LoRA is stacked upstream of the ``model`` input, else ``(False, "")`` (see resolve_upstream_loras)."""
    loras = resolve_upstream_loras(prompt_graph, unique_id)
    if not loras:
        return False, ""
    return True, ", ".join(name for name, _ in loras)


def text_quant(models_root, text_encoder_name=None):
    """tela's ``--quant text=`` value. From the encoder file name when the workflow names one, else ``nvfp4a8`` when the
    NVFP4-AWQ Qwen3-VL encoder is installed, else ``auto``."""
    if text_encoder_name:
        low = str(text_encoder_name).lower()
        if "nvfp4" in low:
            return "nvfp4a8"
        if "int4" in low or "w4a8" in low:
            return "w4a8"
        if "int8" in low:
            return "int8"
        return "auto"
    if models_root and (Path(models_root) / "text_encoders" / NVFP4_AWQ_TEXT_ENCODER).is_file():
        return "nvfp4a8"
    return "auto"


def effective_attn(tela_attn):
    """The attention quant to run: fp4 needs Blackwell (SM120); on an older GPU it steps down to fp8."""
    attn = tela_attn if tela_attn in TELA_ATTN_MODES else DEFAULT_TELA_ATTN
    if attn == "fp4":
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 12:
                _LOG.info("tela: attention fp4 needs a Blackwell GPU (SM120); using fp8")
                return "fp8"
        except Exception:
            pass
    return attn


def h3_frame_count(duration_sec):
    """H3's 17k + 5 frame rule, identical to pdd_pure_engine.duration_to_h3_frames (15 s -> 362, 5 s -> 124, 10 s -> 243)."""
    frames = max(5, int(round(float(duration_sec) * 24.0)))
    while frames % 17 != 5:
        frames += 1
    return frames


# ---------------------------------------------------------------------------------------------------------------------
# Compatibility
# ---------------------------------------------------------------------------------------------------------------------

def _truthy_json(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return bool(value)


def _num(value, default=0.0):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def can_use_tela(accel_mode, pass2_enabled, pass2_engine, pih3_version, pass1_steps, clips, *,
                 turbo_lora="none", turbo_sampler="euler", turbo_scheduler="simple", diversity_lora="none",
                 final_decode="standard", pih3_steps=2, time_gate=None, pih3_adapter_json="",
                 audio_refine_steps=0, semantic_bridge="none", pass1_cfg=1.0, tela_bin="__find__", upstream_loras=""):
    """``(ok, reason)``: can tela render this Master Extender run?

    Phase 1 covers single-pass runs: pi-H3 1.5 DWD (2 or 4 steps), Turbo LoRA and AnyFlow 2.0 (a .safetensors LoRA).
    Presets' ``ref_codec_prune``, ``chain_memory`` and ``pih3_recipe`` (opt_v1_chain) settings are NOT blockers: tela
    chains through ``first_frame`` + references and runs the stock DWD adapter, TST and CodecOPSD are simply not applied.
    """
    binary = find_tela_bin() if tela_bin == "__find__" else tela_bin
    if not binary:
        return False, "tela binary not found (set TELA_BIN, or put tela on PATH / in %LOCALAPPDATA%\\tela\\bin)"
    if pass2_enabled:
        return False, "pass 2 is on (Steppe / refine / upscale / DMAD): tela renders single-pass clips only"
    if int(pass1_steps or 0) > 0:
        return False, f"pass1_steps={int(pass1_steps)} (early-stop two-pass runs) is not supported by tela"
    if str(final_decode or "standard") not in ("standard", "", "None"):
        return False, f"final_decode '{final_decode}' needs the video latent, which tela does not produce"
    if diversity_lora not in (None, "", "none"):
        return False, "diversity_lora is not supported by tela"
    if _truthy_json(time_gate):
        return False, "time_gate_json (per-frame time-gated LoRA) is not supported by tela"
    if _truthy_json(pih3_adapter_json):
        return False, "a wired pih3_adapter_json (adapter experiments) is not supported by tela; it runs the stock adapter"
    if int(audio_refine_steps or 0) > 0:
        return False, "audio refine is not supported by tela"
    # semantic_bridge is accepted for compatibility but never blocks: new nodes default to the BUNNY adapter, tela just does not apply it.
    if isinstance(upstream_loras, str):
        if upstream_loras:
            return False, "upstream LoRA stack is not forwarded to tela (" + upstream_loras + ")"
    else:
        # a list of (name, strength): .safetensors LoRAs are forwarded with --lora; anything else tela cannot load
        for entry in upstream_loras or ():
            name = entry[0] if isinstance(entry, (list, tuple)) else entry
            if not str(name).lower().endswith(".safetensors"):
                return False, f"upstream LoRA '{name}' is not a .safetensors file, which tela cannot load (upstream LoRA stack is not forwarded)"
    if _num(pass1_cfg, 1.0) > 1.0 + 1e-6:
        return False, "pass1_cfg above 1 (CFG runs) is not supported by tela"
    for number, clip in enumerate(clips or [], 1):
        if isinstance(clip, dict) and clip.get("loras"):
            loras = clip.get("loras")
            if isinstance(loras, str):
                try:
                    loras = json.loads(loras)
                except ValueError:
                    pass
            if loras:
                return False, f"clip {number} has per-clip LoRAs, which tela does not support"

    if accel_mode == PIH3_ACCEL_MODE:
        if pih3_version != PIH3_VERSION_15:
            return False, f"pi-H3 version '{pih3_version}' is not supported by tela (only '{PIH3_VERSION_15}')"
        if int(pih3_steps) not in PIH3_STEPS_SUPPORTED:
            return False, f"pi-H3 {pih3_steps}-step is not supported by tela (2 or 4)"
        return True, f"pi-H3 {PIH3_VERSION_15} {int(pih3_steps)}-step single pass"
    if accel_mode in (TURBO_ACCEL_MODE, ANYFLOW2_ACCEL_MODE):
        lora = str(turbo_lora or "")
        if lora in ("", "none"):
            return False, f"{accel_mode} without a turbo_lora is not supported by tela"
        if accel_mode == ANYFLOW2_ACCEL_MODE and not lora.lower().endswith(".safetensors"):
            return False, "AnyFlow 2.0 .pt checkpoints are not supported by tela (a .safetensors LoRA is)"
        if turbo_sampler not in SAMPLER_MAP:
            return False, f"sampler '{turbo_sampler}' has no tela equivalent (supported: {', '.join(SAMPLER_MAP)})"
        if turbo_scheduler not in SUPPORTED_SCHEDULERS:
            return False, f"scheduler '{turbo_scheduler}' is not supported by tela (supported: {', '.join(SUPPORTED_SCHEDULERS)})"
        return True, f"{accel_mode} single pass"
    return False, f"accel_mode '{accel_mode}' is not supported by tela"


def use_tela(render_backend, ok, reason):
    """Resolve the ``render_backend`` choice: True = tela, False = ComfyUI. An explicit ``tela`` that cannot run raises."""
    backend = render_backend if render_backend in RENDER_BACKENDS else BACKEND_AUTO
    if backend == BACKEND_COMFYUI:
        return False
    if ok:
        return True
    if backend == BACKEND_TELA:
        raise ValueError(f"render_backend 'tela' cannot render this run: {reason}")
    return False


_ENV_OFF = ("0", "off", "false", "no")
_ENV_ON = ("1", "on", "true", "yes")


def f1_audio_enabled(accel_mode, pih3_steps, env=None):
    """Whether tela gets ``--pih3-f1-audio on``: the step-gated F1 audio fix of the pi-H3 1.5 DWD 4-step run.

    On by default for pi-H3 at 4 steps; ``TELA_F1_AUDIO=off`` disables it and ``TELA_F1_AUDIO=on`` forces it for any pi-H3 step
    count. Turbo LoRA and AnyFlow 2.0 never use it.
    """
    env = os.environ if env is None else env
    if accel_mode != PIH3_ACCEL_MODE:
        return False
    flag = str(env.get("TELA_F1_AUDIO", "")).strip().lower()
    if flag in _ENV_OFF:
        return False
    if flag in _ENV_ON:
        return True
    try:
        return int(pih3_steps) == 4
    except (TypeError, ValueError):
        return False


def effective_spectral_trace(tela_spectral_trace, accel_mode, *, pih3_steps=4, pdd_nfe=4):
    """The Spectral Tracing mode a run really uses: unknown / empty -> off, and off under 3 steps (no room for coarse + full steps)."""
    mode = tela_spectral_trace if tela_spectral_trace in TELA_SPECTRAL_MODES else TELA_SPECTRAL_OFF
    try:
        steps = int(pih3_steps) if accel_mode == PIH3_ACCEL_MODE else int(float(pdd_nfe))
    except (TypeError, ValueError):
        return TELA_SPECTRAL_OFF
    return TELA_SPECTRAL_OFF if steps < 3 else mode


def spectral_flags(tela_spectral_trace, accel_mode, *, pih3_steps=4, pdd_nfe=4):
    """tela's ``--spectral-*`` flags. ``off`` is passed explicitly so a persistent ``tela serve`` never keeps a previous run's setting."""
    mode = effective_spectral_trace(tela_spectral_trace, accel_mode, pih3_steps=pih3_steps, pdd_nfe=pdd_nfe)
    if mode == TELA_SPECTRAL_OFF:
        return ["--spectral-trace", "off"]
    if mode == TELA_SPECTRAL_ONLINE:
        # the calibration file is auto-discovered in tela's model roots (--spectral-calib is denied over HTTP)
        return ["--spectral-trace", "on", "--spectral-delta", "0.01"]
    steps = int(pih3_steps) if accel_mode == PIH3_ACCEL_MODE else int(float(pdd_nfe))
    if mode == TELA_SPECTRAL_BALANCED:
        if steps == 3:
            schedule = "0.65@0,1.0@1"
        elif steps == 4:
            schedule = "0.65@0,1.0@2"
        else:
            schedule = f"0.65@0,0.82@{steps // 3},1.0@{steps // 2}"
    else:
        if steps == 3:
            schedule = "0.65@0,1.0@2"
        elif steps == 4:
            schedule = "0.65@0,1.0@3"
        else:
            schedule = f"0.65@0,1.0@{max(1, (steps * 3) // 4)}"
    return ["--spectral-trace", "fixed", "--spectral-schedule", schedule]


def backend_signature(used_tela, tela_attn, f1_audio=False, upstream_loras=(), spectral_trace=TELA_SPECTRAL_OFF):
    """What a clip fingerprint records about the backend: None for ComfyUI (so old caches keep their fingerprints).

    ``f1_audio`` appends ``"f1"``: clips rendered with the F1 audio fix get a different chain from those without it.
    """
    if not used_tela:
        return None
    signature = ["tela", tela_attn if tela_attn in TELA_ATTN_MODES else DEFAULT_TELA_ATTN]
    if f1_audio:
        signature.append("f1")
    if upstream_loras:
        # only when LoRAs are forwarded, so every no-LoRA cache keeps its fingerprint
        signature.append("loras:" + ",".join(f"{name}:{_fmt_float(strength)}" for name, strength in upstream_loras))
    if spectral_trace and spectral_trace != TELA_SPECTRAL_OFF:
        # only when enabled, so every spectral-off cache keeps its fingerprint
        signature.append(f"spectral:{spectral_trace}")
    return signature


# ---------------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------------

def _fmt_float(value):
    return repr(round(float(value), 4))


def mode_flags(accel_mode, *, pih3_steps=2, turbo_lora="none", turbo_lora_strength=1.0, turbo_sampler="euler", pdd_nfe=4,
               checkpoint_name=FALLBACK_CHECKPOINT, resolve_lora=None, f1_audio=False):
    """The sampling flags of one supported mode: adapter / LoRA, sampler, steps, shift, CFG.

    ``f1_audio`` (pi-H3 only) appends ``--pih3-f1-audio on``; the caller decides with ``f1_audio_enabled``.
    """
    if accel_mode == PIH3_ACCEL_MODE:
        steps = int(pih3_steps)
        flags = ["--dwd-adapter", PIH3_ADAPTER_FILE.format(steps=steps), "--sampler", "piflow", "--steps", str(steps),
                 "--shift", "12/3", "--cfg", "1.0", "--lora", "none"]
        if f1_audio:
            flags += ["--pih3-f1-audio", "on"]
        return flags
    lora = resolve_lora(turbo_lora) if resolve_lora else str(turbo_lora)
    return ["--lora", f"{lora}:{_fmt_float(turbo_lora_strength)}:{lora_apply_mode(checkpoint_name)}",
            "--sampler", SAMPLER_MAP[turbo_sampler], "--steps", str(int(float(pdd_nfe))), "--cfg", "1.0"]


def upstream_lora_flags(upstream_loras, *, checkpoint_name=FALLBACK_CHECKPOINT, resolve_lora=None):
    """``--lora path:strength:mode`` for each upstream ``(name, strength)``, in order.

    Append right after ``mode_flags``: pi-H3's ``--lora none`` clears first, a Turbo / AnyFlow LoRA stays and the upstream ones stack after it.
    """
    mode = lora_apply_mode(checkpoint_name)
    flags = []
    for name, strength in upstream_loras or ():
        path = resolve_lora(name) if resolve_lora else str(name)
        flags += ["--lora", f"{path}:{_fmt_float(strength)}:{mode}"]
    return flags


def quant_flags(checkpoint_name, models_root, tela_attn, text_encoder=None):
    return ["--quant", f"dit={checkpoint_dit_quant(checkpoint_name)}",
            "--quant", f"text={text_quant(models_root, text_encoder)}",
            "--quant", f"attn={effective_attn(tela_attn)}"]


def spark_flags(sla_enabled, sparse_method, sla_sparsity):
    """Spark-Attn sparse attention: keep 1 - sparsity of the blocks (at least 1 %)."""
    if sla_enabled and sparse_method == "spark-attn":
        keep = max(0.01, min(1.0, 1.0 - _num(sla_sparsity, 0.9)))
        return ["--spark", "on", "--spark-topk", _fmt_float(keep), "--spark-warmup", "0"]
    return ["--spark", "off"]


def build_storyboard(shots, *, first_frame=None, pictures=None):
    """The ``--shots`` JSON for several pending clips rendered in one warm tela process.

    ``shots``: one dict per clip: ``prompt``, ``frames``, ``seed`` and optionally ``refs`` (that clip's own picture paths).
    ``first_frame``: PNG of the last frame of the cached clip before the first shot (resume), else the first shot has none.
    Every later shot continues from the one before it (``"first_frame": "prev"``). A shot gets its own ``ref`` list only
    when its pictures differ from the global ``pictures`` passed on the command line.
    """
    out = []
    for position, shot in enumerate(shots):
        entry = {"prompt": shot["prompt"], "frames": int(shot["frames"]), "seed": int(shot["seed"])}
        if position == 0:
            if first_frame:
                entry["first_frame"] = str(first_frame)
        else:
            entry["first_frame"] = "prev"
        refs = shot.get("refs")
        if refs is not None and list(map(str, refs)) != list(map(str, pictures or [])):
            entry["ref"] = [str(p) for p in refs]
        out.append(entry)
    return {"shots": out}


def build_render_cmd(tela_bin, *, checkpoint_name, width, height, out_path, flags, pictures=(), media_refs=(),
                     prompt_file=None, shots_file=None, seed=0, frames=None, first_frame=None, text_encoder=None):
    """``tela render`` for one clip (``prompt_file`` + ``frames`` + ``seed``) or a storyboard (``shots_file``)."""
    cmd = [str(tela_bin), "render", "--checkpoint", str(checkpoint_name), "--width", str(int(width)), "--height", str(int(height)),
           "--audio", "generate", "--preview", "off", "--crf", str(CLIP_VIDEO_CRF), "--pix-fmt", "yuv420p"]
    if text_encoder:
        cmd += ["--text-encoder", str(text_encoder)]
    cmd += list(flags)
    for ref in list(pictures) + list(media_refs):
        cmd += ["--ref", str(ref)]
    if shots_file:
        cmd += ["--shots", f"@{shots_file}"]
    else:
        cmd += ["--prompt", f"@{prompt_file}", "--frames", str(int(frames)), "--seed", str(int(seed))]
        if first_frame:
            cmd += ["--first-frame", str(first_frame)]
    cmd += ["-o", str(out_path)]
    return cmd


# ---------------------------------------------------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------------------------------------------------

def _input_dir():
    import folder_paths
    return Path(folder_paths.get_input_directory()).resolve()


def _input_file(name, label):
    import folder_paths
    root = _input_dir()
    path = Path(folder_paths.get_annotated_filepath(name)).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"{label}: file is missing or outside the input folder. Attach it again.")
    return str(path)


def save_frame_png(frame, path):
    """Write one IMAGE frame ([H, W, 3] or [1, H, W, 3] float 0..1 torch tensor) as an 8-bit PNG."""
    import numpy as np
    from PIL import Image
    arr = frame.detach().cpu().numpy() if hasattr(frame, "detach") else np.asarray(frame)
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(str(path))
    return str(path)


def resolve_picture_paths(refs_json, tensors, work_dir):
    """``{ref_image_k: absolute path}`` for every picture of the job.

    Pictures named in ``refs_json["images"]`` use their file in ComfyUI's input folder; a picture that only exists as a
    tensor (a ref_image_N socket) is written to a PNG in ``work_dir``.
    """
    config = json.loads(refs_json) if isinstance(refs_json, str) else (refs_json or {})
    images = config.get("images", []) if isinstance(config, dict) else []
    paths = {}
    for index, name in enumerate(images):
        if isinstance(name, str) and name:
            paths[f"ref_image_{index}"] = _input_file(name, f"Picture {index + 1}")
    for key, tensor in (tensors or {}).items():
        if key not in paths and tensor is not None:
            paths[key] = save_frame_png(tensor[0] if getattr(tensor, "ndim", 0) == 4 else tensor, Path(work_dir) / f"{key}.png")
    return dict(sorted(paths.items(), key=lambda item: int(item[0].rsplit("_", 1)[1])))


def picture_list(paths, clip=None):
    """The ordered picture paths of one clip: its own ``refs`` (1-based picture numbers) or every job picture."""
    wanted = clip.get("refs") if isinstance(clip, dict) else None
    if wanted is None:
        return list(paths.values())
    return [paths[f"ref_image_{int(n) - 1}"] for n in wanted]


def _write_video_ref(ffmpeg, frames, audio, path):
    """Frames [T, H, W, 3] float 0..1 (+ optional AUDIO dict) -> an mp4 at 24 fps."""
    import numpy as np
    t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    raw = np.clip(frames.detach().cpu().numpy() * 255.0 + 0.5, 0, 255).astype(np.uint8)
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "pipe:0"]
    audio_raw = None
    if audio is not None:
        wave = audio["waveform"].detach().cpu().float()
        wave = wave[0] if wave.ndim == 3 else wave
        audio_raw = wave.t().contiguous().numpy().astype("<f4").tobytes()
    with_audio = audio_raw is not None
    tmp_audio = None
    if with_audio:
        tmp_audio = Path(str(path) + ".f32le")
        tmp_audio.write_bytes(audio_raw)
        cmd += ["-f", "f32le", "-ar", str(int(audio["sample_rate"])), "-ac", str(int(wave.shape[0])), "-i", str(tmp_audio)]
    cmd += ["-map", "0:v:0"] + (["-map", "1:a:0", "-c:a", "aac"] if with_audio else ["-an"])
    cmd += ["-c:v", "libx264", "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p", "-shortest", str(path)]
    try:
        proc = subprocess.run(cmd, input=raw.tobytes(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        if tmp_audio is not None:
            tmp_audio.unlink(missing_ok=True)
    if proc.returncode != 0 or t <= 0:
        raise RuntimeError("could not write a video reference for tela: " + proc.stderr.decode("utf-8", "replace")[-400:])
    return str(path)


def _write_audio_ref(ffmpeg, audio, path):
    wave = audio["waveform"].detach().cpu().float()
    wave = wave[0] if wave.ndim == 3 else wave
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(int(audio["sample_rate"])), "-ac", str(int(wave.shape[0])),
           "-i", "pipe:0", str(path)]
    proc = subprocess.run(cmd, input=wave.t().contiguous().numpy().astype("<f4").tobytes(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError("could not write an audio reference for tela: " + proc.stderr.decode("utf-8", "replace")[-400:])
    return str(path)


def resolve_media_refs(refs_json, ref_videos, ref_video_audios, ref_audios, work_dir, ffmpeg):
    """Video then audio reference files, in <Video k> / <Audio j> order.

    ``refs_json`` may name ``videos`` / ``audios`` files in ComfyUI's input folder; the ref_video_N / ref_audio_N sockets
    (tensors) are written to ``work_dir``.
    """
    config = json.loads(refs_json) if isinstance(refs_json, str) else (refs_json or {})
    config = config if isinstance(config, dict) else {}
    videos, audios = [], []
    for index, name in enumerate(config.get("videos", []) or []):
        if isinstance(name, str) and name:
            videos.append(_input_file(name, f"Video {index + 1}"))
    for index, name in enumerate(config.get("audios", []) or []):
        if isinstance(name, str) and name:
            audios.append(_input_file(name, f"Audio {index + 1}"))
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    for key in sorted(ref_videos or {}, key=lambda k: int(k.rsplit("_", 1)[1])):
        audio = (ref_video_audios or {}).get(key.replace("ref_video_", "ref_video_audio_"))
        videos.append(_write_video_ref(ffmpeg, ref_videos[key], audio, work / f"{key}.mp4"))
    for key in sorted(ref_audios or {}, key=lambda k: int(k.rsplit("_", 1)[1])):
        audios.append(_write_audio_ref(ffmpeg, ref_audios[key], work / f"{key}.wav"))
    return videos + audios


# ---------------------------------------------------------------------------------------------------------------------
# Media probing and splitting (ffmpeg only; no ffprobe needed)
# ---------------------------------------------------------------------------------------------------------------------

def probe_media(ffmpeg, path):
    """Exact stream facts of a media file by decoding it once: frames, fps, size, audio sample rate / channels."""
    proc = subprocess.run([str(ffmpeg), "-hide_banner", "-nostdin", "-i", str(path), "-map", "0:v:0", "-an", "-f", "null", "-"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    text = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        raise RuntimeError(f"cannot read video {Path(path).name}: {text[-300:]}")
    frames = re.findall(r"frame=\s*(\d+)", text)
    size = re.search(r"Stream #0:\d+.*?Video:.*?[ ,](\d{2,5})x(\d{2,5})", text)
    fps = re.search(r"([\d.]+) fps", text)
    audio = re.search(r"Stream #0:\d+.*?Audio:.*?, (\d+) Hz, ([\w.]+)", text)
    channels = 0
    if audio:
        layout = audio.group(2)
        channels = {"mono": 1, "stereo": 2}.get(layout, 0)
        if not channels:
            found = re.match(r"(\d+)(?:\.(\d+))?", layout)
            channels = int(found.group(1)) + int(found.group(2) or 0) if found else 2
    return {
        "frames": int(frames[-1]) if frames else 0,
        "fps": float(fps.group(1)) if fps else float(FPS),
        "width": int(size.group(1)) if size else 0,
        "height": int(size.group(2)) if size else 0,
        "sample_rate": int(audio.group(1)) if audio else 0,
        "channels": channels,
        "has_audio": audio is not None,
    }


def extract_last_frame_png(ffmpeg, mp4_path, png_path, frames):
    """The last decoded frame of a clip as a PNG (``frames`` = its exact frame count)."""
    Path(png_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ffmpeg), "-y", "-hide_banner", "-loglevel", "error", "-i", str(mp4_path), "-map", "0:v:0", "-vf", f"select=eq(n\\,{int(frames) - 1})",
           "-frames:v", "1", "-fps_mode", "passthrough", str(png_path)]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not Path(png_path).is_file():
        # Older ffmpeg builds have no -fps_mode.
        cmd[cmd.index("-fps_mode")] = "-vsync"
        cmd[cmd.index("passthrough")] = "0"
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if proc.returncode != 0 or not Path(png_path).is_file():
            raise RuntimeError("could not extract the last frame: " + proc.stderr.decode("utf-8", "replace")[-300:])
    return str(png_path)


def split_batch_mp4(ffmpeg, batch_mp4, frame_counts, out_dir, fps=FPS):
    """Cut one multi-shot render into one MP4 per clip, frame- and sample-exact, with matching audio slices.

    Boundaries are cumulative frame counts; each slice is re-encoded once (libx264, CRF 16, yuv420p) so the cut never
    depends on keyframes, and its audio is trimmed at the matching sample (cumulative rounding, so there is no drift).
    Raises when tela produced fewer frames than the storyboard asked for. Returns the per-clip paths.
    """
    info = probe_media(ffmpeg, batch_mp4)
    wanted = sum(int(n) for n in frame_counts)
    if info["frames"] < wanted:
        raise RuntimeError(f"tela returned {info['frames']} frames for a storyboard of {wanted}")
    if info["frames"] > wanted:
        _LOG.warning("tela returned %d frames for a storyboard of %d; the extra %d are dropped", info["frames"], wanted, info["frames"] - wanted)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = info["sample_rate"]
    paths, start = [], 0
    for index, count in enumerate(frame_counts):
        count = int(count)
        end = start + count
        target = out_dir / f"clip_{index:03d}.mp4"
        vfilter = f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS"
        cmd = [str(ffmpeg), "-y", "-hide_banner", "-loglevel", "error", "-i", str(batch_mp4), "-map", "0:v:0", "-vf", vfilter]
        cmd += ["-c:v", "libx264", "-crf", str(CLIP_VIDEO_CRF), "-preset", CLIP_VIDEO_PRESET, "-pix_fmt", "yuv420p"]
        if info["has_audio"] and sr > 0:
            s0 = int(round(start / float(fps) * sr))
            s1 = int(round(end / float(fps) * sr))
            cmd += ["-map", "0:a:0", "-af", f"atrim=start_sample={s0}:end_sample={s1},asetpts=PTS-STARTPTS", "-c:a", "alac"]
        else:
            cmd += ["-an"]
        cmd += ["-movflags", "+faststart", str(target)]
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RuntimeError(f"could not cut clip {index + 1} out of the tela batch: " + proc.stderr.decode("utf-8", "replace")[-300:])
        got = probe_media(ffmpeg, target)["frames"]
        if got != count:
            raise RuntimeError(f"clip {index + 1} cut to {got} frames, expected {count}")
        paths.append(str(target))
        start = end
    return paths


# ---------------------------------------------------------------------------------------------------------------------
# Running tela
# ---------------------------------------------------------------------------------------------------------------------

_STEP_RE = re.compile(r"\bstep\s+(\d+)\s*/\s*(\d+)", re.I)
_SHOT_RE = re.compile(r"\bshot\s+(?:i=)?(\d+)\s*/\s*(\d+)", re.I)


def parse_progress(line, shot=(1, 1)):
    """``(stage, message, pct)`` for a tela progress line, else None. ``shot`` = (current, total) already seen."""
    text = line.strip()
    low = text.lower()
    current, total = shot
    match = _SHOT_RE.search(text)
    if match:
        current, total = int(match.group(1)), int(match.group(2))
        return "shot", f"shot {current}/{total}", max(0.0, min(0.95, (current - 1) / max(1, total)))
    match = _STEP_RE.search(text)
    if match:
        k, n = int(match.group(1)), max(1, int(match.group(2)))
        frac = (current - 1 + 0.1 + 0.8 * min(1.0, k / n)) / max(1, total)
        return "sample", f"step {k}/{n}" + (f" (shot {current}/{total})" if total > 1 else ""), max(0.0, min(0.95, frac))
    if low.startswith("encode") or " encode" in low[:20]:
        return "encode", "encoding", max(0.0, (current - 1) / max(1, total))
    if low.startswith("decode") or " decode" in low[:20]:
        return "decode", "decoding", min(0.95, (current - 0.1) / max(1, total))
    return None


_PREPARE_DEPTH = 0


def prepare_gpu():
    """Give tela the whole card: unload ComfyUI's models and empty the allocator caches."""
    global _PREPARE_DEPTH
    _PREPARE_DEPTH += 1
    try:
        try:
            import comfy.model_management as mm
            mm.unload_all_models()
            mm.soft_empty_cache()
        except Exception as exc:
            _LOG.warning("tela: could not unload ComfyUI models (%s)", exc)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    finally:
        _PREPARE_DEPTH -= 1


def comfy_interrupted():
    try:
        import comfy.model_management as mm
        return bool(mm.processing_interrupted())
    except Exception:
        return False


def _interrupt_exception():
    try:
        import comfy.model_management as mm
        return mm.InterruptProcessingException()
    except Exception:
        return RuntimeError("interrupted")


def tela_env(models_root, base=None):
    env = dict(base if base is not None else os.environ)
    if models_root:
        env["COMFYUI_MODELS"] = str(models_root)
    env["TELA_OVERWRITE"] = "1"
    env.setdefault("TELA_X264_PRESET", CLIP_VIDEO_PRESET)
    return env


def run_tela(cmd, env, *, progress_hook=None, interrupted=None, shots=1, popen=subprocess.Popen):
    """Run one tela process to completion, forwarding progress and honouring Cancel. Returns the perf summary lines.

    stdout and stderr are merged and read line by line; ``progress_hook(stage, message, pct)`` gets encode / step k/N /
    decode / shot i/M. ``interrupted()`` is polled every 100 ms: when true the child is terminated (killed after 5 s) and
    ComfyUI's InterruptProcessingException is raised.
    """
    interrupted = interrupted or comfy_interrupted
    proc = popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                 encoding="utf-8", errors="replace", bufsize=1)
    lines = queue.Queue()

    def reader():
        try:
            for line in proc.stdout:
                lines.put(line)
        finally:
            lines.put(None)

    thread = threading.Thread(target=reader, daemon=True, name="tela-output")
    thread.start()
    tail, perf = [], []
    shot = (1, int(shots))
    finished = False
    try:
        while not finished:
            if interrupted():
                _terminate(proc)
                raise _interrupt_exception()
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                finished = True
                break
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            tail.append(line[:_TAIL_LINE_CHARS])
            del tail[:-_TAIL_LINES]
            if "[tela:perf]" in line:
                perf.append(line.strip()[:400])
                _LOG.info("%s", line.strip()[:400])
                continue
            parsed = parse_progress(line, shot)
            if parsed:
                if parsed[0] == "shot":
                    shot = (int(re.search(r"(\d+)/", parsed[1]).group(1)), shot[1])
                if progress_hook:
                    progress_hook(*parsed)
        code = proc.wait()
    except BaseException:
        if proc.poll() is None:
            _terminate(proc)
        raise
    finally:
        thread.join(timeout=2.0)
        try:
            proc.stdout.close()
        except Exception:
            pass
    if code != 0:
        raise RuntimeError(f"tela exited with code {code}. Last output:\n" + "\n".join(tail))
    return perf


def _terminate(proc):
    try:
        proc.terminate()
        deadline = time.time() + 5.0
        while proc.poll() is None and time.time() < deadline:
            time.sleep(0.05)
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
    except Exception:
        pass


def render_pending(tela_bin, ffmpeg, **kwargs):
    """``render_pending_rich`` reduced to one finished MP4 path per clip."""
    return [item["mp4"] for item in render_pending_rich(tela_bin, ffmpeg, **kwargs)]


def render_pending_rich(tela_bin, ffmpeg, *, jobs, settings, work_dir, models_root, first_frame_png=None, progress_hook=None,
                        interrupted=None, popen=subprocess.Popen, prepare=prepare_gpu, serve=None):
    """Render pending clips with tela and return one result dict per clip.

    ``jobs``: ordered list of ``{"prompt", "duration", "seed", "refs"}`` (``refs`` = that clip's picture paths).
    ``settings``: ``{"checkpoint", "width", "height", "flags", "pictures", "media_refs"}`` (flags from mode_flags / quant_flags / spark_flags).
    Result: ``{"mp4", "last_frame_png", "audio_pcm_f32", "media_info"}``; the last three are None for a CLI render (only
    ``tela serve`` writes the lossless sidecars).
    ``serve``: a ``TelaServeManager``: the clips are rendered by the persistent server (one request per clip, each continuing
    from the lossless last frame of the one before). When the server cannot start or dies twice, the rest renders with the CLI.
    CLI: one job runs ``tela render -o clip.mp4``; several run ONE warm process with ``--shots @storyboard.json`` and the batch
    file is cut into exact per-clip files with ``split_batch_mp4``.
    """
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    frames = [h3_frame_count(job["duration"]) for job in jobs]
    interrupted = interrupted or comfy_interrupted
    _LOG.info("tela: %d clip(s), %dx%d, frames %s, checkpoint %s, flags %s", len(jobs), settings["width"], settings["height"], frames,
              settings["checkpoint"], _loggable_flags(settings["flags"]))
    done = []
    if serve is not None:
        try:
            done = serve.render_jobs(tela_bin, jobs=jobs, frames=frames, settings=settings, work=work, models_root=models_root,
                                     first_frame_png=first_frame_png, progress_hook=progress_hook, interrupted=interrupted, prepare=prepare)
            return done
        except ServeUnavailable as exc:
            done = list(exc.done)
            _LOG.warning("tela serve unavailable (%s); rendering %s with the tela CLI instead", str(exc).splitlines()[0][:300],
                         "the remaining clip(s)" if done else "the clip(s)")
    if done:
        first_frame_png = done[-1].get("last_frame_png")
        work = work / "cli"
        work.mkdir(parents=True, exist_ok=True)
    pending_jobs, pending_frames = jobs[len(done):], frames[len(done):]
    return done + _render_cli(tela_bin, ffmpeg, pending_jobs, pending_frames, settings, work, models_root, first_frame_png,
                              progress_hook, interrupted, popen, prepare)


def _render_cli(tela_bin, ffmpeg, jobs, frames, settings, work, models_root, first_frame_png, progress_hook, interrupted, popen, prepare):
    prepare()
    env = tela_env(models_root)
    common = dict(checkpoint_name=settings["checkpoint"], width=settings["width"], height=settings["height"], flags=settings["flags"],
                  pictures=settings["pictures"], media_refs=settings.get("media_refs", ()), text_encoder=settings.get("text_encoder"))
    if len(jobs) == 1:
        job = jobs[0]
        prompt_file = work / "prompt_0.txt"
        prompt_file.write_text(job["prompt"], encoding="utf-8")
        out = work / "clip_000.mp4"
        pictures = job["refs"] if job.get("refs") is not None else settings["pictures"]
        cmd = build_render_cmd(tela_bin, **{**common, "pictures": pictures}, out_path=out, prompt_file=prompt_file, seed=job["seed"],
                               frames=frames[0], first_frame=first_frame_png)
        run_tela(cmd, env, progress_hook=progress_hook, interrupted=interrupted, shots=1, popen=popen)
        return [_cli_result(out)]
    storyboard = build_storyboard(
        [{"prompt": j["prompt"], "frames": f, "seed": j["seed"], "refs": j.get("refs")} for j, f in zip(jobs, frames)],
        first_frame=first_frame_png, pictures=settings["pictures"])
    shots_file = work / "storyboard.json"
    shots_file.write_text(json.dumps(storyboard, ensure_ascii=False, indent=2), encoding="utf-8")
    batch = work / "batch.mp4"
    cmd = build_render_cmd(tela_bin, **common, out_path=batch, shots_file=shots_file)
    run_tela(cmd, env, progress_hook=progress_hook, interrupted=interrupted, shots=len(jobs), popen=popen)
    return [_cli_result(p) for p in split_batch_mp4(ffmpeg, batch, frames, work / "clips")]


def _cli_result(path):
    return {"mp4": str(path), "last_frame_png": None, "audio_pcm_f32": None, "media_info": None}


# ---------------------------------------------------------------------------------------------------------------------
# Persistent `tela serve`
# ---------------------------------------------------------------------------------------------------------------------

DEFAULT_SERVE_PORT = 8788
DEFAULT_SERVE_IDLE_FREE_S = 600.0
SERVE_STARTUP_TIMEOUT_S = 180.0
_SERVE_DROPPED_OPTIONS = ("cfg",)       # sent as a top-level field of the render request


class ServeUnavailable(RuntimeError):
    """tela serve cannot start, lacks the patched endpoints, or died twice; ``done`` = the clips it finished before."""

    def __init__(self, message, done=()):
        super().__init__(message)
        self.done = list(done)


class _ServeConnectionError(RuntimeError):
    pass


def serve_enabled(env=None):
    env = os.environ if env is None else env
    return str(env.get("TELA_SERVE", "1")).strip().lower() not in _ENV_OFF


def serve_idle_free_s(env=None):
    env = os.environ if env is None else env
    try:
        return max(0.0, float(env.get("TELA_SERVE_IDLE_FREE_S", DEFAULT_SERVE_IDLE_FREE_S)))
    except (TypeError, ValueError):
        return DEFAULT_SERVE_IDLE_FREE_S


def pick_port(preferred=DEFAULT_SERVE_PORT):
    """``preferred`` when it can be bound on loopback, else an open ephemeral loopback port."""
    for port in ([int(preferred)] if preferred else []) + [0]:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", port))
            return sock.getsockname()[1]
        except OSError:
            continue
        finally:
            sock.close()
    raise OSError("no free loopback port for tela serve")


def flags_to_serve_options(flags, checkpoint_name=None, text_encoder=None, first_frame=None):
    """CLI-style ``--key value`` flags as the ``key=value`` strings of a render request's ``options``.

    Repeated flags stay repeated (``--quant dit=int8 --quant text=auto`` -> ``quant=dit=int8``, ``quant=text=auto``); a flag with no
    value becomes the bare key. ``cfg`` is dropped (it is a top-level field). Checkpoint, text encoder and first frame come first.
    """
    options = []
    if checkpoint_name:
        options.append(f"checkpoint={checkpoint_name}")
    if text_encoder:
        options.append(f"text-encoder={text_encoder}")
    if first_frame:
        options.append(f"first-frame={first_frame}")
    items = [str(f) for f in flags]
    i = 0
    while i < len(items):
        token = items[i]
        if not token.startswith("--"):
            i += 1
            continue
        key = token[2:]
        if i + 1 < len(items) and not items[i + 1].startswith("--"):
            value, i = items[i + 1], i + 2
            if key not in _SERVE_DROPPED_OPTIONS:
                options.append(f"{key}={value}")
        else:
            i += 1
            if key not in _SERVE_DROPPED_OPTIONS:
                options.append(key)
    return options


# Per-request options: sent on every POST /render (flags_to_serve_options), never at `tela serve` startup, where they would be baked into
# serve's base options and stop a later request from switching Spectral Tracing to off / online.
_SERVE_STARTUP_DROPPED_FLAGS = ("--spectral-trace", "--spectral-schedule", "--spectral-delta", "--spectral-min-scale", "--spectral-calib")


def _strip_flags(flags, dropped):
    """``flags`` without the ``dropped`` ``--key`` flags and the value that follows each (if any)."""
    items = [str(f) for f in flags]
    kept, i = [], 0
    while i < len(items):
        if items[i] in dropped:
            i += 1
            if i < len(items) and not items[i].startswith("--"):
                i += 1
            continue
        kept.append(items[i])
        i += 1
    return kept


def build_serve_cmd(tela_bin, port, checkpoint_name, flags, text_encoder=None):
    """``tela serve`` warm for the first render: checkpoint, text encoder, sampling / quant / spark flags, audio on, no preview."""
    cmd = [str(tela_bin), "serve", "--listen", f"127.0.0.1:{int(port)}", "--allow-legacy-render", "--allow-local-paths",
           "--checkpoint", str(checkpoint_name)]
    if text_encoder:
        cmd += ["--text-encoder", str(text_encoder)]
    return cmd + _strip_flags(flags, _SERVE_STARTUP_DROPPED_FLAGS) + ["--audio", "generate", "--preview", "off"]


class TelaServeClient:
    """Minimal JSON-over-HTTP client for one ``tela serve`` (loopback; system proxies are bypassed)."""

    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, method, path, payload=None, timeout=5.0):
        """``(status, dict)``; connection problems raise OSError."""
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers)
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                status, body = resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            status, body = exc.code, exc.read()
        try:
            parsed = json.loads(body or b"{}")
        except ValueError:
            parsed = {}
        return status, parsed if isinstance(parsed, dict) else {}

    def get(self, path, timeout=5.0):
        return self.request("GET", path, None, timeout)

    def post(self, path, payload=None, timeout=5.0):
        return self.request("POST", path, {} if payload is None else payload, timeout)


class TelaServeManager:
    """Owns one persistent ``tela serve`` (a child process, or an external ``TELA_SERVE_URL``) and renders through it."""

    def __init__(self, *, popen=subprocess.Popen, env=None, startup_timeout=SERVE_STARTUP_TIMEOUT_S, poll_interval=0.2,
                 status_interval=0.15, idle_free_s=None):
        self._popen = popen
        self._env = env
        self.startup_timeout = float(startup_timeout)
        self.poll_interval = float(poll_interval)
        self.status_interval = float(status_interval)
        self._idle_free_s = idle_free_s
        self._lock = threading.RLock()
        self._proc = None
        self._client = None
        self._external = False
        self._unsupported = False
        self._rendering = False
        self.vram_resident = False
        self._idle_timer = None
        self._atexit = False
        self.output_tail = collections.deque(maxlen=_TAIL_LINES * 2)

    # -- lifecycle -----------------------------------------------------------------------------------------------

    def _environ(self):
        return os.environ if self._env is None else self._env

    def alive(self):
        if self._client is None:
            return False
        if self._external:
            try:
                return self._client.get("/readyz", timeout=2.0)[0] == 200
            except OSError:
                return False
        return self._proc is not None and self._proc.poll() is None

    def _drain(self, proc):
        def reader():
            try:
                for line in proc.stdout:
                    line = line.rstrip("\r\n")
                    if not line.strip():
                        continue
                    self.output_tail.append(line[:_TAIL_LINE_CHARS])
                    if "[tela:perf]" in line or "f1_audio" in line:
                        _LOG.info("%s", line.strip()[:400])
            except (OSError, ValueError):
                pass

        threading.Thread(target=reader, daemon=True, name="tela-serve-output").start()

    def _wait_ready(self, client, proc, progress_hook, interrupted):
        deadline = time.time() + self.startup_timeout
        while True:
            if interrupted():
                raise _interrupt_exception()
            if proc is not None and proc.poll() is not None:
                raise ServeUnavailable(f"tela serve exited with code {proc.returncode} while starting. Last output:\n" + "\n".join(self.output_tail))
            try:
                status, body = client.get("/readyz", timeout=2.0)
                if status == 200 and body.get("ready"):
                    return
            except OSError:
                pass
            if time.time() > deadline:
                raise ServeUnavailable(f"tela serve was not ready after {self.startup_timeout:.0f} s")
            time.sleep(self.poll_interval)

    def _verify_patched(self, client):
        try:
            status = client.get("/status", timeout=3.0)[0]
        except OSError as exc:
            raise ServeUnavailable(f"tela serve /status unreachable ({exc})")
        if status != 200:
            self._unsupported = True
            raise ServeUnavailable(f"this tela build has no /status endpoint (HTTP {status}); the patched tela is needed for serve mode")

    def ensure(self, tela_bin, *, checkpoint, flags, text_encoder, models_root, progress_hook=None, interrupted=None):
        """The client of a live server, starting one when needed. Raises ServeUnavailable when there is none."""
        interrupted = interrupted or comfy_interrupted
        with self._lock:
            if self._unsupported:
                raise ServeUnavailable("tela serve unsupported by this tela build")
            if self.alive():
                return self._client
            self._kill()
            external = str(self._environ().get("TELA_SERVE_URL", "")).strip()
            if external:
                client = TelaServeClient(external)
                self._external = True
                if progress_hook:
                    progress_hook("load", "connecting to tela server...", 0.05)
                self._wait_ready(client, None, progress_hook, interrupted)
                self._verify_patched(client)
                self._client = client
                self.vram_resident = True
                install_free_memory_hook()
                return client
            try:
                port = pick_port(int(self._environ().get("TELA_SERVE_PORT", DEFAULT_SERVE_PORT)))
            except (OSError, ValueError) as exc:
                raise ServeUnavailable(f"no port for tela serve ({exc})")
            cmd = build_serve_cmd(tela_bin, port, checkpoint, flags, text_encoder)
            if progress_hook:
                progress_hook("load", "starting tela server...", 0.05)
            _LOG.info("tela serve: starting on 127.0.0.1:%d, checkpoint %s, flags %s", port, checkpoint, _loggable_flags(flags))
            try:
                proc = self._popen(cmd, env=tela_env(models_root, base=self._environ()), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1)
            except OSError as exc:
                raise ServeUnavailable(f"could not start tela serve ({exc})")
            self._proc, self._external = proc, False
            self.output_tail.clear()
            self._drain(proc)
            if not self._atexit:
                atexit.register(self.shutdown)
                self._atexit = True
            client = TelaServeClient(f"http://127.0.0.1:{port}")
            try:
                self._wait_ready(client, proc, progress_hook, interrupted)
                self._verify_patched(client)
            except BaseException:
                self._kill()
                raise
            self._client = client
            self.vram_resident = True
            install_free_memory_hook()
            return client

    def _kill(self):
        proc, self._proc, self._client = self._proc, None, None
        self.vram_resident = False
        if proc is not None:
            if proc.poll() is None:
                _terminate(proc)
            try:
                proc.stdout.close()
            except Exception:
                pass

    def shutdown(self):
        with self._lock:
            self._cancel_idle()
            if self._external:
                self._client = None
                self.vram_resident = False
            else:
                self._kill()

    # -- VRAM ----------------------------------------------------------------------------------------------------

    def free_vram(self):
        """POST /free when the server holds the card and is not rendering. True when memory was given back."""
        with self._lock:
            if not self.vram_resident or self._rendering or not self.alive():
                return False
            client = self._client
        try:
            status, body = client.post("/free", {}, timeout=30.0)
        except OSError as exc:
            _LOG.warning("tela serve: /free failed (%s)", exc)
            return False
        if status != 200:
            return False
        self.vram_resident = False
        _LOG.info("tela serve: gave back GPU memory (%s of %s MB free)", body.get("vram_free_mb"), body.get("vram_total_mb"))
        return True

    def _cancel_idle(self):
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle(self):
        seconds = serve_idle_free_s(self._environ()) if self._idle_free_s is None else float(self._idle_free_s)
        self._cancel_idle()
        if seconds <= 0:
            return
        timer = threading.Timer(seconds, self.free_vram)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    # -- rendering -----------------------------------------------------------------------------------------------

    def render_jobs(self, tela_bin, *, jobs, frames, settings, work, models_root, first_frame_png, progress_hook, interrupted, prepare):
        """One POST /render per clip; clip k+1 starts from the lossless last frame of clip k. Returns the rich result per clip."""
        results, restarts = [], 0
        with self._lock:
            self._cancel_idle()
        prepare()
        while True:
            try:
                client = self.ensure(tela_bin, checkpoint=settings["checkpoint"], flags=settings["flags"], text_encoder=settings.get("text_encoder"),
                                     models_root=models_root, progress_hook=progress_hook, interrupted=interrupted)
            except ServeUnavailable as exc:
                raise ServeUnavailable(str(exc), results)
            self._rendering = True
            self.vram_resident = True
            try:
                while len(results) < len(jobs):
                    idx = len(results)
                    previous = results[-1]["last_frame_png"] if results else first_frame_png
                    results.append(self._render_one(client, jobs, frames, idx, settings, work, previous, progress_hook, interrupted))
                return results
            except _ServeConnectionError as exc:
                self._rendering = False
                with self._lock:
                    self._kill()
                restarts += 1
                if restarts > 1:
                    raise ServeUnavailable(f"tela serve became unreachable twice ({exc})", results)
                _LOG.warning("tela serve became unreachable (%s); restarting it once", exc)
            finally:
                self._rendering = False
                self._schedule_idle()

    def _render_one(self, client, jobs, frames, idx, settings, work, first_frame, progress_hook, interrupted):
        job, total = jobs[idx], len(jobs)
        out = work / f"clip_{idx:03d}.mp4"
        last_png = work / f"clip_{idx:03d}_last.png"
        pcm = work / f"clip_{idx:03d}.f32"
        for stale in (out, last_png, pcm):
            stale.unlink(missing_ok=True)
        refs = job["refs"] if job.get("refs") is not None else settings["pictures"]
        payload = {
            "prompt": job["prompt"], "refs": [str(r) for r in list(refs) + list(settings.get("media_refs", ()))],
            "width": int(settings["width"]), "height": int(settings["height"]), "frames": int(frames[idx]), "seed": int(job["seed"]),
            "cfg": 1.0, "crf": CLIP_VIDEO_CRF, "pix_fmt": "yuv420p", "out": str(out), "last_frame_out": str(last_png),
            "audio_pcm_out": str(pcm),
            "options": flags_to_serve_options(settings["flags"], checkpoint_name=settings["checkpoint"], text_encoder=settings.get("text_encoder"),
                                              first_frame=first_frame),
        }
        outcome = {}

        def worker():
            try:
                outcome["response"] = client.post("/render", payload, timeout=None)
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, daemon=True, name="tela-serve-render")
        if progress_hook:
            progress_hook("shot", f"shot {idx + 1}/{total}", idx / max(1, total))
        thread.start()
        last_seen = None
        while thread.is_alive():
            if interrupted():
                try:
                    client.post("/cancel", {}, timeout=2.0)
                except OSError:
                    pass
                thread.join(timeout=5.0)
                raise _interrupt_exception()
            try:
                status, body = client.get("/status", timeout=1.0)
            except OSError:
                status, body = 0, {}
            if status == 200 and body.get("busy") and progress_hook:
                event = serve_progress(body, idx, total)
                if event and event[:2] != last_seen:
                    last_seen = event[:2]
                    progress_hook(*event)
            thread.join(timeout=self.status_interval)
        if "error" in outcome:
            exc = outcome["error"]
            if isinstance(exc, OSError):
                raise _ServeConnectionError(type(exc).__name__)
            raise exc
        status, body = outcome["response"]
        if status != 200 or not body.get("ok"):
            raise RuntimeError(f"tela serve render failed (HTTP {status}): {str(body.get('error', ''))[:400]}")
        if not out.is_file():
            raise RuntimeError(f"tela serve reported success but wrote no file for clip {idx + 1}")
        samples = int(body.get("audio_samples") or 0)
        return {
            "mp4": str(out),
            "last_frame_png": str(last_png) if last_png.is_file() else None,
            "audio_pcm_f32": str(pcm) if samples > 0 and pcm.is_file() else None,
            "media_info": {"frames": int(body.get("frames") or frames[idx]), "width": int(body.get("width") or settings["width"]),
                           "height": int(body.get("height") or settings["height"]), "fps": float(FPS),
                           "sample_rate": int(body.get("audio_rate") or 0), "channels": 2 if samples > 0 else 0, "has_audio": samples > 0},
        }


def serve_progress(status, idx, total):
    """``(stage, message, fraction)`` for a /status body, scaled across ``total`` clips; None when there is nothing to show."""
    stage = str(status.get("stage") or "").lower()
    step, steps = int(status.get("step") or 0), int(status.get("steps") or 0)
    suffix = f" (shot {idx + 1}/{total})" if total > 1 else ""
    if "encode" in stage:
        inner, event = 0.05, ("encode", "encoding")
    elif "decode" in stage:
        inner, event = 0.95, ("decode", "decoding")
    elif steps > 0:
        inner, event = 0.1 + 0.8 * min(1.0, step / steps), ("sample", f"step {step}/{steps}{suffix}")
    else:
        return None
    return event[0], event[1], max(0.0, min(0.95, (idx + inner) / max(1, total)))


_MANAGER = None
_MANAGER_LOCK = threading.Lock()
_HOOK_INSTALLED = False


def get_serve_manager():
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = TelaServeManager()
        return _MANAGER


def free_serve_vram():
    """Ask a running tela serve to give back its GPU memory; a no-op (False) when there is none or it is not resident."""
    manager = _MANAGER
    if manager is None:
        return False
    try:
        return manager.free_vram()
    except Exception as exc:
        _LOG.debug("tela serve: free skipped (%s)", exc)
        return False


def install_free_memory_hook():
    """Wrap comfy.model_management.free_memory once: tela serve gives its VRAM back before ComfyUI asks for more.

    Skipped inside prepare_gpu (tela is about to take the card), while tela renders, and on any error.
    """
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return
    try:
        import comfy.model_management as mm
        original = getattr(mm, "free_memory", None)
        if not callable(original) or getattr(original, "_tela_hook", False):
            _HOOK_INSTALLED = callable(original)
            return

        def free_memory(*args, **kwargs):
            if not _PREPARE_DEPTH:
                try:
                    free_serve_vram()
                except Exception:
                    pass
            return original(*args, **kwargs)

        free_memory._tela_hook = True
        free_memory.__wrapped__ = original
        mm.free_memory = free_memory
        _HOOK_INSTALLED = True
    except Exception as exc:
        _LOG.debug("tela serve: free_memory hook not installed (%s)", exc)


def _loggable_flags(flags):
    """The flags with the long adapter / LoRA paths shortened to file names (no prompt is ever in them)."""
    return " ".join(re.split(r"[\\/]", f)[-1] if (":" in f or f.endswith(".safetensors")) and ("/" in f or "\\" in f) else f for f in flags)


def new_work_dir(root):
    path = Path(root) / f"_tela_{uuid.uuid4().hex[:10]}"
    path.mkdir(parents=True, exist_ok=True)
    return path
