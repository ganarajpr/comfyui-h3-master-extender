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

import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

_LOG = logging.getLogger("minimax_h3_master_extender.tela")

BACKEND_AUTO = "auto (tela)"
BACKEND_TELA = "tela"
BACKEND_COMFYUI = "comfyui"
RENDER_BACKENDS = [BACKEND_AUTO, BACKEND_TELA, BACKEND_COMFYUI]
TELA_ATTN_MODES = ["fp4", "fp8", "int8"]
DEFAULT_TELA_ATTN = "fp4"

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


def has_upstream_active_loras(prompt_graph, unique_id):
    """``(True, description)`` when LoRAs are stacked upstream of the ``model`` input and would change the render, else ``(False, "")``.

    Looks for an LTX_lora_loader with an enabled, non-zero entry in ``stack_data`` and for LoraLoader / LoraLoaderModelOnly with a
    LoRA and a non-zero strength. tela is given only the run's own LoRA, so these would be silently dropped.
    """
    for node in _upstream_nodes(prompt_graph, unique_id, "model"):
        inputs = node.get("inputs") or {}
        kind = node.get("class_type")
        if kind == "LTX_lora_loader":
            stack = inputs.get("stack_data")
            if isinstance(stack, str):
                try:
                    stack = json.loads(stack)
                except ValueError:
                    stack = []
            for item in stack if isinstance(stack, list) else []:
                if not isinstance(item, dict) or not item.get("enabled", True) or not _lora_is_set(item.get("lora")):
                    continue
                try:
                    strength = float(item.get("strength", 1.0))
                except (TypeError, ValueError):
                    strength = 1.0
                if strength != 0.0:
                    return True, f"LTX_lora_loader: {item['lora']}"
        elif kind in ("LoraLoader", "LoraLoaderModelOnly") and _lora_is_set(inputs.get("lora_name")):
            try:
                strength = float(inputs.get("strength_model", 1.0))
            except (TypeError, ValueError):
                strength = 1.0
            if strength != 0.0:
                return True, f"{kind}: {inputs['lora_name']}"
    return False, ""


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
    if upstream_loras:
        return False, "upstream LoRA stack is not forwarded to tela (" + str(upstream_loras) + ")"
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


def backend_signature(used_tela, tela_attn):
    """What a clip fingerprint records about the backend: None for ComfyUI (so old caches keep their fingerprints)."""
    if not used_tela:
        return None
    return ["tela", tela_attn if tela_attn in TELA_ATTN_MODES else DEFAULT_TELA_ATTN]


# ---------------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------------

def _fmt_float(value):
    return repr(round(float(value), 4))


def mode_flags(accel_mode, *, pih3_steps=2, turbo_lora="none", turbo_lora_strength=1.0, turbo_sampler="euler", pdd_nfe=4,
               checkpoint_name=FALLBACK_CHECKPOINT, resolve_lora=None):
    """The sampling flags of one supported mode: adapter / LoRA, sampler, steps, shift, CFG."""
    if accel_mode == PIH3_ACCEL_MODE:
        steps = int(pih3_steps)
        return ["--dwd-adapter", PIH3_ADAPTER_FILE.format(steps=steps), "--sampler", "piflow", "--steps", str(steps),
                "--shift", "12/3", "--cfg", "1.0", "--lora", "none"]
    lora = resolve_lora(turbo_lora) if resolve_lora else str(turbo_lora)
    return ["--lora", f"{lora}:{_fmt_float(turbo_lora_strength)}:{lora_apply_mode(checkpoint_name)}",
            "--sampler", SAMPLER_MAP[turbo_sampler], "--steps", str(int(float(pdd_nfe))), "--cfg", "1.0"]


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
           "--audio", "generate", "--preview", "off"]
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


def prepare_gpu():
    """Give tela the whole card: unload ComfyUI's models and empty the allocator caches."""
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


def render_pending(tela_bin, ffmpeg, *, jobs, settings, work_dir, models_root, first_frame_png=None, progress_hook=None,
                   interrupted=None, popen=subprocess.Popen, prepare=prepare_gpu):
    """Render pending clips with tela and return one finished MP4 path per clip.

    ``jobs``: ordered list of ``{"prompt", "duration", "seed", "refs"}`` (``refs`` = that clip's picture paths).
    ``settings``: ``{"checkpoint", "width", "height", "flags", "pictures", "media_refs"}`` (flags from mode_flags / quant_flags / spark_flags).
    One job runs ``tela render -o clip.mp4``; several run ONE warm process with ``--shots @storyboard.json`` and the batch
    file is cut into exact per-clip files with ``split_batch_mp4``.
    """
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    frames = [h3_frame_count(job["duration"]) for job in jobs]
    prepare()
    env = tela_env(models_root)
    common = dict(checkpoint_name=settings["checkpoint"], width=settings["width"], height=settings["height"], flags=settings["flags"],
                  pictures=settings["pictures"], media_refs=settings.get("media_refs", ()), text_encoder=settings.get("text_encoder"))
    _LOG.info("tela: %d clip(s), %dx%d, frames %s, checkpoint %s, flags %s", len(jobs), settings["width"], settings["height"], frames,
              settings["checkpoint"], _loggable_flags(settings["flags"]))
    if len(jobs) == 1:
        job = jobs[0]
        prompt_file = work / "prompt_0.txt"
        prompt_file.write_text(job["prompt"], encoding="utf-8")
        out = work / "clip_000.mp4"
        pictures = job["refs"] if job.get("refs") is not None else settings["pictures"]
        cmd = build_render_cmd(tela_bin, **{**common, "pictures": pictures}, out_path=out, prompt_file=prompt_file, seed=job["seed"],
                               frames=frames[0], first_frame=first_frame_png)
        run_tela(cmd, env, progress_hook=progress_hook, interrupted=interrupted, shots=1, popen=popen)
        return [str(out)]
    storyboard = build_storyboard(
        [{"prompt": j["prompt"], "frames": f, "seed": j["seed"], "refs": j.get("refs")} for j, f in zip(jobs, frames)],
        first_frame=first_frame_png, pictures=settings["pictures"])
    shots_file = work / "storyboard.json"
    shots_file.write_text(json.dumps(storyboard, ensure_ascii=False, indent=2), encoding="utf-8")
    batch = work / "batch.mp4"
    cmd = build_render_cmd(tela_bin, **common, out_path=batch, shots_file=shots_file)
    run_tela(cmd, env, progress_hook=progress_hook, interrupted=interrupted, shots=len(jobs), popen=popen)
    return split_batch_mp4(ffmpeg, batch, frames, work / "clips")


def _loggable_flags(flags):
    """The flags with the long adapter / LoRA paths shortened to file names (no prompt is ever in them)."""
    return " ".join(Path(f).name if (":" in f or f.endswith(".safetensors")) and ("/" in f or "\\" in f) else f for f in flags)


def new_work_dir(root):
    path = Path(root) / f"_tela_{uuid.uuid4().hex[:10]}"
    path.mkdir(parents=True, exist_ok=True)
    return path
