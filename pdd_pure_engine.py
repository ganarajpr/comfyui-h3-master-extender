"""
Pure 2-Stage 2-Pass MiniMax H3 Master Engine (HyperFlow 8-step / Turbo LoRA) + 3D Latent Upscaler
====================================================================================================

Stage 1: Pass 1 Low-Res Draft Ref2VA Generation (HyperFlow grid, or turbo LoRA + BasicScheduler)
Stage 2: 3D Latent Upscaling (MinimaxH3LatentUpscaler3D) + Concat AV
Stage 3: Pass 2 High-Res Refinement via the quality tail (denoise 0.25)
"""

import contextlib
import gc
import inspect
import math
import logging
import os
import json
import re
import sys
import time
import torch
import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.nested_tensor
import comfy.utils
from comfy.ldm.modules.attention import get_attention_function
import nodes
import node_helpers
from comfy_extras.nodes_minimax_h3 import (
    MiniMaxH3ReferenceToVideo,
    MiniMaxH3SigmaShift,
    _empty_av_latent,
    _resize,
    CANVAS_MULTIPLE,
)
from .motion_context_ram import (
    MiniMaxH3MotionContextRAM,
    _streams_from_latent,
)
from . import chain_memory
from . import codec_prune
from . import x0_debug
from . import time_gate_lora
from . import uf_overlap

_LOG = logging.getLogger("minimax_h3_master_extender.engine")


def parse_resolution(res_str: str, default_w: int, default_h: int):
    """Parse '1344x768 (16:9)' or '1344x768' into (w, h)."""
    if not res_str:
        return default_w, default_h
    try:
        core = res_str.split()[0]
        parts = core.split("x")
        if len(parts) == 2:
            return int(parts[0]), int(parts[1])
    except Exception:
        pass
    return default_w, default_h


def duration_to_h3_frames(duration_sec: float) -> int:
    """Convert duration in seconds to nearest valid H3 frame count (17k + 5)."""
    frames = max(5, int(round(float(duration_sec) * 24.0)))
    while frames % 17 != 5:
        frames += 1
    return frames


def _safe_get_output(obj, idx: int, key: str = None):
    """Safely extracts an output by index or key from tuple, list, dict, or io.NodeOutput."""
    if obj is None:
        return None
    if hasattr(obj, "__getitem__"):
        try:
            return obj[idx]
        except (KeyError, TypeError, IndexError):
            pass
    if hasattr(obj, "result"):
        try:
            return obj.result[idx]
        except Exception:
            pass
    if isinstance(obj, dict):
        if key and key in obj:
            return obj[key]
        vals = list(obj.values())
        if idx < len(vals):
            return vals[idx]
    if hasattr(obj, "as_dict"):
        try:
            d = obj.as_dict()
            if key and key in d:
                return d[key]
            vals = list(d.values())
            if idx < len(vals):
                return vals[idx]
        except Exception:
            pass
    return obj


def apply_semantic_bridge(positive, adapter, alpha, magnitude_match, node_mappings, label="", log=None):
    """Run the BUNNY H3 Conditioning Bridge (a small residual MLP over the
    5120-d H3 text conditioning) on `positive`. `adapter` "none" / "" or
    alpha 0 = pass-through. The bridge pack (custom_nodes/BUNNY_H3_Conditioning_Bridge)
    is an optional dependency resolved from `node_mappings` at run time."""
    if not adapter or str(adapter).lower() == "none" or float(alpha) == 0.0:
        return positive
    bridge_cls = node_mappings.get("BunnyH3ConditioningBridge")
    if bridge_cls is None:
        raise RuntimeError(
            "semantic_bridge is set but the BUNNY H3 Conditioning Bridge node is not installed "
            "(clone github.com/aa335615543-ux/BUNNY_H3_Conditioning_Bridge into custom_nodes and "
            "restart ComfyUI), or set semantic_bridge to none."
        )
    res = bridge_cls().apply(positive, str(adapter), float(alpha), str(magnitude_match), True)
    bridged = _safe_get_output(res, 0, "conditioning")
    if log is not None:
        log.info("Semantic bridge%s: %s @ alpha %.2f (%s)",
                 f" ({label})" if label else "", adapter, float(alpha), magnitude_match)
    return bridged


_UPSCALER_PRECISION_CACHE = {}


def _upscaler_precision(model_name, default="fp16"):
    """Compute precision for the latent upscaler, matched to the checkpoint's own
    storage dtype (a bf16 requantization runs as bf16, an fp16 file as fp16; fp32
    files keep the fast fp16 default). Cached per file name."""
    if model_name in _UPSCALER_PRECISION_CACHE:
        return _UPSCALER_PRECISION_CACHE[model_name]
    precision = default
    try:
        import folder_paths
        from safetensors import safe_open
        path = folder_paths.get_full_path("latent_upscale_models", model_name)
        if path:
            with safe_open(path, framework="pt", device="cpu") as f:
                dtypes = {f.get_slice(k).get_dtype() for k in list(f.keys())[:64]}
            if "BF16" in dtypes:
                precision = "bf16"
            elif dtypes == {"F16"}:
                precision = "fp16"
    except Exception as exc:  # unknown format: keep the default
        _LOG.debug("upscaler precision probe failed for %s: %s", model_name, exc)
    _UPSCALER_PRECISION_CACHE[model_name] = precision
    _LOG.info("Latent upscaler %s -> compute precision %s", model_name, precision)
    return precision


FLASH_ACCEL_MODE = "HyperFlow Flash (GGUF)"
HYPERFLOW_ACCEL_MODE = "HyperFlow 8-step"
HANDOFF_ACCEL_MODE = "Pika \u2192 Flash hand-off"
HANDOFF_STEP_OPTIONS = [
    "1 \u00b7 Pika to 0.98",
    "2 \u00b7 Pika to 0.96",
    "3 \u00b7 Pika to 0.92",
    "4 \u00b7 Pika to 0.86",
    "5 \u00b7 Pika to 0.71",
]
HANDOFF_STEP_DEFAULT = 3
HANDOFF_STEP_DEFAULT_LABEL = HANDOFF_STEP_OPTIONS[2]
ANYFLOW2_ACCEL_MODE = "AnyFlow 2.0"
ANYFLOW2_LORA = "h3\\AnyFlow2-H3-Ref2VA-33B-4step.pt"
ANYFLOW2_SHIFT_AUDIO = 3.0     # AnyFlow 2.0 always runs at shift_video 12 / shift_audio 3 (UltraFrame pass 2 keeps its own 6.0)
ANYFLOW2_NODES = ("AnyFlow2LoraLoader", "AnyFlow2Sigmas")
ANYFLOW2_INSTALL_HINT = ("AnyFlow 2.0 needs the AnyFlow ComfyUI nodes (AnyFlow2LoraLoader, AnyFlow2Sigmas) in custom_nodes: "
                         "git clone -b anyflow2-comfyui https://github.com/NVlabs/AnyFlow, then restart ComfyUI.")


def _ensure_anyflow2_positional_options_fix():
    """Upstream NVlabs/AnyFlow (anyflow2-comfyui) `anyflow2/patch.py` wrapper reads only kwargs["transformer_options"], but ComfyUI's
    MiniMaxH3Model.forward passes transformer_options POSITIONALLY (args[3]) to WrapperExecutor.execute. ACTIVE_STATE then stays None
    and FinalLayer silently falls back to the unpatched proj_out: BasisHead never runs. Probe the registered wrapper; if it ignores a
    positional options dict, install a fixed one on both `patch` and `nodes` modules. Returns True when a fix was installed."""
    try:
        loader_cls = nodes.NODE_CLASS_MAPPINGS.get("AnyFlow2LoraLoader")
        nodes_mod = sys.modules.get(getattr(loader_cls, "__module__", ""))
        orig_wrapper = getattr(nodes_mod, "patch_wrapper", None)
        patch_mod = sys.modules.get(getattr(orig_wrapper, "__module__", ""))
        state_var = getattr(patch_mod, "ACTIVE_STATE", None)
        if orig_wrapper is None or patch_mod is None or state_var is None:
            return False
    except Exception:
        return False
    sentinel = object()
    try:
        seen = orig_wrapper(lambda *a, **k: state_var.get(), "x", 0, None, {"anyflow2_head": sentinel})
        if isinstance(seen, tuple) and seen and seen[0] is sentinel:
            return False                       # already fixed (upstream or local patch.py)
    except Exception:
        pass                                   # unexpected signature / behaviour: fall through to the safe replacement

    def wrapper(executor, *args, **kwargs):
        options = kwargs.get("transformer_options")
        if options is None:
            if len(args) > 3 and isinstance(args[3], dict):
                options = args[3]
            else:
                options = next((a for a in args if isinstance(a, dict) and "anyflow2_head" in a), {})
        head = options.get("anyflow2_head")
        state = None if head is None else (
            head,
            float(options.get("minimax_h3_sigma_shift_video", getattr(patch_mod, "SHIFT_VIDEO", 12.0))),
            float(options.get("minimax_h3_sigma_shift_audio", getattr(patch_mod, "SHIFT_AUDIO", 3.0))))
        token = patch_mod.ACTIVE_STATE.set(state)
        try:
            return executor(*args, **kwargs)
        finally:
            patch_mod.ACTIVE_STATE.reset(token)

    wrapper.__module__ = patch_mod.__name__
    patch_mod.wrapper = wrapper
    nodes_mod.patch_wrapper = wrapper
    _LOG.warning("AnyFlow 2.0: upstream anyflow2.patch.wrapper ignores positional transformer_options (BasisHead would never run); "
                 "installed a fixed wrapper on %s and %s", patch_mod.__name__, nodes_mod.__name__)
    return True


def anyflow2_pass2_sigmas(pass1_sigmas, steps, pass2_denoise, shift_video=12.0):
    """AnyFlow 2.0 pass-2 schedule. pass2_denoise >= 1/steps keeps the exact trained-grid tail (the last round(steps x denoise) steps).
    Below one grid step, AnyFlow's BasisHead is a continuous-time head, so the tail is one step [sigma -> 0] with sigma scaled
    proportionally in the shared raw-time coordinate (sigma = s*raw / (1 + (s-1)*raw), s = shift_video): d = 0.25 -> 0.7059 (the grid
    point), d = 0.17 -> ~0.6054, d = 0.12 -> ~0.5107. Dtype / device of `pass1_sigmas` are kept."""
    steps = max(1, int(steps))
    d = float(pass2_denoise)
    one_step = 1.0 / steps
    if d >= one_step - 1e-6 or d <= 0.0:
        n = max(1, min(len(pass1_sigmas) - 1, int(round(steps * d))))
        return pass1_sigmas[-(n + 1):]
    s = float(shift_video)
    sigma_1 = float(pass1_sigmas[-2])
    raw_1 = sigma_1 / (s - (s - 1.0) * sigma_1)
    raw = max(1e-4, min(raw_1, raw_1 * (d / one_step)))
    sigma = (s * raw) / (1.0 + (s - 1.0) * raw)
    if hasattr(pass1_sigmas, "dtype"):
        return torch.tensor([sigma, 0.0], dtype=pass1_sigmas.dtype, device=pass1_sigmas.device)
    return [sigma, 0.0]


def anyflow2_missing_nodes():
    """Names of the AnyFlow 2.0 nodes that are not registered (empty = installed)."""
    return [n for n in ANYFLOW2_NODES if n not in nodes.NODE_CLASS_MAPPINGS]


def anyflow2_mode_for(turbo_lora):
    """AnyFlow2Sigmas mode: 't2va' for a t2va checkpoint, otherwise 'ref2va'."""
    return "t2va" if "t2va" in str(turbo_lora or "").lower() else "ref2va"


CFG_ACCEL_MODE = "Base + CFG (undistilled)"
CFG_HANDOFF_ACCEL_MODE = "CFG \u2192 Pika hand-off"
CFG_STEPS_DEFAULT = 24
PASS1_CFG_DEFAULT = 4.5
CFG_HANDOFF_STEPS_DEFAULT = 8
FLASH_STEPS = (4, 6, 8)
FLASH_DEFAULT_FILE = "minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors"
FLASH_FALLBACK_FILE = "minimax_h3_ref2va_hyperflow_flash_14b-Q8_0.gguf"
# The Pika x Flash merge baked into one file (founder 2026-11-17: "use baked"): preferred whenever it is installed.
FLASH_MERGE_FILE = "minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot_pikamerge.safetensors"
_FLASH_CACHE = {}


def flash_file_list(pack, scanned):
    """Flash builds: .gguf names from `scanned` plus .safetensors names, all with 'hyperflow_flash' in the name. With the
    pack loaded the safetensors come from its own safetensors_files() (only files carrying HyperFlow metadata; a v1.0.0
    pack has none, so GGUF only); without it they come from `scanned`."""
    def keep(n):
        return "hyperflow_flash" in str(n).lower()
    names = [n for n in scanned if str(n).lower().endswith(".gguf") and keep(n)]
    if pack is None:
        names += [n for n in scanned if str(n).lower().endswith(".safetensors") and keep(n)]
    elif hasattr(pack, "safetensors_files"):
        try:
            names += [n for n in pack.safetensors_files() if keep(n)]
        except Exception:
            pass
    return sorted(set(names))


def default_flash_file(available):
    """The baked Pika x Flash merge when installed, else the INT8 convrot ref2va build, else the Q8_0 GGUF, else any ref2va build."""
    available = list(available or [])
    for name in (FLASH_MERGE_FILE, FLASH_DEFAULT_FILE, FLASH_FALLBACK_FILE):
        if name in available:
            return name
    return next((n for n in available if "ref2va" in n.lower()), FLASH_DEFAULT_FILE)


def check_flash_file_supported(pack, name):
    if str(name or "").lower().endswith(".safetensors") and not hasattr(pack, "load_hyperflow"):
        raise RuntimeError(f"hyperflow_flash_file {name} is a safetensors build, which needs ComfyUI-HyperFlow-Flash >= 1.1.0 "
                           "(the installed pack only loads GGUF). Update the node pack and restart ComfyUI.")


def load_flash_model(pack, name):
    check_flash_file_supported(pack, name)
    if hasattr(pack, "load_hyperflow"):
        return pack.load_hyperflow(pack.model_path(name), "auto")
    return pack.load_hyperflow_gguf(pack.gguf_path(name), "auto")


def resolve_flash_file(name, available):
    """The extender always renders Ref2VA, so a Flash file must be the ref2va build. A fl2va pick is swapped for its
    ref2va sibling (same quant and extension) when that is installed, otherwise it is an error. Returns (file, note or None)."""
    available = list(available or [])
    name = str(name or "") or default_flash_file(available)
    if "fl2va" in name.lower():
        sibling = name.replace("fl2va", "ref2va").replace("FL2VA", "REF2VA")
        if sibling in available:
            return sibling, f"{name} is the fl2va build but the extender renders Ref2VA; using {sibling}"
        raise ValueError(f"hyperflow_flash_file {name} is the fl2va build and the extender renders Ref2VA; "
                         f"install {sibling} in diffusion_models and select it.")
    if available and name not in available:
        raise ValueError(f"hyperflow_flash_file {name} not found; available: {available}")
    return name, None


def check_flash_steps(steps):
    try:
        steps = int(steps)
    except (TypeError, ValueError):
        steps = 6
    if steps not in FLASH_STEPS:
        raise ValueError(f"hyperflow_flash_steps must be one of {list(FLASH_STEPS)}, got {steps}")
    return steps


def warn_pikafold_without_lora(flash_file, lora):
    if "pikafold" in str(flash_file).lower() and (not lora or lora == "none"):
        _LOG.warning("HyperFlow Flash: %s is a pikafold checkpoint and needs its companion `_for_flash` LoRA "
                     "(set hyperflow_flash_lora, e.g. h3\\pika_h3_flex_ref2va_for_flash.safetensors at 1.0); "
                     "without it pass 1 is not the Pika x Flash merge", flash_file)


def apply_flash_lora(model, lora, strength):
    """Model-only LoRA on the Flash pass-1 ModelPatcher; returns the patched clone (the cached Flash patcher is untouched)."""
    import comfy.sd
    import folder_paths
    lora_sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", lora), safe_load=True)
    patched = comfy.sd.load_lora_for_models(model, None, lora_sd, float(strength), 0)[0]
    count = len(getattr(patched, "patches", {}) or {})
    _LOG.info("HyperFlow Flash: applied LoRA %s at strength %s to the pass-1 model (%d patched keys)", lora, strength, count)
    return patched


def flash_pack_module():
    """The ComfyUI-HyperFlow-Flash module (loader, schedule and path helpers), found through its node class; None when
    the pack is not installed. v1.1.0+ registers HyperFlowLoader, v1.0.0 only HyperFlowGGUFLoader."""
    mappings = nodes.NODE_CLASS_MAPPINGS
    cls = mappings.get("HyperFlowLoader") or mappings.get("HyperFlowGGUFLoader")
    return sys.modules[cls.__module__] if cls is not None else None


def _flash_pack():
    pack = flash_pack_module()
    if pack is None:
        raise RuntimeError("HyperFlow Flash needs the ComfyUI-HyperFlow-Flash node pack "
                           "(HyperFlowLoader or HyperFlowGGUFLoader), and ComfyUI-GGUF for GGUF builds, in custom_nodes. "
                           "git clone https://github.com/Video-Rebirth/ComfyUI-HyperFlow-Flash, then restart ComfyUI.")
    return pack


PIH3_ACCEL_MODE = "pi-H3 (FL2VA adapter)"
PIH3_STEPS = (2, 3, 4)
# pi-H3 patches its adapter onto the diffusion model wired into the extender's `model` input (the UNETLoader), like every
# other mode: no second base load from a widget. pih3_base_file is kept only so saved workflows / API graphs still validate.
PIH3_BASE_FROM_INPUT = "model input"
PIH3_BASE_DEFAULT = PIH3_BASE_FROM_INPUT
PIH3_ADAPTER_FILES = {
    2: "pi_h3_2step_dwd_adapter_int8_convrot.safetensors",
    4: "pi_h3_4step_dwd_adapter_int8_convrot.safetensors",
}
# (min_raw_t, max_raw_t, final_step_size_scale) of the pi-Flow Scheduler, from Lakonik/ComfyUI-piFlow docs/piH3.md.
PIH3_SCHEDULE = {2: (0.0, 0.93, 0.6), 4: (0.0, 0.96, 0.6)}
# pi-H3 versions (founder 2026-12-03). 1.5 (Lakonik/pi-H3 README): max_raw_t 1.0 and final_step_size_scale 0.5 for 2 and 4 steps.
# The "LoRA" versions are Kijai's ComfyUI conversions of Lakonik's NON-DWD adapters (Kijai/MiniMax-H3_comfy loras/pi-H3): plain
# ComfyUI LoRAs (lora_A/B + diff), no pixel head, so the clip is decoded by the video VAE. (Kijai's 1.5 metadata repeats the 1.0
# sigmas; the 1.5 schedule here is the README's.)
PIH3_SCHEDULE_15 = {2: (0.0, 1.0, 0.5), 4: (0.0, 1.0, 0.5)}
# UltraFrame DWD (Ref2VA) pi-Flow schedules (2 / 3 / 4 steps): (min_raw_t, max_raw_t, final_step_size_scale).
PIH3_SCHEDULE_ULTRAFRAME = {2: (0.0, 0.93, 0.85), 3: (0.0, 0.96, 0.45), 4: (0.0, 0.96, 0.70)}
PIH3_VERSION_ULTRAFRAME = "UltraFrame DWD (Ref2VA)"
PIH3_VERSION_DEFAULT = "1.0 DWD"
PIH3_VERSIONS = {
    "1.0 DWD": ({2: "pi_h3_2step_dwd_adapter_int8_convrot.safetensors", 4: "pi_h3_4step_dwd_adapter_int8_convrot.safetensors"},
                PIH3_SCHEDULE),
    "1.5 DWD": ({2: "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors", 4: "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"},
                PIH3_SCHEDULE_15),
    "1.5 LoRA (Kijai, VAE decode)": ({2: "pi-H3\\minimax_pi_h3_1_5_2step_fl2va_pruned_rank_64_fp16.safetensors",
                                      4: "pi-H3\\minimax_pi_h3_1_5_4step_fl2va_pruned_rank_64_fp16.safetensors"}, PIH3_SCHEDULE_15),
    "1.0 LoRA (Kijai, VAE decode)": ({2: "pi-H3\\minimax_pi_h3_2step_fl2va_pruned_rank_64_fp16.safetensors",
                                      4: "pi-H3\\minimax_pi_h3_4step_fl2va_pruned_rank_64_fp16.safetensors"}, PIH3_SCHEDULE),
    # UltraFrame (Ref2VA): one adapter file serves 2 / 3 / 4 steps (only the schedule differs); needs the Ref2VA base.
    PIH3_VERSION_ULTRAFRAME: ({2: "DWD_Ultraframe.safetensors", 3: "DWD_Ultraframe.safetensors", 4: "DWD_Ultraframe.safetensors"},
                              PIH3_SCHEDULE_ULTRAFRAME),
}
UF_DEFAULT_CHAIN_STAB = {"lut_hf": True, "hf_radius": 2.0, "hf_max": 0.0, "xfade_frames": 4, "anchor_pull": 0.20}   # LUT-only: tone / colour match, zero blur
PIH3_UF_SHIFT_AUDIO = 6.0      # UltraFrame is trained with audio shift 6 (the other pi-H3 versions use 3)
PIH3_DEFAULT_SHIFT_AUDIO = 3.0


def check_pih3_version(version):
    version = str(version or PIH3_VERSION_DEFAULT)
    if version not in PIH3_VERSIONS:
        raise ValueError(f"pih3_version must be one of {list(PIH3_VERSIONS)}, got {version!r}")
    return version


def pih3_is_ultraframe(version):
    return str(version or "") == PIH3_VERSION_ULTRAFRAME


def pih3_shift_audio_for(version):
    """The audio sigma shift a pi-H3 version is trained for (6 for UltraFrame, 3 otherwise)."""
    return PIH3_UF_SHIFT_AUDIO if pih3_is_ultraframe(version) else PIH3_DEFAULT_SHIFT_AUDIO


def pih3_steps_for(version):
    """Step counts a pi-H3 version offers (UltraFrame 2/3/4, the others 2/4)."""
    return tuple(sorted(PIH3_VERSIONS[check_pih3_version(version)][0]))


def pih3_is_comfy_lora(adapter_file):
    """Kijai's conversions are plain ComfyUI LoRAs (no DWD head); Lakonik's adapters go through piFlow's adapter loader."""
    return str(adapter_file).replace("/", "\\").startswith("pi-H3\\")
PASS2_ENGINE_LORA = "LoRA refine"
PASS2_ENGINE_PIH3 = "pi-H3 refine (DWD, no VAE decode)"
# piFlow's own BlockSparseAttention values in workflows/pi-H3-DWD.json (vendor recipe), used for every pi-H3 model.
PIH3_SPARSE = {"tau": 1.0, "start": 0.0, "dense_blocks": "0, 1", "sink": "exact_kv_and_rows"}
# Pass 1 runs to sigma 0, the 3D / Steppe latent upscaler brings it to the pass-2 size, and the video VAE decodes it: NO pass-2 sampling.
PASS2_ENGINE_UPSCALE_ONLY = "upscale only (no Pass 2)"
PASS2_ENGINES = [PASS2_ENGINE_LORA, PASS2_ENGINE_PIH3, PASS2_ENGINE_UPSCALE_ONLY]
PIH3_REFINE_STEPS = 2
_PIH3_CACHE = {}
_PIH3_CACHE_MAX = 2


def check_pih3_steps(steps, version=None):
    """Validate a pi-H3 step count. With `version`, against the steps that version offers (UltraFrame 2/3/4, the others 2/4);
    without, against every step count any version offers (PIH3_STEPS)."""
    try:
        steps = int(steps)
    except (TypeError, ValueError):
        steps = 2
    allowed = PIH3_STEPS if version is None else pih3_steps_for(version)
    if steps not in allowed:
        raise ValueError(f"pih3_steps must be one of {list(allowed)}" + (f" for {version}" if version is not None else "") + f", got {steps}")
    return steps


def check_pih3_tail(tail, steps):
    """Number of last steps of the refine adapter's grid that pass 2 runs: 1..steps."""
    try:
        tail = int(tail)
    except (TypeError, ValueError):
        tail = 1
    if tail < 1 or tail > int(steps):
        raise ValueError(f"pih3_refine_tail must be between 1 and pih3_refine_steps ({int(steps)}), got {tail}")
    return tail


def pih3_tail_sigmas(grid, tail):
    """The last `tail` steps of a pi-Flow grid (steps + 1 points, ending in 0): [first sigma of the tail, ..., 0]."""
    return grid[-(int(tail) + 1):]


def pih3_raw_ts(steps, version=PIH3_VERSION_DEFAULT):
    """The pi-Flow grid's raw times (the scheduler's own linspace, before the model's time shift), one per step."""
    min_raw_t, max_raw_t, final_scale = PIH3_VERSIONS[check_pih3_version(version)][1][check_pih3_steps(steps, version)]
    steps = int(steps)
    return torch.linspace(max_raw_t, (max_raw_t - min_raw_t) * final_scale / (steps - 1 + final_scale) + min_raw_t,
                          steps).tolist()


def handover_pika_sigmas(model_sampling, handover_sigma, handover_raw_t, n):
    """Pika's schedule for the mid-run hand-over: `n` steps from sigma 1.0 that end EXACTLY at `handover_sigma`. The steps are
    evenly spaced in the model's raw time (1.0 -> handover_raw_t, the time the pi-Flow grid point handover_sigma comes from) and
    mapped through the model's own time shift, as the pi-Flow scheduler maps its grid; the last point is set to `handover_sigma`."""
    n = int(n)
    ts = [1.0 + (float(handover_raw_t) - 1.0) * k / n for k in range(n + 1)]
    sigmas = [float(model_sampling.percent_to_sigma(1.0 - t)) for t in ts]
    sigmas[-1] = float(handover_sigma)
    return sigmas


def pih3_adapter_file(steps, version=PIH3_VERSION_DEFAULT):
    return PIH3_VERSIONS[check_pih3_version(version)][0][check_pih3_steps(steps, check_pih3_version(version))]


def pih3_pack_module():
    """The ComfyUI-piFlow module that holds the adapter loader (patch_model_with_adapter, ADAPTER_KEY_RULES), found through
    its 'Load LakonLab Adapter' node class; None when the pack is not installed."""
    cls = nodes.NODE_CLASS_MAPPINGS.get("Load LakonLab Adapter")
    return sys.modules[cls.__module__] if cls is not None else None


def pih3_missing_pack_error():
    return RuntimeError("pi-H3 needs the ComfyUI-piFlow node pack (Load LakonLab Adapter, pi-Flow Scheduler) in custom_nodes: "
                        "git clone https://github.com/Lakonik/ComfyUI-piFlow, then restart ComfyUI.")


def _pih3_pack():
    pack = pih3_pack_module()
    if pack is None or not hasattr(pack, "patch_model_with_adapter") or not hasattr(pack, "ADAPTER_KEY_RULES"):
        raise pih3_missing_pack_error()
    return pack


FINAL_LAYER_PARTS = ("adaln_proj", "norm", "video_out")


PIH3_AUDIO_FIRST_DEFAULTS = {"width": 128, "height": 64, "steps": 12, "cfg": 4.0, "scheduler": "simple", "negative_prompt": ""}


def parse_pih3_audio_first(value):
    """pih3_adapter_json "audio_first": true (defaults) or an object with any of width / height (int, multiple of 32, 32-512),
    steps (int, 2-50), cfg (1-12), scheduler (non-empty str), negative_prompt (str). Returns the full settings dict.
    Audio-first: the audio is sampled FIRST on the undistilled model with real CFG on a tiny (128x64) video latent, then frozen
    while the pi-H3 4-step pass makes the video; the clean audio latent is carried into the result bit-exact."""
    if value is True:
        return dict(PIH3_AUDIO_FIRST_DEFAULTS)
    if not isinstance(value, dict):
        raise ValueError("pih3_adapter_json: audio_first must be true, false, null or an object")
    bad = set(value) - set(PIH3_AUDIO_FIRST_DEFAULTS)
    if bad:
        raise ValueError(f"pih3_adapter_json: audio_first unknown keys {sorted(bad)}")
    af = dict(PIH3_AUDIO_FIRST_DEFAULTS)
    af.update(value)

    def _int(name, lo, hi, multiple=None):
        v = af[name]
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"pih3_adapter_json: audio_first.{name} must be an integer")
        if not lo <= v <= hi:
            raise ValueError(f"pih3_adapter_json: audio_first.{name} must be in [{lo}, {hi}]")
        if multiple and v % multiple:
            raise ValueError(f"pih3_adapter_json: audio_first.{name} must be a multiple of {multiple}")
        return v
    out = {"width": _int("width", 32, 512, 32), "height": _int("height", 32, 512, 32), "steps": _int("steps", 2, 50)}
    cfg = af["cfg"]
    if isinstance(cfg, bool) or not isinstance(cfg, (int, float)) or not 1.0 <= float(cfg) <= 12.0:
        raise ValueError("pih3_adapter_json: audio_first.cfg must be a number in [1.0, 12.0]")
    out["cfg"] = float(cfg)
    if not isinstance(af["scheduler"], str) or not af["scheduler"].strip():
        raise ValueError("pih3_adapter_json: audio_first.scheduler must be a non-empty string")
    out["scheduler"] = af["scheduler"].strip()
    if not isinstance(af["negative_prompt"], str):
        raise ValueError("pih3_adapter_json: audio_first.negative_prompt must be a string")
    out["negative_prompt"] = af["negative_prompt"]
    return out


PIH3_AUDIO_POST_DEFAULTS = {"width": 384, "height": 224, "steps": 12, "cfg": 4.0, "denoise": 1.0, "scheduler": "simple",
                            "negative_prompt": "", "cache_precision": "int4", "cache_backend": "auto"}
PIH3_AUDIO_POST_PRECISIONS = ("int4", "fp8", "bf16")
PIH3_AUDIO_POST_BACKENDS = ("auto", "vram", "ram")
_AP_KV_D = 7168          # K / V width per block
_AP_KV_BLOCKS = 50
_AP_KV_AUDIO_ROWS = 400  # audio tokens packed next to the video rows (~400 at 362 frames)
_AP_KV_TEXT_ROWS_FALLBACK = 2048


def _audio_post_kv_bytes_per_row(precision):
    """Packed KV bytes per cached row: blocks x (K,V) x width x bytes/elem. int4 group-128 = d/2 + (d/128)*2 bytes per d elems."""
    per_elem = {"int4": 0.5 + 2.0 / 128, "fp8": 1.0 + 4.0 / _AP_KV_D, "bf16": 2.0}[precision]
    return _AP_KV_BLOCKS * 2 * _AP_KV_D * per_elem


def _audio_post_cond_text_rows(cond):
    try:
        return int(cond[0][0].shape[1])
    except Exception:
        return _AP_KV_TEXT_ROWS_FALLBACK


def _choose_audio_post_kv_backend(requested, v_small_lat, pos_ap, neg_ap, precision, free_vram_bytes,
                                  model_vram_bytes=20 * 1024**3):
    """Pick the H3FrozenVideoCache backend. "vram" / "ram" are returned as asked. "auto" returns "vram" when the packed KV of ALL
    slots (pos, plus neg when present) fits in free_vram_bytes - model_vram_bytes - 6 GB headroom, else "auto"
    (the cache's own logic, which spills with its fixed 4 GB margin). free_vram_bytes is the VRAM the pass may occupy
    (device total on the caller), not what is free while pi-H3 is still resident. Video rows = T * (H // 2) * (W // 2) of the
    latent (2x2 patchify; 384x224 -> latent 14x24 -> 7*12 per step)."""
    if requested in ("vram", "ram"):
        return requested
    total = _audio_post_kv_estimate_bytes(v_small_lat, pos_ap, neg_ap, precision)
    # 6 GiB headroom: ComfyUI's dynamic VRAM loader + transient activations need it. With less (2 GiB measured on a 32 GB
    # 5090), pinning the KV slots evicted 4.8-15.7 GB of the 20 GB DiT, so every step re-streamed weights over PCIe
    # (audio-post 21.1 s -> 38.2 s at 352p). 48 GB+ (20 + 7.5 + 6 = 33.5) still upgrades "auto" to "vram".
    budget = max(0.0, float(free_vram_bytes) - float(model_vram_bytes) - 6.0 * 2**30)
    return "vram" if total <= budget else "auto"


def _audio_post_kv_estimate_bytes(v_small_lat, pos_ap, neg_ap, precision):
    # H3 patchify_video(patch_size=(1, 2, 2)): latent [B, C, T, H, W] -> T * (H // 2) * (W // 2) video rows
    video_rows = int(v_small_lat.shape[2]) * max(1, int(v_small_lat.shape[3]) // 2) * max(1, int(v_small_lat.shape[4]) // 2)
    return sum((video_rows + _AP_KV_AUDIO_ROWS + _audio_post_cond_text_rows(c)) * _audio_post_kv_bytes_per_row(precision)
               for c in (pos_ap, neg_ap) if c is not None)


def parse_pih3_audio_post(value):
    """pih3_adapter_json "audio_post": true (defaults) or an object with any of width / height (int, multiple of 32, 32-640),
    steps (int, 2-50), cfg (1-12), denoise ((0, 1]), scheduler (non-empty str), negative_prompt (str), cache_precision
    (int4 / fp8 / bf16), cache_backend (auto / vram / ram). Returns the full settings dict. Audio-post: the pi-H3 4-step pass makes the video; its finished frames
    are shrunk and re-encoded, and the audio is then sampled on the undistilled base at real CFG against the frozen small video
    (H3FrozenVideoCache + H3AudioRefineSampler). The video is carried bit-exact, only the audio stream is replaced."""
    if value is True:
        return dict(PIH3_AUDIO_POST_DEFAULTS)
    if not isinstance(value, dict):
        raise ValueError("pih3_adapter_json: audio_post must be true, false, null or an object")
    bad = set(value) - set(PIH3_AUDIO_POST_DEFAULTS)
    if bad:
        raise ValueError(f"pih3_adapter_json: audio_post unknown keys {sorted(bad)}")
    ap = dict(PIH3_AUDIO_POST_DEFAULTS)
    ap.update(value)

    def _int(name, lo, hi, multiple=None):
        v = ap[name]
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"pih3_adapter_json: audio_post.{name} must be an integer")
        if not lo <= v <= hi:
            raise ValueError(f"pih3_adapter_json: audio_post.{name} must be in [{lo}, {hi}]")
        if multiple and v % multiple:
            raise ValueError(f"pih3_adapter_json: audio_post.{name} must be a multiple of {multiple}")
        return v
    out = {"width": _int("width", 32, 640, 32), "height": _int("height", 32, 640, 32), "steps": _int("steps", 2, 50)}
    if ap["cache_backend"] not in PIH3_AUDIO_POST_BACKENDS:
        raise ValueError(f"pih3_adapter_json: audio_post.cache_backend must be one of {list(PIH3_AUDIO_POST_BACKENDS)}")
    cfg = ap["cfg"]
    if isinstance(cfg, bool) or not isinstance(cfg, (int, float)) or not 1.0 <= float(cfg) <= 12.0:
        raise ValueError("pih3_adapter_json: audio_post.cfg must be a number in [1.0, 12.0]")
    out["cfg"] = float(cfg)
    den = ap["denoise"]
    if isinstance(den, bool) or not isinstance(den, (int, float)) or not 0.0 < float(den) <= 1.0:
        raise ValueError("pih3_adapter_json: audio_post.denoise must be a number in (0, 1]")
    out["denoise"] = float(den)
    if not isinstance(ap["scheduler"], str) or not ap["scheduler"].strip():
        raise ValueError("pih3_adapter_json: audio_post.scheduler must be a non-empty string")
    out["scheduler"] = ap["scheduler"].strip()
    if not isinstance(ap["negative_prompt"], str):
        raise ValueError("pih3_adapter_json: audio_post.negative_prompt must be a string")
    out["negative_prompt"] = ap["negative_prompt"]
    if ap["cache_precision"] not in PIH3_AUDIO_POST_PRECISIONS:
        raise ValueError(f"pih3_adapter_json: audio_post.cache_precision must be one of {list(PIH3_AUDIO_POST_PRECISIONS)}")
    out["cache_precision"] = ap["cache_precision"]
    out["cache_backend"] = ap["cache_backend"]
    return out


def strip_visual_refs_from_conditioning(conditioning):
    """Audio-post conditioning: keep the audio reference blocks of `minimax_refs`, drop every picture / video block (they would
    ride in the packed sequence at the full video size). A `video_audio` block keeps only its soundtrack."""
    out = []
    for cond, opts in conditioning:
        opts = dict(opts)
        keep = []
        for ref in opts.get("minimax_refs") or []:
            kind = ref.get("kind")
            if kind == "audio":
                keep.append(ref)
            elif kind == "video_audio" and ref.get("audio_latent") is not None and ref.get("ref_audio_t"):
                keep.append({"kind": "audio", "ref_audio_t": ref["ref_audio_t"], "audio_latent": ref["audio_latent"]})
        if keep:
            opts["minimax_refs"] = keep
        else:
            opts.pop("minimax_refs", None)
        out.append([cond, opts])
    return out


def shrink_frames_area(frames, width, height, chunk=48):
    """(F, H, W, 3) float [0, 1] -> (F, height, width, 3), area-averaged, chunked over frames so a 361-frame 720p clip never
    needs a second full-size copy."""
    parts = []
    for i in range(0, int(frames.shape[0]), chunk):
        x = frames[i:i + chunk].float().permute(0, 3, 1, 2)
        x = torch.nn.functional.interpolate(x, size=(int(height), int(width)), mode="area")
        parts.append(x.permute(0, 2, 3, 1).clamp(0.0, 1.0).contiguous())
    return torch.cat(parts, dim=0)


def freeze_audio_in_av_latent(latent_dict, a_clean):
    """Shallow copy of an AV latent whose audio stream is `a_clean` and whose noise_mask freezes it (audio mask 0, so the
    sampler never changes it); the video mask is kept when the latent already has one (motion context), else all ones."""
    v_lat, _a_old = latent_dict["samples"].unbind()
    a_cast = a_clean.to(device=v_lat.device, dtype=v_lat.dtype)
    a_mask = torch.zeros((1, 1, a_cast.shape[2], a_cast.shape[3]), dtype=torch.float32)
    old = latent_dict.get("noise_mask")
    if old is not None and getattr(old, "is_nested", False):
        v_mask = old.unbind()[0]
    else:
        v_mask = torch.ones((1, 1, v_lat.shape[2], v_lat.shape[3], v_lat.shape[4]), dtype=torch.float32)
    out = dict(latent_dict)
    out["samples"] = comfy.nested_tensor.NestedTensor((v_lat, a_cast))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((v_mask, a_mask))
    return out


def strip_video_guides_from_conditioning(conditioning):
    """Keep only the AUDIO continuation guide MiniMaxH3MotionContextRAM.apply attached: the native API stores video blocks and the
    audio tail in one `minimax_keyframes` list (audio entries carry `audio_latent`), the legacy API puts audio in `minimax_refs`.
    Used by audio-first, whose draft video latent is 128x64 and cannot take the previous clip's full-size video context."""
    out = []
    for cond, opts in conditioning:
        opts = dict(opts)
        if "minimax_keyframes" in opts:
            opts["minimax_keyframes"] = [k for k in opts["minimax_keyframes"] if isinstance(k, dict) and "audio_latent" in k]
        out.append([cond, opts])
    return out


def parse_chain_overlap_stab(value):
    """pih3_adapter_json "chain_overlap_stab": true / false / null, or an object {"enabled": true, "lut_hf": true, "hf_radius": 0.85,
    "hf_max": 0.35, "xfade_frames": 12}. Returns the normalized settings dict. It changes no adapter weight (the engine pops it before
    the adapter cache key is built). lut_hf = the closed-loop LUT + HF-blur stabilizer: opt-in (true for an explicit `true` or object
    unless it says otherwise). Left unset, UltraFrame runs with lut_hf off and only the 4-frame boundary crossfade; an explicit false
    turns the whole thing off."""
    if value is None:
        return {"enabled": None}          # not set: the engine's default (on for UltraFrame)
    if isinstance(value, bool):
        return {"enabled": value, "lut_hf": True} if value else {"enabled": False}
    if not isinstance(value, dict):
        raise ValueError("pih3_adapter_json: chain_overlap_stab must be true, false, null or an object")
    bad = set(value) - {"enabled", "lut_hf", "hf_radius", "hf_max", "xfade_frames", "mode", "anchor_pull"}
    if bad:
        raise ValueError(f"pih3_adapter_json: chain_overlap_stab unknown keys {sorted(bad)}")
    if value.get("lut_hf") is not None and not isinstance(value["lut_hf"], bool):
        raise ValueError("pih3_adapter_json: chain_overlap_stab.lut_hf must be true or false")
    out = {"enabled": True if value.get("enabled") is None else bool(value["enabled"]),
           "lut_hf": True if value.get("lut_hf") is None else value["lut_hf"]}
    try:
        hf_radius = float(value.get("hf_radius", 0.85))
        hf_max = float(value.get("hf_max", 0.35))
        xf = value.get("xfade_frames", 12)
        if isinstance(xf, bool) or int(xf) != float(xf):
            raise ValueError
        xf = int(xf)
    except (TypeError, ValueError):
        raise ValueError("pih3_adapter_json: chain_overlap_stab hf_radius / hf_max must be numbers and xfade_frames an integer")
    if not 0.1 <= hf_radius <= 4.0:
        raise ValueError("pih3_adapter_json: chain_overlap_stab.hf_radius must be in [0.1, 4]")
    if not 0.0 <= hf_max <= 1.0:
        raise ValueError("pih3_adapter_json: chain_overlap_stab.hf_max must be in [0, 1]")
    if not 0 <= xf <= 48:
        raise ValueError("pih3_adapter_json: chain_overlap_stab.xfade_frames must be in [0, 48]")
    out.update(hf_radius=hf_radius, hf_max=hf_max, xfade_frames=xf)
    # optional: only present when the recipe sets them, so older recipes parse to exactly what they did before
    if value.get("mode") is not None:
        if value["mode"] not in ("smooth_ycbcr", "legacy_lut"):
            raise ValueError('pih3_adapter_json: chain_overlap_stab.mode must be null, "smooth_ycbcr" or "legacy_lut"')
        out["mode"] = value["mode"]
    if value.get("anchor_pull") is not None:
        ap = value["anchor_pull"]
        if isinstance(ap, bool) or not isinstance(ap, (int, float)):
            raise ValueError("pih3_adapter_json: chain_overlap_stab.anchor_pull must be a number")
        if not 0.0 <= float(ap) <= 0.5:
            raise ValueError("pih3_adapter_json: chain_overlap_stab.anchor_pull must be in [0, 0.5]")
        out["anchor_pull"] = float(ap)
    return out


def parse_pih3_adapter_opts(text):
    """pih3_adapter_json (experiments, founder 2026-12-01). Empty = the adapter as shipped. Keys:
    strength (float, scales the adapter's LoRA tensors only; its full 'set' tensors are applied as they are),
    blocks ("0-24", "0-9,40-49": only these transformer blocks get ANY adapter tensor,
    the others keep the base model's weights), keep_base_audio_out (bool: drop the adapter's final_layer.audio_out,
    the only audio-only tensor), keep_base_final_layer (bool: drop all final_layer.* tensors), final_layer_mix (float 0-1:
    1 = the adapter's final_layer as shipped, 0 = the base model's (same as keep_base_final_layer), in between = the linear
    blend m*adapter + (1-m)*base; applies to every final_layer.* tensor except final_layer.audio_out.*, which
    keep_base_audio_out governs), final_layer_mix_parts (list, subset of ["adaln_proj", "norm", "video_out"]: blend only
    these final_layer parts, the rest keep the adapter's; default all three), pre_loras (list of [lora_file, strength]: LoRAs
    merged into the BASE model before the pi-H3 adapter is patched on, e.g. [["h3\\pika_h3_flex_ref2va_comfy_bf16.safetensors",
    0.3]]), block_strength ({"0-24": 0.8, "40-49": 1.1}: extra factor on the adapter's LoRA tensors in those blocks, on
    top of strength; its full 'set' tensors are untouched), adapter_blend ({"file": "<other pi-H3 adapter>", "mix": 0-1,
    "blocks": "0-49", "nonblock": false}: the loaded adapter's weights become (1-mix)*this + mix*file, see blend_pih3_adapters;
    applied first, before the other options)."""
    import json as _json
    import math
    if not text or not str(text).strip():
        return {}
    o = _json.loads(text)
    if not isinstance(o, dict):
        raise ValueError("pih3_adapter_json must be a JSON object")
    bad = set(o) - {"strength", "blocks", "keep_base_audio_out", "keep_base_final_layer", "final_layer_mix",
                    "final_layer_mix_parts", "pre_loras", "block_strength",
                    "audio_channel_mix", "audio_mod_mix", "audio_lora_mask", "audio_neuron_mask", "activation_probe", "mod_edits",
                    "audio_neuron_full", "adapter_blend", "audio_out_gain", "raw_context", "context_source", "colour_neurons",
                    "audio_token_mlp", "video_token_mlp", "audio_final_adaln", "dwd_norm_scale", "dwd_rgb_fold",
                    "text_attn_boost", "audio_first", "audio_post", "chain_overlap_stab",
                    "split_b46_lora", "dwd_norm_shift_scale", "dwd_norm_var_scale", "dwd_rgb_matrix"}
    if bad:
        raise ValueError(f"pih3_adapter_json: unknown keys {sorted(bad)}")
    out = {}
    if "strength" in o:
        out["strength"] = float(o["strength"])
    if o.get("blocks") not in (None, ""):
        idx = set()
        for part in str(o["blocks"]).split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-"))
                idx.update(range(lo, hi + 1))
            elif part:
                idx.add(int(part))
        out["blocks"] = sorted(idx)
    for k in ("keep_base_audio_out", "keep_base_final_layer"):
        if o.get(k):
            out[k] = True
    if o.get("final_layer_mix") is not None:
        out["final_layer_mix"] = min(1.0, max(0.0, float(o["final_layer_mix"])))
    if o.get("final_layer_mix_parts") is not None:
        parts = o["final_layer_mix_parts"]
        if isinstance(parts, str):
            parts = [x.strip() for x in parts.split(",") if x.strip()]
        badp = set(parts) - set(FINAL_LAYER_PARTS)
        if badp or not parts:
            raise ValueError(f"pih3_adapter_json: final_layer_mix_parts must be a non-empty subset of {list(FINAL_LAYER_PARTS)}")
        out["final_layer_mix_parts"] = sorted(set(parts))
    if o.get("pre_loras"):
        pl = []
        for item in o["pre_loras"]:
            if isinstance(item, dict):
                f, st, br = item.get("file"), item.get("strength", 1.0), item.get("blocks")
            else:
                f, st, br = item[0], (item[1] if len(item) > 1 else 1.0), (item[2] if len(item) > 2 else None)
            if not f:
                raise ValueError("pih3_adapter_json: pre_loras entries need a LoRA file")
            pl.append([str(f), float(st)] + ([str(br)] if br else []))
        out["pre_loras"] = pl
    if o.get("audio_out_gain") is not None:
        g = float(o["audio_out_gain"])
        if not 0.1 <= g <= 10.0:
            raise ValueError("pih3_adapter_json: audio_out_gain must be in [0.1, 10]")
        out["audio_out_gain"] = g
    if o.get("adapter_blend") is not None:
        ab = o["adapter_blend"]
        if not isinstance(ab, dict) or not str(ab.get("file") or "").strip():
            raise ValueError("pih3_adapter_json: adapter_blend needs an object with a 'file' (the other pi-H3 adapter in the loras folder)")
        badb = set(ab) - {"file", "mix", "blocks", "nonblock", "modules", "audio_rows", "row_parts", "neurons"}
        if badb:
            raise ValueError(f"pih3_adapter_json: adapter_blend unknown keys {sorted(badb)}")
        mix = float(ab.get("mix", 0.0))
        if not 0.0 <= mix <= 1.0:
            raise ValueError("pih3_adapter_json: adapter_blend.mix must be in [0, 1]")
        idx = set()
        for part in str(ab.get("blocks") or "0-49").split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-"))
                idx.update(range(lo, hi + 1))
            elif part:
                idx.add(int(part))
        if not idx or min(idx) < 0 or max(idx) > 49:
            raise ValueError("pih3_adapter_json: adapter_blend.blocks must name blocks within 0-49")
        mods = sorted(set(str(x) for x in (ab.get("modules") or [])))
        out["adapter_blend"] = {"file": str(ab["file"]).strip(), "mix": mix, "blocks": sorted(idx),
                                "nonblock": bool(ab.get("nonblock")) or idx == set(range(50))}
        if mods:
            out["adapter_blend"]["modules"] = mods   # substrings of the layer name, e.g. ["mlp.fc1", "attn.qkv_proj"]
        if ab.get("neurons"):
            nn = dict(ab["neurons"])
            if not nn.get("map"):
                raise ValueError("pih3_adapter_json: adapter_blend.neurons.map (an activation_probe file name) is required")
            out["adapter_blend"]["neurons"] = {"map": str(nn["map"]), "top": float(nn.get("top", 0.05)),
                                               "ratio_min": float(nn.get("ratio_min", 4.0))}
        if ab.get("audio_rows"):
            rp = sorted(set(ab.get("row_parts") or ["shift", "scale", "gate"]))
            if not set(rp) <= {"shift", "scale", "gate"}:
                raise ValueError("pih3_adapter_json: adapter_blend.row_parts must be a subset of shift, scale, gate")
            out["adapter_blend"]["audio_rows"] = rp   # blend ONLY the audio-modality rows of block adaln_proj; nothing else
    if o.get("block_strength"):
        bs = {}
        for rng, fac in dict(o["block_strength"]).items():
            for part in str(rng).split(","):
                part = part.strip()
                if "-" in part:
                    lo, hi = (int(x) for x in part.split("-"))
                    for i in range(lo, hi + 1):
                        bs[i] = float(fac)
                elif part:
                    bs[int(part)] = float(fac)
        out["block_strength"] = {str(k): bs[k] for k in sorted(bs)}
    if o.get("audio_channel_mix") is not None:
        acm = dict(o["audio_channel_mix"])
        k = int(acm.get("k", 256)); mix = min(1.0, max(-1.0, float(acm.get("mix", 0.0))))   # < 0 extrapolates past the base
        if k < 1:
            raise ValueError("pih3_adapter_json: audio_channel_mix.k must be >= 1")
        out["audio_channel_mix"] = {"k": k, "mix": mix, "parts": sorted(set(acm.get("parts", ["shift", "scale"])))}
    if o.get("audio_lora_mask") is not None:
        alm = dict(o["audio_lora_mask"])
        out["audio_lora_mask"] = {"k": int(alm.get("k", 512)), "blocks": str(alm.get("blocks", "17-49")),
                                  "factor": float(alm.get("factor", 0.0)),
                                  "layers": sorted(set(alm.get("layers", ["attn.out_proj", "mlp.fc2"])))}
    if o.get("activation_probe") is not None:
        out_name = str(dict(o["activation_probe"]).get("out") or "")
        if not out_name or out_name != os.path.basename(out_name.replace("\\", "/")) or not out_name.endswith(".json"):
            raise ValueError("pih3_adapter_json: activation_probe.out must be a plain file name ending in .json")
        out["activation_probe"] = {"out": out_name}
    if o.get("audio_neuron_mask") is not None:
        anm = dict(o["audio_neuron_mask"])
        if not anm.get("map"):
            raise ValueError("pih3_adapter_json: audio_neuron_mask.map (an activation_probe file name) is required")
        top = float(anm.get("top", 0.05))
        if not 0.0 < top <= 1.0:
            raise ValueError("pih3_adapter_json: audio_neuron_mask.top must be in (0, 1]")
        out["audio_neuron_mask"] = {"map": str(anm["map"]), "top": top, "ratio_min": float(anm.get("ratio_min", 4.0)),
                                    "blocks": str(anm.get("blocks", "17-49")), "factor": float(anm.get("factor", 0.0))}
    if o.get("audio_neuron_full") is not None:
        anf = dict(o["audio_neuron_full"])
        if not anf.get("map"):
            raise ValueError("pih3_adapter_json: audio_neuron_full.map (an activation_probe file name) is required")
        out["audio_neuron_full"] = {"map": str(anf["map"]), "top": float(anf.get("top", 0.05)), "ratio_min": float(anf.get("ratio_min", 4.0)),
                                    "blocks": str(anf.get("blocks", "46-49")), "mix": min(1.0, max(-1.0, float(anf.get("mix", 0.0))))}
        if anf.get("colour_drop") is not None:
            cd = dict(anf["colour_drop"])
            out["audio_neuron_full"]["colour_drop"] = {"dirs": str(cd.get("dirs", "colour_dirs3.json")),
                                                       "frac": min(1.0, max(0.0, float(cd.get("frac", 0.25)))),
                                                       "weight": str(cd.get("weight", "video"))}
    if o.get("colour_neurons") is not None:
        cn = o["colour_neurons"]
        cn = cn if isinstance(cn, list) else [cn]
        out["colour_neurons"] = []
        for c in cn:
            c = dict(c)
            if not c.get("map"):
                raise ValueError("pih3_adapter_json: colour_neurons.map (an activation_probe file name) is required")
            if c.get("dir", "chroma") not in ("chroma", "dark", "sat"):
                raise ValueError("pih3_adapter_json: colour_neurons.dir must be chroma, dark or sat")
            out["colour_neurons"].append({"map": str(c["map"]), "dirs": str(c.get("dirs", "colour_dirs3.json")),
                                          "dir": str(c.get("dir", "chroma")), "sign": 1.0 if float(c.get("sign", 1)) >= 0 else -1.0,
                                          "top": min(1.0, max(0.0, float(c.get("top", 0.02)))), "blocks": str(c.get("blocks", "30-49")),
                                          "mix": max(-4.0, min(4.0, float(c.get("mix", 0.0)))), "factor": max(-4.0, min(4.0, float(c.get("factor", 0.0)))),
                                          "weight": str(c.get("weight", "video")),
                                          "video_ratio_min": float(c.get("video_ratio_min", 2.0))})
    if o.get("audio_mod_mix") is not None:
        amm = dict(o["audio_mod_mix"])
        parts = sorted(set(amm.get("parts", ["shift", "scale", "gate"])))
        if set(parts) - {"shift", "scale", "gate"}:
            raise ValueError("pih3_adapter_json: audio_mod_mix.parts must be a subset of shift, scale, gate")
        out["audio_mod_mix"] = {"blocks": str(amm.get("blocks", "0-49")), "mix": min(1.0, max(-1.0, float(amm.get("mix", 0.0)))),   # < 0 extrapolates past the base
                                "parts": parts}
    if o.get("mod_edits") is not None:
        eds = o["mod_edits"] if isinstance(o["mod_edits"], list) else [o["mod_edits"]]
        outl = []
        for ed in eds:
            ed = dict(ed)
            modality = str(ed.get("modality", "text"))
            if modality not in MOD_TAGS:
                raise ValueError("pih3_adapter_json: mod_edits.modality must be one of video, text, audio")
            parts = sorted(set(ed.get("parts", ["shift", "scale", "gate"])))
            if set(parts) - {"shift", "scale", "gate"}:
                raise ValueError("pih3_adapter_json: mod_edits.parts must be a subset of shift, scale, gate")
            outl.append({"modality": modality, "blocks": str(ed.get("blocks", "0-49")), "parts": parts,
                         "mix": min(1.0, max(-4.0, float(ed.get("mix", 1.0)))),   # 1 = adapter, 0 = base, < 0 past the base (to -4)
                         "gain": max(0.0, min(4.0, float(ed.get("gain", 1.0)))),  # multiplies the selected rows after the blend
                         "chroma": _parse_chroma(ed.get("chroma"))})
        out["mod_edits"] = outl
    for _tk in ("audio_token_mlp", "video_token_mlp"):
        if o.get(_tk) is not None:
            atm = dict(o[_tk])
            bad_atm = set(atm) - {"blocks", "mix", "sigma_max"}
            if bad_atm:
                raise ValueError(f"pih3_adapter_json: {_tk} unknown keys {sorted(bad_atm)}")
            blk_str = str(atm.get("blocks", "46-49"))
            idx = set()
            for part in blk_str.split(","):
                part = part.strip()
                if "-" in part:
                    lo, hi = (int(x) for x in part.split("-"))
                    idx.update(range(lo, hi + 1))
                elif part:
                    idx.add(int(part))
            if not idx or min(idx) < 0 or max(idx) > 49:
                raise ValueError(f"pih3_adapter_json: {_tk}.blocks must name blocks within 0-49")
            mix = min(1.0, max(-2.0, float(atm.get("mix", 0.0))))
            sigma_max = float(atm.get("sigma_max", 1.0))
            if not 0.0 < sigma_max <= 1.0:
                raise ValueError(f"pih3_adapter_json: {_tk}.sigma_max must be in (0, 1]")
            out[_tk] = {"blocks": blk_str, "mix": mix, "sigma_max": sigma_max}
    if o.get("audio_final_adaln") is not None:
        afa = dict(o["audio_final_adaln"])
        bad_afa = set(afa) - {"mix", "parts", "sigma_max"}
        if bad_afa:
            raise ValueError(f"pih3_adapter_json: audio_final_adaln unknown keys {sorted(bad_afa)}")
        mix = min(1.0, max(-2.0, float(afa.get("mix", 0.0))))
        parts = afa.get("parts", ["shift", "scale"])
        if isinstance(parts, str):
            parts = [x.strip() for x in parts.split(",") if x.strip()]
        badp = set(parts) - {"shift", "scale"}
        if badp or not parts:
            raise ValueError("pih3_adapter_json: audio_final_adaln.parts must be a non-empty subset of ['shift', 'scale']")
        sigma_max = float(afa.get("sigma_max", 1.0))
        if not 0.0 < sigma_max <= 1.0:
            raise ValueError("pih3_adapter_json: audio_final_adaln.sigma_max must be in (0, 1]")
        out["audio_final_adaln"] = {"mix": mix, "parts": sorted(set(parts)), "sigma_max": sigma_max}
    if o.get("dwd_norm_scale") is not None:
        dns = float(o["dwd_norm_scale"])
        if not 0.1 < dns <= 2.0:
            raise ValueError("pih3_adapter_json: dwd_norm_scale must be in (0.1, 2.0]")
        out["dwd_norm_scale"] = dns
    if o.get("dwd_rgb_fold") is not None:
        drf = dict(o["dwd_rgb_fold"])
        bad_drf = set(drf) - {"contrast", "lift", "sat"}
        if bad_drf:
            raise ValueError(f"pih3_adapter_json: dwd_rgb_fold unknown keys {sorted(bad_drf)}")
        contrast = float(drf.get("contrast", 1.0))
        lift = float(drf.get("lift", 0.0))
        sat = float(drf.get("sat", 1.0))
        if not 0.2 <= contrast <= 2.0:
            raise ValueError("pih3_adapter_json: dwd_rgb_fold.contrast must be in [0.2, 2.0]")
        if not -0.5 <= lift <= 0.5:
            raise ValueError("pih3_adapter_json: dwd_rgb_fold.lift must be in [-0.5, 0.5]")
        if not 0.0 <= sat <= 2.0:
            raise ValueError("pih3_adapter_json: dwd_rgb_fold.sat must be in [0.0, 2.0]")
        out["dwd_rgb_fold"] = {"contrast": contrast, "lift": lift, "sat": sat}
    if "split_b46_lora" in o and o["split_b46_lora"] is not None and o["split_b46_lora"] is not False:
        sb = o["split_b46_lora"]
        if sb is True:
            out["split_b46_lora"] = True
        elif isinstance(sb, str) and sb.strip():
            out["split_b46_lora"] = sb.strip()
        else:
            raise ValueError("pih3_adapter_json: split_b46_lora must be true or a LoRA file name under the loras folder")
    for _dk in ("dwd_norm_shift_scale", "dwd_norm_var_scale"):
        if o.get(_dk) is not None:
            _dv = o[_dk]
            if isinstance(_dv, bool) or not isinstance(_dv, (int, float)) or not math.isfinite(float(_dv)) or not 0.0 <= float(_dv) <= 2.0:
                raise ValueError(f"pih3_adapter_json: {_dk} must be a number in [0, 2]")
            out[_dk] = float(_dv)
    if o.get("dwd_rgb_matrix") is not None:
        drm = o["dwd_rgb_matrix"]
        if not isinstance(drm, dict):
            raise ValueError("pih3_adapter_json: dwd_rgb_matrix must be an object")
        bad_drm = set(drm) - {"M", "d", "equalize_first_frame"}
        if bad_drm:
            raise ValueError(f"pih3_adapter_json: dwd_rgb_matrix unknown keys {sorted(bad_drm)}")

        def _drm_nums(vals):
            if not isinstance(vals, (list, tuple)):
                return None
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in vals):
                return None
            return [float(v) for v in vals]
        m_in = drm.get("M")
        if m_in is None:
            m_out = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        else:
            rows = [_drm_nums(r) for r in m_in] if isinstance(m_in, (list, tuple)) else None
            if rows is None or len(rows) != 3 or any(r is None or len(r) != 3 for r in rows):
                raise ValueError("pih3_adapter_json: dwd_rgb_matrix.M must be a 3x3 list of finite numbers")
            m_out = rows
        d_in = drm.get("d")
        if d_in is None:
            d_out = [0.0, 0.0, 0.0]
        else:
            d_out = _drm_nums(d_in)
            if d_out is None or len(d_out) != 3:
                raise ValueError("pih3_adapter_json: dwd_rgb_matrix.d must be a list of 3 finite numbers")
        eq = drm.get("equalize_first_frame", False)
        if not isinstance(eq, bool):
            raise ValueError("pih3_adapter_json: dwd_rgb_matrix.equalize_first_frame must be a boolean")
        out["dwd_rgb_matrix"] = {"M": m_out, "d": d_out, "equalize_first_frame": eq}
    if o.get("text_attn_boost") is not None:
        tab = dict(o["text_attn_boost"])
        bad_tab = set(tab) - {"blocks", "k_scale", "v_scale", "sigma_min"}
        if bad_tab:
            raise ValueError(f"pih3_adapter_json: text_attn_boost unknown keys {sorted(bad_tab)}")
        blk_str = str(tab.get("blocks", "0-20"))
        idx = set()
        for part in blk_str.split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-"))
                idx.update(range(lo, hi + 1))
            elif part:
                idx.add(int(part))
        if not idx or min(idx) < 0 or max(idx) > 49:
            raise ValueError("pih3_adapter_json: text_attn_boost.blocks must name blocks within 0-49")
        k_scale = float(tab.get("k_scale", 1.15))
        v_scale = float(tab.get("v_scale", 1.0))
        sigma_min = float(tab.get("sigma_min", 0.85))
        if not 0.2 <= k_scale <= 3.0:
            raise ValueError("pih3_adapter_json: text_attn_boost.k_scale must be in [0.2, 3.0]")
        if not 0.2 <= v_scale <= 3.0:
            raise ValueError("pih3_adapter_json: text_attn_boost.v_scale must be in [0.2, 3.0]")
        if not 0.0 <= sigma_min <= 1.0:
            raise ValueError("pih3_adapter_json: text_attn_boost.sigma_min must be in [0.0, 1.0]")
        out["text_attn_boost"] = {"blocks": blk_str, "k_scale": k_scale, "v_scale": v_scale, "sigma_min": sigma_min}
    if "raw_context" in o:
        out["raw_context"] = bool(o["raw_context"])
    if "context_source" in o:
        if o["context_source"] not in PIH3_CONTEXT_SOURCES:
            raise ValueError(f"pih3_adapter_json: context_source must be one of {list(PIH3_CONTEXT_SOURCES)}, got {o['context_source']!r}")
        out["context_source"] = o["context_source"]
    if "chain_overlap_stab" in o:
        out["chain_overlap_stab"] = parse_chain_overlap_stab(o["chain_overlap_stab"])
    _af_on = o.get("audio_first") not in (None, False)
    _ap_on = o.get("audio_post") not in (None, False)
    if _af_on and _ap_on:
        raise ValueError("pih3_adapter_json: audio_first and audio_post cannot both be enabled")
    if _af_on:
        out["audio_first"] = parse_pih3_audio_first(o["audio_first"])
    if _ap_on:
        out["audio_post"] = parse_pih3_audio_post(o["audio_post"])
    return out


def mask_pih3_audio_loras(adapter_sd, audio_w, k, blocks, factor, layers):
    """audio_lora_mask: the adapter's LoRA up-projections (lora_B, one row per residual channel) of attn.out_proj / mlp.fc2
    in the given blocks are scaled by `factor` on the k audio-dominant residual channels (ranked by base audio_out vs the
    adapter's video_out column norms), so the adapter cannot write its changes into the audio channels there."""
    import torch
    vk = [x for x in adapter_sd if x.endswith("final_layer.video_out.weight")]
    video_w = adapter_sd[vk[0]] if vk else None
    if video_w is None:
        raise ValueError("audio_lora_mask: adapter has no final_layer.video_out to rank channels")
    if hasattr(video_w, "dequantize"): video_w = video_w.dequantize()
    a = audio_w.float().norm(dim=0); v = video_w.float().to(audio_w.device).norm(dim=0)
    idx = ((a / a.sum()) / (v / v.sum() + 1e-12)).topk(int(k)).indices
    sel = set()
    for part in str(blocks).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-")); sel.update(range(lo, hi + 1))
        elif part:
            sel.add(int(part))
    n = 0
    for key in list(adapter_sd):
        m = re.match(r"blocks\.(\d+)\.(.+)\.lora_B\.weight$", key)
        if not m or int(m.group(1)) not in sel or m.group(2) not in layers:
            continue
        w = adapter_sd[key].float().clone()
        if w.shape[0] != a.shape[0]:
            continue
        w[idx.to(w.device)] *= factor
        adapter_sd[key] = w.to(adapter_sd[key].dtype); n += 1
    return n


def select_audio_neurons(audio_mean, video_mean, top, ratio_min, eps=1e-6):
    """audio_neuron_mask: the fc2-input neurons whose mean |activation| on audio tokens is at least ratio_min x that on video
    tokens, strongest ratio first, capped at the top `top` fraction of all neurons. Returns the sorted neuron indices."""
    n = len(audio_mean)
    ratios = [(audio_mean[j] / (video_mean[j] + eps), j) for j in range(n)]
    cand = sorted((r for r in ratios if r[0] >= ratio_min), reverse=True)[:int(top * n)]
    return sorted(j for _, j in cand)


def _chroma_vector(patched, dirs):
    """Per hidden channel, how much a unit push on it moves the video latent along the colour (saturation) direction through
    the final layer: cv = d_chroma . U, U = video_out columns summed over the 2x2 patch x the final RMSNorm gain (see
    chroma_channels). Signed, [hidden]."""
    import json as _json
    import torch
    import folder_paths
    with open(os.path.join(folder_paths.get_output_directory(), "activation_probe", dirs)) as fh:
        d = _json.load(fh)
    dc = torch.tensor(d["d_chroma"], dtype=torch.float32); dc = dc / dc.norm()
    W = _effective_weight(patched, "diffusion_model.final_layer.video_out.weight").cpu()
    g = _effective_weight(patched, "diffusion_model.final_layer.norm.weight").cpu()
    c = dc.numel()
    U = W[: c * 4].reshape(c, 4, -1).sum(1) * g.unsqueeze(0)
    return dc @ U


def _drop_colour_neurons(patched, key, idx, mix, video_mean, cv, cfg, n):
    """audio_neuron_full.colour_drop (2026-12-03 dissection): of the selected audio neurons, drop the fraction whose EDIT moves
    colour most. Score_j = |cv . delta_j| x (video_mean_j if weight == "video"), delta_j = the change the blend makes to fc2
    column j = (1-mix)(base_j - adapter_j). Returns (kept indices, dropped indices, colour share dropped)."""
    import comfy.utils, torch
    dm = patched.model.diffusion_model
    for entry in patched.patches.get(key, []):
        p = entry[1]
        if isinstance(p, tuple) and len(p) == 2 and p[0] == "set":
            ad = p[1][0].float().cpu()
            base = comfy.utils.get_attr(dm, key[len("diffusion_model."):])
            if hasattr(base, "dequantize"): base = base.dequantize()
            base = base.float().cpu()
            t = torch.tensor(idx)
            delta = (1 - mix) * (base[:, t] - ad[:, t])  # [hidden, k]
            score = (cv.unsqueeze(1) * delta).sum(0).abs()
            if cfg["weight"] == "video":
                score = score * torch.tensor([video_mean[j] for j in idx], dtype=torch.float32)
            elif cfg["weight"] == "random":  # control: drop the same fraction at random (seeded per block)
                score = torch.rand(len(idx), generator=torch.Generator().manual_seed(1000 + n))
            k = int(round(cfg["frac"] * len(idx)))
            order = torch.argsort(score, descending=True)
            drop = set(int(t[i]) for i in order[:k])
            share = float(score[order[:k]].sum() / (score.sum() + 1e-12))
            return [j for j in idx if j not in drop], sorted(drop), share
    return idx, [], 0.0


def blend_pih3_full_neurons(patched, probe_map, top, ratio_min, blocks, mix, colour_drop=None):
    """audio_neuron_full: for blocks where the adapter REPLACES the MLP weights ('set' patches, blocks 46-49 in the 2-step
    adapter), blend the audio-specialist neurons back toward the base: fc1 rows j and j+ffn, fc2 column j ->
    mix*adapter + (1-mix)*base. Other neurons keep the adapter's weights."""
    import comfy.utils, torch
    sel = set()
    for part in str(blocks).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-")); sel.update(range(lo, hi + 1))
        elif part:
            sel.add(int(part))
    dm = patched.model.diffusion_model; done = {}; cv = None
    for n in sorted(sel):
        bm = probe_map.get("blocks", {}).get(str(n))
        if not bm:
            continue
        idx = select_audio_neurons(bm["audio_mean"], bm["video_mean"], top, ratio_min)
        if not idx:
            continue
        if colour_drop and colour_drop["frac"] > 0:
            if cv is None:
                cv = _chroma_vector(patched, colour_drop["dirs"])
            idx, dropped, share = _drop_colour_neurons(patched, f"diffusion_model.blocks.{n}.mlp.fc2.weight", idx, mix,
                                                       bm["video_mean"], cv, colour_drop, n)
            _LOG.info("pi-H3: audio_neuron_full block %d colour_drop %s: dropped %d neurons (%.0f%% of the edit's colour score)",
                      n, colour_drop, len(dropped), 100 * share)
            if not idx:
                continue
        ffn = len(bm["audio_mean"]); touched = 0
        for layer, axis in (("mlp.fc1.weight", 0), ("mlp.fc2.weight", 1)):
            key = f"diffusion_model.blocks.{n}.{layer}"
            for i, entry in enumerate(patched.patches.get(key, [])):
                p = entry[1]
                if not (isinstance(p, tuple) and len(p) == 2 and p[0] == "set"):
                    continue
                ad = p[1][0]; base = comfy.utils.get_attr(dm, key[len("diffusion_model."):])
                if hasattr(base, "dequantize"): base = base.dequantize()
                base = base.float().to(ad.device); new = ad.float().clone()
                t = torch.tensor(idx, device=ad.device)
                if axis == 0:
                    rows = torch.cat([t, t + ffn]) if new.shape[0] == 2 * ffn else t
                    new[rows] = mix * new[rows] + (1 - mix) * base[rows]
                else:
                    new[:, t] = mix * new[:, t] + (1 - mix) * base[:, t]
                patched.patches[key][i] = (entry[0], ("set", (new.to(ad.dtype),))) + tuple(entry[2:])
                touched += 1
        if touched:
            done[n] = len(idx)
    _LOG.info("pi-H3: audio_neuron_full blocks %s mix=%.2f neurons per block %s", blocks, mix, done)
    return done


def _parse_block_set(blocks):
    sel = set()
    for part in str(blocks).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-")); sel.update(range(lo, hi + 1))
        elif part:
            sel.add(int(part))
    return sel


def _colour_vector(video_out_w, norm_w, dirs, which):
    """Per hidden channel, the signed push of a unit hidden value along a latent colour direction through the final layer:
    d . U, U = video_out columns summed over the 2x2 patch x final RMSNorm gain. which: chroma (desaturate, brightness removed),
    sat (desaturate), dark (darken); all from colour_dirs.py, as (edited - original) so +d = LESS saturated / darker."""
    import json as _json
    import torch
    import folder_paths
    with open(os.path.join(folder_paths.get_output_directory(), "activation_probe", dirs)) as fh:
        d = _json.load(fh)
    v = torch.tensor(d["d_" + which], dtype=torch.float32); v = v / v.norm()
    c = v.numel()
    U = video_out_w.float().cpu()[: c * 4].reshape(c, 4, -1).sum(1) * norm_w.float().cpu().unsqueeze(0)
    return v @ U


def _colour_scores(delta, cv, video_mean, cfg, audio_mean=None):
    """colour_neurons score per neuron j: sign x (cv . delta_j) x video_mean_j (weight 'video') or without the weight ('none').
    Positive = the adapter's change to neuron j's output pushes along sign x the direction."""
    import torch
    score = cfg["sign"] * (cv.unsqueeze(1) * delta).sum(0)
    if cfg["weight"] == "video":
        score = score * torch.tensor(video_mean, dtype=torch.float32)
    r = cfg.get("video_ratio_min", 0.0)
    if audio_mean is not None and r > 0:
        # video-specialist neurons only: a neuron that also fires on audio tokens carries sound (editing those invented speech,
        # founder 2026-12-03 on kunoichi)
        vm = torch.tensor(video_mean, dtype=torch.float32); am = torch.tensor(audio_mean, dtype=torch.float32)
        score = torch.where(vm >= r * am, score, torch.full_like(score, -1e30))
    return score


def _pick_colour_neurons(score, top):
    import torch
    k = int(round(top * score.numel()))
    if k <= 0:
        return []
    order = torch.argsort(score, descending=True)[:k]
    return sorted(int(j) for j in order if float(score[j]) > 0)


def colour_neurons_lora(adapter_sd, model, cfg):
    """colour_neurons, LoRA blocks (founder 2026-12-03, 1.5 saturation/contrast): per block, score each MLP neuron by how much
    the adapter's LoRA change to its fc2 output column (lora_B @ lora_A[:, j]) pushes the video latent along the chosen colour
    direction (final layer from the adapter when it ships one), weighted by its mean video activation; scale the top fraction's
    fc2.lora_A column by `factor` (0 = that neuron's output keeps the base's weights). Returns {block: n}."""
    import json as _json
    import comfy.utils
    import folder_paths
    with open(os.path.join(folder_paths.get_output_directory(), "activation_probe", cfg["map"])) as fh:
        pm_all = _json.load(fh)["blocks"]
    vo = adapter_sd.get("final_layer.video_out.weight"); nw = adapter_sd.get("final_layer.norm.weight")
    dm = model.model.diffusion_model
    if vo is None:
        vo = comfy.utils.get_attr(dm, "final_layer.video_out.weight")
    if nw is None:
        nw = comfy.utils.get_attr(dm, "final_layer.norm.weight")
    vo = vo.dequantize() if hasattr(vo, "dequantize") else vo
    nw = nw.dequantize() if hasattr(nw, "dequantize") else nw
    cv = _colour_vector(vo, nw, cfg["dirs"], cfg["dir"])
    done = {}
    for n in sorted(_parse_block_set(cfg["blocks"])):
        kb, ka = f"blocks.{n}.mlp.fc2.lora_B.weight", f"blocks.{n}.mlp.fc2.lora_A.weight"
        pm = pm_all.get(str(n))
        if pm is None or kb not in adapter_sd or ka not in adapter_sd:
            continue
        b, a = adapter_sd[kb].float().cpu(), adapter_sd[ka].float().cpu()
        if a.shape[1] != len(pm["video_mean"]):
            raise ValueError(f"colour_neurons: block {n} fc2.lora_A {tuple(a.shape)} does not match the probe map")
        idx = _pick_colour_neurons(_colour_scores(b @ a, cv, pm["video_mean"], cfg, pm.get("audio_mean")), cfg["top"])
        done[n] = len(idx)
        if idx:
            a0 = adapter_sd[ka]; a2 = a0.float().clone()
            a2[:, a2.new_tensor(idx).long()] *= cfg["factor"]
            adapter_sd[ka] = a2.to(a0.dtype)
    _LOG.info("pi-H3: colour_neurons (LoRA blocks) %s: per block %s", cfg, done)
    return done


def colour_neurons_full(patched, cfg):
    """colour_neurons, full-weight blocks (the adapter's 'set' fc2, blocks 46-49 in 1.5): same score with delta = adapter -
    base fc2 column; the top fraction's fc2 column -> mix*adapter + (1-mix)*base (fc1 untouched). Returns {block: n}."""
    import json as _json
    import comfy.utils, torch
    import folder_paths
    with open(os.path.join(folder_paths.get_output_directory(), "activation_probe", cfg["map"])) as fh:
        pm_all = _json.load(fh)["blocks"]
    cv = _colour_vector(_effective_weight(patched, "diffusion_model.final_layer.video_out.weight"),
                        _effective_weight(patched, "diffusion_model.final_layer.norm.weight"), cfg["dirs"], cfg["dir"])
    dm = patched.model.diffusion_model; done = {}
    for n in sorted(_parse_block_set(cfg["blocks"])):
        key = f"diffusion_model.blocks.{n}.mlp.fc2.weight"; pm = pm_all.get(str(n))
        if pm is None:
            continue
        for i, entry in enumerate(patched.patches.get(key, [])):
            p = entry[1]
            if not (isinstance(p, tuple) and len(p) == 2 and p[0] == "set"):
                continue
            ad = p[1][0]; base = comfy.utils.get_attr(dm, key[len("diffusion_model."):])
            if hasattr(base, "dequantize"): base = base.dequantize()
            base = base.float().to(ad.device); new = ad.float().clone()
            idx = _pick_colour_neurons(_colour_scores((new - base).cpu(), cv, pm["video_mean"], cfg, pm.get("audio_mean")), cfg["top"])
            done[n] = len(idx)
            if idx:
                t = torch.tensor(idx, device=new.device)
                new[:, t] = cfg["mix"] * new[:, t] + (1 - cfg["mix"]) * base[:, t]
                patched.patches[key][i] = (entry[0], ("set", (new.to(ad.dtype),))) + tuple(entry[2:])
    _LOG.info("pi-H3: colour_neurons (full blocks) %s: per block %s", cfg, done)
    return done


def mask_pih3_audio_neurons(adapter_sd, probe_map, top, ratio_min, blocks, factor):
    """audio_neuron_mask: for each block in `blocks` that carries LoRA tensors (blocks with full 'set' weights are skipped),
    scale the adapter's LoRA for the audio-dominant MLP neurons by `factor`. The MLP is swiglu: fc1 emits 2*ffn rows (gate
    j, up j + ffn) and fc2 reads ffn columns, so neuron j is rows j and j+ffn of fc1.lora_B and column j of fc2.lora_A.
    Returns {block: n_selected}."""
    sel = set()
    for part in str(blocks).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-")); sel.update(range(lo, hi + 1))
        elif part:
            sel.add(int(part))
    done = {}
    for n in sorted(sel):
        pm = probe_map["blocks"].get(str(n))
        kb, ka = f"blocks.{n}.mlp.fc1.lora_B.weight", f"blocks.{n}.mlp.fc2.lora_A.weight"
        if pm is None or kb not in adapter_sd or ka not in adapter_sd:
            continue
        idx = select_audio_neurons(pm["audio_mean"], pm["video_mean"], top, ratio_min)
        done[n] = len(idx)
        if not idx:
            continue
        b, a = adapter_sd[kb], adapter_sd[ka]
        ffn = a.shape[1]
        if b.shape[0] != 2 * ffn or len(pm["audio_mean"]) != ffn:
            raise ValueError(f"audio_neuron_mask: block {n} shapes do not match the probe map (fc1.lora_B {tuple(b.shape)}, "
                             f"fc2.lora_A {tuple(a.shape)}, map {len(pm['audio_mean'])} neurons)")
        t = b.new_tensor(idx, dtype=b.new_zeros(0, dtype=b.dtype).long().dtype)
        b2 = b.float().clone(); a2 = a.float().clone()
        b2[t] *= factor; b2[t + ffn] *= factor; a2[:, t] *= factor
        adapter_sd[kb] = b2.to(b.dtype); adapter_sd[ka] = a2.to(a.dtype)
    return done


class Pih3ActivationProbe:
    """activation_probe: per block and MLP neuron j, the mean |silu(gate_j) * up_j| (the input of fc2) over audio tokens and over
    video tokens, accumulated in fp32 on the GPU across every forward while installed. The token modality is read from the
    block's mod_segments (mod_row % 3: video 0, text 1, audio 2). Hooks fc1 (the fused swiglu does not call fc2.forward).
    A hook never raises: any problem is logged once and the probe switches itself off (its map is then not written), and
    shapes are checked on the CPU (tensor metadata, no sync) before any GPU indexing."""
    CHUNK = 2048

    @staticmethod
    def _outside_malloc_graph():
        """ComfyUI's dynamic-VRAM loader (comfy-aimdo) records every GPU allocation of a block's forward into a malloc graph and
        replays it on later steps. Allocations a hook adds there (and accumulators that outlive the block) are not part of the
        recording, so they must be made with the graph paused, the way comfy_kitchen does it (set_allocation_context)."""
        try:
            import comfy.model_prefetch as mp
            return mp.pause_malloc_graph()
        except (ImportError, AttributeError):
            return contextlib.nullcontext()

    def __init__(self):
        self.sums, self.counts, self.handles, self.tags = {}, {}, [], None
        self.disabled = None

    def install(self, diffusion_model):
        for n, block in enumerate(diffusion_model.blocks):
            self.handles.append(block.register_forward_pre_hook(self._pre, with_kwargs=True))
            self.handles.append(block.mlp.fc1.register_forward_hook(self._fc1(n)))

    def _fail(self, where, exc):
        if self.disabled is None:
            self.disabled = f"{where}: {type(exc).__name__}: {exc}"
            _LOG.warning("pi-H3 activation_probe disabled for the rest of the clip (%s); sampling continues unprobed", self.disabled)

    def _pre(self, module, args, kwargs):
        if self.disabled:
            return None
        try:
            with self._outside_malloc_graph():
                self._set_tags(args, kwargs)
        except Exception as exc:
            self._fail("mod_segments", exc)
        return None

    def _set_tags(self, args, kwargs):
        import torch
        segs = args[2] if len(args) > 2 else kwargs["mod_segments"]
        x = args[0] if args else kwargs["x"]
        if x.dim() != 2:
            raise ValueError(f"expected a 2-D [tokens, hidden] stream, got shape {tuple(x.shape)}")
        n = int(x.shape[0])
        plan = []
        for a, b, row in segs:
            a, b = int(a), int(b)
            if not 0 <= a <= b <= n:
                raise ValueError(f"mod segment ({a}, {b}) outside the {n}-token stream")
            if torch.is_tensor(row):
                if row.dim() != 1 or int(row.shape[0]) != b - a:
                    raise ValueError(f"per-token mod rows {tuple(row.shape)} for a {b - a}-token segment")
                plan.append((a, b, (row % 3).to(torch.int8)))
            else:
                plan.append((a, b, int(row) % 3))
        tags = torch.full((n,), 1, dtype=torch.int8, device=x.device)
        for a, b, t in plan:
            tags[a:b] = t
        self.tags = tags

    def _fc1(self, n):
        def hook(module, inputs, output):
            if self.disabled:
                return None
            try:
                import torch
                if not torch.is_tensor(output) or type(output) is not torch.Tensor or output.dim() < 2 or output.shape[-1] % 2:
                    raise ValueError(f"unexpected fc1 output {type(output).__name__} {getattr(output, 'shape', None)}")
                y = output.reshape(-1, output.shape[-1])
                ffn = int(y.shape[-1]) // 2
                tags = self.tags
                if tags is None or int(tags.shape[0]) != int(y.shape[0]):
                    raise ValueError(f"block {n}: fc1 saw {int(y.shape[0])} token rows, mod_segments cover "
                                     f"{None if tags is None else int(tags.shape[0])} (a chunked or repacked MLP call)")
                with torch.no_grad(), self._outside_malloc_graph():
                    if n not in self.sums:
                        self.sums[n] = torch.zeros(2, ffn, dtype=torch.float32, device=y.device)
                        self.counts[n] = torch.zeros(2, dtype=torch.float32, device=y.device)
                    for c in range(0, int(y.shape[0]), self.CHUNK):
                        yc = y[c:c + self.CHUNK].float()
                        act = (torch.nn.functional.silu(yc[:, :ffn]) * yc[:, ffn:]).abs()
                        tc = tags[c:c + self.CHUNK]
                        oh = torch.stack([(tc == 2), (tc == 0)]).float()
                        self.sums[n] += oh @ act
                        self.counts[n] += oh.sum(1)
            except Exception as exc:
                self._fail(f"block {n} fc1", exc)
            return None
        return hook

    def remove(self):
        for hd in self.handles:
            try:
                hd.remove()
            except Exception as exc:
                _LOG.warning("pi-H3 activation_probe: could not remove a hook (%s)", exc)
        self.handles = []
        self.tags = None

    def write(self, path):
        """JSON: {"blocks": {"<n>": {"audio_mean": [...], "video_mean": [...], "audio_tokens": N, "video_tokens": N}}}, values
        rounded to 6 significant digits."""
        import json as _json
        out = {}
        for n in sorted(self.sums):
            s = self.sums[n].cpu(); c = self.counts[n].cpu().tolist()
            out[str(n)] = {"audio_mean": [float(f"{v:.6g}") for v in (s[0] / max(c[0], 1)).tolist()],
                           "video_mean": [float(f"{v:.6g}") for v in (s[1] / max(c[1], 1)).tolist()],
                           "audio_tokens": int(c[0]), "video_tokens": int(c[1])}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            _json.dump({"blocks": out}, fh)
        return len(out)


def _load_blend_neurons(nn):
    if not nn:
        return None
    import folder_paths
    with open(os.path.join(folder_paths.get_output_directory(), "activation_probe", nn["map"])) as fh:
        return json.load(fh), nn["top"], nn["ratio_min"]


def blend_pih3_adapters(sd, other, mix, blocks, nonblock, modules=None, audio_rows=None, neurons=None):
    """adapter_blend: edit `sd` in place so it holds (1-mix)*sd + mix*other for every tensor present in both, restricted to
    transformer blocks in `blocks` (non-block tensors, i.e. final_layer.*, only when `nonblock`). dwd_ head tensors are never touched.
    LoRA pairs (R.lora_A.weight / R.lora_B.weight, optional R.alpha) are blended by rank concatenation, so the result
    represents (1-mix)*dW_sd + mix*dW_other exactly: ComfyUI applies a LoRA as (alpha/rank) * B @ A with scale 1 when there is no
    alpha, so each side's scale is folded into its B, B_new = [(1-mix)*s1*B1 | mix*s2*B2], A_new = [A1; A2], and R.alpha is removed
    (scale 1). Full tensors are blended in float32; int8 ConvRot weights (weight + weight_scale + comfy_quant) are dequantized
    through comfy_kitchen and stored as float (the patch path takes a dense 'set' weight). Layers/keys in only one adapter, or
    LoRA in one and full weights in the other, keep sd's. Returns (lora_pairs, full_tensors, skipped)."""
    def in_range(k):
        if modules and not any(md in k for md in modules):
            return False
        m = re.match(r"blocks\.(\d+)\.", k)
        return (int(m.group(1)) in blocks) if m else bool(nonblock)

    def scale_of(d, root, rank):
        return float(d[root + ".alpha"].float().reshape(-1)[0]) / rank if root + ".alpha" in d else 1.0

    def dense(d, k):
        layer = k[:-len(".weight")] if k.endswith(".weight") else None
        if layer is not None and layer + ".comfy_quant" in d:
            from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout as L
            conf = json.loads(bytes(d[layer + ".comfy_quant"].tolist()).decode())
            q = d[k]
            p = L.Params(scale=d[layer + ".weight_scale"], orig_dtype=torch.float32, orig_shape=tuple(q.shape),
                         is_weight=True, convrot=bool(conf.get("convrot", True)), convrot_groupsize=conf.get("convrot_groupsize", 256))
            return L.dequantize(q, p).float()
        return d[k].float()

    if mix <= 0.0:
        return 0, 0, 0
    if neurons is not None:
        # neuron-level blend: per block, only the audio-dominant MLP neurons (probe map) take the other adapter's LoRA delta.
        # fc1 (swiglu): neuron j = output rows j and j+ffn; fc2: input column j. Rank concat keeps it exact:
        # delta = sum_i B_i diag(w_i) A_i style masks, with w = mix on selected neurons, 0 elsewhere for `other`.
        probe_map, top, ratio_min = neurons
        n_sel = {}
        for n in sorted(blocks):
            pm = probe_map["blocks"].get(str(n))
            if pm is None:
                continue
            idx = select_audio_neurons(pm["audio_mean"], pm["video_mean"], top, ratio_min)
            if not idx:
                continue
            for lay in ("mlp.fc1", "mlp.fc2"):
                r = f"blocks.{n}.{lay}"
                if not all(r + x in sd and r + x in other for x in (".lora_A.weight", ".lora_B.weight")):
                    continue
                a1, b1, a2, b2 = sd[r + ".lora_A.weight"], sd[r + ".lora_B.weight"], other[r + ".lora_A.weight"], other[r + ".lora_B.weight"]
                s1, s2 = scale_of(sd, r, a1.shape[0]), scale_of(other, r, a2.shape[0])
                ffn = len(pm["audio_mean"])
                t = torch.tensor(idx, dtype=torch.long)
                if lay == "mlp.fc1":
                    if b1.shape[0] != 2 * ffn:
                        raise ValueError(f"adapter_blend.neurons: {r} has {b1.shape[0]} rows, map has {ffn} neurons")
                    w = torch.zeros(b1.shape[0]); w[t] = mix; w[t + ffn] = mix
                    nb = torch.cat([b1.float() * s1 * (1 - w)[:, None], b2.float() * s2 * w[:, None]], dim=1)
                    na = torch.cat([a1.float(), a2.float()], dim=0)
                else:
                    if a1.shape[1] != ffn:
                        raise ValueError(f"adapter_blend.neurons: {r} has {a1.shape[1]} inputs, map has {ffn} neurons")
                    w = torch.zeros(a1.shape[1]); w[t] = mix
                    na = torch.cat([a1.float() * (1 - w)[None, :], a2.float() * w[None, :]], dim=0)
                    nb = torch.cat([b1.float() * s1, b2.float() * s2], dim=1)
                sd.pop(r + ".alpha", None)
                sd[r + ".lora_B.weight"] = nb.to(b1.dtype); sd[r + ".lora_A.weight"] = na.to(a1.dtype)
            n_sel[n] = len(idx)
        _LOG.info("pi-H3: adapter_blend neurons: audio-dominant neurons per block %s", n_sel)
        return len(n_sel), 0, 0
    if audio_rows:
        # audio-only blend: block adaln_proj.linear weight/bias, audio-modality rows (parts in audio_rows) only.
        # LoRA layers, video/text rows and everything else keep sd's values.
        full = skipped = 0
        for k in list(sd):
            mm = re.match(r"blocks\.(\d+)\.adaln_proj\.linear\.(weight|bias)$", k)
            if not mm or int(mm.group(1)) not in blocks:
                continue
            if k not in other:
                skipped += 1
                continue
            t1, t2 = dense(sd, k), dense(other, k)
            if t1.shape != t2.shape:
                raise ValueError(f"adapter_blend: {k} shapes differ between the adapters")
            rows = torch.tensor(mod_rows(t1.shape[0], t1.shape[0] // 18, set(audio_rows), MOD_TAGS["audio"]))
            new = t1.clone()
            new[rows] = (1.0 - mix) * t1[rows] + mix * t2[rows]
            layer = k[:-len(".weight")] if k.endswith(".weight") else None
            was_q = layer is not None and layer + ".comfy_quant" in sd
            sd[k] = new.to(torch.float16 if was_q else sd[k].dtype)
            if was_q:
                sd.pop(layer + ".weight_scale", None); sd.pop(layer + ".comfy_quant", None)
            full += 1
        return 0, full, skipped
    pairs = full = skipped = 0
    lora_suffixes = (".lora_A.weight", ".lora_B.weight", ".alpha")
    roots = [k[:-len(".lora_A.weight")] for k in sd if k.endswith(".lora_A.weight")]
    lora_keys = set()
    for r in roots:
        lora_keys.update(r + s for s in lora_suffixes)
        if not in_range(r + ".lora_A.weight"):
            continue
        if not all(r + s in other for s in (".lora_A.weight", ".lora_B.weight")) or r + ".lora_B.weight" not in sd:
            skipped += 1
            continue
        a1, b1, a2, b2 = sd[r + ".lora_A.weight"], sd[r + ".lora_B.weight"], other[r + ".lora_A.weight"], other[r + ".lora_B.weight"]
        if a1.shape[1] != a2.shape[1] or b1.shape[0] != b2.shape[0]:
            raise ValueError(f"adapter_blend: {r} LoRA shapes differ between the adapters")
        s1, s2 = scale_of(sd, r, a1.shape[0]), scale_of(other, r, a2.shape[0])
        if mix >= 1.0:
            nb, na = b2.float() * s2, a2.float()
        else:
            nb = torch.cat([(1.0 - mix) * s1 * b1.float(), mix * s2 * b2.float()], dim=1)
            na = torch.cat([a1.float(), a2.float()], dim=0)
        sd.pop(r + ".alpha", None)
        sd[r + ".lora_B.weight"] = nb.to(b1.dtype)
        sd[r + ".lora_A.weight"] = na.to(a1.dtype)
        pairs += 1
    skip_keys = lora_keys | {k for k in list(sd) + list(other) if k.endswith((".lora_A.weight", ".lora_B.weight", ".alpha"))}
    done = set()
    for k in list(sd):
        if k.startswith("dwd_") or k in skip_keys or k in done:
            continue
        if k.endswith((".weight_scale", ".comfy_quant")):
            continue
        if not in_range(k):
            continue
        if k not in other or (k.endswith(".weight") and k[:-7] + ".lora_A.weight" in other):
            skipped += 1
            continue
        t1, t2 = dense(sd, k), dense(other, k)
        if t1.shape != t2.shape:
            raise ValueError(f"adapter_blend: {k} shapes differ between the adapters {tuple(t1.shape)} vs {tuple(t2.shape)}")
        layer = k[:-len(".weight")] if k.endswith(".weight") else None
        was_q = layer is not None and layer + ".comfy_quant" in sd
        dt = torch.float16 if was_q else sd[k].dtype
        sd[k] = ((1.0 - mix) * t1 + mix * t2).to(dt)
        if was_q:
            sd.pop(layer + ".weight_scale", None); sd.pop(layer + ".comfy_quant", None)
        done.add(k); full += 1
    return pairs, full, skipped


def scale_pih3_block_loras(adapter_sd, block_strength):
    """block_strength: multiply the adapter's LoRA up-projections (blocks.N.*.lora_B.weight) by the block's factor.
    Scaling lora_B scales that block's LoRA delta; the full 'set' tensors are not touched. Returns the scaled count."""
    n = 0
    for k in list(adapter_sd):
        m = re.match(r"blocks\.(\d+)\..*\.lora_B\.weight$", k)
        if m and m.group(1) in block_strength and block_strength[m.group(1)] != 1.0:
            adapter_sd[k] = adapter_sd[k] * block_strength[m.group(1)]
            n += 1
    return n


def filter_lora_blocks(lora_sd, ranges):
    """Keep only LoRA tensors of transformer blocks in ranges ("17-49", "0-9,40-49"); everything else (other blocks,
    token_refiner, non-block layers) is dropped, so the merge leaves those weights at the base. Returns (sd, kept)."""
    idx = set()
    for part in str(ranges).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-")); idx.update(range(lo, hi + 1))
        elif part:
            idx.add(int(part))
    out = {}
    for k, v in lora_sd.items():
        m = re.search(r"(?:^|\.)blocks\.(\d+)\.", k)
        if m and not re.search(r"token_refiner", k) and int(m.group(1)) in idx:
            out[k] = v
    return out, len(out)


def apply_pih3_pre_loras(model, pre_loras):
    """pre_loras: merge LoRAs into the pi-H3 base model (a patched clone; the cached base is untouched)."""
    import comfy.sd
    import comfy.utils
    import folder_paths
    for item in pre_loras:
        f, st = item[0], item[1]
        lora_sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", f), safe_load=True)
        if len(item) > 2 and item[2]:
            lora_sd, kept = filter_lora_blocks(lora_sd, item[2])
            _LOG.info("pi-H3: LoRA %s limited to blocks %s (%d tensors kept)", f, item[2], kept)
        model = comfy.sd.load_lora_for_models(model, None, lora_sd, float(st), 0)[0]
        _LOG.info("pi-H3: merged LoRA %s at %.2f into the base before the adapter", f, st)
    return model



def _patch_value(patched, key):
    """The 'set' patch tensor for key (the adapter's replacement), or None."""
    for entry in patched.patches.get(key, []):
        p = entry[1]
        if isinstance(p, tuple) and len(p) == 2 and p[0] == "set":
            return p[1][0]
    return None


def audio_channel_scores(audio_w, video_w):
    """Per hidden channel: share of audio_out weight / share of video_out weight it carries (column norms)."""
    a = audio_w.float().norm(dim=0); v = video_w.float().norm(dim=0)
    a = a / a.sum(); v = v / v.sum()
    return a / (v + 1e-12)


def blend_pih3_audio_channels(patched, k, mix, parts=("shift", "scale")):
    """audio_channel_mix: on the k hidden channels that feed audio_out most and video_out least, set the adapter's
    final_layer adaln shift/scale rows (weight and bias) to mix*adapter + (1-mix)*base. Other channels keep the adapter's.
    final_layer adaln output = [shift (hidden) ; scale (hidden)] (comfy/ldm/minimax/model.py: shift, scale = adaln_proj(t))."""
    import comfy.utils
    dm = patched.model.diffusion_model
    audio_w = comfy.utils.get_attr(dm, "final_layer.audio_out.weight")
    video_w = _patch_value(patched, "diffusion_model.final_layer.video_out.weight")
    if video_w is None:
        video_w = comfy.utils.get_attr(dm, "final_layer.video_out.weight")
    if hasattr(audio_w, "dequantize"): audio_w = audio_w.dequantize()
    if hasattr(video_w, "dequantize"): video_w = video_w.dequantize()
    idx = audio_channel_scores(audio_w, video_w.to(audio_w.device)).topk(int(k)).indices
    n = 0
    for suffix in ("weight", "bias"):
        key = "diffusion_model.final_layer.adaln_proj.linear." + suffix
        plist = patched.patches.get(key)
        if not plist:
            continue
        for i, entry in enumerate(plist):
            p = entry[1]
            if not (isinstance(p, tuple) and len(p) == 2 and p[0] == "set"):
                continue
            ad = p[1][0]
            base = comfy.utils.get_attr(dm, key[len("diffusion_model."):])
            if hasattr(base, "dequantize"): base = base.dequantize()
            hid = ad.shape[0] // 2
            rows = []
            if "shift" in parts: rows.append(idx)
            if "scale" in parts: rows.append(idx + hid)
            rows = __import__("torch").cat(rows).to(ad.device)
            new = ad.float().clone()
            new[rows] = mix * ad.float()[rows] + (1 - mix) * base.float().to(ad.device)[rows]
            plist[i] = (entry[0], ("set", (new.to(ad.dtype),))) + tuple(entry[2:])
            n += 1
    _LOG.info("pi-H3: audio_channel_mix k=%d mix=%.2f parts=%s on %d final_layer adaln tensors", int(k), mix, list(parts), n)
    return patched


AUDIO_MOD_TAG = 2   # comfy/ldm/minimax/model.py SEG_TAG: video 0, text 1, audio 2
BLOCK_MOD_ORDER = ("shift", "scale", "gate", "shift", "scale", "gate")   # shift/scale/gate msa, then mlp


def audio_mod_rows(n_out, hidden, parts, modalities=3, expand=6):
    """Output rows of a block adaln_proj.linear that modulate AUDIO tokens only. The linear's output is viewed as
    [modalities, expand*hidden] (row-major), modality tag 2 = audio; within it chunk e covers [e*hidden, (e+1)*hidden)."""
    assert n_out == modalities * expand * hidden, (n_out, hidden)
    base = AUDIO_MOD_TAG * expand * hidden
    rows = []
    for e, kind in enumerate(BLOCK_MOD_ORDER):
        if kind in parts:
            rows.extend(range(base + e * hidden, base + (e + 1) * hidden))
    return rows


MOD_TAGS = {"video": 0, "text": 1, "audio": 2}   # comfy/ldm/minimax/model.py SEG_TAG


def mod_rows(n_out, hidden, parts, tag, modalities=3, expand=6):
    """Output rows of a block adaln_proj.linear that modulate tokens of modality `tag` (0 video, 1 text, 2 audio)."""
    assert n_out == modalities * expand * hidden, (n_out, hidden)
    base = tag * expand * hidden
    rows = []
    for e, kind in enumerate(BLOCK_MOD_ORDER):
        if kind in parts:
            rows.extend(range(base + e * hidden, base + (e + 1) * hidden))
    return rows


def _parse_chroma(c):
    """mod_edits.chroma (founder 2026-12-03 saturation probe): restrict the edit to the hidden channels that move COLOUR
    (saturation) more than brightness through the final layer. {"dirs": "colour_dirs.json" (in output/activation_probe/,
    written by colour_dirs.py: per-latent-channel d_chroma / d_dark), "top": 0.1 (fraction of the 5376 channels, by chroma
    score), "ratio_min": 1.0 (chroma score / brightness score at least this), "invert": false (true = the brightness-dominant
    channels instead, as a control)}."""
    if not c:
        return None
    c = dict(c)
    return {"dirs": str(c.get("dirs", "colour_dirs.json")), "top": min(1.0, max(0.0, float(c.get("top", 0.1)))),
            "ratio_min": float(c.get("ratio_min", 1.0)), "invert": bool(c.get("invert", False))}


def _effective_weight(patched, key):
    """A weight as the patched model will use it: the adapter's 'set' tensor when it replaces this weight, else the base."""
    import comfy.utils
    for entry in patched.patches.get(key, []):
        p = entry[1]
        if isinstance(p, tuple) and len(p) == 2 and p[0] == "set":
            return p[1][0].float()
    w = comfy.utils.get_attr(patched.model.diffusion_model, key[len("diffusion_model."):])
    if hasattr(w, "dequantize"):
        w = w.dequantize()
    return w.float()


def chroma_channels(patched, cfg):
    """Hidden channels whose final-layer output column moves the latent along the colour direction more than along the
    brightness direction. Column u_j = sum over the 2x2 patch of video_out.weight[c, :, j] (rows are channel-major:
    c*pt*ph*pw) times the final RMSNorm gain g_j; chroma_j = |u_j . d_chroma|, bright_j = |u_j . d_dark| (unit directions).
    Keeps channels with chroma_j / bright_j >= ratio_min, then the top fraction by chroma_j (or, invert, by bright_j among
    channels with bright_j / chroma_j >= ratio_min)."""
    import json as _json
    import torch
    import folder_paths
    with open(os.path.join(folder_paths.get_output_directory(), "activation_probe", cfg["dirs"])) as fh:
        d = _json.load(fh)
    dc = torch.tensor(d["d_chroma"], dtype=torch.float32); dd = torch.tensor(d["d_dark"], dtype=torch.float32)
    dc, dd = dc / dc.norm(), dd / dd.norm()
    W = _effective_weight(patched, "diffusion_model.final_layer.video_out.weight").cpu()
    g = _effective_weight(patched, "diffusion_model.final_layer.norm.weight").cpu()
    c = dc.numel()
    W = W[: c * 4]  # the plain head (a PDD bank stacks more)
    U = W.reshape(c, 4, -1).sum(1) * g.unsqueeze(0)  # [24, hidden]
    chroma = (dc @ U).abs(); bright = (dd @ U).abs()
    eps = 1e-8
    if cfg["invert"]:
        score, ok = bright, bright / (chroma + eps) >= cfg["ratio_min"]
    else:
        score, ok = chroma, chroma / (bright + eps) >= cfg["ratio_min"]
    idx = torch.nonzero(ok).flatten()
    k = max(1, int(round(cfg["top"] * U.shape[1])))
    idx = idx[torch.argsort(score[idx], descending=True)[:k]]
    _LOG.info("pi-H3: chroma channels %s: %d eligible of %d, kept %d (chroma share of kept %.3f)", cfg, int(ok.sum()),
              U.shape[1], idx.numel(), float(chroma[idx].sum() / chroma.sum()))
    return sorted(int(i) for i in idx)


def edit_pih3_modality(patched, modality, blocks, parts, mix, gain, chroma=None):
    """mod_edits: in the given blocks, for ONE modality's adaln rows (video / text / audio; shift/scale/gate parts):
    rows = gain * (mix*adapter + (1-mix)*base). Example: {"modality": "text", "blocks": "0-19", "parts": ["scale"],
    "gain": 1.3} makes text tokens' modulation 30% stronger in the early (text-grounding) blocks. Pure weight edit."""
    import comfy.utils, torch
    sel = set()
    for part in str(blocks).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-")); sel.update(range(lo, hi + 1))
        elif part:
            sel.add(int(part))
    dm = patched.model.diffusion_model; n = 0
    hidden = comfy.utils.get_attr(dm, "final_layer.audio_out.weight").shape[1]
    chans = set(chroma_channels(patched, chroma)) if chroma else None
    for key, plist in patched.patches.items():
        m = re.match(r"diffusion_model\.blocks\.(\d+)\.adaln_proj\.linear\.(weight|bias)$", key) if isinstance(key, str) else None
        if not m or int(m.group(1)) not in sel:
            continue
        for i, entry in enumerate(plist):
            p = entry[1]
            if not (isinstance(p, tuple) and len(p) == 2 and p[0] == "set"):
                continue
            ad = p[1][0]; base = comfy.utils.get_attr(dm, key[len("diffusion_model."):])
            if hasattr(base, "dequantize"): base = base.dequantize()
            rl = mod_rows(ad.shape[0], hidden, parts, MOD_TAGS[modality])
            if chans is not None:
                rl = [r for r in rl if r % hidden in chans]
            rows = torch.tensor(rl, device=ad.device)
            new = ad.float().clone()
            new[rows] = gain * (mix * ad.float()[rows] + (1 - mix) * base.float().to(ad.device)[rows])
            plist[i] = (entry[0], ("set", (new.to(ad.dtype),))) + tuple(entry[2:])
            n += 1
    if n == 0:
        _LOG.warning("pi-H3: mod_edits %s blocks %s touched NO adaln tensors (no 'set' patches there)", modality, blocks)
    _LOG.info("pi-H3: mod_edits %s blocks %s parts=%s mix=%.2f gain=%.2f on %d block adaln tensors", modality, blocks, list(parts), mix, gain, n)
    return patched


def blend_pih3_audio_modality(patched, blocks, mix, parts):
    """audio_mod_mix: in the given blocks, set the adapter's AUDIO-modality adaln rows (weight and bias) to
    mix*adapter + (1-mix)*base. Video and text modulation rows keep the adapter's, so video tokens are not modulated
    differently; only the audio tokens' shift/scale/gate change."""
    import comfy.utils, torch
    sel = set()
    for part in str(blocks).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-")); sel.update(range(lo, hi + 1))
        elif part:
            sel.add(int(part))
    dm = patched.model.diffusion_model; n = 0
    hidden = comfy.utils.get_attr(dm, "final_layer.audio_out.weight").shape[1]
    for key, plist in patched.patches.items():
        m = re.match(r"diffusion_model\.blocks\.(\d+)\.adaln_proj\.linear\.(weight|bias)$", key) if isinstance(key, str) else None
        if not m or int(m.group(1)) not in sel:
            continue
        for i, entry in enumerate(plist):
            p = entry[1]
            if not (isinstance(p, tuple) and len(p) == 2 and p[0] == "set"):
                continue
            ad = p[1][0]; base = comfy.utils.get_attr(dm, key[len("diffusion_model."):])
            if hasattr(base, "dequantize"): base = base.dequantize()
            rows = torch.tensor(audio_mod_rows(ad.shape[0], hidden, parts), device=ad.device)
            new = ad.float().clone()
            new[rows] = mix * ad.float()[rows] + (1 - mix) * base.float().to(ad.device)[rows]
            plist[i] = (entry[0], ("set", (new.to(ad.dtype),))) + tuple(entry[2:])
            n += 1
    _LOG.info("pi-H3: audio_mod_mix blocks %s mix=%.2f parts=%s on %d block adaln tensors", blocks, mix, list(parts), n)
    return patched


def scale_pih3_audio_out(patched, gain):
    """audio_out_gain: multiply final_layer.audio_out (weight and bias), the layer that writes ONLY the audio latent, by `gain`.
    Uses the adapter's 'set' tensor when the adapter patches it, else the base model's. Pure weight edit, audio-only."""
    import comfy.utils
    dm = patched.model.diffusion_model; n = 0
    for suf in ("weight", "bias"):
        key = f"diffusion_model.final_layer.audio_out.{suf}"
        try:
            base = comfy.utils.get_attr(dm, f"final_layer.audio_out.{suf}")
        except AttributeError:
            continue
        if base is None:
            continue
        plist = patched.patches.get(key) or []
        done = False
        for i, entry in enumerate(plist):
            p = entry[1]
            if isinstance(p, tuple) and len(p) == 2 and p[0] == "set":
                plist[i] = (entry[0], ("set", ((p[1][0].float() * gain).to(p[1][0].dtype),))) + tuple(entry[2:]); done = True
        if not done:
            if hasattr(base, "dequantize"): base = base.dequantize()
            patched.add_patches({key: ("set", ((base.float() * gain).to(base.dtype),))}, 1.0, 1.0)
        n += 1
    _LOG.info("pi-H3: audio_out_gain %.3f on %d final_layer.audio_out tensors", gain, n)
    return patched


def blend_pih3_final_layer(patched, mix, parts=None):
    """final_layer_mix: replace the adapter's final_layer.* 'set' tensors (not audio_out) with m*adapter + (1-m)*base.
    parts (optional): only final_layer.<part>.* for these parts (see FINAL_LAYER_PARTS)."""
    import comfy.utils
    m = float(mix)
    prefix, audio = "diffusion_model.final_layer.", "diffusion_model.final_layer.audio_out."
    n = 0
    for key, plist in patched.patches.items():
        if not isinstance(key, str) or not key.startswith(prefix) or key.startswith(audio):
            continue
        if parts and key[len(prefix):].split(".", 1)[0] not in parts:
            continue
        for i, entry in enumerate(plist):
            patch = entry[1]
            if not (isinstance(patch, tuple) and len(patch) == 2 and patch[0] == "set"):
                continue
            adapter = patch[1][0]
            base = comfy.utils.get_attr(patched.model.diffusion_model, key[len("diffusion_model."):])
            if hasattr(base, "dequantize"):
                base = base.dequantize()
            if tuple(base.shape) != tuple(adapter.shape):
                raise ValueError(f"pi-H3 final_layer_mix: {key} shape {tuple(adapter.shape)} (adapter) != {tuple(base.shape)} (base)")
            blended = (m * adapter.float() + (1 - m) * base.float().to(adapter.device)).to(adapter.dtype)
            plist[i] = (entry[0], ("set", (blended,))) + tuple(entry[2:])
            n += 1
    _LOG.info("pi-H3: final_layer_mix %.2f blended %d final_layer tensors with the base", m, n)
    return patched


def _pih3_outside_malloc_graph():
    try:
        import comfy.model_prefetch as mp
        return mp.pause_malloc_graph()
    except (ImportError, AttributeError):
        return contextlib.nullcontext()


def _pih3_get_attr(obj, attr):
    try:
        import comfy.utils
        return comfy.utils.get_attr(obj, attr)
    except ImportError:
        cur = obj
        for part in attr.split("."):
            cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
        return cur


def _pih3_base_raw(dm, rel_key):
    """Return the unpatched base tensor for `diffusion_model.<rel_key>` WITHOUT dequantizing,
    checking active sibling patchers' backup dicts first so reusing a cached base model never
    captures an adapter-patched weight."""
    full_key = f"diffusion_model.{rel_key}"
    try:
        import comfy.model_management as mm
        for lm in getattr(mm, "current_loaded_models", ()):
            m = getattr(lm, "model", None)
            if m is not None and getattr(getattr(m, "model", None), "diffusion_model", None) is dm:
                bk = getattr(m, "backup", None)
                if bk and full_key in bk:
                    return bk[full_key].weight
    except Exception:
        pass
    return _pih3_get_attr(dm, rel_key)


def _pih3_base_tensor(dm, rel_key):
    """Return the unpatched dequantized base tensor for `diffusion_model.<rel_key>`."""
    w = _pih3_base_raw(dm, rel_key)
    return w.dequantize() if hasattr(w, "dequantize") else w


def _pih3_step_sigma(transformer_options):
    if not isinstance(transformer_options, dict):
        return None
    s = transformer_options.get("sigmas")
    if s is None:
        return None
    if hasattr(s, "flatten"):
        return float(s.flatten()[0])
    return float(s)


def _pih3_modality_spans(mod_segments, tag):
    """Extract (start, stop, bool_mask_or_None) spans for tokens with (mod_row % 3 == tag).
    MiniMax H3 SEG_TAG: video=0, text=1, audio=2."""
    import torch
    spans = []
    for a, b, row in mod_segments:
        a, b = int(a), int(b)
        if b <= a:
            continue
        if torch.is_tensor(row):
            m = (row % 3) == tag
            if bool(m.any()):
                spans.append((a, b, m))
        elif int(row) % 3 == tag:
            spans.append((a, b, None))
    return spans


def _pih3_audio_spans(mod_segments):
    """Extract (start, stop, bool_mask_or_None) spans for audio tokens (mod_row % 3 == 2)."""
    return _pih3_modality_spans(mod_segments, AUDIO_MOD_TAG)


def _pih3_minimax_helpers():
    try:
        import comfy.ldm.minimax.model as mm_mod
        return mm_mod._mod_scale_shift, mm_mod._mod_gate, mm_mod._pdd_head
    except ImportError:
        def _mod_row(vecs, row, dtype):
            return vecs[row].to(dtype)

        def _mod_scale_shift(h, shift, scale, segments):
            for a, b, row in segments:
                h[a:b].mul_(1.0 + _mod_row(scale, row, h.dtype)).add_(_mod_row(shift, row, h.dtype))
            return h

        def _mod_gate(x, gate, other, segments):
            for a, b, row in segments:
                x[a:b].addcmul_(other[a:b], _mod_row(gate, row, x.dtype))
            return x

        def _pdd_head(head, h, grid, start, stop):
            return head(h)

        return _mod_scale_shift, _mod_gate, _pdd_head


def _pih3_is_quantized_tensor(t):
    return (
        t is not None
        and hasattr(t, "_qdata")
        and hasattr(t, "_layout_cls")
        and hasattr(t, "_params")
        and hasattr(t, "dequantize")
    )


def _pih3_mlp_chunk_size(dev):
    """Token chunk size for base SwiGLU MLP passes.
    Keeping 8192 tokens (~0.47 GB fc1 activation peak) avoids pushing comfy-aimdo dynamic VRAM
    into evicting staged 20 GB transformer weights during step 4; override via PIH3_TOKEN_MLP_CHUNK."""
    forced = os.environ.get("PIH3_TOKEN_MLP_CHUNK")
    if forced:
        try:
            return max(512, int(forced))
        except ValueError:
            pass
    return 8192


_PIH3_LINEAR_FALLBACK_WARNED = False


def _pih3_linear_safe(x, w, b):
    """Run F.linear(x, w, b), using native GPU QuantizedTensor kernels when available
    (half PCIe transfer + 2x INT8 Tensor Core GEMM + zero fp16 weight alloc), with clean
    dequantize fallback if the layout/device does not support direct linear dispatch."""
    global _PIH3_LINEAR_FALLBACK_WARNED
    import torch.nn.functional as F
    if _pih3_is_quantized_tensor(w):
        xin = x if x.dtype == w.dtype else x.to(w.dtype)
        try:
            return F.linear(xin, w, b)
        except Exception as exc:
            if not _PIH3_LINEAR_FALLBACK_WARNED:
                _PIH3_LINEAR_FALLBACK_WARNED = True
                _LOG.warning("pi-H3: native quantized F.linear fell back to dequantize (%s)", exc)
            w_fp = w.dequantize()
            if w_fp.dtype != x.dtype:
                w_fp = w_fp.to(x.dtype)
            return F.linear(x, w_fp, b)
    return F.linear(x, w, b)


def _pih3_base_mlp_chunked(h_tok, w1, b1, w2, b2, chunk=None):
    """Run base FL2VA SwiGLU MLP on h_tok in chunks so large video streams (45k-95k tokens at 720p) never spike VRAM."""
    import torch
    import torch.nn.functional as F
    if chunk is None:
        chunk = _pih3_mlp_chunk_size(h_tok.device)
    n = int(h_tok.shape[0])
    if n <= chunk:
        y = _pih3_linear_safe(h_tok, w1, b1)
        gate, up = y.chunk(2, dim=-1)
        act = F.silu(gate).mul_(up)
        del y, gate, up
        out = _pih3_linear_safe(act, w2, b2)
        del act
        return out
    out = torch.empty((n, w2.shape[0]), dtype=h_tok.dtype, device=h_tok.device)
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        y = _pih3_linear_safe(h_tok[i:j], w1, b1)
        gate, up = y.chunk(2, dim=-1)
        act = F.silu(gate).mul_(up)
        del y, gate, up
        out[i:j] = _pih3_linear_safe(act, w2, b2)
        del act
    return out


def _pih3_pinned_copy(t):
    """Pinned CPU copy of a base weight for fast non_blocking host->GPU transfer.
    Preserves QuantizedTensor (e.g. ConvRot int8) directly in pinned CPU RAM -- half the PCIe bytes
    (231 MB/block vs 462 MB/block) and half the pinned RAM -- while plain float tensors stay fp16."""
    import dataclasses
    import torch
    if _pih3_is_quantized_tensor(t):
        qdata = t._qdata.detach().to(device="cpu", copy=True).contiguous()
        try:
            qdata = qdata.pin_memory()
        except Exception as e:  # pragma: no cover - depends on the host
            _LOG.warning("pi-H3: token_mlp could not pin %s MB of quantized base weights (%s); using pageable memory",
                         qdata.nbytes // (1 << 20), e)
        params = t._params
        if dataclasses.is_dataclass(params) and hasattr(params, "_tensor_fields"):
            tfields = set(params._tensor_fields())
            kwargs = {}
            for f in dataclasses.fields(params):
                v = getattr(params, f.name)
                if f.name in tfields and torch.is_tensor(v):
                    v = v.detach().to(device="cpu", copy=True).contiguous()
                    try:
                        v = v.pin_memory()
                    except Exception:
                        pass
                kwargs[f.name] = v
            params_cpu = type(params)(**kwargs)
        elif hasattr(params, "to_device"):
            params_cpu = params.to_device(torch.device("cpu"))
            if hasattr(params_cpu, "clone"):
                params_cpu = params_cpu.clone()
        else:
            params_cpu = params
        return type(t)(qdata, t._layout_cls, params_cpu)
    c = t.detach().to(device="cpu", dtype=torch.float16, copy=True).contiguous()
    try:
        return c.pin_memory()
    except Exception as e:  # pragma: no cover - depends on the host
        _LOG.warning("pi-H3: token_mlp could not pin %s MB of base weights (%s); using pageable memory",
                     c.numel() * 2 // (1 << 20), e)
        return c


def _pih3_to_compute_device(t, dev, cdtype):
    """Transfer a pinned base weight (QuantizedTensor or fp16) to `dev` asynchronously.
    On CUDA, QuantizedTensors stay quantized so F.linear runs native INT8/FP8 Tensor Core GEMM;
    on CPU (unit tests / non-CUDA), dequantize cleanly."""
    import dataclasses
    import torch
    if _pih3_is_quantized_tensor(t):
        if getattr(dev, "type", None) != "cuda":
            return t.dequantize().to(device=dev, dtype=cdtype)
        qdata = t._qdata.to(device=dev, non_blocking=True)
        params = t._params
        if dataclasses.is_dataclass(params) and hasattr(params, "_tensor_fields"):
            tfields = set(params._tensor_fields())
            kwargs = {}
            for f in dataclasses.fields(params):
                v = getattr(params, f.name)
                if f.name in tfields and torch.is_tensor(v):
                    v = v.to(device=dev, non_blocking=True)
                kwargs[f.name] = v
            params_dev = type(params)(**kwargs)
        elif hasattr(params, "to_device"):
            params_dev = params.to_device(dev)
        else:
            params_dev = params
        return type(t)(qdata, t._layout_cls, params_dev)
    return t.to(device=dev, dtype=cdtype, non_blocking=True)


def _pih3_lora_factors(patched, key):
    """The weight patches on `diffusion_model.<key>` as stacked LoRA factors (down [R, in], up [out, R], with each LoRA's
    strength x alpha/rank folded into up), when EVERY patch on that key is a plain LoRA (no set/diff replacement, no DoRA,
    mid, reshape, offset, function, and strength_model 1). Then patched_weight = base + up @ down exactly, and the base
    layer's output is the patched layer's output minus (x @ down.T) @ up.T. Returns None otherwise."""
    import torch
    plist = (getattr(patched, "patches", None) or {}).get(f"diffusion_model.{key}")
    if not plist:
        return None
    downs, ups = [], []
    for p in plist:
        if len(p) < 5 or float(p[2]) != 1.0 or p[3] is not None or p[4] is not None:
            return None
        v = p[1]
        if getattr(v, "name", None) != "lora":
            return None
        w = v.weights
        if len(w) < 6 or w[3] is not None or w[4] is not None or w[5] is not None:
            return None
        up, down, alpha = w[0], w[1], w[2]
        if up.dim() != 2 or down.dim() != 2:
            return None
        scale = float(p[0]) * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
        downs.append(down.detach().float())
        ups.append(up.detach().float() * scale)
    return torch.cat(downs, 0).contiguous(), torch.cat(ups, 1).contiguous()


def _pih3_base_mlp_lowrank(mlp, h_tok, f1, f2, chunk=None):
    """Base MLP output for a block whose adapter is a LoRA, without the base weights: run the PATCHED fc1 / fc2 (the
    model's own fast int8 path) and subtract the LoRA's low-rank term at each layer. Same function as
    _pih3_base_mlp_chunked up to the int8 rounding of the patched weight; no 462 MB host copy, no fp16 dense pass."""
    import torch
    import torch.nn.functional as F
    if chunk is None:
        chunk = _pih3_mlp_chunk_size(h_tok.device)
    d1, u1 = f1
    d2, u2 = f2
    if d1.dtype != h_tok.dtype:
        d1 = d1.to(h_tok.dtype)
    if u1.dtype != h_tok.dtype:
        u1 = u1.to(h_tok.dtype)
    if d2.dtype != h_tok.dtype:
        d2 = d2.to(h_tok.dtype)
    if u2.dtype != h_tok.dtype:
        u2 = u2.to(h_tok.dtype)
    n = int(h_tok.shape[0])
    out = None
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        x = h_tok[i:j]
        y = mlp.fc1(x)
        y = y - F.linear(F.linear(x, d1), u1).to(y.dtype)
        gate, up = y.chunk(2, dim=-1)
        act = F.silu(gate).mul_(up)
        del y, gate, up
        o = mlp.fc2(act)
        act_d = act if act.dtype == d2.dtype else act.to(d2.dtype)
        o = o - F.linear(F.linear(act_d, d2), u2).to(o.dtype)
        del act, act_d
        if out is None:
            if j == n:
                return o
            out = torch.empty((n, o.shape[-1]), dtype=o.dtype, device=o.device)
        out[i:j] = o
        del o
    return out


def patch_pih3_token_mlps(patched, audio_cfg=None, video_cfg=None):
    """Unified token-gated MLP patcher supporting audio_token_mlp (tag=2), video_token_mlp (tag=0), or BOTH
    composing cleanly on the same transformer block without double-wrapping DiTBlock.forward.
    Unselected modalities (and text tokens, tag=1) are bit-for-bit untouched."""
    import torch
    _mod_scale_shift, _mod_gate, _ = _pih3_minimax_helpers()
    dm = patched.model.diffusion_model
    n_blocks = len(dm.blocks)

    aud_blocks = _parse_block_set(audio_cfg["blocks"]) if audio_cfg else set()
    vid_blocks = _parse_block_set(video_cfg["blocks"]) if video_cfg else set()
    all_blocks = sorted(b for b in (aud_blocks | vid_blocks) if 0 <= b < n_blocks)
    if not all_blocks:
        return patched

    n_patched = 0
    lowrank_blocks, dense_blocks = [], []
    dense_quant_bytes, dense_fp16_bytes = 0, 0
    # PIH3_TOKEN_MLP_LOWRANK=0 forces the dense base-weight path everywhere (A/B against the low-rank path).
    allow_lowrank = os.environ.get("PIH3_TOKEN_MLP_LOWRANK", "1") != "0"
    for n in all_blocks:
        blk = dm.blocks[n]
        b1_attr = getattr(blk.mlp.fc1, "bias", None)
        b2_attr = getattr(blk.mlp.fc2, "bias", None)
        lowrank = None
        if allow_lowrank and b1_attr is None and b2_attr is None:
            f1 = _pih3_lora_factors(patched, f"blocks.{n}.mlp.fc1.weight")
            f2 = _pih3_lora_factors(patched, f"blocks.{n}.mlp.fc2.weight") if f1 is not None else None
            if f1 is not None and f2 is not None:
                lowrank = (f1, f2)
        if lowrank is not None:
            base_fc1 = base_fc2 = base_b1 = base_b2 = None
            lowrank_blocks.append(n)
        else:
            base_fc1 = _pih3_pinned_copy(_pih3_base_raw(dm, f"blocks.{n}.mlp.fc1.weight"))
            base_fc2 = _pih3_pinned_copy(_pih3_base_raw(dm, f"blocks.{n}.mlp.fc2.weight"))
            base_b1 = _pih3_pinned_copy(_pih3_base_raw(dm, f"blocks.{n}.mlp.fc1.bias")) if b1_attr is not None else None
            base_b2 = _pih3_pinned_copy(_pih3_base_raw(dm, f"blocks.{n}.mlp.fc2.bias")) if b2_attr is not None else None
            for bw in (base_fc1, base_fc2):
                if _pih3_is_quantized_tensor(bw):
                    dense_quant_bytes += int(bw._qdata.nbytes)
                else:
                    dense_fp16_bytes += int(bw.nbytes)
            dense_blocks.append(n)

        specs = []
        if n in aud_blocks:
            specs.append((AUDIO_MOD_TAG, float(audio_cfg["mix"]), float(audio_cfg.get("sigma_max", 1.0))))
        if n in vid_blocks:
            specs.append((0, float(video_cfg["mix"]), float(video_cfg.get("sigma_max", 1.0))))

        def _make_forward(block, fc1_w, fc2_w, fc1_b, fc2_b, block_specs, lowrank):
            lr_dev = {}  # the low-rank factors, moved to the compute device once
            def _token_mlp_forward(x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
                attn_fn = block.attn if attention is None else attention
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
                h = _mod_scale_shift(block.norm1(x), shift_msa, scale_msa, mod_segments)
                x = _mod_gate(x, gate_msa, attn_fn(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
                h = _mod_scale_shift(block.norm2(x), shift_mlp, scale_mlp, mod_segments)
                mlp_out = block.mlp(h)

                sig = _pih3_step_sigma(transformer_options)
                active = [(tag, mix) for tag, mix, smax in block_specs if (sig is None or sig <= smax)]
                if active and lowrank is not None:
                    # Low-rank path: the base output from the patched layers minus the LoRA term (no base weights moved).
                    dev = h.device
                    if dev not in lr_dev:
                        (d1, u1), (d2, u2) = lowrank
                        lr_dev.clear()
                        lr_dev[dev] = tuple(t.to(device=dev, dtype=h.dtype if h.dtype in (torch.float16, torch.bfloat16) else torch.float16)
                                            for t in (d1, u1, d2, u2))
                    d1, u1, d2, u2 = lr_dev[dev]
                    for tag, mix in active:
                        spans = _pih3_modality_spans(mod_segments, tag)
                        if not spans:
                            continue
                        if len(spans) == 1 and spans[0][2] is None:
                            a, b, _ = spans[0]
                            base_out = _pih3_base_mlp_lowrank(block.mlp, h[a:b], (d1, u1), (d2, u2))
                            mlp_out[a:b].copy_((mix * mlp_out[a:b].float() + (1.0 - mix) * base_out.float()).to(mlp_out.dtype))
                            del base_out
                            continue
                        h_tok = torch.cat([h[a:b] if m is None else h[a:b][m] for a, b, m in spans], dim=0)
                        base_out = _pih3_base_mlp_lowrank(block.mlp, h_tok, (d1, u1), (d2, u2))
                        del h_tok
                        off = 0
                        for a, b, m in spans:
                            seg_out = mlp_out[a:b]
                            if m is None:
                                k = b - a
                                seg_out.copy_((mix * seg_out.float() + (1.0 - mix) * base_out[off:off + k].float()).to(mlp_out.dtype))
                            else:
                                idx_t = torch.nonzero(m, as_tuple=False).squeeze(-1)
                                k = int(idx_t.numel())
                                seg_out[idx_t] = (mix * seg_out[idx_t].float() + (1.0 - mix) * base_out[off:off + k].float()).to(mlp_out.dtype)
                                del idx_t
                            off += k
                        del base_out
                elif active:
                    with _pih3_outside_malloc_graph():
                        work = []
                        for tag, mix in active:
                            spans = _pih3_modality_spans(mod_segments, tag)
                            if spans:
                                work.append((mix, spans))
                        if work:
                            dev = h.device
                            cdtype = h.dtype if h.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
                            # pinned host buffers -> non_blocking copies (int8 QuantizedTensor = half PCIe bytes + native Tensor Cores)
                            w1 = _pih3_to_compute_device(fc1_w, dev, cdtype)
                            b1 = _pih3_to_compute_device(fc1_b, dev, cdtype) if fc1_b is not None else None
                            w2 = _pih3_to_compute_device(fc2_w, dev, cdtype)
                            b2 = _pih3_to_compute_device(fc2_b, dev, cdtype) if fc2_b is not None else None
                            for mix, spans in work:
                                if len(spans) == 1 and spans[0][2] is None:
                                    a, b, _ = spans[0]
                                    base_out = _pih3_base_mlp_chunked(h[a:b].to(cdtype), w1, b1, w2, b2)
                                    blended = (mix * mlp_out[a:b].float() + (1.0 - mix) * base_out.float()).to(mlp_out.dtype)
                                    mlp_out[a:b].copy_(blended)
                                    del base_out, blended
                                else:
                                    h_tok = torch.cat([h[a:b] if m is None else h[a:b][m] for a, b, m in spans], dim=0).to(cdtype)
                                    base_out = _pih3_base_mlp_chunked(h_tok, w1, b1, w2, b2)
                                    del h_tok
                                    off = 0
                                    for a, b, m in spans:
                                        seg_out = mlp_out[a:b]
                                        if m is None:
                                            k = b - a
                                            blended = (mix * seg_out.float() + (1.0 - mix) * base_out[off:off + k].float()).to(mlp_out.dtype)
                                            seg_out.copy_(blended)
                                            del blended
                                            off += k
                                        else:
                                            idx_t = torch.nonzero(m, as_tuple=False).squeeze(-1)
                                            k = int(idx_t.numel())
                                            blended = (mix * seg_out[idx_t].float() + (1.0 - mix) * base_out[off:off + k].float()).to(mlp_out.dtype)
                                            seg_out[idx_t] = blended
                                            del blended, idx_t
                                            off += k
                                    del base_out
                            del w1, b1, w2, b2
                return _mod_gate(x, gate_mlp, mlp_out, mod_segments)
            return _token_mlp_forward

        patched.add_object_patch(f"diffusion_model.blocks.{n}.forward",
                                 _make_forward(blk, base_fc1, base_fc2, base_b1, base_b2, tuple(specs), lowrank))
        n_patched += 1
    _LOG.info("pi-H3: token_mlp audio=%s video=%s patched %d blocks (low-rank base path: %s; pinned dense base weights: %s, quant=%d MB, fp16=%d MB)",
              audio_cfg, video_cfg, n_patched, lowrank_blocks or "none", dense_blocks or "none",
              dense_quant_bytes // (1 << 20), dense_fp16_bytes // (1 << 20))
    return patched


def patch_pih3_audio_token_mlp(patched, blocks, mix, sigma_max=1.0):
    """audio_token_mlp: wrap diffusion_model.blocks.{n}.forward so ONLY audio tokens (mod_row % 3 == 2) blend
    their MLP output with base FL2VA MLP: mix*adapter + (1-mix)*base."""
    return patch_pih3_token_mlps(patched, audio_cfg={"blocks": blocks, "mix": mix, "sigma_max": sigma_max})


def patch_pih3_video_token_mlp(patched, blocks, mix, sigma_max=1.0):
    """video_token_mlp: wrap diffusion_model.blocks.{n}.forward so ONLY video tokens (mod_row % 3 == 0) blend
    their MLP output with base FL2VA MLP when sigma <= sigma_max."""
    return patch_pih3_token_mlps(patched, video_cfg={"blocks": blocks, "mix": mix, "sigma_max": sigma_max})


def edit_pih3_dwd_norm_scale(dwd_sd, scale):
    """dwd_norm_scale: scale (1 + scale_vec) in MiniMaxH3DWDNormOut by `scale`, i.e.
    scale_vec' = scale * scale_vec + (scale - 1). Acts on the first half of dwd_norm_out.linear.{weight,bias}."""
    import torch
    g = float(scale)
    wk, bk = "dwd_norm_out.linear.weight", "dwd_norm_out.linear.bias"
    if wk not in dwd_sd:
        _LOG.warning("pi-H3: dwd_norm_scale %.3f skipped (%s missing from dwd_sd)", g, wk)
        return dwd_sd
    w = dwd_sd[wk]
    half = w.shape[0] // 2
    w_new = w.float().clone()
    w_new[:half] *= g
    dwd_sd[wk] = w_new.to(w.dtype)
    if bk in dwd_sd:
        b = dwd_sd[bk]
        b_new = b.float().clone()
        b_new[:half] = b_new[:half] * g + (g - 1.0)
        dwd_sd[bk] = b_new.to(b.dtype)
    else:
        b_new = torch.zeros(w.shape[0], dtype=torch.float32, device=w.device)
        b_new[:half] = g - 1.0
        dwd_sd[bk] = b_new.to(w.dtype)
    _LOG.info("pi-H3: dwd_norm_scale %.3f applied to dwd_norm_out.linear (half=%d)", g, half)
    return dwd_sd


def edit_pih3_dwd_rgb_fold(dwd_sd, contrast=1.0, lift=0.0, sat=1.0):
    """dwd_rgb_fold: exact affine RGB transform rgb' = contrast * M_sat @ (rgb - 0.5) + 0.5 + lift folded directly into
    dwd_pixel_refiner.{proj_out, first_frame_proj_out} BEFORE sol_h3's COLOR_STD/COLOR_MEAN codec and clamp(-1, 1).
    Zero runtime overhead and recovers shadow detail before clipping."""
    import torch
    color_mean = torch.tensor((-0.03, -0.088, -0.188), dtype=torch.float64)
    color_std = torch.tensor((0.458, 0.448, 0.45), dtype=torch.float64)
    a = 0.5 * color_std
    b0 = 0.5 * (color_mean + 1.0)

    lw = torch.tensor((0.2126, 0.7152, 0.0722), dtype=torch.float64)
    c, lf, s = float(contrast), float(lift), float(sat)
    m_sat = s * torch.eye(3, dtype=torch.float64) + (1.0 - s) * torch.ones((3, 1), dtype=torch.float64) * lw[None, :]
    M = c * m_sat
    d = (0.5 + lf) - M @ torch.full((3,), 0.5, dtype=torch.float64)

    # y_raw'_i = sum_j (M_ij * a_j / a_i) * y_raw_j + (sum_j M_ij * b0_j + d_i - b0_i) / a_i
    M_y = (M * (a[None, :] / a[:, None])).to(torch.float32)
    d_y = ((M @ b0 + d - b0) / a).to(torch.float32)

    n_folded = 0
    for prefix in ("dwd_pixel_refiner.proj_out", "dwd_pixel_refiner.first_frame_proj_out"):
        wk, bk = f"{prefix}.weight", f"{prefix}.bias"
        if wk not in dwd_sd or bk not in dwd_sd:
            continue
        W, B = dwd_sd[wk], dwd_sd[bk]
        if W.shape[0] % 3 != 0 or B.shape[0] != W.shape[0]:
            raise ValueError(f"dwd_rgb_fold: unexpected shapes for {prefix}: W={tuple(W.shape)}, B={tuple(B.shape)}")
        K, D = W.shape[0] // 3, W.shape[1]
        my = M_y.to(device=W.device)
        dy = d_y.to(device=B.device)
        W_new = torch.einsum("ij,jkd->ikd", my, W.float().view(3, K, D)).reshape_as(W).to(W.dtype)
        B_new = (torch.einsum("ij,jk->ik", my, B.float().view(3, K)) + dy[:, None]).reshape_as(B).to(B.dtype)
        dwd_sd[wk] = W_new
        dwd_sd[bk] = B_new
        n_folded += 1
    _LOG.info("pi-H3: dwd_rgb_fold contrast=%.3f lift=%.4f sat=%.3f folded into %d DWD pixel projections",
              c, lf, s, n_folded)
    return dwd_sd


def edit_pih3_dwd_norm_shift_var(dwd_sd, shift_scale=1.0, var_scale=1.0):
    """dwd_norm_shift_scale / dwd_norm_var_scale on dwd_norm_out.linear.{weight, bias} ([2H, 8] / [2H]; first half = scale, second half = shift).
    shift' = shift_scale * shift. scale' = mean_c(scale) + var_scale * (scale - mean_c(scale)), the mean over the H channels: LN(x) * (1 + scale)
    is linear in scale, so the channel-mean gain is kept at EVERY timestep embedding while the channel-wise spread shrinks by exactly var_scale."""
    import torch
    ss, vs = float(shift_scale), float(var_scale)
    wk, bk = "dwd_norm_out.linear.weight", "dwd_norm_out.linear.bias"
    if wk not in dwd_sd:
        _LOG.warning("pi-H3: dwd_norm_shift/var skipped (%s missing from dwd_sd)", wk)
        return dwd_sd
    w = dwd_sd[wk]
    half = w.shape[0] // 2
    wf = w.float().clone()
    w_s = wf[:half]
    wf[:half] = w_s.mean(dim=0, keepdim=True) + vs * (w_s - w_s.mean(dim=0, keepdim=True))
    wf[half:] *= ss
    dwd_sd[wk] = wf.to(w.dtype)
    if bk in dwd_sd:
        b = dwd_sd[bk]
        bf = b.float().clone()
        b_s = bf[:half]
        bf[:half] = b_s.mean() + vs * (b_s - b_s.mean())
        bf[half:] *= ss
        dwd_sd[bk] = bf.to(b.dtype)
    _LOG.info("pi-H3: dwd_norm_out shift x%.3f, channel spread of scale x%.3f (half=%d)", ss, vs, half)
    return dwd_sd


def edit_pih3_dwd_rgb_matrix(dwd_sd, M=None, d=None, equalize_first_frame=False):
    """dwd_rgb_matrix: the exact affine RGB transform rgb' = M @ rgb + d (rgb in [0, 1]) folded into dwd_pixel_refiner.{proj_out,
    first_frame_proj_out}, through sol_h3's COLOR_STD / COLOR_MEAN codec (same math as edit_pih3_dwd_rgb_fold, any 3x3 M).
    equalize_first_frame: FIRST rescale each RGB channel of first_frame_proj_out.weight so its mean row L2 norm equals proj_out's
    (the first frame's gain pulse), THEN fold the same affine into both."""
    import torch
    color_mean = torch.tensor((-0.03, -0.088, -0.188), dtype=torch.float64)
    color_std = torch.tensor((0.458, 0.448, 0.45), dtype=torch.float64)
    a = 0.5 * color_std
    b0 = 0.5 * (color_mean + 1.0)
    Mt = torch.eye(3, dtype=torch.float64) if M is None else torch.as_tensor(M, dtype=torch.float64).reshape(3, 3)
    dt = torch.zeros(3, dtype=torch.float64) if d is None else torch.as_tensor(d, dtype=torch.float64).reshape(3)
    M_y = (Mt * (a[None, :] / a[:, None])).to(torch.float32)
    d_y = ((Mt @ b0 + dt - b0) / a).to(torch.float32)

    wk_p, wk_f = "dwd_pixel_refiner.proj_out.weight", "dwd_pixel_refiner.first_frame_proj_out.weight"
    if equalize_first_frame and wk_p in dwd_sd and wk_f in dwd_sd:
        Wp, Wf = dwd_sd[wk_p], dwd_sd[wk_f]
        if Wp.shape[0] % 3 or Wf.shape[0] % 3:
            raise ValueError(f"dwd_rgb_matrix: unexpected shapes proj_out={tuple(Wp.shape)} first_frame_proj_out={tuple(Wf.shape)}")
        np_ = Wp.float().view(3, -1, Wp.shape[1]).norm(dim=-1).mean(dim=-1)
        nf_ = Wf.float().view(3, -1, Wf.shape[1]).norm(dim=-1).mean(dim=-1)
        gain = np_ / nf_.clamp_min(1e-12)
        dwd_sd[wk_f] = (Wf.float().view(3, -1, Wf.shape[1]) * gain[:, None, None]).reshape_as(Wf).to(Wf.dtype)
        _LOG.info("pi-H3: dwd_rgb_matrix equalized first_frame_proj_out per-channel row norms by %s", [round(float(g), 4) for g in gain])

    n_folded = 0
    for prefix in ("dwd_pixel_refiner.proj_out", "dwd_pixel_refiner.first_frame_proj_out"):
        wk, bk = f"{prefix}.weight", f"{prefix}.bias"
        if wk not in dwd_sd or bk not in dwd_sd:
            continue
        W, B = dwd_sd[wk], dwd_sd[bk]
        if W.shape[0] % 3 != 0 or B.shape[0] != W.shape[0]:
            raise ValueError(f"dwd_rgb_matrix: unexpected shapes for {prefix}: W={tuple(W.shape)}, B={tuple(B.shape)}")
        K, D = W.shape[0] // 3, W.shape[1]
        my, dy = M_y.to(device=W.device), d_y.to(device=B.device)
        dwd_sd[wk] = torch.einsum("ij,jkd->ikd", my, W.float().view(3, K, D)).reshape_as(W).to(W.dtype)
        dwd_sd[bk] = (torch.einsum("ij,jk->ik", my, B.float().view(3, K)) + dy[:, None]).reshape_as(B).to(B.dtype)
        n_folded += 1
    _LOG.info("pi-H3: dwd_rgb_matrix M=%s d=%s equalize_first_frame=%s folded into %d DWD pixel projections",
              Mt.tolist(), dt.tolist(), bool(equalize_first_frame), n_folded)
    return dwd_sd


PIH3_SPLIT_B46_DEFAULT_LORAS = {
    "1.5": {4: "pi-H3\\minimax_pi_h3_1_5_4step_fl2va_pruned_rank_64_fp16.safetensors",
            2: "pi-H3\\minimax_pi_h3_1_5_2step_fl2va_pruned_rank_64_fp16.safetensors"},
    "1.0": {4: "pi-H3\\minimax_pi_h3_4step_fl2va_pruned_rank_64_fp16.safetensors",
            2: "pi-H3\\minimax_pi_h3_2step_fl2va_pruned_rank_64_fp16.safetensors"},
}


def pih3_split_b46_lora_file(value, adapter_file):
    """The LoRA file (relative to the loras folder) for split_b46_lora: the string itself, or for True the Kijai LoRA matching the
    adapter's version and step count (read from the adapter file name: '1_5' = 1.5 DWD, else a 'pi_h3_' name = 1.0 DWD; '4step' / '2step').
    None for True when the adapter is anything else (UltraFrame, an unknown file): the caller skips split_b46_lora with a warning."""
    if isinstance(value, str):
        return value
    name = str(adapter_file or "").replace("/", "\\").split("\\")[-1]
    m = re.search(r"(\d)step", name)
    steps = int(m.group(1)) if m else None
    if "1_5" in name:
        family = "1.5"
    elif name.startswith("pi_h3_"):
        family = "1.0"
    else:
        return None
    return PIH3_SPLIT_B46_DEFAULT_LORAS[family].get(steps)


def pih3_resolve_split_b46_lora(value, adapter_file):
    """Full path of the split_b46_lora LoRA, or None (with a WARNING) when `value` is True and either the adapter has no matching Kijai LoRA
    or that LoRA is not installed: the render then runs as plain 1.5 DWD instead of crashing. An explicit file name that is missing raises."""
    import folder_paths
    rel = pih3_split_b46_lora_file(value, adapter_file)
    if isinstance(value, str):
        return rel if os.path.isfile(rel) else folder_paths.get_full_path_or_raise("loras", rel)
    if rel is None:
        _LOG.warning("pi-H3: split_b46_lora skipped: no matching Kijai LoRA for adapter %r (only the 1.5 / 1.0 DWD 2- and 4-step adapters have one)",
                     adapter_file)
        return None
    full = folder_paths.get_full_path("loras", rel)
    if not full:
        _LOG.warning("pi-H3: split_b46_lora skipped: LoRA %r is not in the ComfyUI loras folder (install it to enable the split); "
                     "blocks 46-49 run the DWD weights on every step", rel)
        return None
    return full


def _pih3_is_final_step(transformer_options):
    """Same test as minimax_h3_dwd.py: the DWD head fires when this call's sigma is the last positive sigma of the sampler's schedule.
    Missing sigmas -> True (safe: behave like the stock DWD adapter)."""
    import torch
    if not isinstance(transformer_options, dict):
        return True
    sigmas = transformer_options.get("sigmas")
    sample_sigmas = transformer_options.get("sample_sigmas")
    if sigmas is None or sample_sigmas is None:
        return True
    pos = sample_sigmas[sample_sigmas > 0]
    return bool(pos.numel() > 0 and torch.isclose(sigmas.flatten()[0].float(), pos[-1].float().to(sigmas.device), rtol=1e-4, atol=1e-5))


def _pih3_load_b46_lora(lora_path, blocks):
    """blocks.{n}.* tensors of a Kijai pi-H3 LoRA -> {n: {...}} (CPU fp16 factors, float scales). Both 'diffusion_model.blocks.N.' and
    'blocks.N.' prefixes. Raises if a needed tensor is missing, so a wrong file cannot silently do nothing."""
    from safetensors import safe_open
    out = {}
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for n in blocks:
            def find(suffix):
                for pfx in (f"diffusion_model.blocks.{n}.", f"blocks.{n}."):
                    if pfx + suffix in keys:
                        return pfx + suffix
                return None
            ent = {}
            k = find("adaln_proj.linear.diff")
            if k is None:
                raise ValueError(f"split_b46_lora: {os.path.basename(lora_path)} has no blocks.{n}.adaln_proj.linear.diff")
            ent["adaln_diff"] = f.get_tensor(k)
            for layer in ("attn.out_proj", "mlp.fc1", "mlp.fc2"):
                ka, kb = find(f"{layer}.lora_A.weight"), find(f"{layer}.lora_B.weight")
                if ka is None or kb is None:
                    raise ValueError(f"split_b46_lora: {os.path.basename(lora_path)} has no blocks.{n}.{layer}.lora_A/B.weight")
                A, B = f.get_tensor(ka), f.get_tensor(kb)
                kal = find(f"{layer}.alpha")
                scale = float(f.get_tensor(kal).float().item()) / A.shape[0] if kal is not None else 1.0
                ent[layer] = (A, B, scale)
            out[n] = ent
    return out


def patch_pih3_split_b46_lora(patched, lora_path, blocks=(46, 47, 48, 49)):
    """split_b46_lora: on every step BEFORE the last one (the steps where the DWD head is idle) run `blocks` as BASE + the Kijai 1.5 LoRA
    (adaln_proj diff, attn.out_proj, mlp.fc1, mlp.fc2) instead of the adapter's full-rank DWD tensors; on the last step call the previous
    forward untouched (bit-for-bit the stock DWD adapter, plus any audio/video_token_mlp wrapper already installed).
    adaln_proj goes through the block's own AdalnProj with only its `linear` swapped, so silu / reshape / chunk stay the model's own code;
    attn.out_proj is swapped only while `state['step13']` is set around the attention call. Base weights are pinned host copies of the
    UNPATCHED base (int8 stays int8). Call this AFTER patch_pih3_token_mlps so it wraps that wrapper."""
    import torch
    import torch.nn.functional as F
    _mod_scale_shift, _mod_gate, _ = _pih3_minimax_helpers()
    dm = patched.model.diffusion_model
    blocks = tuple(int(b) for b in blocks)
    lora = _pih3_load_b46_lora(lora_path, blocks)
    obj_patches = getattr(patched, "object_patches", None) or {}
    logged = {"first": False}

    def _prev(name, live):
        return obj_patches.get(name) or live

    for n in blocks:
        blk = dm.blocks[n]
        ent = lora[n]
        lin = blk.adaln_proj.linear
        w_ad = _pih3_base_raw(dm, f"blocks.{n}.adaln_proj.linear.weight")
        w_ad = (w_ad.dequantize() if hasattr(w_ad, "dequantize") else w_ad).detach().to(device="cpu", dtype=torch.float32)
        adaln_w = _pih3_pinned_copy((w_ad + ent["adaln_diff"].float()).to(torch.float16))
        adaln_b = (_pih3_pinned_copy(_pih3_base_raw(dm, f"blocks.{n}.adaln_proj.linear.bias"))
                   if getattr(lin, "bias", None) is not None else None)
        base = {}
        for layer, mod in (("attn.out_proj", blk.attn.out_proj), ("mlp.fc1", blk.mlp.fc1), ("mlp.fc2", blk.mlp.fc2)):
            base[layer] = (_pih3_pinned_copy(_pih3_base_raw(dm, f"blocks.{n}.{layer}.weight")),
                           _pih3_pinned_copy(_pih3_base_raw(dm, f"blocks.{n}.{layer}.bias")) if getattr(mod, "bias", None) is not None else None)
        state = {"step13": False, "adaln": False}
        dev_cache = {}

        def _factors(layer, dev, dt, ent=ent, dev_cache=dev_cache):
            key = (layer, str(dev), dt)
            if key not in dev_cache:
                A, B, s = ent[layer]
                dev_cache[key] = (A.to(device=dev, dtype=dt), B.to(device=dev, dtype=dt), s)
            return dev_cache[key]

        def _lin_lora(x, layer, dev_w=None, base=base, factors=_factors):
            dev, cdt = x.device, (x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16)
            A, B, s = factors(layer, dev, cdt)
            if dev_w is not None:
                y = _pih3_linear_safe(x, dev_w[0], dev_w[1])
            else:
                w, b = base[layer]
                with _pih3_outside_malloc_graph():
                    wd = _pih3_to_compute_device(w, dev, cdt)
                    bd = _pih3_to_compute_device(b, dev, cdt) if b is not None else None
                    y = _pih3_linear_safe(x, wd, bd)
                    del wd, bd
            lo = F.linear(F.linear(x.to(cdt), A), B)
            if s != 1.0:
                lo = lo * s
            return y + lo.to(y.dtype)

        def _mlp_lora(h, base=base, _lin_lora=_lin_lora):
            chunk = _pih3_mlp_chunk_size(h.device)
            n_tok = int(h.shape[0])
            dev, cdt = h.device, (h.dtype if h.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16)
            outs = []
            with _pih3_outside_malloc_graph():
                # the base fc1 / fc2 cross PCIe once per call, not once per token chunk
                dev_w = {layer: (_pih3_to_compute_device(base[layer][0], dev, cdt),
                                 _pih3_to_compute_device(base[layer][1], dev, cdt) if base[layer][1] is not None else None)
                         for layer in ("mlp.fc1", "mlp.fc2")}
                try:
                    for i in range(0, n_tok, chunk):
                        y = _lin_lora(h[i:i + chunk], "mlp.fc1", dev_w["mlp.fc1"])
                        gate, up = y.chunk(2, dim=-1)
                        act = F.silu(gate).mul_(up)
                        del y, gate, up
                        outs.append(_lin_lora(act, "mlp.fc2", dev_w["mlp.fc2"]))
                        del act
                finally:
                    del dev_w
            return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

        fwd_name = f"diffusion_model.blocks.{n}.forward"
        out_name = f"diffusion_model.blocks.{n}.attn.out_proj.forward"
        lin_name = f"diffusion_model.blocks.{n}.adaln_proj.linear.forward"
        prev_forward = _prev(fwd_name, blk.forward)
        prev_out = _prev(out_name, blk.attn.out_proj.forward)
        prev_lin = _prev(lin_name, lin.forward)

        def _make(block, n, state, prev_forward, prev_out, prev_lin, adaln_w, adaln_b, _lin_lora, _mlp_lora):
            def _out_proj_forward(y):
                return _lin_lora(y, "attn.out_proj") if state["step13"] else prev_out(y)

            def _lin_forward(x):
                if not state["adaln"]:
                    return prev_lin(x)
                dev, cdt = x.device, (x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16)
                with _pih3_outside_malloc_graph():
                    return F.linear(x, _pih3_to_compute_device(adaln_w, dev, cdt),
                                    _pih3_to_compute_device(adaln_b, dev, cdt) if adaln_b is not None else None)

            def _forward(x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
                kw = {} if attention is None else {"attention": attention}
                if _pih3_is_final_step(transformer_options):
                    return prev_forward(x, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options, **kw)
                if not logged["first"]:
                    logged["first"] = True
                    _LOG.info("pi-H3: split_b46_lora is active on a pre-final step (block %d runs base + 1.5 LoRA)", n)
                attn_fn = block.attn if attention is None else attention
                state["adaln"] = True
                try:
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
                finally:
                    state["adaln"] = False
                h = _mod_scale_shift(block.norm1(x), shift_msa, scale_msa, mod_segments)
                state["step13"] = True
                try:
                    a_out = attn_fn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
                finally:
                    state["step13"] = False
                x = _mod_gate(x, gate_msa, a_out, mod_segments)
                h = _mod_scale_shift(block.norm2(x), shift_mlp, scale_mlp, mod_segments)
                return _mod_gate(x, gate_mlp, _mlp_lora(h), mod_segments)
            return _forward, _out_proj_forward, _lin_forward

        f_fwd, f_out, f_lin = _make(blk, n, state, prev_forward, prev_out, prev_lin, adaln_w, adaln_b, _lin_lora, _mlp_lora)
        patched.add_object_patch(lin_name, f_lin)
        patched.add_object_patch(out_name, f_out)
        patched.add_object_patch(fwd_name, f_fwd)
    _LOG.info("pi-H3: split_b46_lora patched blocks %s from %s", list(blocks), lora_path)
    return patched


def patch_pih3_audio_final_adaln(patched, mix, parts=("shift", "scale"), sigma_max=1.0):
    """audio_final_adaln: wrap diffusion_model.final_layer.forward via ModelPatcher.add_object_patch so video_seg keeps
    the adapter's exact final_layer.adaln_proj (shift, scale), while audio_seg blends selected parts with the unpatched
    base FL2VA final_layer.adaln_proj: mix*adapter + (1-mix)*base."""
    import torch
    import torch.nn.functional as F
    _, _, _pdd_head = _pih3_minimax_helpers()
    dm = patched.model.diffusion_model
    fl = dm.final_layer
    base_w = _pih3_base_tensor(dm, "final_layer.adaln_proj.linear.weight").detach().to(device="cpu", dtype=torch.float32, copy=True).contiguous()
    b_attr = getattr(fl.adaln_proj.linear, "bias", None)
    base_b = (_pih3_base_tensor(dm, "final_layer.adaln_proj.linear.bias").detach().to(device="cpu", dtype=torch.float32, copy=True).contiguous()
              if b_attr is not None else None)
    part_set = set(parts)

    def _audio_final_forward(x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        shift, scale = fl.adaln_proj(t_emb)
        n = fl.pdd_steps
        if n > 1:
            if sample_sigmas is None:
                raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
            i = int((sample_sigmas - sigma).abs().argmin())
            sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
            start, stop = (min(range(n + 1), key=lambda k: abs(grids[0][k] - float(s))) for s in (sigma, sigma_next))
            start = min(start, n - 1)
            stop = max(stop, start + 1)

        a_shift, a_scale = shift, scale
        sig_val = float(sigma.flatten()[0]) if hasattr(sigma, "flatten") else float(sigma)
        if audio_seg is not None and fl.audio_out is not None and sig_val <= sigma_max:
            with _pih3_outside_malloc_graph():
                dev = t_emb.device
                cdtype = t_emb.dtype
                t_in = F.silu(t_emb) if getattr(fl.adaln_proj, "apply_silu", True) else t_emb
                bw = base_w.to(device=dev, dtype=cdtype)
                bb = base_b.to(device=dev, dtype=cdtype) if base_b is not None else None
                bx = F.linear(t_in, bw, bb)
                del bw, bb
                bx = bx.view(bx.shape[0] * fl.adaln_proj.modalities, fl.adaln_proj.expand * fl.adaln_proj.hidden)
                b_shift, b_scale = bx.chunk(fl.adaln_proj.expand, dim=-1)
                if "shift" in part_set:
                    a_shift = (mix * shift.float() + (1.0 - mix) * b_shift.float()).to(shift.dtype)
                if "scale" in part_set:
                    a_scale = (mix * scale.float() + (1.0 - mix) * b_scale.float()).to(scale.dtype)
                del bx, b_shift, b_scale

        out = []
        for idx_stream, (head, seg, grid) in enumerate(zip((fl.video_out, fl.audio_out), (video_seg, audio_seg), grids)):
            sh, sc = (a_shift, a_scale) if idx_stream == 1 else (shift, scale)
            h = fl._modulate(x, sh, sc, seg)
            out.append(head(h) if n == 1 else _pdd_head(head, h, grid, start, stop))
        return out

    patched.add_object_patch("diffusion_model.final_layer.forward", _audio_final_forward)
    _LOG.info("pi-H3: audio_final_adaln mix=%.2f parts=%s sigma_max=%.3f patched final_layer.forward (audio stream only)",
              mix, sorted(part_set), sigma_max)
    return patched


def _pih3_text_spans(transformer_options):
    """Extract contiguous (start, stop) slices for text tokens from minimax_h3_layout (or text_len fallback)."""
    if not isinstance(transformer_options, dict):
        return []
    layout = transformer_options.get("minimax_h3_layout")
    if layout is not None and hasattr(layout, "segments"):
        return [(int(a), int(b)) for a, b, kind in layout.segments if kind == "text" and int(b) > int(a)]
    tl = transformer_options.get("text_len")
    if tl is not None and int(tl) > 0:
        return [(0, int(tl))]
    return []


def _pih3_attn_runtime():
    """Return (AttentionTensorContainer, optimized_attention, model_management, quant_ops) with a clean PyTorch fallback."""
    try:
        import comfy.ldm.minimax.model as mm_mod
        import comfy.model_management as mm_mgmt
        import comfy.quant_ops as q_ops
        return mm_mod.AttentionTensorContainer, mm_mod.optimized_attention, mm_mgmt, q_ops
    except ImportError:
        import torch.nn.functional as F

        def _identity_wrap(t):
            return t

        def _eager_attn(q, k, v, heads, preferred_attention=None, mask=None, skip_reshape=True, transformer_options={}):
            override = transformer_options.get("optimized_attention_override") if isinstance(transformer_options, dict) else None
            if override is not None:
                return override(
                    lambda qq, kk, vv, hh, **kw: F.scaled_dot_product_attention(qq, kk, vv).transpose(1, 2).reshape(qq.shape[0], qq.shape[2], -1),
                    q, k, v, heads, mask=mask, skip_reshape=skip_reshape, transformer_options=transformer_options,
                )
            out = F.scaled_dot_product_attention(q, k, v)
            return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)

        return _identity_wrap, _eager_attn, None, None


def patch_pih3_text_attn_boost(patched, blocks, k_scale=1.15, v_scale=1.0, sigma_min=0.85):
    """text_attn_boost: wrap diffusion_model.blocks.{n}.attn.forward via ModelPatcher.add_object_patch so on early
    layout steps (sigma >= sigma_min), text token keys (and optionally values) are scaled IN PLACE AFTER k_norm/RoPE.
    Because scaling happens post-k_norm, video->text attention logits scale directly by k_scale while video->video
    attention, audio tokens, sol-attn / BlockSparseAttention, and comfy-aimdo malloc graphs stay 100% intact."""
    import torch
    dm = patched.model.diffusion_model
    sel = sorted(_parse_block_set(blocks))
    n_blocks = len(dm.blocks)
    ks, vs, smin = float(k_scale), float(v_scale), float(sigma_min)
    wrap_tc, opt_attn, mm_mgmt, q_ops = _pih3_attn_runtime()
    n_patched = 0

    for n in sel:
        if not 0 <= n < n_blocks:
            continue
        attn_mod = dm.blocks[n].attn

        def _make_attn_forward(attn):
            def _boosted_attn_forward(x, rope_freqs=None, transformer_options={}):
                s = x.shape[0]
                q, k, v = attn.qkv_proj(x).split(attn.heads * attn.head_dim, dim=-1)
                v = v.view(s, attn.heads, attn.head_dim)
                if rope_freqs is not None and mm_mgmt is not None and q_ops is not None:
                    q = q.view(1, s, attn.heads, attn.head_dim)
                    k = k.view(1, s, attn.heads, attn.head_dim)
                    qw = mm_mgmt.cast_to(attn.q_norm.weight, device=x.device)
                    kw = mm_mgmt.cast_to(attn.k_norm.weight, device=x.device)
                    rot = rope_freqs.shape[-3] * 2
                    if mm_mgmt.in_training:
                        q, k = q_ops.ck.rms_rope_split_half(
                            q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
                    else:
                        q_ops.ck.rms_rope_split_half_(
                            q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
                    q = q[0]
                    k = k[0]
                else:
                    q = attn.q_norm(q.view(s, attn.heads, attn.head_dim))
                    k = attn.k_norm(k.view(s, attn.heads, attn.head_dim))

                sig = _pih3_step_sigma(transformer_options)
                if (sig is None or sig >= smin) and (ks != 1.0 or vs != 1.0):
                    spans = _pih3_text_spans(transformer_options)
                    if spans:
                        if ks != 1.0:
                            if k.requires_grad and torch.is_grad_enabled():
                                k = k.clone()
                            for a, b in spans:
                                k[a:b].mul_(ks)
                        if vs != 1.0:
                            if v.requires_grad and torch.is_grad_enabled():
                                v = v.clone()
                            for a, b in spans:
                                v[a:b].mul_(vs)

                q = wrap_tc(q.transpose(0, 1).unsqueeze(0))
                k = wrap_tc(k.transpose(0, 1).unsqueeze(0))
                v = wrap_tc(v.transpose(0, 1).unsqueeze(0))
                out = opt_attn(
                    q, k, v, attn.heads,
                    preferred_attention=getattr(attn, "comfy_attention", None),
                    mask=None, skip_reshape=True, transformer_options=transformer_options,
                )
                return attn.out_proj(out.squeeze(0))
            return _boosted_attn_forward

        patched.add_object_patch(f"diffusion_model.blocks.{n}.attn.forward", _make_attn_forward(attn_mod))
        n_patched += 1

    _LOG.info("pi-H3: text_attn_boost blocks=%s k_scale=%.3f v_scale=%.3f sigma_min=%.3f patched %d attn modules",
              blocks, ks, vs, smin, n_patched)
    return patched


def filter_pih3_adapter_sd(adapter_sd, opts):
    """Drop adapter tensors per parse_pih3_adapter_opts (the dwd_ head is never touched here). Returns the dropped keys."""
    dropped = []
    blocks = set(opts.get("blocks") or [])
    for k in list(adapter_sd):
        if k.startswith("dwd_"):
            continue
        m = re.match(r"blocks\.(\d+)\.", k)
        drop = False
        if m and opts.get("blocks") is not None and int(m.group(1)) not in blocks:
            drop = True
        if k.startswith("final_layer.") and opts.get("keep_base_final_layer"):
            drop = True
        if k.startswith("final_layer.audio_out.") and opts.get("keep_base_audio_out"):
            drop = True
        if drop:
            del adapter_sd[k]
            dropped.append(k)
    return dropped


def pih3_base_name(model):
    """A label for the base model: the diffusion-model file the UNETLoader loaded it from, else "model input"."""
    init = getattr(model, "cached_patcher_init", None)
    try:
        return os.path.basename(str(init[1][0])) if init else PIH3_BASE_FROM_INPUT
    except (IndexError, TypeError):
        return PIH3_BASE_FROM_INPUT


def pih3_base_key(model):
    """Identity of the base model for the patched-model cache: the underlying module and its current patch set (a LoRA
    stacked on the model input changes patches_uuid). The cached clone holds a reference to model.model, so the id is not
    reused while the entry lives."""
    return ("input", id(getattr(model, "model", model)), str(getattr(model, "patches_uuid", "")))


def load_pih3_model(pack, base_model, adapter_file, strength=1.0, keep_dwd=False, opts=None):
    """The pi-H3 ModelPatcher: the FL2VA base with the pi-H3 adapter patched in, as the vendor graph does (UNETLoader ->
    Load LakonLab Adapter, strength 1).

    keep_dwd=False (pass 1): the adapter's `dwd_` tensors are dropped before patching. They are only the pixel head that
    decodes frames at the last step; without them the model never stashes pixels (a few GB per clip in lakonlab's
    DWD_PIXELS) and never fingerprints the output latent, and the sampler's latent is the same.
    keep_dwd=True (pass 2 refine): piFlow's own LakonLabAdapterLoader installs the head and its OUTER_SAMPLE wrapper.
    `base_model` is the extender's `model` input (the diffusion model node wired into it). The adapter is patched onto a CLONE
    (patch_model_with_adapter / LakonLabAdapterLoader both clone), so the input model itself is never modified."""
    import comfy.sd
    import comfy.utils
    import folder_paths
    model = base_model
    base_file = pih3_base_name(model)
    unet_config = model.model.model_config.unet_config
    image_model = unet_config.get("image_model")
    if image_model not in pack.ADAPTER_KEY_RULES:
        raise ValueError(f"pi-H3 adapters are not supported on {image_model} models; the diffusion model wired into the "
                         f"extender's model input ({base_file}) must be a MiniMax H3 base (FL2VA / hybrid / Ref2VA)")
    opts = opts or {}
    strength = float(opts.get("strength", strength))
    if pih3_is_comfy_lora(adapter_file):
        # Kijai's ComfyUI LoRA of the non-DWD adapter: ComfyUI's own LoRA loader, no head (keep_dwd has nothing to keep).
        if opts.get("pre_loras"):
            model = apply_pih3_pre_loras(model, opts["pre_loras"])
        lora_sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", adapter_file))
        patched = comfy.sd.load_lora_for_models(model, None, lora_sd, float(strength), 0)[0]
        _apply_pih3_post_opts(patched, opts, adapter_file)
        _LOG.info("pi-H3: loaded %s + %s as a ComfyUI LoRA (%d tensors, strength %.2f, no DWD head: VAE decode)",
                  base_file, adapter_file, len(lora_sd), float(strength))
        return patched
    if keep_dwd and not opts:
        patched = pack.LakonLabAdapterLoader().load_adapter(model, adapter_file, float(strength))[0]
        _LOG.info("pi-H3: loaded %s + %s with the dwd_ head kept", base_file, adapter_file)
        return patched
    key_mapping = pack.ADAPTER_KEY_RULES[image_model](unet_config)
    adapter_sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", adapter_file))
    if opts.get("adapter_blend"):
        ab = opts["adapter_blend"]
        other_sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", ab["file"]))
        n_pairs, n_full, n_skip = blend_pih3_adapters(adapter_sd, other_sd, ab["mix"], set(ab["blocks"]), ab["nonblock"], ab.get("modules"), ab.get("audio_rows"),
                                                        _load_blend_neurons(ab.get("neurons")))
        del other_sd
        _LOG.info("pi-H3: adapter_blend %s mix=%.3f blocks=%s : %d lora pairs rank-concat, %d full tensors blended, %d skipped",
                  ab["file"], ab["mix"], ab["blocks"], n_pairs, n_full, n_skip)
    if opts:
        dropped = filter_pih3_adapter_sd(adapter_sd, opts)
        _LOG.info("pi-H3 adapter options %s: LoRA strength %.2f, %d adapter tensors dropped (base weights kept there)",
                  opts, strength, len(dropped))
        if opts.get("audio_lora_mask"):
            alm = opts["audio_lora_mask"]
            aw = comfy.utils.get_attr(model.model.diffusion_model, "final_layer.audio_out.weight")
            if hasattr(aw, "dequantize"): aw = aw.dequantize()
            _LOG.info("pi-H3: audio_lora_mask %s scaled %d adapter lora_B tensors", alm,
                      mask_pih3_audio_loras(adapter_sd, aw, alm["k"], alm["blocks"], alm["factor"], alm["layers"]))
        if opts.get("audio_neuron_mask"):
            anm = opts["audio_neuron_mask"]
            import json as _json
            with open(os.path.join(folder_paths.get_output_directory(), "activation_probe", anm["map"])) as fh:
                probe_map = _json.load(fh)
            done = mask_pih3_audio_neurons(adapter_sd, probe_map, anm["top"], anm["ratio_min"], anm["blocks"], anm["factor"])
            _LOG.info("pi-H3: audio_neuron_mask %s selected %d neurons over %d LoRA blocks (factor %.2f); per block %s",
                      anm, sum(done.values()), len(done), anm["factor"], done)
        for cn in opts.get("colour_neurons") or []:
            colour_neurons_lora(adapter_sd, model, cn)
        if opts.get("block_strength"):
            _LOG.info("pi-H3: block_strength scaled %d adapter LoRA tensors", scale_pih3_block_loras(adapter_sd, opts["block_strength"]))
        if opts.get("pre_loras"):
            model = apply_pih3_pre_loras(model, opts["pre_loras"])
    if keep_dwd:
        # piFlow's LakonLabAdapterLoader.load_adapter, on the filtered state dict
        mod = sys.modules[pack.LakonLabAdapterLoader.__module__]
        dwd_sd = {k: adapter_sd.pop(k) for k in list(adapter_sd) if k.startswith("dwd_")}
        patched = pack.patch_model_with_adapter(model, adapter_sd, key_mapping, float(strength))
        if dwd_sd:
            if opts.get("dwd_norm_scale") is not None:
                edit_pih3_dwd_norm_scale(dwd_sd, opts["dwd_norm_scale"])
            if opts.get("dwd_rgb_fold") is not None:
                drf = opts["dwd_rgb_fold"]
                edit_pih3_dwd_rgb_fold(dwd_sd, drf["contrast"], drf["lift"], drf["sat"])
            if opts.get("dwd_norm_shift_scale") is not None or opts.get("dwd_norm_var_scale") is not None:
                edit_pih3_dwd_norm_shift_var(dwd_sd, opts.get("dwd_norm_shift_scale", 1.0), opts.get("dwd_norm_var_scale", 1.0))
            if opts.get("dwd_rgb_matrix") is not None:
                drm = opts["dwd_rgb_matrix"]
                edit_pih3_dwd_rgb_matrix(dwd_sd, drm["M"], drm["d"], drm["equalize_first_frame"])
            patched = mod.DWD_HEAD_PATCHES[image_model](patched, dwd_sd, mod.load_adapter_module)
        _apply_pih3_post_opts(patched, opts, adapter_file)
        _LOG.info("pi-H3: loaded %s + %s with the dwd_ head kept (adapter options applied)", base_file, adapter_file)
        return patched
    dwd = [k for k in list(adapter_sd) if k.startswith("dwd_")]
    for k in dwd:
        del adapter_sd[k]
    patched = pack.patch_model_with_adapter(model, adapter_sd, key_mapping, float(strength))
    _apply_pih3_post_opts(patched, opts, adapter_file)
    _LOG.info("pi-H3: loaded %s + %s (%d adapter tensors, %d dwd_ head tensors dropped)", base_file, adapter_file,
              len(adapter_sd), len(dwd))
    return patched


def _apply_pih3_post_opts(patched, opts, adapter_file=None):
    """The adapter options that edit the PATCHED model (final layer / audio edits / token-gated hooks)."""
    if opts.get("final_layer_mix", 1.0) < 1:
        blend_pih3_final_layer(patched, opts["final_layer_mix"], opts.get("final_layer_mix_parts"))
    if opts.get("audio_channel_mix"):
        acm = opts["audio_channel_mix"]; blend_pih3_audio_channels(patched, acm["k"], acm["mix"], acm["parts"])
    if opts.get("audio_neuron_full"):
        anf = opts["audio_neuron_full"]
        import json as _jsn
        with open(os.path.join(__import__("folder_paths").get_output_directory(), "activation_probe", anf["map"])) as _fh:
            blend_pih3_full_neurons(patched, _jsn.load(_fh), anf["top"], anf["ratio_min"], anf["blocks"], anf["mix"],
                                        anf.get("colour_drop"))
    for _cn in opts.get("colour_neurons") or []:
        colour_neurons_full(patched, _cn)
    if opts.get("audio_mod_mix"):
        amm = opts["audio_mod_mix"]; blend_pih3_audio_modality(patched, amm["blocks"], amm["mix"], amm["parts"])
    for ed in opts.get("mod_edits") or []:
        edit_pih3_modality(patched, ed["modality"], ed["blocks"], ed["parts"], ed["mix"], ed["gain"], ed.get("chroma"))
    if opts.get("audio_out_gain") is not None:
        scale_pih3_audio_out(patched, opts["audio_out_gain"])
    if opts.get("audio_token_mlp") or opts.get("video_token_mlp"):
        patch_pih3_token_mlps(patched, audio_cfg=opts.get("audio_token_mlp"), video_cfg=opts.get("video_token_mlp"))
    if opts.get("split_b46_lora"):
        _sb = pih3_resolve_split_b46_lora(opts["split_b46_lora"], adapter_file)
        if _sb:
            patch_pih3_split_b46_lora(patched, _sb)
    if opts.get("audio_final_adaln"):
        afa = opts["audio_final_adaln"]
        patch_pih3_audio_final_adaln(patched, afa["mix"], afa.get("parts", ["shift", "scale"]), afa.get("sigma_max", 1.0))
    if opts.get("text_attn_boost"):
        tab = opts["text_attn_boost"]
        patch_pih3_text_attn_boost(patched, tab["blocks"], tab["k_scale"], tab["v_scale"], tab["sigma_min"])


def pih3_dwd_module(pack):
    """The piFlow module holding the DWD pixel stash (DWD_PIXELS, latent_fingerprint)."""
    return sys.modules[pack.get_dwd_pixels.__module__]


def cache_pih3_model(key, loader):
    """Patched pi-H3 models, newest last, at most _PIH3_CACHE_MAX (pass 1 and the DWD refine can differ). key[0] is the
    base's pih3_base_key: entries on another base are dropped first."""
    patcher = _PIH3_CACHE.get(key)
    if patcher is not None:
        return patcher, True
    for old in [k for k in _PIH3_CACHE if k and k[0] != key[0]]:
        _PIH3_CACHE.pop(old)
    while len(_PIH3_CACHE) >= _PIH3_CACHE_MAX:
        _PIH3_CACHE.pop(next(iter(_PIH3_CACHE)))
    patcher = loader()
    _PIH3_CACHE[key] = patcher
    return patcher, False


def pih3_sigmas(scheduler_cls, model, steps, version=PIH3_VERSION_DEFAULT):
    """The pi-Flow Scheduler's sigmas for the 2 / 4-step adapter, on `model`'s own (shifted) model sampling."""
    min_raw_t, max_raw_t, final_scale = PIH3_VERSIONS[check_pih3_version(version)][1][check_pih3_steps(steps, version)]
    return scheduler_cls().get_sigmas(model, int(steps), min_raw_t, max_raw_t, final_scale)[0]


def pass_sampler_name(turbo_mode, sampler_name):
    """HyperFlow was distilled for plain Euler; only Turbo LoRA mode uses the user's sampler."""
    return sampler_name if turbo_mode else "euler"


def hyperflow_tail_sigmas(grid, denoise):
    """Last round(steps x denoise) steps of HyperFlow's own 9-point grid (steps + 1 points)."""
    steps = len(grid) - 1
    tail = max(1, int(round(steps * float(denoise))))
    return grid[-(tail + 1):]


def parse_handoff_step(value):
    """Combo label ("3 \u00b7 Pika to 0.92") -> its leading integer; an unparseable value is the default."""
    m = re.match(r"\s*(\d+)", str(value))
    return int(m.group(1)) if m else HANDOFF_STEP_DEFAULT


def clamp_handoff_step(step, nfe):
    """Hand-off step k: Pika runs steps 1..k of its nfe-step schedule, so k is 1..nfe-1."""
    k = max(1, min(int(step), int(nfe) - 1))
    if k != int(step):
        _LOG.info("Pika -> Flash hand-off: handoff_step %s clamped to %d (pdd_nfe %d)", step, k, int(nfe))
    return k


def split_handoff_sigmas(pika_sigmas, k, flash_grid):
    """(pika_segment, flash_segment, sigma). Pika samples sigmas[0..k]; Flash continues from sigma = sigmas[k] on its own
    grid: [sigma] + the grid points below sigma (the grid ends with 0)."""
    pika = [float(x) for x in pika_sigmas]
    sigma = pika[k]
    flash = [sigma] + [float(g) for g in flash_grid if float(g) < sigma - 1e-6]
    return pika[:k + 1], flash, sigma


TURBO_ACCEL_MODE = "Turbo LoRA"


def clamp_diversity_steps(k, nfe):
    """Diversity-LoRA steps: 1..nfe-1 of the nfe-step turbo schedule (at least one step must stay plain turbo)."""
    return max(1, min(int(k), int(nfe) - 1))


def split_diversity_sigmas(sigmas, k):
    """(diversity_segment, turbo_segment): the diversity LoRA samples sigmas[0..k], plain turbo continues from sigmas[k]."""
    s = [float(x) for x in sigmas]
    return s[:k + 1], s[k:]


def diversity_p1_settings(accel_mode, lora, strength, steps):
    """Pass-1 fingerprint entry of the first-step diversity LoRA (None when it is off or not applicable, so every other
    pass-1 cache keeps its fingerprint)."""
    if str(accel_mode) != TURBO_ACCEL_MODE or lora in (None, "", "none"):
        return None
    return [str(lora), round(float(strength), 4), int(steps)]


def is_cfg_accel_mode(accel_mode):
    return str(accel_mode) in (CFG_ACCEL_MODE, CFG_HANDOFF_ACCEL_MODE)


def clamp_cfg_handoff_steps(k, steps):
    """CFG steps that run before Pika takes over: 1..steps-1 of the cfg_steps schedule."""
    return max(1, min(int(k), int(steps) - 1))


def cfg_pass1_settings(accel_mode, pass1_cfg, cfg_steps, negative_prompt, cfg_handoff_steps):
    """Pass-1 fingerprint entry of the undistilled modes (None in every other mode, so their caches keep their fingerprint).
    Everything that changes what the base model samples is in it: the guidance, the schedule length, the negative text and,
    for the hand-off, where Pika takes over."""
    if not is_cfg_accel_mode(accel_mode):
        return None
    entry = [float(pass1_cfg), int(cfg_steps), str(negative_prompt or "")]
    if str(accel_mode) == CFG_HANDOFF_ACCEL_MODE:
        entry.append(int(cfg_handoff_steps))
    return entry


def capture_x0_callback(base, store):
    """Sampler callback that records the latest denoised x0 in `store["x0"]` and then defers to `base`.

    ComfyUI hands every callback (step, x0, x, total_steps), so the clean estimate needs no look inside the guider
    (CFGGuider drops its `inner_model` as soon as sample() returns)."""
    def callback(step, x0, x, total_steps):
        store["x0"] = x0
        if base is not None:
            return base(step, x0, x, total_steps)
    return callback


def capture_x0_at_step_callback(base, store, step_index):
    """Sampler callback that keeps a copy of the x0 handed over at 0-based `step_index` (in `store["x0"]`) and then defers to `base`."""
    def callback(step, x0, x, total_steps):
        if int(step) == step_index:
            # a nested AV x0 is kept by reference (the sampler hands over a fresh tensor every step and never edits it)
            store["x0"] = x0 if getattr(x0, "is_nested", False) or not torch.is_tensor(x0) else x0.clone()
        if base is not None:
            return base(step, x0, x, total_steps)
    return callback


def _is_steppe_upscaler(model_name):
    """True for a ComfyUI-Steppe generative latent upscaler file (steppe_h3_video_259M_4step / _base), in any sub-folder."""
    return os.path.basename(str(model_name or "").replace("\\", "/")).lower().startswith("steppe_")


# ComfyUI-Spark-H3 compiles architecture-specific CUDA kernels: one node class per GPU generation, never a substitute.
SPARK_NODES_BY_CAPABILITY = {(12, 0): "MiniMaxH3SparkAttentionSM120", (8, 9): "MiniMaxH3SparkAttentionSM89", (8, 6): "MiniMaxH3SparkAttentionSM86"}
# Lakonik's pi-H3-1_5-DWD-Spark-SM120.json "speed" settings (every step sparse, which fits 2-4 step distilled H3 models)
SPARK_SPEED_SETTINGS = dict(
    steps=20, warmup_mode="warmup_ratio", warmup_ratio=0.0, warmup_steps=0, topk_mode="topk_ratio", topk_ratio=0.2, topk_blocks=228,
    dense_layers=0, min_tokens=12288, strict=False, dense_backend="inherit", tail_granularity="query", reblock_layout="q_reuse_k",
    sparse_scope="target-video", producer_chunk=16384, chunk_path="none")


def _resolve_spark_node(capability=None):
    """(node name, node class) of the Spark-H3 attention node for THIS GPU's compute capability, else (None, None).
    Never falls back to another architecture's node (its kernels would not run). `capability` overrides the detected (major, minor)."""
    if capability is None:
        try:
            if not torch.cuda.is_available():
                return None, None
            capability = tuple(torch.cuda.get_device_capability())
        except Exception:
            return None, None
    name = SPARK_NODES_BY_CAPABILITY.get(tuple(capability))
    cls = nodes.NODE_CLASS_MAPPINGS.get(name) if name else None
    return (name, cls) if cls is not None else (None, None)


def _spark_dense_layers(dense_blocks):
    """Spark's dense_layers from the sparse_dense_blocks text: "auto" / "" = 0 (Lakonik's value); a single integer is a count ("2" -> 2);
    a comma list that is a prefix from block 0 is its length ("0, 1" -> 2). Anything else is 0 (Spark only keeps a PREFIX dense)."""
    text = "" if dense_blocks is None else str(dense_blocks).strip().lower()
    if text in ("", "auto"):
        return 0
    try:
        parts = [int(p) for p in text.replace(" ", "").split(",") if p != ""]
    except ValueError:
        return 0
    if len(parts) == 1:
        return max(0, parts[0])
    return len(parts) if parts == list(range(len(parts))) else 0


def _core_supports_spark_attn(native):
    """True when core's BlockSparseAttention (ComfyUI >= 0.48) has the spark-attn selection: its apply_block_sparse_attention takes `spark_attn`."""
    try:
        fn = getattr(sys.modules.get(getattr(native, "__module__", "")), "apply_block_sparse_attention", None)
        return fn is not None and "spark_attn" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def vram_keep_models(loaded_models, model_patcher):
    """The loaded models a sampling pass must NOT evict: the sampling patcher, any CLONE of it (pass 1 and pass 2 usually share one
    underlying MiniMaxH3: a clone's `lm.model is model_patcher` is False, yet evicting it re-stages ~20 GB), and the additional models
    attached to it (the DWD head). Text encoder, VAEs and any other base model are not clones, so they are still evicted."""
    if model_patcher is None:
        return []
    try:
        extras = list(model_patcher.get_additional_models())
    except Exception:
        extras = []

    def related(m):
        if m is None:
            return False
        for target in [model_patcher] + extras:
            if m is target:
                return True
            try:
                if hasattr(m, "is_clone") and m.is_clone(target):
                    return True
            except Exception:
                pass
        return False
    return [lm for lm in loaded_models if related(getattr(lm, "model", None))]


class VideoOnlyRandomNoise:
    """Noise_RandomNoise(seed) for the VIDEO stream of a joint AV latent and exact zeros for the AUDIO stream.

    Continuous audio hand-over of an early-stop two-pass render: pass 1 stops at sigma_split and hands pass 2 its noisy Euler audio
    state (the sampler's inverse_noise_scaling x / (1 - sigma) output). Pass 2's noise_scaling is sigma * noise + (1 - sigma) * latent, so with
    ZERO audio noise the audio latent comes back bit-for-bit as the noisy state pass 1 stopped at, and the audio finishes its own
    trajectory instead of being re-noised with fresh Gaussian noise (which rings at the audio VAE's temporal stride harmonics).
    The video stream gets exactly the noise Noise_RandomNoise(seed) would give it (the audio noise is generated, then zeroed, so the
    RNG consumption and the video noise are unchanged)."""

    def __init__(self, seed, base_cls=None):
        self.seed = seed
        self.base_cls = base_cls

    def generate_noise(self, input_latent):
        base_cls = self.base_cls
        if base_cls is None:
            from comfy_extras.nodes_custom_sampler import Noise_RandomNoise as base_cls
        noise = base_cls(self.seed).generate_noise(input_latent)
        if getattr(noise, "is_nested", False):
            video, audio = noise.unbind()
            return type(noise)((video, torch.zeros_like(audio)))
        return noise


def clean_latent_from_x0(model_patcher, x0):
    """The last step's x0 (model latent space) mapped back to the latent the VAE and upscaler expect."""
    return model_patcher.model.process_latent_out(x0.to(torch.float32))


def dual_split_index(grid, split):
    """Grid index where pass 2 takes over in dual sampling: at least 1, and pass 2 keeps at least 1 step (split 7 = only
    HyperFlow's final step at pass-2 size)."""
    return max(1, min(int(split), len(grid) - 2))


def dual_pass1_sigmas(grid, split):
    """Pass 1 of dual sampling with early stop: only grid[:k+1]."""
    return grid[:dual_split_index(grid, split) + 1]


def dual_pass2_sigmas(grid, split):
    """Pass 2 of dual sampling: the grid tail from index k, i.e. len(grid) - 1 - k steps."""
    return grid[dual_split_index(grid, split):]


def with_dual_p1_settings(settings, active, split, early_stop):
    """Add the dual-sampling keys to the pass-1 fingerprint settings, only when they change what pass 1 produces
    (early stop). Otherwise the dict is returned untouched so existing pass-1 caches keep hitting."""
    if active and early_stop:
        settings = dict(settings)
        settings["dual"] = [int(split), True]
    return settings


def with_pass1_steps_p1_settings(settings, steps):
    """Add the pass-1 step cut to the pass-1 fingerprint settings, only when it is on (steps > 0). Otherwise the
    dict is returned untouched so existing pass-1 caches keep hitting."""
    if int(steps or 0) > 0:
        settings = dict(settings)
        settings["pass1_steps"] = int(steps)
    return settings


def pass1_steps_sigmas(grid, steps):
    """Pass 1 stopped after `steps` of the trained grid's steps: grid[:steps + 1]. Needs 1 <= steps < len(grid) - 1."""
    return grid[:int(steps) + 1]


PASS2_CHUNK_WHEN = ("above 720p", "always")
PASS2_CHUNK_MIN_SHORT_SIDE = 800


SPARSE_SINK_CHOICES = ("exact_kv_and_rows", "exact_kv", "off")


def resolve_sparse_settings(hyperflow, method, start_percent, dense_blocks, sink,
                            default_start=0.2):
    """Resolve the three 'auto' sparse-attention inputs.

    Auto means HyperFlow's validated sol-attn recipe (start 0.16, dense blocks
    0,1, sink off) when HyperFlow is the accelerator and the method is sol-attn,
    else the long-standing defaults (start ``default_start``, no dense blocks,
    exact_kv_and_rows). Any value the user set wins. Returns
    ``{"start", "dense_blocks", "sink", "sources"}`` where sources maps each
    field to "user", "hyperflow recipe" or "default".
    """
    recipe = bool(hyperflow) and method == "sol-attn"
    sources = {}
    try:
        start = float(start_percent)
    except (TypeError, ValueError):
        start = -1.0
    if start < 0:
        start, sources["start"] = (0.16, "hyperflow recipe") if recipe else (float(default_start), "default")
    else:
        sources["start"] = "user"
    blocks = "auto" if dense_blocks is None else str(dense_blocks).strip()
    if blocks.lower() == "auto":
        blocks, sources["dense_blocks"] = ("0,1", "hyperflow recipe") if recipe else ("", "default")
    else:
        sources["dense_blocks"] = "user"
    pick = str(sink or "auto").strip()
    if pick not in SPARSE_SINK_CHOICES:
        pick, sources["sink"] = ("off", "hyperflow recipe") if recipe else ("exact_kv_and_rows", "default")
    else:
        sources["sink"] = "user"
    return {"start": start, "dense_blocks": blocks, "sink": pick, "sources": sources}


PIH3_CONTEXT_SOURCES = ("dwd_pixels", "x0_prev")


def _pih3_context_steps(frames):
    """(latent steps, frames covered) for `frames` pixel frames: H3's first latent step is 1 frame, the rest 4 each, with the
    (1, 4, 4, 4, 4) phase the motion context slices by."""
    steps = 0
    covered = 0
    while covered < frames:
        covered += (1, 4, 4, 4, 4)[steps % 5]
        steps += 1
    return steps, covered


def splice_video_tail(video, x0_tail, steps):
    """`video` ([B, C, T, H, W]) with its last `steps` latent steps replaced by the last `steps` of `x0_tail`; earlier steps are
    bit-identical. None when the tail cannot cover `steps` or its channel / spatial dims differ."""
    steps = int(steps)
    if steps <= 0 or x0_tail.ndim != 5 or video.ndim != 5 or steps > int(x0_tail.shape[2]) or steps > int(video.shape[2]):
        return None
    if (int(x0_tail.shape[0]), int(x0_tail.shape[1])) != (int(video.shape[0]), int(video.shape[1])) \
            or tuple(x0_tail.shape[3:]) != tuple(video.shape[3:]):
        return None
    out = video.clone()
    out[:, :, -steps:] = x0_tail[:, :, -steps:].to(device=out.device, dtype=out.dtype)
    return out


def _pih3_context_tail_frames(total_t, tail_frames, context_frames):
    """Minimum phase-aligned H3 tail frame count (<= tail_frames) covering `context_frames`.
    MiniMaxH3VideoVAE.encode_temporal encodes independent 17-frame (5-latent-step) chunks with zero
    cross-chunk state, so slicing a 39-frame DWD tail down to 22 frames when context_length=22 saves
    an entire 17-frame VAE encode chunk while yielding bit-identical motion-context latents."""
    tail_frames = int(tail_frames)
    total_t = int(total_t)
    if context_frames is None or int(context_frames) <= 0:
        return tail_frames
    need = int(context_frames)
    steps = 0
    covered = 0
    while covered < need:
        covered += (1, 4, 4, 4, 4)[steps % 5]
        steps += 1
    if covered < tail_frames and steps <= total_t and (total_t - steps) % 5 == 0:
        return covered
    return tail_frames


def _move_nested_to_cpu(obj):
    """Recursively move CUDA tensors inside conditioning / latent structures to CPU RAM."""
    if torch.is_tensor(obj):
        return obj.detach().to(device="cpu") if obj.device.type != "cpu" else obj
    if isinstance(obj, list):
        return [_move_nested_to_cpu(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_move_nested_to_cpu(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _move_nested_to_cpu(v) for k, v in obj.items()}
    return obj


class MasterEngine:
    def __init__(
        self,
        model,
        clip,
        vae,
        audio_vae,
        upscaler_model="minimax_h3_latent_upscaler_3d_fp16.safetensors",
        turbo_steps="8",
        shift_video=12.0,
        shift_audio=3.0,
        attention_backend="comfy kitchen attention",
        smart_offload=True,
        accel_mode="Turbo LoRA",
        turbo_lora="none",
        turbo_lora_strength=1.0,
        sampler_name="res_multistep",
        scheduler_name="simple",
        sla_enabled=False,
        sla_sparsity=0.9,
        pass2_chunk_frames=124,
        pass2_chunk_overlap=22,
        pass2_chunk_when="above 720p",
        background_busy=None,
        wait_background=None,
        sparse_method="sla",
        sparse_tau=1.3,
        hyperflow_file="custom_node_hyperflow_8step_v1.0_comfyui_pruned.safetensors",
        hyperflow_curve_refit=True,
        hyperflow_strength=1.0,
        hyperflow_lora_mode="bypass",
        sparse_start_percent=-1.0,
        sparse_dense_blocks="auto",
        sparse_sink="auto",
        pass2_sla_sparsity=0.0,
        hyperflow_flash_file=FLASH_DEFAULT_FILE,
        hyperflow_flash_steps=6,
        hyperflow_flash_lora="none",
        hyperflow_flash_lora_strength=1.0,
        pih3_base_file=PIH3_BASE_DEFAULT,
        pih3_steps=2,
        pass2_engine=PASS2_ENGINE_LORA,
        pih3_refine_steps=PIH3_REFINE_STEPS,
        pih3_version=PIH3_VERSION_DEFAULT,
        pih3_refine_tail=1,
        pih3_adapter_json="",
        handoff_step=HANDOFF_STEP_DEFAULT,
        pass1_cfg=PASS1_CFG_DEFAULT,
        cfg_steps=CFG_STEPS_DEFAULT,
        negative_prompt="",
        cfg_handoff_steps=CFG_HANDOFF_STEPS_DEFAULT,
    ):
        self.raw_model = model
        self.accel_mode = str(accel_mode)
        self.handoff_mode = self.accel_mode == HANDOFF_ACCEL_MODE
        self.cfg_mode = self.accel_mode == CFG_ACCEL_MODE
        self.cfg_handoff_mode = self.accel_mode == CFG_HANDOFF_ACCEL_MODE
        self.pass1_cfg = float(pass1_cfg if pass1_cfg is not None else PASS1_CFG_DEFAULT)
        self.cfg_steps = max(2, int(cfg_steps or CFG_STEPS_DEFAULT))
        self.negative_prompt = str(negative_prompt or "")
        self.cfg_handoff_steps = clamp_cfg_handoff_steps(cfg_handoff_steps or CFG_HANDOFF_STEPS_DEFAULT, self.cfg_steps)
        # CFG 1.0 is "no guidance": the plain positive-only path, no negative encode and no second forward pass.
        self.cfg_active = (self.cfg_mode or self.cfg_handoff_mode) and self.pass1_cfg > 1.0 + 1e-6
        self.cfg_model = None
        self.handoff_step = int(handoff_step or HANDOFF_STEP_DEFAULT)
        self.flash_grid = None
        # Hand-off pass 1 is Pika (Turbo LoRA) up to the hand-off step, so everything keyed on turbo (sampler, pass-2 tail) applies.
        # The undistilled modes count as turbo for everything after pass 1: pass 2 keeps its turbo-keyed schedule
        # (pdd_nfe steps, round(steps x denoise) tail) and the user's sampler.
        self.anyflow2_mode = self.accel_mode == ANYFLOW2_ACCEL_MODE
        self.turbo_mode = (self.accel_mode.lower().startswith("turbo") or self.handoff_mode
                           or self.cfg_mode or self.cfg_handoff_mode or self.anyflow2_mode)
        self.flash_mode = self.accel_mode == FLASH_ACCEL_MODE
        self.hyperflow_mode = self.accel_mode == HYPERFLOW_ACCEL_MODE
        self.flash_file = str(hyperflow_flash_file or FLASH_DEFAULT_FILE)
        self.flash_steps = int(hyperflow_flash_steps or 6)
        self.flash_lora = hyperflow_flash_lora if hyperflow_flash_lora and hyperflow_flash_lora != "none" else None
        self.flash_lora_strength = float(hyperflow_flash_lora_strength if hyperflow_flash_lora_strength is not None else 1.0)
        self.flash_model = None
        self.flash_raw = None
        self.pih3_mode = self.accel_mode == PIH3_ACCEL_MODE
        # The pi-H3 base is the model input; pih3_base_file is only a label (the UNETLoader's file name) for logs.
        if pih3_base_file and str(pih3_base_file) != PIH3_BASE_FROM_INPUT and (self.accel_mode == PIH3_ACCEL_MODE
                                                                               or str(pass2_engine) == PASS2_ENGINE_PIH3):
            _LOG.info("pi-H3: pih3_base_file %s ignored: pi-H3 now runs on the diffusion model wired into the model input "
                      "(load the base you want in that node)", pih3_base_file)
        self.pih3_base_file = pih3_base_name(model)
        self.pih3_steps = int(pih3_steps or 2)
        self.pih3_version = check_pih3_version(pih3_version)
        self.pih3_model = None
        self.pih3_raw = None
        self.pih3_refine = str(pass2_engine) == PASS2_ENGINE_PIH3
        self.upscale_only = str(pass2_engine) == PASS2_ENGINE_UPSCALE_ONLY
        self.pih3_refine_steps = check_pih3_steps(pih3_refine_steps, self.pih3_version)
        self.pih3_refine_tail = check_pih3_tail(pih3_refine_tail, self.pih3_refine_steps)
        self.pih3_adapter_opts = parse_pih3_adapter_opts(pih3_adapter_json)
        self.pih3_probe_cfg = self.pih3_adapter_opts.pop("activation_probe", None)
        self.pih3_raw_context = bool(self.pih3_adapter_opts.pop("raw_context", False))
        self.pih3_x0_context = self.pih3_adapter_opts.pop("context_source", "dwd_pixels") == "x0_prev"
        # audio_first does not change any adapter weight: keep it out of pih3_adapter_key (the _PIH3_CACHE patch key).
        _audio_first = self.pih3_adapter_opts.pop("audio_first", None)
        self.pih3_audio_first = _audio_first if self.pih3_mode else None
        self.pih3_af_model = None
        # audio_post likewise changes no adapter weight: popped before pih3_adapter_key is built.
        _audio_post = self.pih3_adapter_opts.pop("audio_post", None)
        self.pih3_audio_post = _audio_post if self.pih3_mode else None
        # chain_overlap_stab changes no adapter weight either: popped before the key. On by default for UltraFrame (explicit false wins).
        _stab = self.pih3_adapter_opts.pop("chain_overlap_stab", None) or {}
        _stab_on = _stab.get("enabled")
        if _stab_on is None:
            _stab_on = pih3_is_ultraframe(self.pih3_version)
        self.chain_overlap_stab = None
        if (self.pih3_mode or self.pih3_refine) and _stab.get("enabled") is None and _stab_on:
            # UltraFrame default (pure DWD_Ultraframe chains cleanly): LUT-only stabilizer (hf_max 0: no Gaussian blur) plus the 4-frame
            # boundary crossfade, which also makes the disk join force shift 0 and skip the legacy photometric fix so the 2 conditioned
            # overlap frames never strobe
            self.chain_overlap_stab = dict(UF_DEFAULT_CHAIN_STAB)
        elif (self.pih3_mode or self.pih3_refine) and _stab_on:
            self.chain_overlap_stab = {"lut_hf": bool(_stab.get("lut_hf", True)),
                                       "hf_radius": _stab.get("hf_radius", uf_overlap.DEFAULT_HF_RADIUS),
                                       "hf_max": _stab.get("hf_max", uf_overlap.DEFAULT_HF_MAX),
                                       "xfade_frames": _stab.get("xfade_frames", uf_overlap.DEFAULT_XFADE_FRAMES),
                                       "mode": _stab.get("mode"),
                                       "anchor_pull": float(_stab.get("anchor_pull", 0.0))}
        self._uf_prev_tail = None          # previous clip's registered (stabilized) DWD tail
        self._uf_floor_lap_v = None        # 0.92 x clip 1's tail lapV: the sharpness floor of the whole chain
        self._uf_anchor_stats = None       # clip 1's body grade stats: the weak long-chain anchor (re-anchored only on a real lighting change)
        self._uf_overlap = 22
        self._uf_ctx_tail = None           # chain-memory context truncation: the DWD frames that actually conditioned this clip
        self._uf_ctx_truncated = False     # ... and that its physical join to the previous clip is therefore a visual cut
        self._last_dwd_frames = None
        self._pih3_ap_neg_cache = {}
        self.handover_steps = 0
        self.handover_sigma = None
        self.pih3_probe = None
        self.pih3_adapter_key = json.dumps(self.pih3_adapter_opts, sort_keys=True) if self.pih3_adapter_opts else ""
        self.pih3_refine_model = None
        self.pih3_refine_raw = None
        self.dwd_sink = None
        self.hyperflow_file = str(hyperflow_file)
        self.hyperflow_curve_refit = bool(hyperflow_curve_refit)
        self.hyperflow_strength = float(hyperflow_strength)
        self.hyperflow_lora_mode = "merge" if str(hyperflow_lora_mode).lower() == "merge" else "bypass"
        self.hyperflow_pruned_refit = False
        self.turbo_lora = turbo_lora if turbo_lora and turbo_lora != "none" else None
        self.turbo_lora_strength = float(turbo_lora_strength)
        self.diversity_lora = None
        self.diversity_lora_strength = 1.0
        self.diversity_steps = 1
        self.diversity_model = None
        self.sampler_name = sampler_name
        self.scheduler_name = scheduler_name
        self.sla_enabled = bool(sla_enabled)
        self.sla_sparsity = float(sla_sparsity)
        self.pass2_sla_sparsity = float(pass2_sla_sparsity or 0.0)
        self.pass2_sla_model = None
        self.sparse_method = str(sparse_method or "sla")
        self.sparse_tau = float(sparse_tau)
        self.sparse_start_percent = sparse_start_percent
        self.sparse_dense_blocks = sparse_dense_blocks
        self.sparse_sink = sparse_sink
        self.pass2_chunk_frames = int(pass2_chunk_frames or 0)
        self.pass2_chunk_overlap = int(pass2_chunk_overlap or 0)
        self.pass2_chunk_when = pass2_chunk_when if pass2_chunk_when in PASS2_CHUNK_WHEN else "above 720p"
        # Hooks from the Master node: is a background decode running, and how
        # to wait for it. The reclaim must not evict models under a live decode.
        self.background_busy = background_busy or (lambda: False)
        self.wait_background = wait_background or (lambda: None)
        self.clip = clip
        self.vae = vae
        self.audio_vae = audio_vae
        self.upscaler_model = upscaler_model
        self.turbo_steps = str(turbo_steps)
        self.shift_video = float(shift_video)
        self.shift_audio = float(shift_audio)
        self.attention_backend = attention_backend
        self.smart_offload = smart_offload

        self.motion_ram = MiniMaxH3MotionContextRAM()
        self.prepared_model = None
        self.pass1_sigmas = None
        self.dual_active = False
        self.dual_split_step = 2
        self.pass1_early_stop = False
        self.pass1_steps = 0
        self.time_gate = None

    def initialize_model(self):
        """Prepare base model with SigmaShift, the acceleration (Turbo LoRA or HyperFlow) and the attention backend."""
        if self.prepared_model is not None:
            return self.prepared_model, self.pass1_sigmas

        if self.cfg_mode:
            accel_desc = f"Base + CFG {self.pass1_cfg:g}, {self.cfg_steps} steps, no turbo LoRA"
        elif self.cfg_handoff_mode:
            accel_desc = (f"CFG {self.pass1_cfg:g} for {self.cfg_handoff_steps}/{self.cfg_steps} steps, then Turbo LoRA "
                          f"{self.turbo_lora or 'none'} ({self.turbo_steps} steps)")
        elif self.anyflow2_mode:
            accel_desc = f"AnyFlow 2.0: {self.turbo_lora or 'none'} ({self.turbo_steps} steps)"
        elif self.turbo_mode:
            accel_desc = f"Turbo LoRA: {self.turbo_lora or 'none'} ({self.turbo_steps} steps)"
        elif self.flash_mode:
            accel_desc = f"HyperFlow Flash (GGUF): {self.flash_file}, {self.flash_steps} steps"
        elif self.pih3_mode:
            accel_desc = f"pi-H3: {self.pih3_base_file} + {pih3_adapter_file(self.pih3_steps, self.pih3_version)}, {self.pih3_steps} steps"
        else:
            accel_desc = f"HyperFlow 8-step: {self.hyperflow_file}"
        _LOG.info(f"Initializing Master Engine: Shift ({self.shift_video}, {self.shift_audio}), {accel_desc}")

        # 1. Apply SigmaShift
        shifted_model = self._apply_sigma_shift(self.raw_model, shift_audio=ANYFLOW2_SHIFT_AUDIO if self.anyflow2_mode else None)
        self.shifted_model = shifted_model

        # 2. Acceleration: a plain turbo / lightning LoRA, or HyperFlow (legacy 8-step, Flash)
        if self.cfg_mode:
            accelerated, sigmas_p1 = self._prepare_cfg_base(shifted_model)
        elif self.anyflow2_mode:
            accelerated, sigmas_p1 = self._prepare_anyflow2_model(shifted_model)
        elif self.turbo_mode:
            accelerated, sigmas_p1 = self._prepare_turbo_model(shifted_model)
        elif self.flash_mode:
            accelerated, sigmas_p1 = self._prepare_flash_base(shifted_model)
        elif self.pih3_mode:
            accelerated, sigmas_p1 = self._prepare_pih3_base(shifted_model)
        else:
            accelerated, sigmas_p1 = self._prepare_hyperflow_model(shifted_model)
        self.accel_model = accelerated
        accelerated = self._finish_model(accelerated, tst=True)

        self.prepared_model = accelerated
        self.pass1_sigmas = sigmas_p1
        return self.prepared_model, self.pass1_sigmas

    def _apply_sigma_shift(self, model, shift_audio=None):
        """SigmaShift with this engine's shifts; `shift_audio` overrides the audio shift for one model (UltraFrame pass 2 needs its trained 6.0
        even when pass 1 is a Turbo LoRA that runs at 3.0)."""
        try:
            res_shift = MiniMaxH3SigmaShift.execute(
                model,
                shift_video=self.shift_video,
                shift_audio=self.shift_audio if shift_audio is None else float(shift_audio),
            )
            return res_shift[0] if hasattr(res_shift, "__getitem__") else getattr(res_shift, "result", [model])[0]
        except Exception as e:
            _LOG.warning(f"Error applying MiniMaxH3SigmaShift: {e}")
            return model

    def _prepare_cfg_base(self, model):
        """Undistilled pass 1: the base model (SigmaShift only, no turbo LoRA) on a regular cfg_steps schedule."""
        sigmas = self._basic_sigmas(model, self.cfg_steps, 1.0)
        _LOG.info("Base + CFG: %d steps, %s / %s, guidance %g%s", self.cfg_steps, self.sampler_name, self.scheduler_name,
                  self.pass1_cfg, "" if self.cfg_active else " (no guidance: positive-only path)")
        return model, sigmas

    def initialize_cfg_model(self):
        """Hand-off mode: the un-LoRA'd base model for the CFG segment (the Pika model is the engine's pass-1 model)."""
        if self.cfg_model is None:
            self.initialize_model()
            self.cfg_model = self._finish_model(self.shifted_model, tst=True)
        return self.cfg_model

    def _prepare_flash_base(self, model):
        """Flash mode: the base model (SigmaShift) is the pass-2 / audio-refine model; pass 1 is the Flash transformer,
        loaded lazily by initialize_flash_model. Only its sigmas are needed here (pass-2 tails and cached clips)."""
        self.flash_steps = check_flash_steps(self.flash_steps)
        self.turbo_steps = "8"
        pack = _flash_pack()
        _LOG.info("HyperFlow Flash: pass 1 runs the Flash transformer (%s, %d steps, euler, cfg 1); the base "
                  "model input and any LoRAs stacked on it are NOT used for pass 1, only for pass 2 / audio refine",
                  self.flash_file, self.flash_steps)
        if self.shift_video != 12.0:
            _LOG.warning("HyperFlow Flash: shift_video is %.2f but the Flash schedule is built for 12.0", self.shift_video)
        return model, pack.step_sigmas(self.flash_steps).clone().cpu()

    def initialize_flash_model(self):
        """Pass-1 model in Flash mode: the GGUF / INT8 transformer from the pack's loader (cached across clips and jobs), with
        SigmaShift, the dense attention backend and sparse attention applied like for the base model."""
        if self.flash_model is not None:
            return self.flash_model
        self.initialize_model()
        pack = _flash_pack()
        steps = check_flash_steps(self.flash_steps)
        check_flash_file_supported(pack, self.flash_file)
        try:
            available = flash_file_list(pack, pack.gguf_files())
        except Exception:
            available = []
        name, note = resolve_flash_file(self.flash_file, available)
        if note:
            _LOG.warning("HyperFlow Flash: %s", note)
        key = name
        patcher = _FLASH_CACHE.get(key)
        if patcher is None:
            _FLASH_CACHE.clear()
            _LOG.info("HyperFlow Flash: loading %s", name)
            patcher = load_flash_model(pack, name)
            _FLASH_CACHE[key] = patcher
        else:
            _LOG.info("HyperFlow Flash: %s already loaded, reusing", name)
        self.flash_raw = patcher
        warn_pikafold_without_lora(name, self.flash_lora)
        if self.flash_lora:
            patcher = apply_flash_lora(patcher, self.flash_lora, self.flash_lora_strength)
        dm = patcher.model.diffusion_model
        schedule = getattr(dm, "hyperflow_sigmas", None)
        sigmas = schedule.clone().cpu() if (steps == 6 and schedule is not None) else pack.step_sigmas(steps).clone().cpu()
        self.flash_grid = sigmas
        if not self.handoff_mode:
            self.pass1_sigmas = sigmas
        if self.sla_enabled:
            _LOG.info("HyperFlow Flash: sparse attention ON for pass 1 (%s); the Flash blocks keep the attention module "
                      "calls (qkv_proj / out_proj are plain modules), so it runs, but it is not validated on Flash "
                      "weights. Turn sla_enabled off for a dense reference.", self.sparse_method)
        _LOG.info("HyperFlow Flash: grid %s, sampler euler, cfg 1; feed-forward chunking is skipped for this pass "
                  "(it assumes the dense fused fc1/fc2)", [round(float(x), 4) for x in sigmas])
        self.flash_model = self._finish_model(self._apply_sigma_shift(patcher), tst=True)
        return self.flash_model

    def _prepare_pih3_base(self, model):
        """pi-H3 mode: the base model (SigmaShift) is the pass-2 / audio-refine model; pass 1 is the pi-H3 model, loaded lazily by
        initialize_pih3_model. Only its sigmas are needed here (pass-2 tails and cached clips)."""
        self.pih3_steps = check_pih3_steps(self.pih3_steps, getattr(self, "pih3_version", PIH3_VERSION_DEFAULT))
        self.turbo_steps = "8"
        _pih3_pack()
        scheduler_cls = nodes.NODE_CLASS_MAPPINGS.get("pi-Flow Scheduler")
        if scheduler_cls is None:
            raise pih3_missing_pack_error()
        _LOG.info("pi-H3: pass 1 runs the model input (%s) + %s (%d steps, euler, cfg 1); LoRAs stacked on the model input "
                  "apply except where the adapter replaces a tensor; pdd_nfe and the turbo sampler / scheduler do not apply",
                  self.pih3_base_file, pih3_adapter_file(self.pih3_steps, self.pih3_version), self.pih3_steps)
        if self.shift_video != 12.0:
            _LOG.warning("pi-H3: shift_video is %.2f but the pi-H3 adapters are trained for 12.0", self.shift_video)
        shift_audio = getattr(self, "shift_audio", PIH3_DEFAULT_SHIFT_AUDIO)
        if pih3_is_ultraframe(getattr(self, "pih3_version", PIH3_VERSION_DEFAULT)):
            if shift_audio != PIH3_UF_SHIFT_AUDIO:
                _LOG.warning("pi-H3: shift_audio is %.2f but UltraFrame is trained for %.1f", shift_audio, PIH3_UF_SHIFT_AUDIO)
        elif shift_audio != PIH3_DEFAULT_SHIFT_AUDIO:
            _LOG.warning("pi-H3: shift_audio is %.2f but the pi-H3 adapters are trained for %.1f", shift_audio, PIH3_DEFAULT_SHIFT_AUDIO)
        return model, pih3_sigmas(scheduler_cls, model, self.pih3_steps, self.pih3_version).clone().cpu()

    def initialize_pih3_model(self, keep_head=False):
        """Pass-1 model in pi-H3 mode: the FL2VA base with the adapter patched in (cached across clips and jobs, so clip 2 reuses
        it and the adapter is never patched twice), then SigmaShift, the dense attention backend and sparse attention like
        for the base model. keep_head=True (pass 2 off): the DWD head is kept and its pixels become the clip's frames; without
        it the pass-1 latent of a DWD adapter is VAE-decoded half-finished (issue #21)."""
        if self.pih3_model is not None and getattr(self, "pih3_keep_head", False) == bool(keep_head):
            return self.pih3_model
        self.pih3_keep_head = bool(keep_head)
        self.initialize_model()
        pack = _pih3_pack()
        steps = check_pih3_steps(self.pih3_steps, self.pih3_version)
        adapter = pih3_adapter_file(steps, self.pih3_version)
        keep_dwd = bool(keep_head) or (self.pih3_refine and adapter == pih3_adapter_file(self.pih3_refine_steps, self.pih3_version))
        key = (pih3_base_key(self.raw_model), adapter, keep_dwd, getattr(self, "pih3_adapter_key", ""))
        patcher, hit = cache_pih3_model(key, lambda: load_pih3_model(
            pack, self.raw_model, adapter, keep_dwd=keep_dwd,
            opts=getattr(self, "pih3_adapter_opts", None)))
        if hit:
            _LOG.info("pi-H3: %s + %s already loaded, reusing", self.pih3_base_file, adapter)
        else:
            _LOG.info("pi-H3: loaded %s + %s%s", self.pih3_base_file, adapter,
                      " (shared with the pi-H3 refine: the head fires on pass 1's last step and its pixels are discarded)" if keep_dwd else "")
        self.pih3_raw = patcher
        shifted = self._apply_sigma_shift(patcher)
        scheduler_cls = nodes.NODE_CLASS_MAPPINGS["pi-Flow Scheduler"]
        sigmas = pih3_sigmas(scheduler_cls, shifted, steps, self.pih3_version).clone().cpu()
        self.pass1_sigmas = sigmas
        if self.sla_enabled:
            _LOG.info("pi-H3: sparse attention ON for pass 1 (%s)", f"piFlow's sol-attn recipe {PIH3_SPARSE}"
                      if self.sparse_method == "sol-attn" else self.sparse_method)
        _LOG.info("pi-H3: grid %s, sampler euler, cfg 1", [round(float(x), 4) for x in sigmas])
        self.pih3_model = self._finish_model(shifted, tst=True, pih3=True)
        return self.pih3_model

    def initialize_pih3_refine_model(self):
        """Pass-2 model of the pi-H3 refine: the FL2VA base + the 2-step DWD adapter with its head kept (piFlow's own loader
        installs the head and its OUTER_SAMPLE wrapper), SigmaShift 12 / 3 and the pass-2 sparse-attention handling."""
        if self.pih3_refine_model is not None:
            return self.pih3_refine_model
        self.initialize_model()
        pack = _pih3_pack()
        if not hasattr(pack, "LakonLabAdapterLoader") or not hasattr(pack, "get_dwd_pixels"):
            raise pih3_missing_pack_error()
        adapter = pih3_adapter_file(self.pih3_refine_steps, self.pih3_version)
        key = (pih3_base_key(self.raw_model), adapter, True, getattr(self, "pih3_adapter_key", ""))
        patcher, hit = cache_pih3_model(key, lambda: load_pih3_model(
            pack, self.raw_model, adapter, keep_dwd=True,
            opts=getattr(self, "pih3_adapter_opts", None)))
        _LOG.info("pi-H3 refine: pass 2 on %s + %s (DWD head kept, last %d step(s), euler, cfg 1)%s", self.pih3_base_file, adapter,
                  self.pih3_refine_tail,
                  ", model already loaded" if hit else "")
        self.pih3_refine_raw = patcher
        self.pih3_refine_model = self._finish_model(self._apply_sigma_shift(patcher, shift_audio=pih3_shift_audio_for(self.pih3_version)), pih3=True)
        return self.pih3_refine_model

    # ------------------------------------------------------------------
    # Audio-first (pih3_adapter_json "audio_first"): audio at real CFG on a tiny video latent, frozen into the pi-H3 4-step pass
    # ------------------------------------------------------------------
    def _audio_first_active(self):
        return bool(self.pih3_mode and getattr(self, "pih3_audio_first", None))

    def _encode_audio_first(self, prompt, frame_count, ref_video_audios=None, ref_audios=None):
        """Audio-first conditioning at the tiny size, encoded while the text encoder is resident: (pos, neg, latent). No
        reference pictures (they only matter for the video; at 128x64 they would cost tokens for nothing). neg is None at cfg 1."""
        af = self.pih3_audio_first

        def encode(text):
            return MiniMaxH3ReferenceToVideo.execute(
                clip=self.clip, vae=self.vae, audio_vae=self.audio_vae, prompt=text,
                width=af["width"], height=af["height"], length=frame_count, ref_image_size="match",
                ref_images={}, ref_videos=None,
                ref_video_audios=ref_video_audios or None, ref_audios=ref_audios or None)
        out_pos = encode(prompt)
        pos_af = _safe_get_output(out_pos, 0, "positive")
        latent_af = _safe_get_output(out_pos, 1, "latent")
        neg_af = None
        if af["cfg"] > 1.0 + 1e-6:
            neg_af = _safe_get_output(encode(af["negative_prompt"]), 0, "positive")
        return pos_af, neg_af, latent_af

    def _initialize_pih3_audio_first_model(self):
        """The undistilled base (the model input the pi-H3 patch is cloned from: no disk load), SigmaShift, dense
        attention (no sparse attention: the video latent is tiny)."""
        if self.pih3_af_model is not None:
            return self.pih3_af_model
        shifted = self._apply_sigma_shift(self.raw_model.clone())
        self.pih3_af_model = self._finish_model(shifted, sparse=False)
        return self.pih3_af_model

    def _audio_first_context(self, conditioning, latent_af, previous_draft, context_length, audio_context_length):
        """Audio-only continuation for a clip > 0. MiniMaxH3MotionContextRAM.apply insists the previous video latent has the
        TARGET's spatial size (it raises on 1280x736 vs 128x64), so it gets the previous clip's real audio plus a zero video of the
        target's size, and the video guides it attaches are stripped again. The audio tail and its end alignment are exactly what
        the real pass would carry (same context_length / audio_context_length)."""
        v_prev, a_prev = _streams_from_latent(previous_draft, "previous_draft")
        v_target, _ = _streams_from_latent(latent_af, "latent")
        dummy = torch.zeros((v_prev.shape[0], v_prev.shape[1], v_prev.shape[2], v_target.shape[3], v_target.shape[4]),
                            dtype=v_prev.dtype, device=v_prev.device)
        ctx = {"samples": comfy.nested_tensor.NestedTensor((dummy, a_prev))}
        out = self.motion_ram.apply(conditioning, latent_af, ctx, str(context_length), int(audio_context_length))[0]
        return strip_video_guides_from_conditioning(out)

    def _sample_pih3_audio_first(self, pos_af, neg_af, latent_af, seed, clip_index, previous_draft=None,
                                 audio_context_length=0, context_length=22):
        """Sample the audio on the undistilled model at real CFG with a tiny video latent; returns the clean audio latent."""
        af = self.pih3_audio_first
        model = self._initialize_pih3_audio_first_model()
        if clip_index > 0 and previous_draft is not None:
            # Same audio carry the real pass applies (audio_context_length 0 = the whole motion-context span).
            pos_af = self._audio_first_context(pos_af, latent_af, previous_draft, context_length, audio_context_length)
            if neg_af is not None:
                neg_af = self._audio_first_context(neg_af, latent_af, previous_draft, context_length, audio_context_length)
            _LOG.info("Clip %d: audio-first carries the previous clip's audio tail (video guides stripped)", clip_index + 1)
        sigmas = self._basic_sigmas(model, af["steps"], 1.0, scheduler=af["scheduler"])
        started = time.time()
        sampled = self._sample_euler(model, pos_af, latent_af, sigmas, seed, sampler_name="euler", cfg=af["cfg"], negative=neg_af)
        a_clean = _streams_from_latent(sampled, "samples")[1].detach().clone()
        del sampled, pos_af, neg_af
        _LOG.info("Clip %d: audio-first sampling %.1f s (%dx%d, %d steps, cfg %g)", clip_index + 1, time.time() - started,
                  af["width"], af["height"], af["steps"], af["cfg"])
        return a_clean

    # ------------------------------------------------------------------
    # Audio-post (pih3_adapter_json "audio_post"): the pi-H3 pass makes the video, then the audio is sampled on the undistilled base
    # at real CFG against that finished video, shrunk and frozen (H3FrozenVideoCache + H3AudioRefineSampler)
    # ------------------------------------------------------------------
    def _audio_post_active(self):
        return bool(self.pih3_mode and getattr(self, "pih3_audio_post", None))

    @staticmethod
    def _free_gpu():
        gc.collect()
        comfy.model_management.soft_empty_cache(force=True)

    def _encode_audio_post(self, prompt, frame_count, ref_images, ref_videos, ref_video_audios, ref_audios, base_pos=None):
        """Audio-post conditioning (pos, neg), encoded while the text encoder is resident. neg is None at cfg 1.
        The Qwen embedding of the node depends on the reference pictures / videos (they go through clip.tokenize as
        minimax_ref_items), so `base_pos` (the un-bridged pass-1 positive) is reused ONLY when the clip has none; otherwise the
        positive is encoded text-only at the audio-post size, like the negative, so CFG amplifies only the text difference. Picture
        / video blocks are stripped either way; audio references stay. The negative is cached per
        (width, height, frames, negative_prompt) when the clip carries no audio references."""
        ap = self.pih3_audio_post

        def encode(text):
            return MiniMaxH3ReferenceToVideo.execute(
                clip=self.clip, vae=self.vae, audio_vae=self.audio_vae, prompt=text,
                width=ap["width"], height=ap["height"], length=frame_count, ref_image_size="match",
                ref_images={}, ref_videos=None,
                ref_video_audios=ref_video_audios or None, ref_audios=ref_audios or None)
        if base_pos is not None and not ref_images and not ref_videos:
            pos_ap = strip_visual_refs_from_conditioning(base_pos)
            _LOG.info("audio-post: positive conditioning reused from pass 1 (no reference pictures / videos)")
        else:
            pos_ap = _safe_get_output(encode(prompt), 0, "positive")
        neg_ap = None
        if ap["cfg"] > 1.0 + 1e-6:
            has_audio_refs = bool(ref_video_audios) or bool(ref_audios)
            key = (ap["width"], ap["height"], int(frame_count), ap["negative_prompt"])
            if not has_audio_refs and key in self._pih3_ap_neg_cache:
                neg_ap = self._pih3_ap_neg_cache[key]
            else:
                neg_ap = _safe_get_output(encode(ap["negative_prompt"]), 0, "positive")
                if not has_audio_refs:
                    self._pih3_ap_neg_cache.clear()
                    self._pih3_ap_neg_cache[key] = _move_nested_to_cpu(neg_ap)
        return pos_ap, neg_ap

    def _audio_post_small_video_latent(self, video_p1, frames, ap):
        """The finished clip as a small video latent: the DWD frames ((F, H, W, 3) float [0, 1]) or, without them, the VAE decode
        of video_p1, area-shrunk to the audio-post size and VAE-encoded."""
        if frames is None:
            images = self.vae.decode(video_p1)
            if images.ndim == 5:
                images = images.reshape(-1, *images.shape[-3:])
            frames = images
        small = shrink_frames_area(frames, ap["width"], ap["height"])
        del frames
        enc = self.vae.encode(small)
        if enc.ndim == 4:
            enc = enc.unsqueeze(0)
        if int(enc.shape[2]) != int(video_p1.shape[2]):
            raise ValueError(f"audio-post: the small video encodes to {int(enc.shape[2])} latent steps, the clip has {int(video_p1.shape[2])}")
        return enc

    def _initialize_pih3_audio_post_model(self, ap, backend="auto"):
        """Undistilled base = the model input (no disk load), SigmaShift, dense attention, then the frozen
        video cache. A fresh model per clip: the cache belongs to one pass."""
        cache_cls = nodes.NODE_CLASS_MAPPINGS.get("H3FrozenVideoCache")
        if cache_cls is None:
            raise RuntimeError("audio_post needs the H3FrozenVideoCache and H3AudioRefineSampler nodes from ComfyUI-H3-AudioRefine")
        model = self._finish_model(self._apply_sigma_shift(self.raw_model.clone()), sparse=False)
        kwargs = dict(enabled=True, cache_contents="kv", backend=backend, precision=ap["cache_precision"], refresh_interval=0,
                      verbose=False, allow_disk=False, free_after_pass=True, vram_margin_gb=0.5)
        patch = cache_cls().patch
        params = inspect.signature(patch).parameters
        if not any(x.kind is inspect.Parameter.VAR_KEYWORD for x in params.values()):
            dropped = sorted(set(kwargs) - set(params))
            if dropped:
                _LOG.warning("audio-post: H3FrozenVideoCache.patch has no %s; continuing without", dropped)
            kwargs = {k: v for k, v in kwargs.items() if k in params}
        return patch(model, **kwargs)[0]

    def _sample_pih3_audio_post(self, pos_ap, neg_ap, sampled_p1, seed, clip_index, previous_draft=None,
                                audio_context_length=0, context_length=22):
        """Audio-only sampling against the finished video; returns the new audio latent. Consumes (and clears) the stashed DWD
        frames."""
        ap = self.pih3_audio_post
        for name in ("H3AudioRefineSampler", "H3FrozenVideoCache"):
            if nodes.NODE_CLASS_MAPPINGS.get(name) is None:
                raise RuntimeError(f"audio_post needs the {name} node from ComfyUI-H3-AudioRefine")
        frames, self._last_dwd_frames = self._last_dwd_frames, None
        started = time.time()
        video_p1, a_p1 = _streams_from_latent(sampled_p1, "samples")
        ap_model = refined = av_small = v_small = None
        try:
            v_small = self._audio_post_small_video_latent(video_p1, frames, ap)
            frames = None
            self._unload_pass1_model(self.pih3_model, "pi-H3 (before audio-post)")
            self._free_gpu()
            if getattr(v_small, "is_cuda", False):
                v_small = v_small.cpu()  # tiny, but keep it off the GPU while everything else is evicted
            self._reclaim_vram_all("before audio-post")
            dev = comfy.model_management.get_torch_device()
            try:
                total_vram = int(torch.cuda.get_device_properties(dev).total_memory)
            except Exception:
                total_vram = 0
            model_bytes = 20 * 1024**3
            backend = _choose_audio_post_kv_backend(ap.get("cache_backend", "auto"), v_small, pos_ap, neg_ap, ap["cache_precision"],
                                                    total_vram, model_bytes)
            _LOG.info("Clip %d: audio-post KV cache backend=%s (est %.1f GB for %d slot(s), model %.1f GB / GPU %.1f GB)",
                      clip_index + 1, backend, _audio_post_kv_estimate_bytes(v_small, pos_ap, neg_ap, ap["cache_precision"]) / 2**30,
                      1 if neg_ap is None else 2, model_bytes / 2**30, total_vram / 2**30)
            ap_model = self._initialize_pih3_audio_post_model(ap, backend)
            v_small = v_small.to(device=video_p1.device, dtype=video_p1.dtype)
            a_init = torch.zeros_like(a_p1) if ap["denoise"] >= 1.0 - 1e-6 else a_p1
            av_small = {"samples": comfy.nested_tensor.NestedTensor((v_small, a_init.to(device=v_small.device, dtype=v_small.dtype)))}
            if clip_index > 0 and previous_draft is not None:
                pos_ap = self._audio_first_context(pos_ap, av_small, previous_draft, context_length, audio_context_length)
                if neg_ap is not None:
                    neg_ap = self._audio_first_context(neg_ap, av_small, previous_draft, context_length, audio_context_length)
                _LOG.info("Clip %d: audio-post carries the previous clip's audio tail (video guides stripped)", clip_index + 1)
            sampler = nodes.NODE_CLASS_MAPPINGS["H3AudioRefineSampler"]()
            refined = sampler.refine(ap_model, pos_ap, neg_ap if neg_ap is not None else pos_ap, av_small, seed, ap["steps"],
                                     ap["cfg"], "euler", ap["scheduler"], ap["denoise"], 0.0)[0]
            a_post = _streams_from_latent(refined, "samples")[1].detach().clone()
        finally:
            del frames, refined, av_small, v_small
            if ap_model is not None:
                self._unload_pass1_model(ap_model, "audio-post")
            del ap_model
            self._release_node_scoped_vram()
            self._free_gpu()
        _LOG.info("Clip %d: audio-post sampling %.1f s (%dx%d, %d steps, cfg %g, denoise %g)", clip_index + 1, time.time() - started,
                  ap["width"], ap["height"], ap["steps"], ap["cfg"], ap["denoise"])
        return a_post

    def _apply_audio_post(self, sampled, pos_ap, neg_ap, seed, clip_index, previous_draft, audio_context_length, context_length,
                          progress_cb=None):
        """Replace ONLY the audio of a finished clip latent; the video tensor is carried verbatim (its DWD frame fingerprint stays)."""
        ap = self.pih3_audio_post
        if progress_cb:
            progress_cb("audio_post", f"Clip {clip_index + 1} - Audio-post CFG{ap['cfg']:g} ({ap['width']}x{ap['height']}, {ap['steps']} steps)...", 0.85)
        a_post = self._sample_pih3_audio_post(pos_ap, neg_ap, sampled, seed, clip_index, previous_draft=previous_draft,
                                              audio_context_length=audio_context_length, context_length=int(context_length))
        video_before = _streams_from_latent(sampled, "samples")[0]
        sampled = dict(sampled)
        sampled["samples"] = comfy.nested_tensor.NestedTensor((video_before, a_post.to(video_before.device)))
        return sampled

    def _collect_dwd_pixels(self, latent, clip_index):
        """Move the DWD pixels of the pass-2 run that returned `latent` out of lakonlab's stash (found by the fingerprint of its
        video latent, the stash's own key) into the extender's frame registry, and empty the stash so nothing piles up. The
        latent is not touched. Without pixels the clip simply falls back to the VAE decode."""
        dwd = pih3_dwd_module(_pih3_pack())
        video = _streams_from_latent(latent, "samples")[0]
        pixels = dwd.DWD_PIXELS.pop(dwd.latent_fingerprint(video), None)
        dwd.DWD_PIXELS.clear()
        if pixels is None:
            _LOG.warning("Clip %d: pi-H3 refine produced no DWD pixels (the head did not fire on the last step); "
                         "this clip is decoded with the VAE", clip_index + 1)
            return False
        stab = self._stabilize_dwd_pixels(pixels, clip_index) if getattr(self, "chain_overlap_stab", None) is not None else None
        sink = self.dwd_sink
        if sink is None:
            from .motion_context_disk import register_dwd_frames as sink
        xfade = int(stab["xfade_frames"]) if stab and clip_index > 0 else 0
        skip_seam = bool(stab and clip_index > 0 and stab.get("skip_seam_correct"))
        extra = {}
        if xfade > 0 or skip_seam:
            # optional join metadata; a custom sink that does not take a keyword keeps the old (video, pixels) call
            try:
                params = inspect.signature(sink).parameters
            except (TypeError, ValueError):
                params = {}
            if xfade > 0 and "xfade_frames" in params:
                extra["xfade_frames"] = xfade
            if skip_seam and "skip_seam_correct" in params:
                extra["skip_seam_correct"] = True
        if not getattr(self, "keep_dwd_full_u8", True):
            # no later clip of this run truncates a chain-memory context, so the 8-bit copy register_dwd_truncated_tail reads is never needed
            try:
                if "keep_full_u8" in inspect.signature(sink).parameters:
                    extra["keep_full_u8"] = False
            except (TypeError, ValueError):
                pass
        ok = bool(sink(video, pixels, **extra))
        if ok and (getattr(self, "chain_overlap_stab", None) or {}).get("lut_hf", True) and getattr(self, "chain_overlap_stab", None) is not None:
            # the next clip's stabilizer reference: what was just registered (the stabilized pixels)
            self._uf_prev_tail = pixels[-max(int(self._uf_overlap), 8) - 2:].detach().float().cpu().clone()
        # audio-post shrinks these same frames (a reference, not a copy); consumed and cleared by _sample_pih3_audio_post
        self._last_dwd_frames = pixels if ok and getattr(self, "pih3_audio_post", None) else None
        return ok

    def _stabilize_dwd_pixels(self, pixels, clip_index):
        """Closed-loop overlap stabilizer (see uf_overlap): with hf_max > 0 clip 1 records the sharpness floor (LUT-only needs none); later clips
        are matched in place to the previous clip's registered tail, BEFORE the pixels are registered.

        Returns None (clip 1 / inactive) or the join settings for register_dwd_frames: {"xfade_frames", "skip_seam_correct"}.
          * a continuous join (stabilizer applied, or lut_hf off): the boundary crossfade length, no legacy seam correction;
          * a scene cut (the stabilizer skipped the clip), a chain-memory context join (the clip continues from an EARLIER shot, not from the
            physical end of the previous clip), or a failed / impossible fit: xfade 0 and still no legacy seam correction, so neither the
            boundary offset nor the legacy gamma / gain ever runs across a cut."""
        cfg = self.chain_overlap_stab
        ctx_tail = getattr(self, "_uf_ctx_tail", None)
        ctx_truncated = bool(getattr(self, "_uf_ctx_truncated", False))
        self._uf_ctx_tail = None            # consumed by this clip, whatever happens below
        self._uf_ctx_truncated = False
        if cfg is None:
            return None
        cut = {"xfade_frames": 0, "skip_seam_correct": True}
        overlap = int(self._uf_overlap)
        if clip_index == 0:
            if cfg.get("lut_hf", True):
                try:
                    self._uf_anchor_stats = uf_overlap.compute_body_grade_stats(pixels)
                except Exception as exc:
                    _LOG.debug("Clip 1: anchor stats unavailable (%s)", exc)
            if cfg.get("lut_hf", True) and float(cfg.get("hf_max", 0.0)) > 0.0 and pixels.shape[0] > overlap:
                self._uf_floor_lap_v = uf_overlap.tail_floor_lap_v(pixels[-overlap:])
                _LOG.info("Clip %d: overlap stabilizer: sharpness floor lapV %.2f (0.92 x this clip's tail)", clip_index + 1, self._uf_floor_lap_v)
            return None
        if not cfg.get("lut_hf", True):
            # boundary crossfade only: no LUT / HF blur, no floor or previous-tail bookkeeping
            return cut if ctx_truncated else {"xfade_frames": int(cfg["xfade_frames"]), "skip_seam_correct": True}
        ref_tail = ctx_tail if ctx_tail is not None else self._uf_prev_tail
        lut_skipped = False
        applied = False
        try:
            if ref_tail is None:
                _LOG.info("Clip %d: overlap stabilizer skipped (no reference tail)", clip_index + 1)
            else:
                info = uf_overlap.stabilize_dwd_overlap_frames(pixels, ref_tail, overlap, self._uf_floor_lap_v,
                                                               cfg["hf_radius"], cfg["hf_max"], force_overlap_sensor=ctx_truncated,
                                                               mode=cfg.get("mode"), anchor_stats=getattr(self, "_uf_anchor_stats", None),
                                                               anchor_pull=float(cfg.get("anchor_pull", 0.0)))
                body = pixels[overlap:] if pixels.shape[0] > overlap + 4 else pixels
                self._uf_anchor_stats = uf_overlap.maybe_update_anchor(getattr(self, "_uf_anchor_stats", None),
                                                                        uf_overlap.compute_body_grade_stats(body))
                lut_skipped = bool(info.get("lut_skipped"))
                applied = bool(info.get("applied"))
                mode = info.get("mode")
                g = lambda k: info.get(k, 1.0)
                nan = float("nan")
                if applied and mode == "overlap_sensor_ycbcr":
                    # A cut or a chain-memory join: the generator's own gain is calibrated from the conditioned overlap and cancelled.
                    _LOG.info("Clip %d: overlap stabilizer: cut overlap-sensor calibration (ovl_mad=%.3f, gamma=%.3f, c_gain=%.2f, cb_g=%.2f, cr_g=%.2f, hf_a=%.2f, lapV %.1f->%.1f)",
                              clip_index + 1, info.get("ovl_mad", nan), g("gamma"), g("c_gain"), g("cb_gain"), g("cr_gain"), info.get("hf_a", 0.0),
                              info.get("ref_lap_v", nan), info.get("post_lap_v", nan))
                elif applied and mode == "smooth_ycbcr":
                    _LOG.info("Clip %d: overlap stabilizer: smooth YCbCr seam match (gamma=%.3f, c_gain=%.2f, cb_g=%.2f, cr_g=%.2f, ovl_mad=%.3f, "
                              "ovl/body Y=%.2f/%.2f std=%.2f/%.2f, hf_a=%.2f, lapV %.1f/%.1f)", clip_index + 1, g("gamma"), g("c_gain"), g("cb_gain"), g("cr_gain"),
                              info.get("ovl_mad", nan), info.get("ovl_ym", nan), info.get("body_ym", nan), info.get("ovl_ys", nan),
                              info.get("body_ys", nan), info.get("hf_a", 0.0), info.get("ref_lap_v", nan), info.get("post_lap_v", nan))
                elif applied:
                    _LOG.info("Clip %d: overlap stabilizer: LUT + HF attenuation %.3f (lapV src %.1f ref %.1f target %.1f)", clip_index + 1,
                              info["hf_a"], info["src_lap_v"], info["ref_lap_v"], info["target_lap_v"])
                else:
                    _LOG.info("Clip %d: overlap stabilizer skipped (%s)", clip_index + 1, info["reason"])
        except Exception as exc:     # a stabilizer failure must never cost the clip
            _LOG.warning("Clip %d: overlap stabilizer failed (%s); the clip's pixels are used as they are", clip_index + 1, exc)
            applied = False
        if lut_skipped or ctx_truncated:
            if ctx_truncated:
                _LOG.info("Clip %d: chain memory context join is a visual cut: no boundary crossfade, no legacy seam correction", clip_index + 1)
            return cut          # a cut (or a chain-memory join): no boundary offset and no legacy seam correction across it
        if applied:
            return {"xfade_frames": int(cfg["xfade_frames"]), "skip_seam_correct": True}
        return cut

    def _pih3_clean_context(self, previous_draft, clip_index, context_frames=None):
        """Single-pass pi-H3: the stored clip latent is what the DWD adapter's sampler left, not a clean VAE latent (the head
        decodes the pixels from the hidden states; issue #21), so conditioning the next clip on its tail makes that clip grainy.
        Re-encode ONLY the DWD pixels actually needed for `context_frames` (H3's video VAE encodes independent 17-frame chunks,
        so encoding 22 frames instead of 39 for context_length=22 is bit-identical on the 7 steps motion_ram slices and 33% faster)."""
        return self._pih3_clean_context_for_size(previous_draft, None, clip_index, context_frames)

    def _pih3_x0_context_latent(self, previous_draft, clip_index, context_frames):
        """previous_draft with the last latent steps of its video stream replaced by the previous clip's step-(N-1) x0 latent
        (registered by render_clip), the audio stream untouched. None (with the reason logged) when there is no usable x0, so
        the caller falls back to the DWD pixel re-encode."""
        from . import motion_context_disk as mcd
        video, audio = _streams_from_latent(previous_draft, "previous_draft")
        x0_tail = mcd._x0_context_tail(video)
        if x0_tail is None:
            _LOG.info("Clip %d: pi-H3 x0 context: no x0 latent registered for the previous clip (cache hit or truncated chain-memory "
                      "context); falling back to the DWD pixel context", clip_index + 1)
            return None
        steps, _ = _pih3_context_steps(int(context_frames))
        new_video = splice_video_tail(video, x0_tail, steps)
        if new_video is None:
            _LOG.info("Clip %d: pi-H3 x0 context: registered x0 tail %s does not fit the previous latent %s (%d steps); falling back to "
                      "the DWD pixel context", clip_index + 1, tuple(x0_tail.shape), tuple(video.shape), steps)
            return None
        samples = previous_draft["samples"]
        parts = [new_video, audio]
        if getattr(samples, "is_nested", False):
            new_samples = comfy.nested_tensor.NestedTensor(tuple(parts))
        else:
            new_samples = type(samples)(parts)
        out = {k: previous_draft[k] for k in previous_draft.keys() if k != "samples"}
        out["samples"] = new_samples
        _LOG.info("Clip %d: pi-H3 context: last %d latent steps are the previous clip's step-%d x0 latent (no pixel re-encode)",
                  clip_index + 1, steps, max(int(self.pih3_steps) - 1, 1))
        return out

    def _pih3_clean_context_for_size(self, previous_latent, target_video_hw, clip_index, context_frames=None, template=None):
        """_pih3_clean_context at a chosen size. `previous_latent` is the clip whose DWD pixels are registered (its finished
        latent, at the pass-2 size). `target_video_hw` = (h, w) PIXEL size of the pass this context is for; None / the registered
        size = the native path. For a smaller pass (UltraFrame two-pass, pass 1 at w1 x h1) the last `context_frames` stabilized
        DWD frames are resized to (h, w) (area when shrinking, bicubic otherwise), VAE-encoded, and written into `template` (the
        low-res latent whose size they match, e.g. the stored pass-1 draft) with previous_latent's audio stream."""
        from . import motion_context_disk as mcd
        video, audio = _streams_from_latent(previous_latent, "previous_draft")
        tail = mcd._dwd_tail(video)
        if tail is None or self.vae is None:
            _LOG.info("Clip %d: pi-H3 context: no DWD pixels for the previous clip, using its stored latent", clip_index + 1)
            return template if template is not None else previous_latent
        fallback = template if template is not None else previous_latent
        tvideo = _streams_from_latent(template, "template")[0] if template is not None else video
        need_frames = _pih3_context_tail_frames(int(video.shape[2]), int(tail.shape[0]), context_frames)
        if need_frames < int(tail.shape[0]):
            tail = tail[-need_frames:]
        frames = int(tail.shape[0])
        steps, covered = _pih3_context_steps(frames)
        if covered != frames or steps > int(tvideo.shape[2]) or (int(tvideo.shape[2]) - steps) % 5 != 0:
            _LOG.warning("Clip %d: pi-H3 context: DWD tail of %d frames does not fit the latent; using its stored latent", clip_index + 1, frames)
            return fallback
        pixels = tail.float().clamp(0.0, 1.0)
        if target_video_hw is not None and tuple(int(x) for x in target_video_hw) != tuple(int(x) for x in pixels.shape[1:3]):
            th, tw = (int(x) for x in target_video_hw)
            x = pixels.permute(0, 3, 1, 2)
            shrink = th <= x.shape[2] and tw <= x.shape[3]
            x = torch.nn.functional.interpolate(x, size=(th, tw), mode="area" if shrink else "bicubic",
                                                **({} if shrink else {"align_corners": False}))
            pixels = x.permute(0, 2, 3, 1).clamp(0.0, 1.0).contiguous()
        enc = self.vae.encode(pixels)
        if enc.ndim == 4:
            enc = enc.unsqueeze(0)
        if tuple(enc.shape[2:]) != (steps,) + tuple(tvideo.shape[3:]):
            _LOG.warning("Clip %d: pi-H3 context: re-encoded tail is %s, expected %s; using its stored latent", clip_index + 1,
                         tuple(enc.shape), (tvideo.shape[0], tvideo.shape[1], steps) + tuple(tvideo.shape[3:]))
            return fallback
        new_video = tvideo.clone()
        new_video[:, :, -steps:] = enc.to(device=new_video.device, dtype=new_video.dtype)
        samples = (template if template is not None else previous_latent)["samples"]
        parts = [new_video, audio]
        if getattr(samples, "is_nested", False):
            new_samples = comfy.nested_tensor.NestedTensor(tuple(parts))
        else:
            new_samples = type(samples)(parts)
        base = template if template is not None else previous_latent
        out = {k: base[k] for k in base.keys() if k != "samples"}
        out["samples"] = new_samples
        _LOG.info("Clip %d: pi-H3 context: the last %d latent steps of the previous clip are re-encoded from its DWD pixels (%d frames%s)",
                  clip_index + 1, steps, frames,
                  f", resized to {int(target_video_hw[1])}x{int(target_video_hw[0])}" if target_video_hw is not None else "")
        return out

    def _uf_two_pass_active(self, pass2_enabled):
        """UltraFrame 3+1 / 2+1: pi-H3 mode + pi-H3 refine on the UltraFrame adapter with the same step count on both passes."""
        if not (self.pih3_mode and pass2_enabled and self.pih3_refine and pih3_is_ultraframe(self.pih3_version)):
            return False
        if self.handover_steps > 0 or self.pih3_steps != self.pih3_refine_steps or self.pih3_steps - self.pih3_refine_tail < 1:
            if self.handover_steps <= 0:
                _LOG.warning("UltraFrame two-pass needs pih3_steps == pih3_refine_steps and a refine tail < steps (got %d / %d / tail %d); "
                             "falling back to the full pass 1 + refine", self.pih3_steps, self.pih3_refine_steps, self.pih3_refine_tail)
            return False
        return True

    def _discard_dwd_stash(self):
        """Pass 1 on the shared DWD model: its head fired on pass 1's last step; drop those pixels."""
        try:
            pih3_dwd_module(_pih3_pack()).DWD_PIXELS.clear()
        except Exception as exc:
            _LOG.warning("pi-H3: could not clear the DWD stash after pass 1 (%s)", exc)

    def _unload_flash(self):
        """Evict ONLY the Flash transformer from the GPU, so it and the base model are never resident together."""
        self._unload_pass1_model(self.flash_raw, "HyperFlow Flash")

    @contextlib.contextmanager
    def _pih3_probe_scope(self, model):
        """activation_probe (pi-H3 pass 1 only): hooks installed for the sampling, always removed, the map rewritten after each
        clip (accumulated over the job's clips) to ComfyUI/output/activation_probe/<out>."""
        cfg = getattr(self, "pih3_probe_cfg", None)
        if not cfg or not self.pih3_mode:
            yield
            return
        if self.pih3_probe is None:
            self.pih3_probe = Pih3ActivationProbe()
        probe = self.pih3_probe
        import folder_paths
        probe.disabled = None
        installed = False
        try:
            probe.install(self.pih3_raw.model.diffusion_model)
            installed = True
        except Exception as exc:
            probe._fail("install", exc)
            probe.remove()
        try:
            yield
        finally:
            probe.remove()
        if not installed or probe.disabled or not probe.sums:
            _LOG.warning("pi-H3: activation_probe wrote nothing (%s)", probe.disabled or "no data")
            return
        try:
            path = os.path.join(folder_paths.get_output_directory(), "activation_probe", cfg["out"])
            _LOG.info("pi-H3: activation_probe wrote %d blocks to %s", probe.write(path), path)
        except Exception as exc:
            _LOG.warning("pi-H3: activation_probe could not write its map (%s)", exc)

    def _pih3_pass1_is_the_refine_model(self):
        """True when the pi-H3 refine's (base, adapter, keep_dwd, adapter-key) cache entry IS the pass-1 model (same adapter file on both
        passes, e.g. 1.5 DWD 4+1): the model stays hot between the passes instead of being unloaded and reloaded."""
        return bool(self.pih3_refine and pih3_adapter_file(self.pih3_steps, self.pih3_version)
                    == pih3_adapter_file(self.pih3_refine_steps, self.pih3_version))

    def _unload_pih3(self):
        """Evict ONLY the pi-H3 model from the GPU, so it and the base model are never resident together."""
        self._unload_pass1_model(self.pih3_raw, "pi-H3")

    def _unload_pass1_model(self, flash, label):
        if flash is None:
            return
        mm = comfy.model_management
        try:
            def is_flash(lm):
                m = getattr(lm, "model", None)
                return m is not None and (m is flash or m.is_clone(flash))
            keep = [lm for lm in mm.current_loaded_models if not is_flash(lm)]
            before = mm.get_free_memory(mm.get_torch_device())
            mm.free_memory(1e30, mm.get_torch_device(), keep_loaded=keep)
            mm.soft_empty_cache(force=True)
            _LOG.info("%s: transformer offloaded before pass 2: free %.1f -> %.1f GB", label,
                      before / 1024 ** 3, mm.get_free_memory(mm.get_torch_device()) / 1024 ** 3)
        except Exception as exc:
            _LOG.warning("%s: could not offload the transformer explicitly (%s); pass 2's VRAM reclaim evicts it", label, exc)

    def _finish_model(self, model, sparse=True, sparsity=None, tst=False, pih3=False):
        """Dense attention backend, then TST (pass-1 models only, when on), then optional block-sparse
        attention on top (SLA wraps the override below it as its fall-through, so order matters)."""
        attention_name = {
            "comfy kitchen attention": "comfy_kitchen_int8",
            "sage attention 2.2": "sage",
            "pytorch attention": "pytorch",
        }.get(self.attention_backend)
        if attention_name is None:
            raise ValueError(f"Unknown attention backend: {self.attention_backend}")
        attention_function = get_attention_function(attention_name, None)
        if attention_function is None:
            raise RuntimeError(
                f"Attention backend '{self.attention_backend}' is unavailable. "
                "Check its installation or select another attention backend."
            )
        model = model.clone()
        model.set_model_optimized_attention(attention_function)
        _LOG.info("Sampling attention: %s", self.attention_backend)
        if tst:
            model = self._apply_tst(model)
        return self._apply_sla(model, sparsity, pih3=pih3) if sparse else model

    # ------------------------------------------------------------------
    # YoYo H3 Temporal State Transport (ComfyUI-YoYo-H3-TST), pass 1 only
    # ------------------------------------------------------------------
    def configure_tst(self, enabled=True, tau=0.2):
        """TST (arXiv:2609.08505): per-head spectral-tension diagnosis of the frame-level attention operator,
        corrected by a scheduled query temperature (strong in early steps, ~0 at the last). Applied to the pass-1
        models only: pass 2 is a low-noise tail, where the paper's step schedule is already ~0, but the node would
        see it as a 1-step schedule and run it at full strength."""
        self.tst_tau = float(tau if tau is not None else 0.2)
        self.tst_enabled = bool(enabled) and self.tst_tau > 0.0

    def _tst_active(self):
        return bool(getattr(self, "tst_enabled", False))

    def _apply_tst(self, model):
        if not self._tst_active():
            return model
        node = nodes.NODE_CLASS_MAPPINGS.get("YoYo_H3TemporalStateTransport")
        if node is None:
            _LOG.warning("TST is on but the ComfyUI-YoYo-H3-TST node is not installed; continuing without it")
            return model
        try:
            out = node().patch(model, self.tst_tau, True)[0]
        except Exception as exc:
            _LOG.warning("TST could not be applied (%s); continuing without it", exc)
            return model
        _LOG.info("TST (YoYo H3 Temporal State Transport): tau %.2f on pass 1%s", self.tst_tau,
                  "; with SLA on it acts on the dense steps only (core's sparse H3 block path bypasses attention "
                  "overrides)" if self.sla_enabled else "")
        return out

    # ------------------------------------------------------------------
    # Pass-2 (refine) LoRA: a different LoRA for the high-res tail only
    # ------------------------------------------------------------------
    def configure_pass2_lora(self, lora="none", strength=1.0, mode="stack", steps=0):
        """`mode`: "stack" adds the LoRA on top of the engine's acceleration
        (turbo LoRA or HyperFlow); "replace" samples pass 2 with base model +
        this LoRA only (for step-distilled LoRAs such as a 3-step turbo).
        `steps` (0 = same as pass 1) is the full schedule length the tail is cut from."""
        self.pass2_lora = lora if lora and lora != "none" else None
        self.pass2_lora_strength = float(strength)
        self.pass2_lora_mode = "replace" if str(mode).lower().startswith("replace") else "stack"
        if (self.flash_mode or getattr(self, "pih3_mode", False)) and self.pass2_lora_mode != "replace":
            self.pass2_lora_mode = "replace"
        if self.hyperflow_mode and self.pass2_lora and self.pass2_lora_mode != "replace":
            _LOG.info("HyperFlow: pass-2 LoRA forces 'replace' mode (pass 2 runs on the SigmaShift model + this "
                      "LoRA, without HyperFlow, so HyperFlow never sees a non-trained sigma tail)")
            self.pass2_lora_mode = "replace"
        self.pass2_steps = int(steps or 0)
        self.pass2_model = None
        self.pass2_sla_model = None

    def configure_dual_sampling(self, enabled=False, split_step=2, early_stop=False):
        """HyperFlow dual sampling: pass 2 is the tail of the trained grid from index `split_step`, with no pass-2
        LoRA; `early_stop` also cuts pass 1 to grid[:split_step + 1]. Off (the default) changes nothing."""
        self.dual_active = False
        self.pass1_early_stop = False
        self.pass1_steps = 0
        self.dual_split_step = int(split_step)
        if not enabled:
            return
        if getattr(self, "upscale_only", False):
            raise ValueError(f"dual sampling cannot be combined with pass2_engine '{PASS2_ENGINE_UPSCALE_ONLY}': dual sampling makes pass 2 "
                             "the tail of the HyperFlow grid, and upscale-only has no pass 2")
        if not self.hyperflow_mode:
            _LOG.warning("Dual sampling needs HyperFlow 8-step; %s mode runs the normal two passes", self.accel_mode)
            return
        if self.pass2_lora:
            _LOG.warning("Dual sampling: pass 2 runs the HyperFlow grid tail without a refine LoRA; ignoring pass-2 LoRA %s",
                         self.pass2_lora)
            self.pass2_lora = None
            self.pass2_model = None
            self.pass2_sla_model = None
        self.dual_active = True
        self.pass1_early_stop = bool(early_stop)

    def configure_time_gate(self, cfg=None):
        """cfg: parsed time_gate_json (time_gate_lora.parse_time_gate) or None = off."""
        self.time_gate = cfg

    def _time_gate_scope(self, model, clip_index, trim_frames):
        """Pass-1 sampling scope of the time-gated LoRA: hooks on the diffusion model, removed on exit (also on an exception)."""
        if not self.time_gate:
            return contextlib.nullcontext()
        if self.handoff_mode or self.cfg_handoff_mode:
            _LOG.warning("Clip %d: time_gate_json is not applied in the hand-off modes (the second segment runs another model)", clip_index + 1)
            return contextlib.nullcontext()
        if self._diversity_active():
            _LOG.warning("Clip %d: time_gate_json acts on the plain turbo segment only; the diversity LoRA segment runs without it", clip_index + 1)
        return time_gate_lora.scope(model, self.time_gate, clip_index, trim_frames)

    def configure_diversity(self, lora="none", strength=1.0, steps=1):
        """First-step diversity LoRA (ReDiverse): applied on top of the turbo LoRA for the first `steps` pass-1 steps only.
        Plain Turbo LoRA mode with a turbo LoRA only; ignored (and logged once) otherwise."""
        self.diversity_lora = None
        self.diversity_model = None
        if lora in (None, "", "none"):
            return
        if self.accel_mode != TURBO_ACCEL_MODE or self.turbo_lora is None:
            _LOG.warning("Diversity LoRA %s ignored: it needs accel_mode Turbo LoRA with a turbo_lora (mode is %s)",
                         lora, self.accel_mode)
            return
        self.diversity_lora = str(lora)
        self.diversity_lora_strength = float(strength if strength is not None else 1.0)
        self.diversity_steps = clamp_diversity_steps(steps or 1, int(self.turbo_steps))

    def _diversity_active(self):
        return self.diversity_lora is not None

    def initialize_diversity_model(self):
        """Pass-1 model of the first segment: the turbo model + the diversity LoRA, finished like the pass-1 model."""
        if self.diversity_model is None:
            self.initialize_model()
            lora_cls = nodes.NODE_CLASS_MAPPINGS.get("LoraLoaderModelOnly")
            res = lora_cls().load_lora_model_only(self.accel_model, self.diversity_lora, self.diversity_lora_strength)
            self.diversity_model = self._finish_model(_safe_get_output(res, 0, "model"), tst=True)
        return self.diversity_model

    def _sample_diversity(self, turbo_model, sigmas, positive, latent, seed):
        """Pass 1 with a diversity first segment: turbo + diversity LoRA samples steps 1..k, then the plain turbo model
        continues from that noise level with no added noise (same seed, same split pattern as the hand-offs)."""
        k = clamp_diversity_steps(self.diversity_steps, len(sigmas) - 1)
        div_seg, turbo_seg = split_diversity_sigmas(sigmas, k)
        _LOG.info("Diversity LoRA: %s @ %.2f on steps 1..%d (sigma 1.0->%.4f), then %s alone",
                  self.diversity_lora, self.diversity_lora_strength, k, turbo_seg[0], self.turbo_lora)
        mid = self._sample_euler(self.initialize_diversity_model(), positive, latent,
                                 torch.tensor(div_seg, dtype=torch.float32), seed)
        return self._sample_euler(turbo_model, positive, mid, torch.tensor(turbo_seg, dtype=torch.float32), seed,
                                  add_noise=False)

    def configure_handover(self, steps=0, pass2_enabled=True):
        """Opt-in mid-run hand-over: Pika (Turbo LoRA) runs `steps` steps from sigma 1.0 to the first sigma of the pi-H3 refine's
        tail, stops there without decoding or cleaning, and the pi-H3 refine continues from that noisy joint latent with no
        re-noising and no upscaler. 0 = off (nothing changes). Needs plain Turbo LoRA pass 1, the pi-H3 refine as pass 2."""
        self.handover_steps = 0
        steps = int(steps or 0)
        if steps <= 0:
            return
        if getattr(self, "upscale_only", False):
            raise ValueError(f"handover_pass1_steps={steps} cannot be combined with pass2_engine '{PASS2_ENGINE_UPSCALE_ONLY}': a hand-over "
                             "passes a NOISY latent to pass 2, and upscale-only has no pass 2 (set handover_pass1_steps to 0)")
        plain_turbo = (self.accel_mode.lower().startswith("turbo") and not self.handoff_mode and not self.cfg_mode
                       and not self.cfg_handoff_mode)
        if not (plain_turbo and self.pih3_refine and pass2_enabled):
            _LOG.warning("handover_pass1_steps=%d ignored: it needs Turbo LoRA pass 1 (%s here) with the pi-H3 refine as pass 2", steps,
                         self.accel_mode)
            return
        self.handover_steps = steps

    def configure_pass1_steps(self, steps=0):
        """Opt-in: stop HyperFlow's pass 1 after `steps` of its 8 steps (AnyFlow 2.0's 4, or a non-UltraFrame two-pass pi-H3's pih3_steps) and hand the model's clean x0 estimate to
        the normal upscale + pass-2 refine. 0 (the default) changes nothing. Call after configure_dual_sampling."""
        self.pass1_steps = 0
        steps = int(steps or 0)
        if steps <= 0:
            return
        if getattr(self, "upscale_only", False):
            raise ValueError(f"pass1_steps={steps} cannot be combined with pass2_engine '{PASS2_ENGINE_UPSCALE_ONLY}': an early-stopped "
                             "pass 1 leaves a noisy x0 estimate and nothing finishes it (set pass1_steps to 0)")
        pih3_two_pass = bool(getattr(self, "pih3_mode", False) and getattr(self, "pih3_refine", False))
        if not (self.hyperflow_mode or getattr(self, "anyflow2_mode", False) or pih3_two_pass):
            _LOG.warning("pass1_steps=%d ignored: it needs HyperFlow 8-step, AnyFlow 2.0 or a two-pass pi-H3 (pi-H3 refine as pass 2), "
                         "%s mode runs the full pass 1", steps, self.accel_mode)
            return
        if self.dual_active:
            _LOG.warning("pass1_steps=%d ignored: dual sampling sets the pass-1 length (dual_split_step)", steps)
            return
        if pih3_two_pass:
            if pih3_is_ultraframe(self.pih3_version):
                _LOG.warning("pass1_steps=%d ignored: UltraFrame two-pass already stops pass 1 at pih3_steps - pih3_refine_tail", steps)
                return
            if getattr(self, "handover_steps", 0) > 0:
                _LOG.warning("pass1_steps=%d ignored: the pass-1 hand-over already sets the pass-1 length", steps)
                return
            if steps >= int(self.pih3_steps):
                raise ValueError(f"pass1_steps={steps} must be below pih3_steps ({int(self.pih3_steps)}) for a pi-H3 early stop "
                                 f"(e.g. pass1_steps {int(self.pih3_steps) - 1} for a {int(self.pih3_steps) - 1}+1); use 0 for the full pass 1")
            if int(self.pih3_steps) - steps != int(self.pih3_refine_tail) or int(self.pih3_steps) != int(self.pih3_refine_steps):
                _LOG.warning("pi-H3 early stop: pass 1 stops after %d of %d steps but pass 2 runs the last %d of %d refine steps; "
                             "they only hand over cleanly when pih3_steps == pih3_refine_steps and pass 2 is the remaining %d step(s)",
                             steps, int(self.pih3_steps), int(self.pih3_refine_tail), int(self.pih3_refine_steps), int(self.pih3_steps) - steps)
        self.pass1_steps = steps

    def configure_audio_refine(self, steps=0, denoise=0.5, cache=True):
        """Audio-only refine after pass 2 (ComfyUI-H3-AudioRefine). steps 0 = off."""
        self.audio_refine_steps = int(steps or 0)
        self.audio_refine_denoise = float(denoise)
        self.audio_refine_cache = bool(cache)
        if self.audio_refine_steps > 0 and nodes.NODE_CLASS_MAPPINGS.get("H3AudioRefineSampler") is None:
            raise RuntimeError("audio_refine_steps > 0 needs the ComfyUI-H3-AudioRefine node pack "
                               "(H3AudioRefineSampler) in custom_nodes: "
                               "git clone https://github.com/Adudeguyman/ComfyUI-H3-AudioRefine.git")

    def _refine_audio(self, latent, positive, seed, clip_index):
        """Audio-only refine of a finished clip: video frozen (bit-identical), audio re-noised to
        audio_refine_denoise and sampled for audio_refine_steps on the undistilled model.

        The model is SigmaShift only (self.shifted_model): no turbo LoRA or HyperFlow
        patch, so HyperFlow is never applied twice and the refine uses the full weights.
        Attention is the chosen dense backend; block-sparse attention is not applied."""
        steps = self.audio_refine_steps
        model = self._finish_model(self.shifted_model, sparse=False)
        tokens = self._packed_tokens(latent["samples"])
        model = self._with_ff_chunking(model, tokens)
        if self.audio_refine_cache:
            cache_cls = nodes.NODE_CLASS_MAPPINGS.get("H3FrozenVideoCache")
            if cache_cls is None:
                raise RuntimeError("audio_refine_cache needs the H3FrozenVideoCache node from ComfyUI-H3-AudioRefine")
            model = cache_cls().patch(
                model, enabled=True, cache_contents="hidden", backend="auto", precision="int4",
                refresh_interval=0, verbose=False, allow_disk=False, free_after_pass=True)[0]
        _LOG.info("Clip %d: audio-only refine, %d steps at denoise %.2f, %d tokens, frozen cache %s",
                  clip_index + 1, steps, self.audio_refine_denoise, tokens,
                  "on (hidden/int4)" if self.audio_refine_cache else "off")
        self._reclaim_vram(model, tokens=tokens)
        sampler = nodes.NODE_CLASS_MAPPINGS["H3AudioRefineSampler"]()
        refined = sampler.refine(model, positive, positive, latent, seed, steps, 1.0,
                                 "euler", "simple", self.audio_refine_denoise, 0.0)[0]
        out = dict(latent)
        video_before = _streams_from_latent(latent, "samples")[0]
        audio_after = _streams_from_latent(refined, "samples")[1]
        # The sampler hands back a re-cast video stream; the DWD frames are keyed by the exact pre-refine video latent,
        # so carry that tensor itself and take only the audio from the refine (#39).
        out["samples"] = comfy.nested_tensor.NestedTensor((video_before, audio_after.to(video_before.device)))
        return out

    def configure_semantic_bridge(self, adapter="none", alpha=0.12, magnitude_match="per_token"):
        """BUNNY H3 Conditioning Bridge on the conditioning of both passes ("none" = off).
        Applied right after the Ref2VA encoder, before the motion context is attached."""
        self.semantic_bridge = adapter if adapter and str(adapter).lower() != "none" else None
        self.semantic_bridge_alpha = float(alpha)
        self.semantic_bridge_match = str(magnitude_match or "per_token")

    def _ref2va(self, *, width, height, length, ref_images=None, ref_videos=None, skip_image_indices=None, **kw):
        """Core MiniMaxH3ReferenceToVideo with this render's ref_image_size; with ref_codec_prune the
        reference blocks also carry codec keep masks (and the runtime patch is installed first).

        ref_image_size "max" decouples the two consumers of the resized pictures: core feeds the SAME resized images to Qwen3-VL
        (vision tokens, +37 s and thousands of extra conditioning tokens at 2304x1312) and to the VAE (the minimax_refs blocks). Here
        Qwen3-VL keeps the "match" size, and only the VAE image blocks are encoded at "max" (then pruned by the codec mask when on).

        Pruning is gated (codec_prune.MIN_*): a light reference set (< MIN_TOTAL_TOKENS picture tokens, no reference video) never touches
        the reader or the runtime patch, and `skip_image_indices` (0-based positions in the non-None ref_images: the continuity frames)
        are never pruned."""
        size_mode = getattr(self, "ref_image_size", "match")
        prune = bool(getattr(self, "ref_codec_prune", False)) and codec_prune.should_prune(ref_images, width, height, size_mode, ref_videos=ref_videos)
        vae = kw.get("vae")
        images = [img for img in (ref_images or {}).values() if img is not None]
        decouple = size_mode == "max" and bool(images) and vae is not None
        if not decouple:
            out = MiniMaxH3ReferenceToVideo.execute(width=width, height=height, length=length, ref_image_size=size_mode,
                                                    ref_images=ref_images, ref_videos=ref_videos, **kw)
            if not prune:
                return out
            codec_prune.ensure_reader()
            codec_prune.install()
            cond = codec_prune.attach_keep(_safe_get_output(out, 0, "positive"), ref_images, width, height, size_mode,
                                           ref_videos=ref_videos, length=length, skip_image_indices=skip_image_indices)
            return cond, _safe_get_output(out, 1, "latent")

        has_videos = any(v is not None for v in (ref_videos or {}).values())
        core_kw = dict(kw)
        if not has_videos:
            core_kw["vae"] = None       # nothing left for core to encode: skip its wasted match-size image encodes
        out = MiniMaxH3ReferenceToVideo.execute(width=width, height=height, length=length, ref_image_size="match",
                                                ref_images=ref_images, ref_videos=ref_videos, **core_kw)
        cond = _safe_get_output(out, 0, "positive")
        max_blocks = []
        for img in images:
            resized, tw, th = codec_prune.resized_picture(img, width, height, "max")
            max_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": vae.encode(resized)})
        new_cond = []
        for t, d in cond:
            d = dict(d)
            blocks = list(d.get("minimax_refs") or [])
            image_idx = [i for i, blk in enumerate(blocks) if blk.get("kind") == "image"]
            if has_videos:
                if len(image_idx) != len(max_blocks):
                    raise RuntimeError("ref_image_size max: %d core image blocks for %d reference pictures" % (len(image_idx), len(max_blocks)))
                for i, blk in zip(image_idx, max_blocks):
                    blocks[i] = blk
            else:
                # core's order is images -> videos -> audios; with no videos the image blocks go first
                blocks = max_blocks + [blk for i, blk in enumerate(blocks) if i not in image_idx]
            d["minimax_refs"] = blocks
            new_cond.append([t, d])
        _LOG.info("[ref2va] ref_image_size=max: Qwen3-VL encoded at match (%dx%d), %d VAE ref image(s) encoded at max",
                  width, height, len(max_blocks))
        latent = _safe_get_output(out, 1, "latent")
        if prune:
            codec_prune.ensure_reader()
            codec_prune.install()
            new_cond = codec_prune.attach_keep(new_cond, ref_images, width, height, "max", ref_videos=ref_videos, length=length,
                                               skip_image_indices=skip_image_indices)
        return new_cond, latent

    def _pass1_from_pass2(self, out_p2, ref_images, w1, h1, frame_count, clip_index):
        """Pass-1 conditioning + empty latent from the pass-2 encode: the text embedding is reused,
        only the image-reference latents are re-encoded at the pass-1 size, with the sizing
        MiniMaxH3ReferenceToVideo uses for ref_image_size="match". Video / audio reference blocks
        do not depend on the generation size in core, so they are carried over unchanged.
        Returns None (caller falls back to the two-encode path) when that cannot be reproduced."""
        cond = _safe_get_output(out_p2, 0, "positive")
        try:
            blocks = list(cond[0][1].get("minimax_refs") or [])
        except (TypeError, IndexError, AttributeError, KeyError):
            _LOG.info("Clip %d: single text encode unavailable (no conditioning structure), using two encodes", clip_index + 1)
            return None
        images = [img for img in ref_images.values() if img is not None]
        image_slots = [i for i, b in enumerate(blocks) if b.get("kind") == "image"]
        if len(image_slots) != len(images) or (images and self.vae is None):
            _LOG.info("Clip %d: single text encode unavailable (%d image blocks for %d reference images), using two encodes",
                      clip_index + 1, len(image_slots), len(images))
            return None
        size_mode = getattr(self, "ref_image_size", "match")
        prune = bool(getattr(self, "ref_codec_prune", False))
        for slot, img in zip(image_slots, images):
            h, w = img.shape[1], img.shape[2]
            # the pass-2 block decides: a picture pass 2 left whole (light set, continuity frame, small, smooth) stays whole here
            had_keep = blocks[slot].get("keep") is not None
            if size_mode == "max":
                # "max" sizing does not depend on the generation size: the pass-2 block (keep mask included) is already right
                continue
            scale = min(1.0, math.sqrt((w1 * h1) / (w * h)))
            tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            resized = _resize(img[:1], tw, th, "disabled")
            blocks[slot] = {"kind": "image", "latent_h": th // 16, "latent_w": tw // 16,
                            "latent": self.vae.encode(resized)}
            if prune and had_keep and (tw // 32) * (th // 32) >= codec_prune.MIN_PICTURE_TOKENS:
                keep = codec_prune.picture_keep(resized)
                frac = float(keep.float().mean())
                if frac < codec_prune.MIN_PICTURE_KEEP_FRAC:
                    _LOG.info("[codecprune] pass-1 picture %dx%d: skipped (%.1f%% kept < %.0f%% floor)", tw, th, 100.0 * frac,
                              100.0 * codec_prune.MIN_PICTURE_KEEP_FRAC)
                else:
                    blocks[slot]["keep"] = keep
                    _LOG.info("[codecprune] pass-1 picture %dx%d: kept %d/%d tokens (%.1f%%)", tw, th,
                              int(keep.sum()), keep.numel(), 100.0 * frac)
        cond_p1 = [[t.clone() if torch.is_tensor(t) else t, dict(d)] for t, d in cond]
        if blocks:
            cond_p1 = node_helpers.conditioning_set_values(cond_p1, {"minimax_refs": blocks})
        latent, _ = _empty_av_latent(w1, h1, frame_count)
        _LOG.info("Clip %d: single text encode: 1 encoder pass (pass-1 refs re-encoded at %dx%d)",
                  clip_index + 1, w1, h1)
        return cond_p1, latent

    def _bridge(self, positive, label=""):
        if getattr(self, "semantic_bridge", None) is None:
            return positive
        return apply_semantic_bridge(positive, self.semantic_bridge, self.semantic_bridge_alpha,
                                     self.semantic_bridge_match, nodes.NODE_CLASS_MAPPINGS, label, _LOG)

    def _pass2_lora_active(self):
        return getattr(self, "pass2_lora", None) is not None

    def initialize_pass2_model(self):
        """Model used for the refine pass: the pass-1 model unless a pass-2 LoRA is set."""
        prepared, _ = self.initialize_model()
        if getattr(self, "pih3_refine", False):
            return self.initialize_pih3_refine_model()
        p2_sparsity = self._pass2_sla_override()
        if not self._pass2_lora_active():
            if p2_sparsity is None and not self._tst_active():
                return prepared
            if self.pass2_sla_model is None:
                self.pass2_sla_model = self._finish_model(self.accel_model, sparsity=p2_sparsity)
            return self.pass2_sla_model
        if getattr(self, "pass2_model", None) is not None:
            return self.pass2_model
        lora_cls = nodes.NODE_CLASS_MAPPINGS.get("LoraLoaderModelOnly")
        if lora_cls is None:
            _LOG.warning("LoraLoaderModelOnly unavailable; pass 2 uses the pass-1 model")
            self.pass2_model = prepared
            return prepared
        if self.pass2_lora_mode == "replace":
            base = self.shifted_model          # SigmaShift only: no turbo LoRA / HyperFlow
        else:
            base = self.accel_model            # turbo LoRA / HyperFlow already applied
        res = lora_cls().load_lora_model_only(base, self.pass2_lora, self.pass2_lora_strength)
        model = _safe_get_output(res, 0, "model")
        self.pass2_model = self._finish_model(model, sparsity=p2_sparsity)
        _LOG.info("Pass 2 LoRA: %s @ %.2f (%s engine LoRA), %s steps schedule",
                  self.pass2_lora, self.pass2_lora_strength,
                  "replacing" if self.pass2_lora_mode == "replace" else "stacked on",
                  self.pass2_steps or self.turbo_steps)
        return self.pass2_model

    # Sparse attention: dense for the first part of the schedule (structure is
    # decided there), sparse after. 0.2 is core's default and matches an
    # 8-step draft (first ~2 steps dense); pass 2's tail sits past it anyway.
    SPARSE_START_PERCENT = 0.2
    SPARSE_MIN_TOKENS = 12288
    SPARSE_EXTRA_TOKENS = 256

    def _sparse_settings(self):
        return resolve_sparse_settings(
            self.hyperflow_mode, str(getattr(self, "sparse_method", "sla") or "sla"),
            self.sparse_start_percent, self.sparse_dense_blocks, self.sparse_sink,
            default_start=self.SPARSE_START_PERCENT)

    # ------------------------------------------------------------------
    # Turbo LoRA mode + SLA
    # ------------------------------------------------------------------
    def configure_pass2_extras(self, scheduler="same as pass 1", audio="pass 2 (refined)"):
        """Opt-in pass-2 overrides. scheduler: a scheduler name for pass 2's tail sigmas ('same as pass 1' = the engine's
        scheduler_name). audio: 'pass 1' decodes the pass-1 audio latent instead of the pass-2 refined one."""
        sched = str(scheduler or "")
        self.pass2_scheduler = None if sched in ("", "same as pass 1") else sched
        self.pass2_audio_from_p1 = str(audio or "").strip().lower() == "pass 1"

    def _basic_sigmas(self, model, steps, denoise, scheduler=None):
        """Sigmas from core's BasicScheduler for the engine's scheduler_name (or `scheduler`).
        `steps` is the number of steps that will actually run; with denoise < 1
        they are the tail of a longer schedule (core's hires-fix semantics)."""
        from comfy_extras.nodes_custom_sampler import BasicScheduler
        steps = max(1, int(steps))
        res = BasicScheduler.execute(model, scheduler or self.scheduler_name, steps, float(denoise))
        sigmas = _safe_get_output(res, 0, "sigmas")
        if sigmas is None:
            raise RuntimeError("BasicScheduler returned no sigmas")
        return sigmas

    def _prepare_anyflow2_model(self, model):
        """AnyFlow 2.0 (NVlabs/AnyFlow, branch anyflow2-comfyui): AnyFlow2LoraLoader applies the trunk patches and installs the BasisHead
        (transformer_options["anyflow2_head"] + the DIFFUSION_MODEL wrapper); AnyFlow2Sigmas builds the few-step schedule. `_finish_model`
        (Sol-Attn / SLA, TST) is applied by the caller on top, exactly as for every other pass-1 model."""
        missing = anyflow2_missing_nodes()
        if missing:
            raise RuntimeError(f"{ANYFLOW2_INSTALL_HINT} (missing: {', '.join(missing)})")
        if self.turbo_lora is None:
            raise ValueError("AnyFlow 2.0 needs a turbo_lora (the AnyFlow2 checkpoint), not none")
        steps = int(self.turbo_steps)
        mode = anyflow2_mode_for(self.turbo_lora)
        _ensure_anyflow2_positional_options_fix()
        res = nodes.NODE_CLASS_MAPPINGS["AnyFlow2LoraLoader"]().load(model, self.turbo_lora, self.turbo_lora_strength)
        model = _safe_get_output(res, 0, "model")
        res = nodes.NODE_CLASS_MAPPINGS["AnyFlow2Sigmas"]().sigmas(steps, mode)
        sigmas = _safe_get_output(res, 0, "sigmas")
        if sigmas is None:
            raise RuntimeError("AnyFlow2Sigmas returned no sigmas")
        _LOG.info("AnyFlow 2.0: %s @ %.2f, %d steps, mode %s, %s / %s", self.turbo_lora, self.turbo_lora_strength, steps, mode,
                  self.sampler_name, self.scheduler_name)
        return model, sigmas

    def _prepare_turbo_model(self, model):
        """Load the turbo LoRA (any step-distilled LoRA) and build the pass-1 schedule."""
        steps = int(self.turbo_steps)
        if self.turbo_lora is None:
            _LOG.warning("Turbo LoRA mode selected but no LoRA chosen; sampling the base model "
                         "with %d steps of %s/%s", steps, self.sampler_name, self.scheduler_name)
            return model, self._basic_sigmas(model, steps, 1.0)

        lora_cls = nodes.NODE_CLASS_MAPPINGS.get("LoraLoaderModelOnly")
        res = lora_cls().load_lora_model_only(model, self.turbo_lora, self.turbo_lora_strength)
        model = _safe_get_output(res, 0, "model")
        _LOG.info("Turbo LoRA: %s @ %.2f, %d steps, %s / %s", self.turbo_lora,
                  self.turbo_lora_strength, steps, self.sampler_name, self.scheduler_name)

        return model, self._basic_sigmas(model, steps, 1.0)

    def _prepare_hyperflow_model(self, model):
        """HyperFlow 8-step (ComfyUI-HyperFlow-H3): backbone LoRA + two-time (t, r)
        conditioning. Its MODEL and its trained 9-point SIGMAS are used as-is; the
        schedule is never a BasicScheduler one, and turbo_steps does not apply."""
        apply_cls = nodes.NODE_CLASS_MAPPINGS.get("ApplyHyperFlowH3")
        if apply_cls is None:
            raise RuntimeError("This workflow uses the legacy HyperFlow 8-step engine (retired 2026-11-17), which needs the "
                               "ComfyUI-HyperFlow-H3 node pack (ApplyHyperFlowH3) in custom_nodes, and it is not "
                               "installed. Reinstall the pack, or switch accel_mode to Turbo LoRA to render the "
                               "clip with Pika + DMAD.")
        self.turbo_steps = "8"
        dm = model.get_model_object("diffusion_model")
        pruned_base = hasattr(dm, "adaln_t_table") or not hasattr(dm, "time_embedder")
        pruned_file = "_pruned" in self.hyperflow_file.lower()
        if pruned_base and not pruned_file:
            raise ValueError(f"{self.hyperflow_file} is the FULL-base build but the loaded base is a pruned/curve "
                             "MiniMax-H3 with no time_embedder. Select the pruned-base build "
                             "(custom_node_hyperflow_8step_v1.0_comfyui_pruned.safetensors).")
        if not pruned_base and pruned_file:
            raise ValueError(f"{self.hyperflow_file} is the PRUNED-base build (backbone LoRA only) but the loaded "
                             "base is a full MiniMax-H3. Select custom_node_hyperflow_8step_v1.0_comfyui.safetensors "
                             "(the file without '_pruned') instead.")
        if pruned_base and not self.hyperflow_curve_refit:
            _LOG.warning("HyperFlow: pruned base without curve refit; running LoRA-only (single-time, off-recipe)")
        self.hyperflow_pruned_refit = pruned_base and self.hyperflow_curve_refit
        _LOG.info("HyperFlow: %s on a %s base, curve refit %s, strength %.2f, lora_mode %s",
                  self.hyperflow_file, "pruned" if pruned_base else "full",
                  "requested" if self.hyperflow_curve_refit else "off", self.hyperflow_strength,
                  self.hyperflow_lora_mode)
        res = apply_cls().apply(
            model,
            hyperflow_file=self.hyperflow_file,
            strength=self.hyperflow_strength,
            lora_mode=self.hyperflow_lora_mode,
            variant="auto",
            download_if_missing=False,
            verbose=False,
            experimental_curve_refit=self.hyperflow_curve_refit and pruned_base,
        )
        hf_model = _safe_get_output(res, 0, "model")
        sigmas = _safe_get_output(res, 1, "sigmas")
        if hf_model is None or sigmas is None:
            raise RuntimeError("ApplyHyperFlowH3 returned no model / sigmas")
        _LOG.info("HyperFlow: trained grid %s, sampler euler", [round(float(x), 4) for x in sigmas])
        if self.sla_enabled:
            cfg = self._sparse_settings()
            src = cfg["sources"]
            if self.sparse_method == "sol-attn":
                sel = "tau %.2f (HyperFlow recipe: 1.0)" % self.sparse_tau
            else:
                sel = "keep %.1f%%" % max(0.5, min(95.0, (1.0 - self.sla_sparsity) * 100.0))
            _LOG.info("HyperFlow: extender sparse attention is ON (%s, %s, start %.2f [%s], dense_blocks '%s' [%s], "
                      "sink %s [%s]); HyperFlow's validated sol-attn recipe is start 0.16, dense_blocks 0,1, tau 1.0, "
                      "sink off",
                      self.sparse_method, sel, cfg["start"], src["start"], cfg["dense_blocks"], src["dense_blocks"],
                      cfg["sink"], src["sink"])
        else:
            _LOG.info("HyperFlow: sparse attention is OFF (dense recipe)")
        return hf_model, sigmas

    def _pih3_sparse_settings(self):
        """pi-H3 models with sol-attn: piFlow's start / dense blocks / sink unless the panel sets its own (start >= 0,
        dense blocks or sink not 'auto'), so they can be swept (founder 2026-11-30)."""
        start = self.sparse_start_percent
        start = PIH3_SPARSE["start"] if start is None or float(start) < 0 else float(start)
        blocks = self.sparse_dense_blocks
        blocks = PIH3_SPARSE["dense_blocks"] if blocks is None or str(blocks).strip().lower() == "auto" else str(blocks)
        sink = self.sparse_sink
        sink = PIH3_SPARSE["sink"] if sink is None or str(sink) == "auto" else str(sink)
        return {"start": start, "dense_blocks": blocks, "sink": sink}

    def _pass2_sla_override(self):
        """Pass-2-only sparsity, or None when pass 2 keeps sla_sparsity (the default, and for sol-attn)."""
        if not self.sla_enabled or self.pass2_sla_sparsity <= 0.0:
            return None
        if self.sparse_method == "sol-attn":
            _LOG.info("pass2_sla_sparsity %.2f ignored: sparse_method sol-attn selects by tau, not keep percent",
                      self.pass2_sla_sparsity)
            return None
        return self.pass2_sla_sparsity          # sla / vsa keep percent, spark-attn topk_ratio = 1 - sparsity

    def _apply_sla(self, model, sparsity=None, pih3=False):
        """Block-sparse attention for both passes. On long sequences it roughly
        halves the per-step time (measured 39 -> 22 s/step at 1344x768 / 362
        frames at 90% sparsity).

        Uses core's BlockSparseAttention (ComfyUI >= 0.35): it chains the
        dense backend selected above as its fall-through and re-installs itself
        every step, keeps the H3 text/audio/reference rows exact, and offers
        three selection methods (sla / sol-attn / vsa)."""
        if not self.sla_enabled:
            return model
        if str(getattr(self, "sparse_method", "sla") or "sla") == "spark-attn":
            return self._apply_spark_attention(model, sparsity)
        native = nodes.NODE_CLASS_MAPPINGS.get("BlockSparseAttention")
        if native is None:
            _LOG.warning("Sparse attention requested but core BlockSparseAttention is unavailable "
                         "(needs ComfyUI >= 0.35); continuing dense")
            return model
        method = str(getattr(self, "sparse_method", "sla") or "sla")
        # pi-H3 models (pass 1 in pi-H3 mode, the pi-H3 refine) with sparse_method sol-attn run piFlow's own sol-attn
        # recipe (workflows/pi-H3-DWD.json values); with sla / vsa they follow the panel like every other model, so the
        # refine can run SLA (founder 2026-11-30: speed test of Pika + pi-H3 refine).
        pih3 = bool(pih3) and method == "sol-attn"
        if sparsity is None:
            sparsity = self.sla_sparsity
        keep_percent = max(0.5, min(95.0, (1.0 - sparsity) * 100.0))
        selection = {"selection": method}
        if method == "sol-attn":
            selection["tau"] = float(getattr(self, "sparse_tau", 1.3))  # pi-H3 presets set piFlow's 1.0
        else:
            selection["keep_percent"] = keep_percent
        cfg = self._pih3_sparse_settings() if pih3 else self._sparse_settings()
        try:
            res = native.execute(
                model, selection=selection,
                start_percent=cfg["start"], end_percent=1.0,
                dense_blocks=cfg["dense_blocks"], min_tokens=self.SPARSE_MIN_TOKENS,
                extra_tokens=0 if method == "vsa" else self.SPARSE_EXTRA_TOKENS,
                sink_conditioning=cfg["sink"], verbose=False,
            )
            out = _safe_get_output(res, 0, "model")
            if out is not None:
                detail = (f"tau={selection['tau']}" if method == "sol-attn"
                          else f"keep={keep_percent:.1f}% (sparsity {sparsity:.2f})")
                _LOG.info("Sparse attention (core BlockSparseAttention, %s): %s, dense before %.0f%%, "
                          "dense_blocks '%s', sink %s, min_tokens %d, dense fall-through = %s", method, detail,
                          cfg["start"] * 100, cfg["dense_blocks"], cfg["sink"], self.SPARSE_MIN_TOKENS,
                          self.attention_backend)
                return out
        except Exception as exc:
            _LOG.warning("Core BlockSparseAttention could not be applied (%s); continuing dense", exc)
        return model

    def _apply_spark_attention(self, model, sparsity=None):
        """sparse_method spark-attn: core's native BlockSparseAttention (ComfyUI >= 0.48) when it has the spark-attn selection, else the
        ComfyUI-Spark-H3 custom node, else dense."""
        native = nodes.NODE_CLASS_MAPPINGS.get("BlockSparseAttention")
        if native is not None and _core_supports_spark_attn(native):
            return self._apply_native_spark_attention(native, model, sparsity)
        return self._apply_spark_custom_node(model, sparsity)

    def _apply_native_spark_attention(self, native, model, sparsity=None):
        """spark-attn on core's BlockSparseAttention. keep_percent = (1 - sparsity) * 100 (sla_sparsity, or the pass-2 override), clamped
        0.5..95. Conditioning rows stay dense and exact (sink exact_kv_and_rows, the old target-video scope) unless the panel sink or the
        H3_SPARK_SCOPE A/B hook says otherwise. Any error: dense."""
        try:
            sp = float(self.sla_sparsity if sparsity is None else sparsity)
            keep_percent = max(0.5, min(95.0, (1.0 - sp) * 100.0))
            start = float(getattr(self, "sparse_start_percent", -1.0) or 0.0)
            start = min(1.0, start) if start > 0.0 else 0.0
            blocks = str(getattr(self, "sparse_dense_blocks", "auto") or "").strip()
            blocks = "" if blocks.lower() == "auto" else blocks
            sink = getattr(self, "sparse_sink", None)
            sink = "exact_kv_and_rows" if sink is None or str(sink) == "auto" else str(sink)
            scope = os.environ.get("H3_SPARK_SCOPE", "").strip().lower()
            if scope == "joint-video":
                sink = "text_and_audio"
            elif scope == "target-video":
                sink = "exact_kv_and_rows"
            elif scope:
                _LOG.warning("H3_SPARK_SCOPE=%r ignored (expected one of target-video/joint-video)", scope)
            if os.environ.get("H3_SPARK_TAIL_GRANULARITY", "").strip():
                _LOG.warning("H3_SPARK_TAIL_GRANULARITY ignored: core's native spark-attn has no tail granularity option")
            res = native.execute(
                model, selection={"selection": "spark-attn", "keep_percent": keep_percent},
                start_percent=start, end_percent=1.0, dense_blocks=blocks, min_tokens=self.SPARSE_MIN_TOKENS,
                extra_tokens=0, sink_conditioning=sink, verbose=False)
            out = _safe_get_output(res, 0, "model")
            if out is None:
                raise RuntimeError("core BlockSparseAttention returned no model")
            _LOG.info("Sparse attention (core BlockSparseAttention, spark-attn): keep=%.1f%% (sparsity %.2f), dense before %.0f%%, "
                      "dense_blocks '%s', sink %s, min_tokens %d, dense fall-through = %s", keep_percent, sp, start * 100, blocks, sink,
                      self.SPARSE_MIN_TOKENS, self.attention_backend)
            return out
        except Exception as exc:
            _LOG.warning("Core spark-attn could not be applied (%s); continuing dense", exc)
            return model

    def _apply_spark_custom_node(self, model, sparsity=None):
        """Fallback for cores without spark-attn: ComfyUI-Spark-H3 block-sparse attention (the closest to dense for MiniMax-H3) with Lakonik's "speed"
        settings, on the node built for this GPU's SM. The kept fraction follows the panel: topk_ratio = 1 - sparsity (sla_sparsity, or the
        pass-2 override), so 0.90 -> 0.10, 0.85 -> 0.15, 0.80 -> 0.20. Not installed / wrong GPU / any error: dense."""
        name, cls = _resolve_spark_node()
        if cls is None:
            _LOG.warning("sparse_method spark-attn needs ComfyUI-Spark-H3 (v0.2.0+) with a node for this GPU (%s); continuing dense",
                         "/".join(SPARK_NODES_BY_CAPABILITY.values()))
            return model
        try:
            start = float(getattr(self, "sparse_start_percent", -1.0) or 0.0)
            settings = dict(SPARK_SPEED_SETTINGS)
            sp = float(self.sla_sparsity if sparsity is None else sparsity)
            settings["topk_ratio"] = round(max(0.01, min(1.0, 1.0 - sp)), 4)
            if start > 0.0:
                settings.update(mode="custom", warmup_ratio=min(1.0, start))
            else:
                settings.update(mode="speed", warmup_ratio=0.0)
            settings["dense_layers"] = _spark_dense_layers(getattr(self, "sparse_dense_blocks", "auto"))
            node = cls()
            patch = getattr(node, "patch", None) or getattr(node, "execute")
            # A/B-only overrides (no UI): H3_SPARK_TAIL_GRANULARITY query|block, H3_SPARK_SCOPE target-video|joint-video
            try:
                accepted = inspect.signature(patch).parameters
            except (TypeError, ValueError):
                accepted = {}
            takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values())
            for env, key, allowed in (("H3_SPARK_TAIL_GRANULARITY", "tail_granularity", ("query", "block")),
                                      ("H3_SPARK_SCOPE", "sparse_scope", ("target-video", "joint-video"))):
                want = os.environ.get(env, "").strip().lower()
                if not want:
                    continue
                if want not in allowed:
                    _LOG.warning("%s=%r ignored (expected one of %s)", env, want, "/".join(allowed))
                elif key in accepted or takes_any:
                    settings[key] = want
                else:
                    _LOG.warning("%s ignored: this Spark-H3 build does not take %s", env, key)
            res = patch(model, **settings)
            out = _safe_get_output(res, 0, "model")
            if out is None:
                raise RuntimeError("the Spark-H3 node returned no model")
            non_default = "".join(f", {k}={settings[k]}" for k in ("tail_granularity", "sparse_scope")
                                  if settings[k] != SPARK_SPEED_SETTINGS[k])
            _LOG.info("Sparse attention (Spark-H3 %s): mode=%s, topk_ratio=%.2f (sparsity %.2f), warmup_ratio=%.2f, dense_layers=%d, min_tokens=%d, "
                      "dense_backend=inherit%s", name, settings["mode"], settings["topk_ratio"], sp, settings["warmup_ratio"],
                      settings["dense_layers"], settings["min_tokens"], non_default)
            return out
        except Exception as exc:
            _LOG.warning("Spark-H3 attention could not be applied (%s); continuing dense", exc)
            return model

    def _pass2_basic_sigmas(self, model, tail, denoise):
        scheduler = getattr(self, "pass2_scheduler", None)
        sigmas = self._basic_sigmas(model, tail, denoise, scheduler)
        if scheduler:
            _LOG.info("Pass 2 scheduler override: %s (pass 1 uses %s), %d steps at denoise %.2f: %s",
                      scheduler, self.scheduler_name, tail, denoise, [round(float(x), 4) for x in sigmas])
        else:
            _LOG.info("Pass 2 sigmas (%s, %d steps, denoise %.2f): %s", self.scheduler_name, tail, denoise,
                      [round(float(x), 4) for x in sigmas])
        return sigmas

    def _pass2_sigmas(self, model, pass2_denoise):
        """Quality-tail schedule for pass 2: the tail of HyperFlow's own grid, or the last
        round(steps x denoise) steps of the turbo schedule. With a pass-2 LoRA
        the schedule length can differ from pass 1 (pass2_steps), and in
        "replace" mode the pass-1 grid no longer applies."""
        if getattr(self, "pih3_refine", False):
            scheduler_cls = nodes.NODE_CLASS_MAPPINGS.get("pi-Flow Scheduler")
            if scheduler_cls is None:
                raise pih3_missing_pack_error()
            steps, n = self.pih3_refine_steps, self.pih3_refine_tail
            tail = pih3_tail_sigmas(pih3_sigmas(scheduler_cls, model, steps, self.pih3_version), n)
            _LOG.info("pi-H3 refine: pass 2 is the last %d step(s) of the %d-step pi-Flow grid on the shifted pass-2 model: %s "
                      "(pass2_denoise, pass2_steps and the pass-2 scheduler do not apply)", n, steps,
                      [round(float(x), 4) for x in tail])
            return tail
        if self.dual_active:
            tail = dual_pass2_sigmas(self.pass1_sigmas, self.dual_split_step)
            _LOG.info("HyperFlow dual sampling: pass 2 runs grid[%d:] (%d steps): %s",
                      dual_split_index(self.pass1_sigmas, self.dual_split_step), len(tail) - 1,
                      [round(float(x), 4) for x in tail])
            return tail
        if getattr(self, "anyflow2_mode", False) and not self._pass2_lora_active():
            # AnyFlow 2.0 refines on its own trained grid (same model, head and Sol-Attn as pass 1; no second load); below one grid
            # step the continuous BasisHead takes a sub-tail [sigma -> 0]
            steps = int(self.turbo_steps)
            tail = anyflow2_pass2_sigmas(self.pass1_sigmas, steps, pass2_denoise, shift_video=self.shift_video)
            _LOG.info("AnyFlow 2.0: pass 2 is %d step(s) (%s, pass2_denoise %.3f of a %d-step grid): %s", len(tail) - 1,
                      "continuous sub-tail below one grid step" if float(pass2_denoise) < 1.0 / max(1, steps) - 1e-6 else "AnyFlow's own grid",
                      float(pass2_denoise), steps, [round(float(x), 4) for x in tail])
            return tail
        if self.flash_mode and not self._pass2_lora_active():
            _LOG.warning("HyperFlow Flash without a pass-2 LoRA: pass 2 runs the tail of the Flash grid on the plain "
                         "base model, which has no few-step distillation. Pick a pass-2 LoRA (DMAD).")
        pih3 = getattr(self, "pih3_mode", False)
        if pih3 and not self._pass2_lora_active():
            _LOG.warning("pi-H3 without a pass-2 LoRA: pass 2 runs the tail of the pi-H3 grid on the plain base model, which "
                         "has no few-step distillation. Pick a pass-2 LoRA (DMAD).")
        if (self.hyperflow_mode or self.flash_mode or pih3) and not self._pass2_lora_active():
            tail = hyperflow_tail_sigmas(self.pass1_sigmas, pass2_denoise)
            _LOG.info("HyperFlow: pass 2 uses the tail of HyperFlow's own grid (%d steps): %s",
                      len(tail) - 1, [round(float(x), 4) for x in tail])
            if self.hyperflow_pruned_refit:
                _LOG.info("HyperFlow: the curve fit is bound to the full 9-point grid, so this pass-2 tail runs "
                          "backbone-only (LoRA, single-time); the node logs 'curve refit disabled for an "
                          "unmatched sampling recipe' for it")
            return tail
        if self._pass2_lora_active() and (self.pass2_steps > 0 or self.pass2_lora_mode == "replace" or self.turbo_mode):
            steps = int(self.pass2_steps or self.turbo_steps)
            tail = max(1, int(round(steps * float(pass2_denoise))))
            return self._pass2_basic_sigmas(model, tail, float(pass2_denoise))
        if self.turbo_mode:
            steps = int(self.turbo_steps)
            tail = max(1, int(round(steps * float(pass2_denoise))))
            return self._pass2_basic_sigmas(model, tail, float(pass2_denoise))

    # Make room for activations before each sampling pass.
    # With dynamic VRAM enabled, core's free_memory() does not evict one dynamic
    # model for another ("0 models unloaded"), so the 32B text encoder that just
    # encoded the prompt stays resident while the UNet needs tens of GB of
    # activations for a long HD clip -> torch.OutOfMemoryError mid-pass
    # (reproduced on clip 3 of a 3 x 15 s @ 1344x768 project on a 32 GB card).
    # Estimate the activation demand from the packed token count, ask core to
    # evict everything except the sampling model, then return cached blocks to
    # the driver so the allocator can serve one large contiguous request.
    ACTIVATION_BYTES_PER_TOKEN = 64 * 1024      # fc1 output measured ~62 KB/token
    ACTIVATION_LIVE_TENSORS = 3
    # Feed-forward chunking: one chunk per this many packed tokens, so the fc1
    # peak stays roughly constant (~1.6 GB) whatever the clip length/resolution.
    # Tested 2 chunks (52k tokens/chunk) on RTX 5090 32 GB: +1.5 GB activation peak
    # pushed comfy-aimdo dynamic VRAM into extra weight paging (+0.8s slower on step 4),
    # so 27000 (4 chunks at 720p) stays the optimal sweet spot.
    FF_TOKENS_PER_CHUNK = 27000
    FF_CHUNK_THRESHOLD = 16384

    @staticmethod
    def _packed_tokens(samples):
        video = samples
        try:
            video, _ = _streams_from_latent({"samples": samples}, "samples")
        except Exception:
            pass
        shape = tuple(int(s) for s in getattr(video, "shape", ()))
        if len(shape) == 5:
            _, _, t, h, w = shape
        elif len(shape) == 4:
            _, t, h, w = shape
        else:
            t, h, w = 1, 64, 64
        return t * ((h + 1) // 2) * ((w + 1) // 2)

    def _with_ff_chunking(self, model, tokens):
        """Return `model` with KJNodes' MiniMaxChunkFeedForward applied, sized to
        the packed token count of this pass (KJNodes >= 1.5.1). On long/HD clips
        the OOM happens inside block.mlp: the fc1 output alone is
        tokens x 2*ffn_dim (~6.4 GB at 1344x768 / 362 frames, ~13 GB at 1080p).
        Splitting the token axis divides that peak by the chunk count at
        negligible cost; the object patches live on a clone so the prepared
        model is untouched. H3_MASTER_FF_CHUNKS forces a count (1 disables)."""
        chunk_cls = nodes.NODE_CLASS_MAPPINGS.get("MiniMaxChunkFeedForward")
        if getattr(self, "pih3_probe_cfg", None):
            return model
        if chunk_cls is None or tokens <= self.FF_CHUNK_THRESHOLD:
            return model
        forced = os.environ.get("H3_MASTER_FF_CHUNKS")
        if forced:
            chunks = int(forced)
        else:
            chunks = max(2, min(64, math.ceil(tokens / self.FF_TOKENS_PER_CHUNK)))
        if chunks <= 1:
            return model
        try:
            res = chunk_cls.execute(model, chunks=chunks, seq_threshold=self.FF_CHUNK_THRESHOLD)
            chunked = _safe_get_output(res, 0, "model")
            if chunked is not None:
                _LOG.info("Master engine: feed-forward chunking -- %d tokens -> %d chunks", tokens, chunks)
                return chunked
        except Exception as exc:
            _LOG.warning("Master engine: could not enable feed-forward chunking (%s)", exc)
        return model

    # Passes at or below this many packed tokens (draft passes) may run beside
    # a background decode instead of evicting it.
    BACKGROUND_TOLERANT_TOKENS = 30000

    @staticmethod
    def _release_node_scoped_vram():
        # ComfyUI frees these when a node finishes, but this engine runs a whole job
        # inside one node, so after every eviction they kept ~4 GB that later passes
        # and clips then started without (outside ComfyUI's model manager, so
        # free_memory cannot reach it):
        #  - bypass-LoRA hooks (HyperFlow's backbone LoRA) copy their adapter weights
        #    to the GPU on inject and never move them back on eject (~2 GB);
        #  - the compiler's CUDA graphs and prefetch state of the last sampled model (~2 GB).
        import gc
        try:
            from comfy.weight_adapter.bypass import BypassForwardHook
            cpu = torch.device("cpu")
            for obj in gc.get_objects():
                if isinstance(obj, BypassForwardHook) and obj.original_forward is None:
                    obj._move_adapter_weights_to_device(cpu)
        except ImportError:
            pass
        try:
            import comfy.model_prefetch
        except ImportError:
            return
        comfy.model_prefetch.cleanup_prefetch_queues()

    def _reclaim_vram_all(self, label):
        """Evict EVERY model ComfyUI still holds (video VAE, DWD, text encoder, ...) and release the node-scoped VRAM (bypass-LoRA
        adapter weights, CUDA graphs, prefetch queues). pi-H3's own pinned token-MLP base weights are pinned HOST memory (copied
        to the GPU transiently per forward), so they cost no VRAM here. Never raises: unit tests / CPU-only hosts skip cleanly."""
        import gc
        try:
            mm = comfy.model_management
            dev = mm.get_torch_device()
            before = mm.get_free_memory(dev)
            mm.free_memory(1e30, dev, keep_loaded=[])
            self._release_node_scoped_vram()
            gc.collect()
            mm.soft_empty_cache(force=True)
            _LOG.info("audio-post: full VRAM reclaim (%s): free %.1f -> %.1f GB", label, before / 1024 ** 3,
                      mm.get_free_memory(dev) / 1024 ** 3)
        except Exception as exc:
            _LOG.warning("audio-post: full VRAM reclaim skipped (%s)", exc)

    def _reclaim_vram(self, model_patcher, samples=None, tokens=None):
        import gc
        mm = comfy.model_management
        try:
            device = mm.get_torch_device()
            if tokens is None:
                tokens = self._packed_tokens(samples)
            required = int(tokens * self.ACTIVATION_BYTES_PER_TOKEN * self.ACTIVATION_LIVE_TENSORS)
            required = max(required, 6 * 1024 ** 3)
            gc.collect()
            if self.background_busy():
                if tokens <= self.BACKGROUND_TOLERANT_TOKENS:
                    mm.soft_empty_cache(force=True)
                    _LOG.info("Master engine: background decode in flight -- small pass (%d tokens), "
                              "sampling alongside it without evicting", tokens)
                    return
                _LOG.info("Master engine: waiting for the background decode before a %d-token pass", tokens)
                self.wait_background()
            before = mm.get_free_memory(device)
            keep = vram_keep_models(mm.current_loaded_models, model_patcher)
            # Evict EVERYTHING but the sampling model, not just enough for the
            # activation estimate. free_memory() stops as soon as the request is
            # met, and when the text encoder / VAEs were left resident the UNet
            # itself ended up partly paged out: identical drafts then ran at
            # 6-18 s/step instead of 2.5 s/step because every step re-streamed
            # weights. The VAEs reload in a second or two when the decode needs
            # them, which is far cheaper than a paging pass.
            mm.free_memory(1e30, device, keep_loaded=keep)
            self._release_node_scoped_vram()
            mm.soft_empty_cache(force=True)
            after = mm.get_free_memory(device)
            _LOG.info("Master engine: VRAM reclaim before sampling -- %d tokens, need ~%.1f GB, evicted all but the "
                      "sampling model: free %.1f -> %.1f GB",
                      tokens, required / 1024 ** 3, before / 1024 ** 3, after / 1024 ** 3)
        except Exception as exc:
            _LOG.warning("Master engine: VRAM reclaim skipped (%s)", exc)

    # ------------------------------------------------------------------
    # Chunked pass 2 (temporal windows via MMH3SplitUpscale)
    # ------------------------------------------------------------------
    def _pass2_chunking_active(self, frame_count, width=None, height=None):
        if getattr(self, "pih3_refine", False):
            return False  # one DWD run over the whole clip: windows would each produce their own pixels
        if self.pass2_chunk_frames <= 0:
            return False
        if int(frame_count) <= int(self.pass2_chunk_frames):
            return False
        if self.pass2_chunk_when == "above 720p" and width and height:
            short_side = min(int(width), int(height))
            if short_side <= PASS2_CHUNK_MIN_SHORT_SIDE:
                _LOG.info("Pass 2: whole clip (pass2_chunk_when=above 720p, short side %d px <= %d)",
                          short_side, PASS2_CHUNK_MIN_SHORT_SIDE)
                return False
        if nodes.NODE_CLASS_MAPPINGS.get("MMH3SplitUpscale") is None or \
                nodes.NODE_CLASS_MAPPINGS.get("MMH3TemporalSplitParamsV10") is None:
            return False
        return int(frame_count) > int(self.pass2_chunk_frames)

    def _sample_pass2_chunked(self, model, positive, latent, sigmas, seed):
        """Refine pass 2 in overlapping temporal windows instead of one shot.

        A 15 s clip at 1344x768 is ~108k packed tokens, at 1920x1088 ~218k;
        attention cost grows with the square of that and the activations no
        longer fit beside the UNet, so the step degenerates into weight
        paging (measured 239-367 s/step at 1080p vs ~21-36 s/step for 5 s
        windows). MMH3SplitUpscale (Comfyui_Minimax_h3_latent_Upscaler) does
        the H3-grid-aware windowing: it re-anchors the conditioning per
        window, carries motion/identity anchors across windows, matches
        colour, and blends the overlaps. At denoise 0.25 the windows only
        polish an already coherent draft, so seams stay invisible.
        """
        from comfy_extras.nodes_custom_sampler import Noise_RandomNoise
        split_cls = nodes.NODE_CLASS_MAPPINGS["MMH3SplitUpscale"]
        param_cls = nodes.NODE_CLASS_MAPPINGS["MMH3TemporalSplitParamsV10"]

        # identity_anchor_frames must stay 0 here. The split node's identity
        # anchors are latent frames sampled from the *unrefined upscaled draft*
        # and injected as keyframe conditioning; H3 preserves keyframes, so the
        # refinement reproduces the latent upscaler's block pattern as visible
        # squares (worse with low-res drafts and sparse attention). Within one
        # clip every window already shares the same draft, so identity is
        # consistent without them. Motion anchors and the window-to-window
        # anchor come from refined output and are kept.
        tparam = _safe_get_output(param_cls.execute(
            chunk_frames=int(self.pass2_chunk_frames),
            temporal_overlap_frames=int(self.pass2_chunk_overlap),
            anchor_strength=0.999,
            motion_anchor_frames="22",
            identity_anchor_frames=0,
        ), 0, "temporal_split_param")

        video = latent["samples"].tensors[0]
        _, _, t_lat, h_lat, w_lat = (int(x) for x in video.shape)
        window_lat = min(t_lat, max(1, (int(self.pass2_chunk_frames) - 5) // 17 * 5 + 2))
        window_tokens = window_lat * ((h_lat + 1) // 2) * ((w_lat + 1) // 2)
        _LOG.info("Master engine: pass 2 in temporal windows of %d frames (overlap %d) -- %d latent frames "
                  "-> windows of %d (~%d tokens each)", self.pass2_chunk_frames, self.pass2_chunk_overlap,
                  t_lat, window_lat, window_tokens)

        model = self._with_ff_chunking(model, window_tokens)
        self._reclaim_vram(model, tokens=window_tokens)

        sampler_name = pass_sampler_name(getattr(self, "turbo_mode", False), self.sampler_name)
        res = split_cls.execute(
            latent=latent,
            conditioning=positive,
            model=model,
            noise=Noise_RandomNoise(seed),
            sampler=comfy.samplers.sampler_object(sampler_name),
            sigmas=sigmas,
            negative=None,
            cfg=1.0,
            temporal_split_param=tparam,
            spatial_split_param=None,
            seam_polish="off",
            color_match=True,
        )
        out = _safe_get_output(res, 0, "latent")
        if not isinstance(out, dict) or "samples" not in out:
            raise RuntimeError("MMH3SplitUpscale returned no latent")
        result = dict(latent)
        result.pop("noise_mask", None)
        result["samples"] = out["samples"].to(comfy.model_management.intermediate_device())
        return result

    @staticmethod
    def _x0_dumper(model_patcher, sigmas):
        """Per-step x0 dump, only while `<ComfyUI base>/user/master_x0_debug` exists; None otherwise."""
        try:
            import folder_paths
            if not x0_debug.debug_enabled(folder_paths.base_path):
                return None
            out_dir = x0_debug.dump_dir(folder_paths.get_output_directory(), x0_debug._current_prompt_id())
            return x0_debug.X0Dump(
                out_dir, sigmas.detach().float().cpu().tolist(),
                lambda x: model_patcher.model.process_latent_out(x.to(torch.float32)))
        except Exception:
            _LOG.exception("x0 debug dump: setup failed, rendering without it")
            return None

    def _handover_sigmas(self, pika_model, clip_index):
        """Pika's pass-1 sigmas in handover mode (see handover_pika_sigmas), and the sigma pi-H3 takes over at."""
        scheduler_cls = nodes.NODE_CLASS_MAPPINGS.get("pi-Flow Scheduler")
        if scheduler_cls is None:
            raise pih3_missing_pack_error()
        steps, tail, n = self.pih3_refine_steps, self.pih3_refine_tail, self.handover_steps
        grid = pih3_sigmas(scheduler_cls, pika_model, steps, self.pih3_version)
        handover_sigma = float(pih3_tail_sigmas(grid, tail)[0])
        raw_t = pih3_raw_ts(steps, self.pih3_version)[steps - tail]
        ms = pika_model.get_model_object("model_sampling")
        sigmas = handover_pika_sigmas(ms, handover_sigma, raw_t, n)
        self.handover_sigma = handover_sigma
        _LOG.info("Clip %d: handover: Pika %d steps sigma 1.0 -> %.4f, pi-H3 last %d steps %.4f -> 0 "
                  "(model shift %s / audio %s, Pika sigmas %s, pi-H3 grid %s)", clip_index + 1, n, handover_sigma, tail,
                  handover_sigma, getattr(ms, "shift", None), getattr(ms, "audio_shift", None),
                  [round(x, 4) for x in sigmas], [round(float(x), 4) for x in grid])
        return torch.tensor(sigmas, dtype=torch.float32)

    def _sample_handoff(self, pika_model, pika_sigmas, positive, latent, seed):
        """Pass 1 as an expert hand-off: Pika samples steps 1..k of its schedule (composition, pose, anatomy), then Flash
        finishes from the noise level Pika stopped at (materials, texture). Flash gets no new noise (_sample_euler add_noise)."""
        flash_model = self.initialize_flash_model()
        k = clamp_handoff_step(self.handoff_step, len(pika_sigmas) - 1)
        pika_seg, flash_seg, sigma = split_handoff_sigmas(pika_sigmas, k, self.flash_grid)
        _LOG.info("Pika -> Flash hand-off: Pika steps 1..%d (sigma 1.0->%.4f), Flash %d steps (%.4f->0) [%s]",
                  k, sigma, len(flash_seg) - 1, sigma, self.flash_file)
        mid = self._sample_euler(pika_model, positive, latent, torch.tensor(pika_seg, dtype=torch.float32), seed)
        return self._sample_euler(flash_model, positive, mid, torch.tensor(flash_seg, dtype=torch.float32), seed,
                                  ff_chunk=False, sampler_name="euler", add_noise=False)

    def _sample_cfg_handoff(self, cfg_model, pika_model, pika_grid, positive, negative, latent, seed):
        """Pass 1 as CFG -> Pika: the undistilled base model with real CFG samples the first k steps of a cfg_steps schedule
        (composition, pose, the negative prompt's work), then Pika finishes from that noise level on its own grid at CFG 1
        (the same split and continuation as the Pika -> Flash hand-off, with Pika in the finishing role)."""
        cfg_sigmas = self._basic_sigmas(cfg_model, self.cfg_steps, 1.0)
        k = clamp_cfg_handoff_steps(self.cfg_handoff_steps, self.cfg_steps)
        cfg_seg, pika_seg, sigma = split_handoff_sigmas(cfg_sigmas, k, pika_grid)
        _LOG.info("CFG -> Pika hand-off: CFG %g steps 1..%d of %d (sigma 1.0->%.4f), Pika %d steps (%.4f->0)",
                  self.pass1_cfg, k, self.cfg_steps, sigma, len(pika_seg) - 1, sigma)
        mid = self._sample_euler(cfg_model, positive, latent, torch.tensor(cfg_seg, dtype=torch.float32), seed,
                                 cfg=self.pass1_cfg, negative=negative)
        return self._sample_euler(pika_model, positive, mid, torch.tensor(pika_seg, dtype=torch.float32), seed,
                                  add_noise=False)

    def _sample_euler(self, model, positive, latent_image, sigmas, seed, return_denoised=False, ff_chunk=True,
                      sampler_name=None, add_noise=True, cfg=1.0, negative=None, zero_audio_noise=False,
                      capture_x0_at_step=None):
        """Standard Euler sampling using ComfyUI core sampler internals directly.

        NOTE: Do NOT place any bare 'import comfy' statements inside this function.
        comfy.* is imported at module level; a local assignment to 'comfy' would cause
        Python to treat the name as unbound-local, raising UnboundLocalError.

        We directly use comfy.samplers.CFGGuider instead of going through the
        BasicGuider node, because ComfyUI v3 node calls return NodeOutput wrappers
        that don't expose .model_patcher, making them unusable for direct sampling.
        """
        from comfy_extras.nodes_custom_sampler import Noise_RandomNoise, Noise_EmptyNoise
        try:
            import latent_preview as _lp
            _have_lp = True
        except ImportError:
            _have_lp = False

        # Noise_RandomNoise is a plain class: Noise_RandomNoise(seed)
        # add_noise=False continues a partially denoised latent (the hand-off's Flash segment): zero noise, as the
        # DisableNoise node does. The previous segment ended at this one's first sigma; the sampler's own
        # inverse_noise_scaling (end of segment 1) / noise_scaling (start of segment 2) pair round-trips the latent.
        noise_obj = Noise_RandomNoise(seed) if add_noise else Noise_EmptyNoise()
        if add_noise and zero_audio_noise:
            noise_obj = VideoOnlyRandomNoise(seed, Noise_RandomNoise)      # audio carried un-re-noised (continuous audio hand-over)

        # Size the feed-forward chunking to this pass's packed token count.
        # CFG > 1 with a negative runs the conditional and unconditional branches (a batch of 2): size for both.
        use_cfg = negative is not None and float(cfg) > 1.0 + 1e-6
        tokens = self._packed_tokens(latent_image["samples"]) * (2 if use_cfg else 1)
        if ff_chunk:
            model = self._with_ff_chunking(model, tokens)

        # Build guider directly — bypass ComfyUI v3 node wrapper (NodeOutput issue)
        # MiniMax H3 is a pure flow model: no negative conditioning needed.
        # CFGGuider.set_conds(positive, negative) — pass positive for both.
        # With set_cfg(1.0): output = neg + 1.0*(pos-neg) = pos, so negative is never used.
        guider = comfy.samplers.CFGGuider(model)
        if use_cfg:
            guider.set_conds(positive, negative)
            guider.set_cfg(float(cfg))
        else:
            guider.set_conds(positive, positive)
            guider.set_cfg(1.0)

        # Build sampler object: HyperFlow was distilled for plain Euler; turbo mode
        # uses the user's sampler (res_multistep by default).
        euler_sampler = comfy.samplers.sampler_object(sampler_name or pass_sampler_name(self.turbo_mode, self.sampler_name))

        # Fix empty latent channels if needed
        latent = dict(latent_image)
        latent["samples"] = comfy.sample.fix_empty_latent_channels(
            guider.model_patcher,
            latent["samples"],
            latent.get("downscale_ratio_spacial"),
            latent.get("downscale_ratio_temporal"),
        )

        noise_mask = latent.get("noise_mask")
        x0_output = {}

        if _have_lp:
            callback = _lp.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1, x0_output)
        else:
            callback = None
        if return_denoised:
            callback = capture_x0_callback(callback, x0_output)

        dumper = self._x0_dumper(guider.model_patcher, sigmas)
        if dumper is not None:
            callback = dumper.wrap(callback)

        x0_at_step = {}
        if capture_x0_at_step is not None:
            callback = capture_x0_at_step_callback(callback, x0_at_step, int(capture_x0_at_step))

        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

        if use_cfg:
            self._reclaim_vram(guider.model_patcher, tokens=tokens)
        else:
            self._reclaim_vram(guider.model_patcher, latent["samples"])

        samples = guider.sample(
            noise_obj.generate_noise(latent),
            latent["samples"],
            euler_sampler,
            sigmas,
            denoise_mask=noise_mask,
            callback=callback,
            disable_pbar=disable_pbar,
            seed=seed,
        )
        if dumper is not None:
            dumper.save_final(samples)
            dumper.decode_frames(self.vae)
        if return_denoised:
            # The sigmas stop above 0, so `samples` still carries noise; the last step's x0 prediction is the clean estimate.
            # Its AUDIO stream is kept (under an internal key render_clip pops) for the continuous audio hand-over.
            audio_noisy = None
            if getattr(samples, "is_nested", False):
                audio_noisy = list(samples.unbind())[1].to(comfy.model_management.intermediate_device())
            samples = clean_latent_from_x0(guider.model_patcher, x0_output["x0"])
        else:
            audio_noisy = None
        samples = samples.to(comfy.model_management.intermediate_device())

        x0_prev = None
        if capture_x0_at_step is not None:
            if "x0" in x0_at_step:
                x0_prev = clean_latent_from_x0(guider.model_patcher, x0_at_step["x0"])
                x0_prev = x0_prev.unbind()[0] if getattr(x0_prev, "is_nested", False) else x0_prev
                x0_prev = x0_prev.to(comfy.model_management.intermediate_device())
            else:
                _LOG.warning("x0 capture: the sampler never called back at step %d; no x0 latent kept", int(capture_x0_at_step))

        out = latent.copy()
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        out["samples"] = samples
        if audio_noisy is not None:
            out["_audio_noisy"] = audio_noisy
        if x0_prev is not None:
            out["_x0_prev"] = x0_prev
        return out

    def _run_steppe_upscaler(self, v_tensor, target_w, target_h, seed=0):
        """ComfyUI-Steppe generative latent upscaler (steppe_h3_video_259M_*): strictly 2x spatial on the 5D video latent
        [B, C, T, H, W]. The loaded model is cached on the engine (multi-clip chains load it once). A target that is not exactly 2x the
        pass-1 size (e.g. 608x352 -> 1280x736) is bilinear-resized per frame to (target_h // 16, target_w // 16)."""
        mappings = nodes.NODE_CLASS_MAPPINGS
        # The Advanced node windows the temporal axis: on a 15 s clip (T > 22 latent steps) that is ~7 s / 1.9 GB peak on an RTX 5090 versus
        # ~44 s / 8.4 GB for the unwindowed O(T^2) pass; the basic node is the fallback for an older pack.
        advanced_cls = mappings.get("SteppeUpscaleLatentAdvanced")
        loader_cls, upscale_cls = mappings.get("SteppeLoadUpscaler"), advanced_cls or mappings.get("SteppeUpscaleLatent")
        if loader_cls is None or upscale_cls is None:
            raise RuntimeError(f"upscaler_model {self.upscaler_model} needs the ComfyUI-Steppe node pack (v1.4.1+: SteppeLoadUpscaler, "
                               "SteppeUpscaleLatentAdvanced / SteppeUpscaleLatent) in custom_nodes; install it and restart ComfyUI, "
                               "or pick another upscaler_model.")
        cache = getattr(self, "_steppe_upscaler_cache", None)
        if cache is None:
            cache = self._steppe_upscaler_cache = {}
        key = (self.upscaler_model, "bfloat16", "full")
        if key not in cache:
            res = loader_cls().load(model_name=self.upscaler_model, dtype="bfloat16", compile=False, h3_tiling="full")
            cache[key] = _safe_get_output(res, 0, "upscaler")
        started = time.time()
        tw = 15 if int(v_tensor.shape[2]) > 22 else 0
        # The distilled 4step checkpoint needs only 2 steps: a 4/3/2/1-step A/B at noise_scale 0.0 showed 2 steps (~3.6 s vs ~7.2 s) is visually
        # indistinguishable from 4 with peak acutance (184.0 vs 183.4) and tighter edges (5.74 vs 5.79 px). steps=0 keeps the checkpoint's own
        # default (4 for the distilled model, 30 for the `base` flow model), so a non-4step file is untouched.
        steps = 2 if "4step" in os.path.basename(str(self.upscaler_model)).lower() else 0
        kwargs = dict(upscaler=cache[key], latent={"samples": v_tensor}, spatial=True, temporal=False, hff=-1.0, guidance=1.0, steps=steps,
                      seed=int(seed))
        if advanced_cls is not None:
            # noise_scale 0.0 = deterministic conditional flow. Steppe's default (-1.0 sentinel -> 1.0) adds stochastic residual noise that
            # hallucinates double eyes / under-eye streaks on H3's first causal frames and shears hard shot cuts; 0.0 removes both and is
            # sharper (acutance 172.5 -> 183.4, flat_luma 0.165 -> 0.157) at no extra runtime.
            kwargs.update(negative_hff=-1.0, shift=0.0, noise_scale=0.0, temporal_window=tw, temporal_context=2)
        else:
            tw = 0
        res = upscale_cls().upscale(**kwargs)
        raw_out = _safe_get_output(res, 0, "latent")
        upscaled = raw_out["samples"] if isinstance(raw_out, dict) and "samples" in raw_out else raw_out
        _LOG.info("Steppe 2x upscale %s -> %s tw=%d in %.2f s (%s)", tuple(int(x) for x in v_tensor.shape[-2:]),
                  tuple(int(x) for x in upscaled.shape[-2:]), tw, time.time() - started, os.path.basename(str(self.upscaler_model)))
        want = (int(target_h) // 16, int(target_w) // 16)
        if tuple(int(x) for x in upscaled.shape[-2:]) != want:
            b, c, t, h, w = (int(x) for x in upscaled.shape)
            frames = upscaled.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            _LOG.warning("Steppe is exactly 2x: its %dx%d px output does not match the %dx%d pass-2 target. Resampling the H3 video latent "
                         "(nonlinear 24-channel VAE space) ghosts faces (double eyes / eyebrows); use an exact-2x pair such as "
                         "672x384 -> 1344x768 or 640x384 -> 1280x768 (pass 1 on H3's 32-px grid).", w * 16, h * 16, int(target_w), int(target_h))
            frames = torch.nn.functional.interpolate(frames, size=want, mode="bilinear", align_corners=False)   # no bicubic ringing lobes
            _LOG.info("Steppe is 2x only: resized the upscaled latent from %dx%d to %dx%d latent cells (%dx%d px)", w, h, want[1], want[0],
                      int(target_w), int(target_h))
            upscaled = frames.reshape(b, t, c, want[0], want[1]).permute(0, 2, 1, 3, 4).contiguous().to(upscaled.dtype)
        if self.smart_offload:
            self._free_gpu()
        return upscaled

    def _run_3d_upscaler(self, video_latent_4d_or_5d, target_w, target_h, seed=0):
        """Upscale video latent using MinimaxH3LatentUpscaler3D (or ComfyUI-Steppe for a steppe_* upscaler_model)."""
        # Ensure 5D tensor [B, C, T, H, W]
        if video_latent_4d_or_5d.ndim == 4:
            v_tensor = video_latent_4d_or_5d.unsqueeze(0)
        else:
            v_tensor = video_latent_4d_or_5d
        if _is_steppe_upscaler(self.upscaler_model):
            return self._run_steppe_upscaler(v_tensor, target_w, target_h, seed=seed)

        upscaler_cls = nodes.NODE_CLASS_MAPPINGS.get("MinimaxH3LatentUpscaler3D")
        if not upscaler_cls:
            raise RuntimeError("MinimaxH3LatentUpscaler3D node is not installed in ComfyUI.")

        # Current Comfyui_Minimax_h3_latent_Upscaler builds expose execute() as
        # (latent, model_name, mode, align, enable_temporal_chunking, force_unload,
        # device, precision); the (keep_proportion, offload_after_upscale) kwargs
        # this engine was written against no longer exist and raise TypeError.
        # Resolve the mode key from the node's own enum when present and pass only
        # the kwargs the installed signature accepts, so either version works.
        mode_key = "target dimensions"
        try:
            _enum = getattr(sys.modules[upscaler_cls.__module__], "UpscaleMode", None)
            if _enum is not None:
                mode_key = getattr(_enum, "TARGET_DIMENSIONS", mode_key)
        except Exception:
            pass
        mode_config = {
            "mode": mode_key,
            "width": int(target_w),
            "height": int(target_h),
        }

        device = "cuda" if torch.cuda.is_available() else "cpu"
        candidate_kwargs = {
            "latent": {"samples": v_tensor},
            "model_name": self.upscaler_model,
            "mode": mode_config,
            "align": 32,
            "keep_proportion": False,
            "device": device,
            "precision": _upscaler_precision(self.upscaler_model),
            "offload_after_upscale": self.smart_offload,
            "enable_temporal_chunking": True,
            "force_unload": bool(self.smart_offload),
        }
        try:
            accepted = set(inspect.signature(upscaler_cls.execute).parameters)
            call_kwargs = {k: v for k, v in candidate_kwargs.items() if k in accepted}
        except (TypeError, ValueError):
            call_kwargs = candidate_kwargs
        res = upscaler_cls.execute(**call_kwargs)

        # Result is io.NodeOutput or tuple/dict containing {"samples": out}
        raw_out = _safe_get_output(res, 0, "latent")
        if isinstance(raw_out, dict) and "samples" in raw_out:
            upscaled = raw_out["samples"]
        elif hasattr(raw_out, "get") and raw_out.get("samples") is not None:
            upscaled = raw_out.get("samples")
        else:
            upscaled = raw_out

        if self.smart_offload and torch.cuda.is_available():
            torch.cuda.empty_cache()

        return upscaled

    def _preview_decoder(self):
        """The tiny H3 preview decoder (taeh3) when this ComfyUI can load it, else None (cached after the first try)."""
        if getattr(self, "_preview_vae_tried", False):
            return getattr(self, "_preview_vae", None)
        self._preview_vae_tried = True
        self._preview_vae = None
        try:
            import comfy.sd
            import comfy.utils
            import folder_paths

            for folder in ("vae_approx", "vae"):
                for name in folder_paths.get_filename_list(folder):
                    if "taeh3" in name.lower():
                        path = folder_paths.get_full_path(folder, name)
                        self._preview_vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(path))
                        _LOG.info("Chain memory: preview decoder %s/%s loaded", folder, name)
                        return self._preview_vae
        except Exception as exc:  # noqa: BLE001 -- no preview decoder means the normal VAE is used
            _LOG.info("Chain memory: no preview decoder (%s); the pass-1 draft is decoded with the video VAE", exc)
        return None

    @torch.no_grad()
    def _start_memory_pick(self, sampled_p1, trim_frames, clip_index):
        """Decode the pass-1 draft before pass 2 and start the CPU pick of the chain-memory frame on it.

        Returns an EarlyPick, or None when anything fails (the final decode then picks the frame as before).
        """
        import time as _time

        started = _time.time()
        try:
            video_p1 = _streams_from_latent(sampled_p1, "samples")[0]
            expected = sum((1, 4, 4, 4, 4)[k % 5] for k in range(int(video_p1.shape[2])))
            frames = None
            decoder = "video VAE"
            tiny = self._preview_decoder()
            if tiny is not None:
                try:
                    out = tiny.decode(video_p1)
                    if out.ndim == 5:
                        out = out.reshape(-1, out.shape[-3], out.shape[-2], out.shape[-1])
                    if int(out.shape[0]) == expected:
                        frames, decoder = out, "taeh3"
                    else:
                        _LOG.info("Chain memory: preview decoder gave %d frames, expected %d; using the video VAE", int(out.shape[0]), expected)
                except Exception as exc:  # noqa: BLE001
                    _LOG.info("Chain memory: preview decode failed (%s); using the video VAE", exc)
            if frames is None:
                out = self.vae.decode(video_p1)
                if out.ndim == 5:
                    out = out.reshape(-1, out.shape[-3], out.shape[-2], out.shape[-1])
                frames = out
            frames = frames[int(trim_frames):].to(device="cpu", dtype=torch.float32)
            return chain_memory.EarlyPick(decoder, round(_time.time() - started, 2)).start(frames)
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("Chain memory: clip %d early pick not started (%s); the final decode will pick the frame", clip_index + 1, exc)
            return None

    def preencode_clip(
        self,
        clip_index: int,
        prompt: str,
        duration_sec: float,
        pass1_res: tuple[int, int],
        pass2_res: tuple[int, int],
        ref_images: dict = None,
        ref_videos: dict = None,
        ref_video_audios: dict = None,
        ref_audios: dict = None,
        pass2_enabled: bool = True,
        p1_text_size: tuple = None,
    ):
        """Pre-encode a clip's text + fixed reference conditioning while Qwen 32B is loaded,
        so multi-clip full_batch chains with fixed per-clip refs pay only ONE 25.9 GB Qwen load."""
        frame_count = duration_to_h3_frames(duration_sec)
        w1, h1 = pass1_res
        w2, h2 = pass2_res
        ref_images = dict(ref_images or {})
        out_p1 = out_p2 = None
        if getattr(self, "single_text_encode", False) and not self.upscale_only:
            enc_w, enc_h = (w2, h2) if pass2_enabled or not p1_text_size else p1_text_size
            out_p2 = self._ref2va(
                clip=self.clip,
                vae=self.vae,
                audio_vae=self.audio_vae,
                prompt=prompt,
                width=enc_w,
                height=enc_h,
                length=frame_count,
                ref_images=ref_images,
                ref_videos=ref_videos or None,
                ref_video_audios=ref_video_audios or None,
                ref_audios=ref_audios or None,
            )
            out_p1 = self._pass1_from_pass2(out_p2, ref_images, w1, h1, frame_count, clip_index)
        if out_p1 is None:
            out_p1 = self._ref2va(
                clip=self.clip,
                vae=self.vae,
                audio_vae=self.audio_vae,
                prompt=prompt,
                width=w1,
                height=h1,
                length=frame_count,
                ref_images=ref_images,
                ref_videos=ref_videos or None,
                ref_video_audios=ref_video_audios or None,
                ref_audios=ref_audios or None,
            )
        neg_p1 = None
        if self.cfg_active:
            out_neg = self._ref2va(
                clip=self.clip,
                vae=self.vae,
                audio_vae=self.audio_vae,
                prompt=self.negative_prompt,
                width=w1,
                height=h1,
                length=frame_count,
                ref_images=ref_images,
                ref_videos=ref_videos or None,
                ref_video_audios=ref_video_audios or None,
                ref_audios=ref_audios or None,
            )
            neg_p1 = _safe_get_output(out_neg, 0, "positive")
            del out_neg
        if pass2_enabled and out_p2 is None and not self.upscale_only:
            out_p2 = self._ref2va(
                clip=self.clip,
                vae=self.vae,
                audio_vae=self.audio_vae,
                prompt=prompt,
                width=w2,
                height=h2,
                length=frame_count,
                ref_images=ref_images,
                ref_videos=ref_videos or None,
                ref_video_audios=ref_video_audios or None,
                ref_audios=ref_audios or None,
            )
        result = {
            "out_p1": _move_nested_to_cpu(out_p1),
            "out_p2": _move_nested_to_cpu(out_p2),
            "neg_p1": _move_nested_to_cpu(neg_p1),
        }
        if self._audio_first_active():
            pos_af, neg_af, latent_af = self._encode_audio_first(prompt, frame_count, ref_video_audios, ref_audios)
            result.update(pos_af=_move_nested_to_cpu(pos_af), neg_af=_move_nested_to_cpu(neg_af),
                          latent_af=_move_nested_to_cpu(latent_af))
        if self._audio_post_active():
            pos_ap, neg_ap = self._encode_audio_post(prompt, frame_count, ref_images, ref_videos, ref_video_audios, ref_audios,
                                                     base_pos=_safe_get_output(out_p1, 0, "positive"))
            result.update(pos_ap=_move_nested_to_cpu(pos_ap), neg_ap=_move_nested_to_cpu(neg_ap))
        return result

    def render_clip(
        self,
        clip_index: int,
        prompt: str,
        duration_sec: float,
        seed: int,
        pass1_res: tuple[int, int],
        pass2_res: tuple[int, int],
        pass2_denoise: float = 0.25,
        ref_images: dict = None,
        previous_latent: dict = None,
        previous_draft: dict = None,
        context_length: str = "22",
        audio_context_length: int = 0,
        last_frame_guide: torch.Tensor = None,
        progress_cb=None,
        ref_videos: dict = None,
        ref_video_audios: dict = None,
        ref_audios: dict = None,
        pass2_enabled: bool = True,
        cached_pass1: dict = None,
        cached_trim: int = 0,
        p1_text_size: tuple = None,
        memory_frame: torch.Tensor = None,
        preencoded: dict = None,
    ):
        """Execute the complete 2-Stage 2-Pass Pipeline for a single clip.

        ``ref_videos`` (``ref_video_N`` -> 24 fps IMAGE batch), ``ref_video_audios``
        (``ref_video_audio_N`` -> AUDIO, the soundtrack of the same-numbered video)
        and ``ref_audios`` (``ref_audio_N`` -> AUDIO) go straight to the core
        reference node, which labels them <Video k> / <Audio j> after the pictures.

        ``p1_text_size`` is the encode size for the single text/reference pass when pass 2 is off.
        ``pass2_enabled=False`` stops after pass 1: the pass-1 latent is returned as the clip
        (``pass2_res`` must equal ``pass1_res``). ``cached_pass1`` is a LATENT-like object holding
        an earlier pass-1 result for this exact clip; pass-1 conditioning and sampling are skipped
        and it is used as if just sampled (``cached_trim`` is its motion-context trim, needed only
        when pass 2 is off).
        """
        model, sigmas_p1 = self.initialize_model()

        frame_count = duration_to_h3_frames(duration_sec)
        w1, h1 = pass1_res
        w2, h2 = pass2_res
        ref_images = dict(ref_images or {})
        # UltraFrame two-pass early stop (3+1 / 2+1): pass 1 runs only the first k = steps - tail steps and hands its x0 estimate to
        # the 3D latent upscaler; pass 2 finishes the last `tail` steps at full size on the SAME hot model.
        uf_two_pass = self._uf_two_pass_active(pass2_enabled)
        self._uf_overlap = int(context_length)
        if (getattr(self, "chain_overlap_stab", None) or {}).get("lut_hf") and clip_index > 0 and previous_latent is not None:
            try:
                from . import motion_context_disk as _mcd
                _tail = _mcd._dwd_tail(_streams_from_latent(previous_latent, "previous_latent")[0])
                if _tail is not None:
                    self._uf_prev_tail = _tail.detach().float().cpu().clone()
            except Exception as exc:
                _LOG.debug("Clip %d: overlap stabilizer: no registered tail of the previous clip (%s)", clip_index + 1, exc)

        # Chain memory: the previous clip's last frame that shows the people, one free picture slot, labelled in the prompt.
        # Every later encode below uses this prompt (the CFG negative keeps its own text).
        continuity_keys = set()      # ref_images slots injected by continuity (memory picture, last-frame guide): never codec-pruned
        # DWD-sharpened frames fed back as reference pictures amplify high-frequency carving clip after clip (chain_memory + identity continuity):
        # under the chain overlap stabilizer (any pi-H3 DWD version: 1.0 / 1.5 / UltraFrame) the continuity COPIES (never the caller's
        # tensors or user pictures) are softened a little.
        if ((self.pih3_mode or self.pih3_refine) and getattr(self, "chain_overlap_stab", None) is not None
                and self.chain_overlap_stab.get("lut_hf", True)):
            if memory_frame is not None:
                memory_frame = uf_overlap.soften_feedback_ref(memory_frame, radius=0.6, alpha=0.25, chroma_radius=2.0, chroma_alpha=0.35)
            if last_frame_guide is not None:
                last_frame_guide = uf_overlap.soften_feedback_ref(last_frame_guide, radius=0.6, alpha=0.25, chroma_radius=2.0, chroma_alpha=0.35)
        if memory_frame is not None:
            if len(ref_images) >= 9:
                _LOG.warning("Clip %d: chain memory skipped, all nine picture slots are in use", clip_index + 1)
            else:
                for index in range(9):
                    key = f"ref_image_{index}"
                    if key not in ref_images:
                        ref_images[key] = memory_frame
                        continuity_keys.add(key)
                        break
                picture_number = list(ref_images).index(key) + 1
                subject_number = chain_memory.next_subject_number(prompt)
                prompt = chain_memory.append_memory_text(prompt, picture_number)
                _LOG.info("Clip %d: chain memory is <Picture %d>, <Subject %d>", clip_index + 1, picture_number, subject_number)

        # Explicit pictures keep their numbered slots; continuity uses a free slot.
        if last_frame_guide is not None:
            for index in range(9):
                key = f"ref_image_{index}"
                if key not in ref_images:
                    ref_images[key] = last_frame_guide
                    continuity_keys.add(key)
                    break
        continuity_skip = frozenset(n for n, k in enumerate(k for k, v in ref_images.items() if v is not None) if k in continuity_keys)
        _LOG.debug("Clip %d: %d reference picture(s)%s", clip_index + 1, len(ref_images),
                   " (the last is the previous clip's last frame)" if last_frame_guide is not None else "")

        # =====================================================================
        # STAGE 1: PASS 1 (Low-Res Ref2VA Generation)
        # =====================================================================
        cached = cached_pass1 is not None
        if progress_cb:
            progress_cb("pass1", f"Clip {clip_index + 1} - Pass 1 " + (f"loaded from cache ({w1}x{h1})" if cached else f"(Draft {w1}x{h1})") + "...", 0.1)

        if cached:
            _LOG.info(f"Clip {clip_index + 1}: Pass 1 ({w1}x{h1}, {frame_count} frames, seed={seed}) loaded from the pass-1 disk cache; pass-1 sampling skipped")
        else:
            _LOG.info(
                f"Clip {clip_index + 1}: Pass 1 Ref2VA at {w1}x{h1}, {frame_count} frames, seed={seed}"
            )

        # Generate Pass 1 conditioning + empty latent
        out_p1 = out_p2 = None
        pos_p1 = latent_p1 = None
        neg_p1 = None
        pos_af = neg_af = latent_af = None
        pos_ap = neg_ap = None
        self._last_dwd_frames = None
        trim_p1 = 0
        used_preencoded = False
        if cached:
            pass
        elif preencoded is not None and memory_frame is None and last_frame_guide is None:
            out_p1 = preencoded.get("out_p1")
            out_p2 = preencoded.get("out_p2")
            neg_p1 = preencoded.get("neg_p1")
            pos_af, neg_af, latent_af = preencoded.get("pos_af"), preencoded.get("neg_af"), preencoded.get("latent_af")
            pos_ap, neg_ap = preencoded.get("pos_ap"), preencoded.get("neg_ap")
            used_preencoded = out_p1 is not None
            if used_preencoded:
                _LOG.info("Clip %d: reusing pre-encoded text/reference conditioning (skipping text encoder reload)", clip_index + 1)
        elif getattr(self, "single_text_encode", False) and not self.upscale_only:
            # (upscale only: no pass-2 encode at all, the pass-1 encode below is the only one)
            # The text encoder sees the reference pictures at the encode size, so with pass 2 off the
            # single encode runs at ``p1_text_size`` (the size a standard final would use) to give the
            # same pass-1 conditioning as a full render that is finalised at that size.
            enc_w, enc_h = (w2, h2) if pass2_enabled or not p1_text_size else p1_text_size
            out_p2 = self._ref2va(
                clip=self.clip,
                vae=self.vae,
                audio_vae=self.audio_vae,
                prompt=prompt,
                width=enc_w,
                height=enc_h,
                length=frame_count,
                ref_images=ref_images,
                skip_image_indices=continuity_skip,
                ref_videos=ref_videos or None,
                ref_video_audios=ref_video_audios or None,
                ref_audios=ref_audios or None,
            )
            out_p1 = self._pass1_from_pass2(out_p2, ref_images, w1, h1, frame_count, clip_index)
        if out_p1 is None and not cached:
            out_p1 = self._ref2va(
                clip=self.clip,
                vae=self.vae,
                audio_vae=self.audio_vae,
                prompt=prompt,
                width=w1,
                height=h1,
                length=frame_count,
                ref_images=ref_images,
                skip_image_indices=continuity_skip,
                ref_videos=ref_videos or None,
                ref_video_audios=ref_video_audios or None,
                ref_audios=ref_audios or None,
            )
        if not cached:
            pos_p1 = self._bridge(_safe_get_output(out_p1, 0, "positive"), "pass 1")
            latent_p1 = _safe_get_output(out_p1, 1, "latent")

        # Negative branch of the undistilled modes. It is the same encode as the positive (same reference pictures / videos /
        # audio, same size) with the negative text as the prompt, so both branches have the same packed layout (H3's reference
        # latents ride in the sequence, and a batched CFG forward needs equal lengths) and CFG amplifies only the text
        # difference, not the references. Not bridged: the semantic bridge is tuned to a real prompt.
        if not cached and self.cfg_active and neg_p1 is None:
            out_neg = self._ref2va(
                clip=self.clip,
                vae=self.vae,
                audio_vae=self.audio_vae,
                prompt=self.negative_prompt,
                width=w1,
                height=h1,
                length=frame_count,
                ref_images=ref_images,
                skip_image_indices=continuity_skip,
                ref_videos=ref_videos or None,
                ref_video_audios=ref_video_audios or None,
                ref_audios=ref_audios or None,
            )
            neg_p1 = _safe_get_output(out_neg, 0, "positive")
            del out_neg
            _LOG.info("Clip %d: CFG %g with %s negative prompt (same references, %dx%d)", clip_index + 1, self.pass1_cfg,
                      "a" if self.negative_prompt.strip() else "an empty", w1, h1)

        # Audio-first conditioning, encoded now while the text encoder is resident (preencoded clips already carry it).
        if not cached and self._audio_first_active() and latent_af is None:
            pos_af, neg_af, latent_af = self._encode_audio_first(prompt, frame_count, ref_video_audios, ref_audios)
            _LOG.info("Clip %d: audio-first conditioning encoded at %dx%d (cfg %g)", clip_index + 1,
                      self.pih3_audio_first["width"], self.pih3_audio_first["height"], self.pih3_audio_first["cfg"])
        if not cached and self._audio_first_active() and pass2_enabled and not getattr(self, "pass2_audio_from_p1", False):
            _LOG.warning("Clip %d: audio-first with a pass 2 keeps its audio bit-exact only through pass 1; the refine pass resamples "
                         "audio unless pass2_audio = pass 1", clip_index + 1)

        # Audio-post conditioning (also while the text encoder is resident; out_p1 is still alive here).
        if not cached and self._audio_post_active() and pos_ap is None:
            pos_ap, neg_ap = self._encode_audio_post(prompt, frame_count, ref_images, ref_videos, ref_video_audios, ref_audios,
                                                     base_pos=_safe_get_output(out_p1, 0, "positive"))
            _LOG.info("Clip %d: audio-post conditioning ready (%dx%d, cfg %g)", clip_index + 1,
                      self.pih3_audio_post["width"], self.pih3_audio_post["height"], self.pih3_audio_post["cfg"])

        # If extending (clip_index > 0) and previous latent available: attach motion context
        self.last_trim_frames = 0
        self.last_draft = None
        self.memory_pick = None
        if not cached and clip_index > 0 and previous_draft is not None:
            if (uf_two_pass or (self.pih3_mode and pass2_enabled and self.pih3_refine)) and not self.pih3_raw_context and previous_latent is not None:
                # previous_draft is pass 1's raw DWD sampler latent (UltraFrame: a half-denoised x0 estimate): the previous clip's finished,
                # stabilized DWD pixels (registered under previous_latent at the pass-2 size) are the clean context, resized to this pass's
                # size, the same context pass 2 gets. Applies to every two-pass pi-H3 with a DWD refine (1.0 / 1.5 4+1 too), also with
                # chain-memory truncated tails (previous_latent / previous_draft arrive truncated together, the DWD tail registered).
                previous_draft = self._pih3_clean_context_for_size(previous_latent, (h1, w1), clip_index, int(context_length),
                                                                   template=previous_draft)
            elif self.pih3_mode and not pass2_enabled and not self.pih3_raw_context:
                x0_ctx = self._pih3_x0_context_latent(previous_draft, clip_index, int(context_length)) \
                    if getattr(self, "pih3_x0_context", False) else None
                previous_draft = x0_ctx if x0_ctx is not None else \
                    self._pih3_clean_context(previous_draft, clip_index, context_frames=int(context_length))
            elif self.handover_steps > 0 and not self.pih3_raw_context and previous_latent is not None:
                # The stored draft is a noisy half-denoised latent: the previous clip's finished latent (its DWD pixels
                # re-encoded) is the only clean context there is, at the same size.
                previous_draft = self._pih3_clean_context(previous_latent, clip_index, context_frames=int(context_length))
            _LOG.info(f"Clip {clip_index + 1}: Applying Pass 1 motion context ({context_length}f video)")
            pos_p1, trim_p1, _, _, _ = self.motion_ram.apply(
                pos_p1,
                latent_p1,
                previous_draft,
                str(context_length),
                int(audio_context_length),
            )
            if neg_p1 is not None:
                # Same continuation guides on the negative so the two branches keep the same layout.
                neg_p1 = self.motion_ram.apply(
                    neg_p1,
                    latent_p1,
                    previous_draft,
                    str(context_length),
                    int(audio_context_length),
                )[0]

        # Pass 2 conditioning is encoded NOW, while the text encoder is still
        # resident, instead of between the passes. It only depends on the
        # prompt, the reference images (sized to the target resolution) and the
        # previous clip's final latent, all of which are known here -- so the
        # UNet can stay resident straight through pass 1 -> upscale -> pass 2
        # and the text-encoder/UNet round trip per clip is halved.
        if pass2_enabled and out_p2 is None and not self.upscale_only:
            out_p2 = self._ref2va(
                clip=self.clip,
                vae=self.vae,
                audio_vae=self.audio_vae,
                prompt=prompt,
                width=w2,
                height=h2,
                length=frame_count,
                ref_images=ref_images,
                skip_image_indices=continuity_skip,
                ref_videos=ref_videos or None,
                ref_video_audios=ref_video_audios or None,
                ref_audios=ref_audios or None,
            )
        if pass2_enabled and not self.upscale_only:
            pos_p2 = self._bridge(_safe_get_output(out_p2, 0, "positive"), "pass 2")
            latent_p2 = _safe_get_output(out_p2, 1, "latent")
            if clip_index > 0 and previous_latent is not None:
                context_p2 = previous_latent
                if self.pih3_refine and not self.pih3_raw_context:
                    context_p2 = self._pih3_clean_context(previous_latent, clip_index, context_frames=int(context_length))
                pos_p2, trim_p2, _, _, _ = self.motion_ram.apply(
                    pos_p2,
                    latent_p2,
                    context_p2,
                    str(context_length),
                    int(audio_context_length),
                )
                self.last_trim_frames = int(trim_p2)
        elif cached:
            self.last_trim_frames = int(cached_trim)
        else:
            self.last_trim_frames = int(trim_p1)
        del out_p1, out_p2

        if cached:
            sampled_p1 = {"samples": cached_pass1["samples"]}
        else:
            if self.flash_mode:
                model = self.initialize_flash_model()
                sigmas_p1 = self.pass1_sigmas
            elif self.pih3_mode and not (self._audio_first_active() and latent_af is not None):
                # With audio-first the pi-H3 model loads once, AFTER the audio pass (model / sigmas_p1 from initialize_model()
                # above stay defined until then).
                model = self.initialize_pih3_model(keep_head=not pass2_enabled)
                sigmas_p1 = self.pass1_sigmas
            # Sample Pass 1 with the pass-1 sigmas
            early_stop = self.dual_active and self.pass1_early_stop and pass2_enabled
            if (not early_stop and self.pass1_steps > 0 and not self.dual_active and pass2_enabled
                    and self.pass1_steps < len(sigmas_p1) - 1):
                k = self.pass1_steps
                early_stop = True
                if self.pih3_mode:
                    _LOG.info("Clip %d: pi-H3 %d+%d early-stop: pass 1 runs grid[:%d] (%d steps) %s, x0 estimate -> upscale -> pass 2 finishes",
                              clip_index + 1, k, len(sigmas_p1) - 1 - k, k + 1, k, [round(float(x), 4) for x in sigmas_p1[:k + 1]])
                else:
                    _LOG.info("Clip %d: Pass 1 early stop: %d of %d %s steps (sigma %.4f), x0 estimate -> upscale -> normal refine",
                              clip_index + 1, k, len(sigmas_p1) - 1, "AnyFlow 2.0" if self.anyflow2_mode else "HyperFlow",
                              float(sigmas_p1[k]))
                sigmas_p1 = pass1_steps_sigmas(sigmas_p1, k)
            elif early_stop:
                sigmas_p1 = dual_pass1_sigmas(sigmas_p1, self.dual_split_step)
                _LOG.info("Clip %d: dual sampling early stop, pass 1 runs grid[:%d] (%d steps): %s",
                          clip_index + 1, len(sigmas_p1), len(sigmas_p1) - 1,
                          [round(float(x), 4) for x in sigmas_p1])
            if self.handover_steps > 0 and pass2_enabled:
                sigmas_p1 = self._handover_sigmas(model, clip_index)
            a_clean = None
            if self._audio_first_active() and latent_af is not None:
                af = self.pih3_audio_first
                if progress_cb:
                    progress_cb("audio_first", f"Clip {clip_index + 1} - Audio-first CFG{af['cfg']:g} ({af['width']}x{af['height']}, {af['steps']} steps)...", 0.15)
                a_clean = self._sample_pih3_audio_first(pos_af, neg_af, latent_af, seed, clip_index, previous_draft=previous_draft,
                                                        audio_context_length=audio_context_length, context_length=int(context_length))
                latent_p1 = freeze_audio_in_av_latent(latent_p1, a_clean)
                self._unload_pass1_model(self.pih3_af_model, "audio-first")
                self._free_gpu()
                if getattr(self, "audio_refine_steps", 0) > 0:
                    _LOG.warning("Clip %d: audio-first and audio_refine_steps are both on; the refine re-samples the audio again", clip_index + 1)
                model = self.initialize_pih3_model(keep_head=not pass2_enabled)
                sigmas_p1 = self.pass1_sigmas
            if early_stop and self.pih3_mode and not uf_two_pass and self.pass1_steps > 0 and pass2_enabled:
                # the audio-first block above re-reads the full pi-H3 grid: keep the pass-1 early-stop cut (idempotent otherwise)
                sigmas_p1 = pass1_steps_sigmas(sigmas_p1, self.pass1_steps)
            if uf_two_pass:
                k_uf = self.pih3_steps - self.pih3_refine_tail
                sigmas_p1 = sigmas_p1[:k_uf + 1]
                early_stop = True
                _LOG.info("Clip %d: UltraFrame %d+%d: pass 1 runs grid[:%d] (%d steps) %s, x0 estimate -> upscale -> pass 2 finishes",
                          clip_index + 1, k_uf, self.pih3_refine_tail, len(sigmas_p1), k_uf, [round(float(x), 4) for x in sigmas_p1])
            x0_capture_step = None
            if self.pih3_mode and not pass2_enabled and getattr(self, "pih3_x0_context", False) and not early_stop:
                if len(sigmas_p1) - 1 < 2 or self.handoff_mode or self.cfg_handoff_mode or self._diversity_active():
                    _LOG.warning("Clip %d: pi-H3 x0 context needs a plain sampler with at least 2 steps; the pixel context is used", clip_index + 1)
                else:
                    x0_capture_step = len(sigmas_p1) - 3
            with self._time_gate_scope(model, clip_index, trim_p1), self._pih3_probe_scope(model):
                if self.handoff_mode:
                    sampled_p1 = self._sample_handoff(model, sigmas_p1, pos_p1, latent_p1, seed)
                elif self.cfg_handoff_mode:
                    sampled_p1 = self._sample_cfg_handoff(self.initialize_cfg_model(), model, sigmas_p1, pos_p1, neg_p1,
                                                          latent_p1, seed)
                elif self._diversity_active() and not early_stop:
                    sampled_p1 = self._sample_diversity(model, sigmas_p1, pos_p1, latent_p1, seed)
                else:
                    sampled_p1 = self._sample_euler(
                        model=model,
                        positive=pos_p1,
                        latent_image=latent_p1,
                        sigmas=sigmas_p1,
                        seed=seed,
                        return_denoised=early_stop,
                        ff_chunk=not self.flash_mode,
                        cfg=self.pass1_cfg if self.cfg_mode else 1.0,
                        negative=neg_p1,
                        capture_x0_at_step=x0_capture_step,
                    )
            if a_clean is not None:
                # Only the audio is swapped, bit-exact. The video tensor is carried verbatim, so the DWD pixels (keyed by its
                # fingerprint, collected later) stay valid.
                video_after = _streams_from_latent(sampled_p1, "samples")[0]
                sampled_p1 = dict(sampled_p1)
                sampled_p1.pop("noise_mask", None)
                sampled_p1["samples"] = comfy.nested_tensor.NestedTensor((video_after, a_clean.to(video_after.device)))
            if (self.flash_mode or self.handoff_mode) and pass2_enabled:
                self._unload_flash()
            elif self.pih3_mode and pass2_enabled:
                if self.pih3_refine:
                    self._discard_dwd_stash()
                if not uf_two_pass and not self.upscale_only and not self._pih3_pass1_is_the_refine_model():
                    # UltraFrame two-pass / any pi-H3 refine on the same adapter as pass 1: pass 1 and pass 2 share one cached
                    # (base, adapter, keep_dwd, adapter-key) model, which stays hot
                    self._unload_pih3()

        # The early-stop sampler's noisy audio state (continuous audio hand-over): never part of a draft, cache or chain context.
        audio_noisy = sampled_p1.pop("_audio_noisy", None) if isinstance(sampled_p1, dict) else None
        x0_prev = sampled_p1.pop("_x0_prev", None) if isinstance(sampled_p1, dict) else None
        _x0_dump_dir = os.environ.get("PIH3_DUMP_X0_DIR") if x0_prev is not None else None
        if _x0_dump_dir:
            # Opt-in diagnostic: the step-(N-1) x0 latent, for offline drift analysis. Never allowed to break a render.
            try:
                os.makedirs(_x0_dump_dir, exist_ok=True)
                _x0_dump_path = os.path.join(_x0_dump_dir, f"clip_{clip_index + 1:02d}_x0.pt")
                torch.save(x0_prev.detach().cpu().to(torch.float16), _x0_dump_path)
                _LOG.info("Clip %d: dumped x0_prev %s to %s", clip_index + 1, tuple(x0_prev.shape), _x0_dump_path)
            except Exception as exc:
                _LOG.warning("Clip %d: PIH3_DUMP_X0_DIR dump failed (%s); render continues", clip_index + 1, exc)
        p1_end_sigma = float(sigmas_p1[-1]) if (audio_noisy is not None and early_stop) else None

        if not pass2_enabled:
            if self.pih3_mode and not cached:
                # The DWD head fired on pass 1's last step: its pixels are the clip (no half-finished VAE decode, #21).
                self._collect_dwd_pixels(sampled_p1, clip_index)
                if x0_prev is not None:
                    from .motion_context_disk import register_x0_context
                    register_x0_context(_streams_from_latent(sampled_p1, "samples")[0], x0_prev)
            if self._audio_post_active() and not cached:
                sampled_p1 = self._apply_audio_post(sampled_p1, pos_ap, neg_ap, seed, clip_index, previous_draft, audio_context_length,
                                                    context_length, progress_cb)
            if getattr(self, "audio_refine_steps", 0) > 0 and not cached:
                # Single pass: re-sample ONLY the audio on the undistilled base model (the UNET input), video frozen
                # bit-identical, so a distilled pass-1 engine's invented speech can be replaced (founder 2026-12-01). The DWD
                # frames registered above stay valid: they are keyed by the video latent, which this does not change.
                if progress_cb:
                    progress_cb("audio_refine", f"Clip {clip_index + 1} - Audio-only refine ({self.audio_refine_steps} steps)...", 0.85)
                sampled_p1 = self._refine_audio(sampled_p1, pos_p1, seed, clip_index)
            self.last_draft = None if cached else sampled_p1
            return sampled_p1, None

        if getattr(self, "chain_memory_pick", False) and self.handover_steps > 0:
            _LOG.warning("Clip %d: chain memory picture skipped in handover mode (the pass-1 latent is still noisy)", clip_index + 1)
        elif getattr(self, "chain_memory_pick", False):
            self.memory_pick = self._start_memory_pick(sampled_p1, self.last_trim_frames, clip_index)

        # =====================================================================
        # LATENT 3D UPSCALE & ALIGNMENT
        # =====================================================================
        if progress_cb:
            progress_cb("upscale", f"Clip {clip_index + 1} - 3D Latent Upscaling to {w2}x{h2}...", 0.5)

        _LOG.info(f"Clip {clip_index + 1}: Separating AV latent and upscaling video to {w2}x{h2}...")

        self.last_draft = None if cached else sampled_p1
        # Separate AV latent
        video_p1, audio_p1 = _streams_from_latent(sampled_p1, "samples")

        # 3D Latent Upscaling on video stream. When pass 1 already rendered at the pass-2 size (e.g. Pika 720p pass 1 +
        # pi-H3 refine 720p: structure from pass 1, detail from the refine), the latent is used as is - no upscaler.
        if self.handover_steps > 0 and tuple(int(x) for x in video_p1.shape[-2:]) != (h2 // 16, w2 // 16):
            raise ValueError(f"handover needs pass 1 at the pass-2 size ({w2}x{h2}); the 3D upscaler cannot run on a noisy latent")
        if tuple(int(x) for x in video_p1.shape[-2:]) == (h2 // 16, w2 // 16):
            _LOG.info(f"Clip {clip_index + 1}: pass 1 is already {w2}x{h2}; skipping the 3D latent upscaler (same-size refine)")
            video_upscaled = video_p1
        else:
            video_upscaled = self._run_3d_upscaler(video_p1, w2, h2, seed=seed)

        actual_hw = tuple(int(x) for x in video_upscaled.shape[-2:])
        if actual_hw != (h2 // 16, w2 // 16):
            raise ValueError(
                f"Upscaler returned {actual_hw[1] * 16}x{actual_hw[0] * 16}; "
                f"expected {w2}x{h2}. Use dimensions aligned to 32."
            )

        # Rejoin with audio stream
        rejoined_latent = {
            "samples": comfy.nested_tensor.NestedTensor((video_upscaled, audio_p1))
        }

        if self.upscale_only:
            # Pass 1 ran to sigma 0, the (Steppe / 3D) upscaler made it the pass-2 size: that IS the clip, decoded by the video VAE.
            _LOG.info("Clip %d: upscale only (no Pass 2) \u2014 skipping Pass-2 sampling", clip_index + 1)
            final_sampled = rejoined_latent
            if self._audio_post_active() and pos_ap is not None:
                final_sampled = self._apply_audio_post(final_sampled, pos_ap, neg_ap, seed, clip_index, previous_draft, audio_context_length,
                                                       context_length, progress_cb)
            if getattr(self, "audio_refine_steps", 0) > 0:
                if progress_cb:
                    progress_cb("audio_refine", f"Clip {clip_index + 1} - Audio-only refine ({self.audio_refine_steps} steps)...", 0.85)
                final_sampled = self._refine_audio(final_sampled, pos_p1, seed, clip_index)
            return final_sampled, None

        # =====================================================================
        # STAGE 2: PASS 2 (High-Res Refinement via the quality tail)
        # =====================================================================
        if progress_cb:
            progress_cb("pass2", f"Clip {clip_index + 1} - Pass 2 (Refine {w2}x{h2} with quality tail)...", 0.7)

        _LOG.info(
            f"Clip {clip_index + 1}: Pass 2 refining at {w2}x{h2} (conditioning pre-encoded), quality tail denoise={pass2_denoise}"
        )

        # Pass-2 model (a different LoRA for the refine tail when configured)
        model_p2 = self.initialize_pass2_model()

        # Quality-tail sigmas (HyperFlow tail, or the turbo schedule's tail)
        sigmas_p2 = self._pass2_sigmas(model_p2, pass2_denoise)

        # Sample Pass 2 (High-Res Refine): whole clip, or overlapping temporal
        # windows when the clip is longer than pass2_chunk_frames.
        pass2_started = time.time()
        handover = self.handover_steps > 0
        audio_handover = bool(
            audio_noisy is not None and p1_end_sigma is not None and self.pih3_mode and self.pih3_refine and not handover
            and not getattr(self, "pass2_audio_from_p1", False) and not self._audio_first_active()
            and (uf_two_pass or self._pih3_pass1_is_the_refine_model())
            and abs(p1_end_sigma - float(sigmas_p2[0])) < 1e-4)
        if audio_handover:
            # pass 1 and pass 2 share the audio shift and the sigma, so the noisy audio state IS pass 2's starting audio
            rejoined_latent = {"samples": comfy.nested_tensor.NestedTensor((video_upscaled, audio_noisy.to(video_upscaled.device,
                                                                                                          video_upscaled.dtype)))}
            _LOG.info("Clip %d: pass-2 continuous audio handover (video re-noised at sigma %.4f, audio carried un-re-noised from pass 1)",
                      clip_index + 1, float(sigmas_p2[0]))
        if handover:
            if abs(float(sigmas_p2[0]) - float(self.handover_sigma)) > 1e-5:
                _LOG.warning("Clip %d: handover: pass-1 stopped at sigma %.6f but the refine grid starts at %.6f",
                             clip_index + 1, float(self.handover_sigma), float(sigmas_p2[0]))
            if self._pass2_chunking_active(frame_count, w2, h2):
                raise ValueError("handover cannot run with windowed pass 2 (the noisy latent is handed over whole)")
        if self._pass2_chunking_active(frame_count, w2, h2):
            final_sampled = self._sample_pass2_chunked(
                model=model_p2,
                positive=pos_p2,
                latent=rejoined_latent,
                sigmas=sigmas_p2,
                seed=seed,
            )
        else:
            final_sampled = self._sample_euler(
                model=model_p2,
                positive=pos_p2,
                latent_image=rejoined_latent,
                sigmas=sigmas_p2,
                seed=seed + 1000 if (uf_two_pass or (self.anyflow2_mode and self.pass1_steps > 0) or (self.pih3_mode and self.pih3_refine)) else seed,   # UltraFrame / AnyFlow 2+2 / pi-H3 refine stage 2 re-noises with its own seed
                add_noise=not handover,
                zero_audio_noise=audio_handover,
            )
        _LOG.info("Clip %d: pass 2 sampling %.1f s", clip_index + 1, time.time() - pass2_started)
        if self.pih3_refine:
            self._collect_dwd_pixels(final_sampled, clip_index)

        if getattr(self, "pass2_audio_from_p1", False):
            video_p2, _ = _streams_from_latent(final_sampled, "samples")
            _LOG.info("Clip %d: pass-2 video with the pass-1 audio latent (pass2_audio = pass 1)", clip_index + 1)
            final_sampled = {**final_sampled, "samples": comfy.nested_tensor.NestedTensor((video_p2, audio_p1))}
        elif self._audio_post_active() and pos_ap is not None:
            final_sampled = self._apply_audio_post(final_sampled, pos_ap, neg_ap, seed, clip_index, previous_draft, audio_context_length,
                                                   context_length, progress_cb)

        if getattr(self, "audio_refine_steps", 0) > 0:
            if progress_cb:
                progress_cb("audio_refine", f"Clip {clip_index + 1} - Audio-only refine ({self.audio_refine_steps} steps)...", 0.85)
            final_sampled = self._refine_audio(final_sampled, pos_p2, seed, clip_index)

        # The disk renderer extracts the guide from the corrected preview decode.
        return final_sampled, None
