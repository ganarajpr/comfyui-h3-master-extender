"""
MiniMax H3 Master Extender Node
===============================
Interactive Master multishot node combining the Pure 2-Stage 2-Pass Turbo LoRA / HyperFlow Flash
/ Turbo LoRA + 3D Latent Upscaler Engine with multishot continuity, per-clip controls,
and clip-by-clip validation.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
import hashlib
import threading
import time
from pathlib import Path
import torch
import comfy.samplers
from server import PromptServer

import folder_paths
import nodes
from .master_projects import load_reference_images, clip_picture_keys, _clip_identity, _chain_key, _clip_fingerprint, _pass1_fingerprint, _audio_refine_signature
from .pih3_recipes import PIH3_RECIPES, PIH3_RECIPE_ALIASES, resolve_pih3_adapter_json
from . import prompt_rewriter
from . import clips_metadata
from . import chain_memory
from . import shared_server
from . import shot_writer
from . import time_gate_lora
from . import tela_engine

from . import motion_context_disk
from .motion_context_disk import (
    CACHE_TYPE,
    FPS,
    MiniMaxH3MotionContextDiskJoin,
    _make_handle,
    _manifest_for_first,
    store_predecoded_mp4_segment,
    _load_manifest_from_paths,
    _proxy_at,
    _truncate_chain,
    _write_json_atomic,
    _load_guide_frame,
    _cache_guide_frame,
    _cache_memory_frame,
    _load_memory_frame,
    _load_memory_tail,
    _render_one_final_video_segment,
    cache_full_batch_ref2va_segment,
    decode_guide_frame,
    FINAL_DECODE_X2,
    _apply_final_decode_record,
    _final_decode_record,
    final_decode_options,
    load_final_vae,
    normalize_final_decode,
    set_manifest_final_decode,
)
from .motion_context_ram import _streams_from_latent
from .pdd_pure_engine import (
    MasterEngine,
    parse_resolution,
    duration_to_h3_frames,
    FLASH_ACCEL_MODE,
    PIH3_ACCEL_MODE,
    PASS2_ENGINES,
    PASS2_ENGINE_LORA,
    PASS2_ENGINE_PIH3,
    PASS2_ENGINE_UPSCALE_ONLY,
    PIH3_BASE_DEFAULT,
    PIH3_BASE_FROM_INPUT,
    pih3_base_name,
    PIH3_STEPS,
    pih3_steps_for,
    pih3_shift_audio_for,
    check_pih3_steps,
    check_pih3_version,
    PIH3_VERSIONS,
    PIH3_VERSION_DEFAULT,
    check_pih3_tail,
    pih3_missing_pack_error,
    pih3_pack_module,
    HYPERFLOW_ACCEL_MODE,
    ANYFLOW2_ACCEL_MODE,
    ANYFLOW2_LORA,
    ANYFLOW2_INSTALL_HINT,
    anyflow2_missing_nodes,
    with_dual_p1_settings,
    with_pass1_steps_p1_settings,
    HANDOFF_ACCEL_MODE,
    HANDOFF_STEP_DEFAULT,
    clamp_handoff_step,
    CFG_ACCEL_MODE,
    CFG_HANDOFF_ACCEL_MODE,
    CFG_STEPS_DEFAULT,
    PASS1_CFG_DEFAULT,
    CFG_HANDOFF_STEPS_DEFAULT,
    cfg_pass1_settings,
    clamp_cfg_handoff_steps,
    diversity_p1_settings,
    parse_handoff_step,
    HANDOFF_STEP_OPTIONS,
    HANDOFF_STEP_DEFAULT_LABEL,
    FLASH_DEFAULT_FILE,
    FLASH_STEPS,
    check_flash_file_supported,
    check_flash_steps,
    default_flash_file,
    flash_file_list,
    flash_pack_module,
    resolve_flash_file,
)

PASS2_OFF = "off (pass 1 only)"


def _nominal_final_size(w, h):
    """720p-class final size (on H3's 32-px grid) matching the aspect of a pass-1 size."""
    if w > h:
        return (1280, 736)
    return (736, 1280) if h > w else (1024, 1024)

_LOG = logging.getLogger("minimax_h3_master_extender")
_LOG.addFilter(prompt_rewriter.ConsoleSafeFilter())
EVENT_PROGRESS = "master_extender_progress"
EVENT_CLIPS = "master_extender_clips"
EVENT_REWRITE = "master_extender_rewrite"
EVENT_PLAN = "master_extender_plan"


def _default_clips():
    return [
        {
            "id": 0,
            "title": "Clip 1",
            "prompt": "",
            "duration": 15,
            "seed": secrets.randbelow(10**14),
            "seed_mode": "randomize",
            "validated": False,
            "loras": [],
        }
    ]


def _default_refs():
    return {
        "images": [None] * 9,
    }


class _DecodeWorker:
    """Runs one clip's decode/cache on a worker thread and its own CUDA stream.

    Inference mode is thread-local, so it is re-entered here. The worker never
    evicts other models (DECODE_ALLOW_RECLAIM is cleared for its duration);
    the Master node joins it before anything that writes the shared manifest
    and before any large sampling pass.
    """

    def __init__(self, fn, label=""):
        self.error = None
        self.result = None
        self.label = label
        self.thread = threading.Thread(target=self._run, args=(fn,), daemon=True,
                                       name=f"h3-master-decode-{label}")
        self.thread.start()

    def _run(self, fn):
        try:
            motion_context_disk.DECODE_ALLOW_RECLAIM = False
            with torch.inference_mode():
                if torch.cuda.is_available():
                    stream = torch.cuda.Stream()
                    with torch.cuda.stream(stream):
                        self.result = fn()
                    stream.synchronize()
                else:
                    self.result = fn()
        except BaseException as exc:  # noqa: BLE001 -- re-raised on the main thread
            self.error = exc
        finally:
            motion_context_disk.DECODE_ALLOW_RECLAIM = True

    def busy(self):
        return self.thread.is_alive()

    def wait(self):
        started = time.time()
        self.thread.join()
        waited = time.time() - started
        if waited > 1.0:
            _LOG.info("Background decode (%s): waited %.1f s for it to finish", self.label, waited)
        if self.error is not None:
            raise self.error
        return self.result


def _async_decode_allowed(mode, vae, sampled_latent):
    """auto: only when the decode's own memory estimate is small enough to sit
    beside the resident UNet; a decode that would page just slows both jobs."""
    mode = str(mode or "auto").lower()
    if mode == "off":
        return False
    # comfy-aimdo's dynamic VRAM streamer is not safe across threads/streams:
    # loading the next clip's text encoder while a worker thread decodes died
    # with "hostbuf_file_reader_read: device copy failed". Never overlap there.
    try:
        import comfy.memory_management as cmm
        if getattr(cmm, "aimdo_enabled", False):
            _LOG.info("Background decode: disabled -- dynamic VRAM (comfy-aimdo) cannot stream weights "
                      "from two threads; decoding sequentially (start ComfyUI with --disable-dynamic-vram "
                      "to allow it)")
            return False
    except Exception:
        pass
    if mode == "on":
        return True
    try:
        import comfy.model_management as mm
        video = _streams_from_latent(sampled_latent, "samples")[0]
        needed = int(vae.memory_used_decode(tuple(video.shape), vae.vae_dtype))
        total = int(mm.get_total_memory(mm.get_torch_device()))
        ok = needed <= 0.2 * total
        _LOG.info("Background decode auto: decode needs ~%.1f GB of %.0f GB -> %s",
                  needed / 1024 ** 3, total / 1024 ** 3, "background" if ok else "sequential")
        return ok
    except Exception as exc:
        _LOG.warning("Background decode auto check failed (%s); decoding sequentially", exc)
        return False


def _send_to_queuer(event, payload):
    """Send a panel event only to the browser that queued the running job.

    Broadcasting reached every open tab, and the panel matches by node id --
    so a run in one tab rewrote prompts/seeds in another tab whose Master node
    had the same id. Jobs queued without a client id (API) still broadcast.
    """
    server = PromptServer.instance
    server.send_sync(event, payload, getattr(server, "client_id", None))


def _send_progress(owner, clip_index, total_clips, stage, message, pct=0.0):
    """Send real-time progress update to ComfyUI frontend."""
    try:
        _send_to_queuer(
            EVENT_PROGRESS,
            {
                "owner": str(owner),
                "clip_index": int(clip_index),
                "total_clips": int(total_clips),
                "stage": str(stage),
                "message": str(message),
                "percent": float(pct),
            },
        )
    except Exception:
        pass



def _send_clips(owner, clips, fields=None, chain=None):
    """Hand the clip list back to the panel.

    ``fields`` names what the panel may take over; anything else it keeps as the
    user has it. The rewrite pass sends the prompt fields; the end of the run
    sends only the seeds, so an edit or 'Rewrite again' made while the clips
    were rendering is not undone by stale server-side state.
    """
    payload = {"owner": str(owner), "clips": clips, "fields": list(fields or [])}
    if chain:
        payload["chain"] = str(chain)
    try:
        _send_to_queuer(EVENT_CLIPS, payload)
    except Exception:
        pass


def _media_digest(value):
    """Stable hash of reference pictures / videos / audio (tensors, dicts, lists) for the pass-1 fingerprint."""
    h = hashlib.sha256()

    def feed(v):
        if torch.is_tensor(v):
            x = v.detach().cpu().contiguous()
            h.update(f"{tuple(x.shape)}{x.dtype}".encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes() if x.numel() else b"")
        elif isinstance(v, dict):
            for key in sorted(v, key=str):
                h.update(str(key).encode())
                feed(v[key])
        elif isinstance(v, (list, tuple)):
            for item in v:
                feed(item)
        else:
            h.update(repr(v).encode())
    feed(value)
    return h.hexdigest()[:16]


def _stored_fingerprints(data_path, manifest_path):
    state = _load_manifest_from_paths(data_path, manifest_path) or {}
    count = len(state.get("segments", []))
    return list(state.get("clip_fingerprints") or [])[:count]


def _store_fingerprints(data_path, manifest_path, fingerprints):
    """Record per-clip fingerprints for the clips currently on disk."""
    state = _load_manifest_from_paths(data_path, manifest_path)
    if not state:
        return
    count = len(state.get("segments", []))
    merged = list(state.get("clip_fingerprints") or [])[:count]
    merged += [None] * (count - len(merged))
    for index, value in fingerprints.items():
        if index < count:
            merged[index] = value
    if merged != state.get("clip_fingerprints"):
        state["clip_fingerprints"] = merged
        _write_json_atomic(manifest_path, state)


def _send_plan(owner, clips, positions, fill=False):
    """Hand the clips a story plan wrote (position + the whole clip) to the panel. ``fill`` marks clips written into empty slots of the founder's own list
    ("Fill from story so far"): the panel takes them even though it has already seen text there."""
    try:
        _send_to_queuer(
            EVENT_PLAN,
            {"owner": str(owner), "planned": [dict({"index": int(i), "clip": clips[i]}, **({"fill": True} if fill else {})) for i in positions if 0 <= i < len(clips)]},
        )
    except Exception:
        pass


def _send_rewrite(owner, index, clip_id, phase, text, source=""):
    """Stream one clip's rewrite to the panel while the writer is still going.

    ``source`` is the raw text being rewritten, so the panel can drop a rewrite
    whose original was replaced after the run was queued."""
    try:
        _send_to_queuer(
            EVENT_REWRITE,
            {"owner": str(owner), "index": int(index), "clip_id": clip_id, "phase": str(phase), "text": text or "",
             "source": source or ""},
        )
    except Exception:
        pass


SEMANTIC_BRIDGE_DEFAULT = "BUNNY_H3_ActionLogic_Bridge_V2.safetensors"
# Retired adapters (deleted from the box, founder 2026-10-07): saved workflows and API graphs that still name them
# run on the replacement instead of failing the combo check.
SEMANTIC_BRIDGE_RETIRED = {"BUNNY_H3_ActionLogic_Bridge_V1.safetensors": SEMANTIC_BRIDGE_DEFAULT}


def _semantic_bridge_adapters():
    """Adapter files known to the BUNNY H3 Conditioning Bridge pack (optional dependency):
    its bundled models/ folder plus the `semantic_bridge` model category."""
    names = []
    bridge_cls = nodes.NODE_CLASS_MAPPINGS.get("BunnyH3ConditioningBridge")
    if bridge_cls is not None:
        try:
            names = list(bridge_cls.INPUT_TYPES()["required"]["adapter"][0])
        except Exception:
            names = []
    if not names:
        try:
            names = list(folder_paths.get_filename_list("semantic_bridge"))
        except Exception:
            names = []
    return [n for n in names if n.lower().endswith(".safetensors") and not n.startswith("NO_ADAPTER_FOUND")]

PASS2_LORA_DEFAULT = "h3\\minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors"
HYPERFLOW_DEFAULT_FILE = "custom_node_hyperflow_8step_v1.0_comfyui_pruned.safetensors"
PIKA_LORA = "h3\\pika_h3_flex_ref2va_comfy_bf16.safetensors"

# Options are restored by name, so new ones are only ever appended (AnyFlow 2.0 last). The two HyperFlow 8-step options sit before it:
# the engine was retired as a choice on 2026-11-17 but stays for workflows saved before, which re-render as saved.
ACCEL_MODES = ["Turbo LoRA", "HyperFlow Flash (GGUF)", "Pika \u2192 Flash hand-off", "Base + CFG (undistilled)", "CFG \u2192 Pika hand-off",
               "HyperFlow 8-step", "HyperFlow 8-step \u00b7 dual sampling", "pi-H3 (FL2VA adapter)", "AnyFlow 2.0"]   # "AnyFlow 2.0" == ANYFLOW2_ACCEL_MODE (literal: tests exec this line alone)
DUAL_SAMPLING_ACCEL_MODE = ACCEL_MODES[6]


def is_legacy_accel_mode(accel_mode):
    """PDD 8-step (removed earlier); it runs as HyperFlow 8-step."""
    return str(accel_mode).lower().startswith("pdd")


def normalize_accel_mode(accel_mode):
    """Workflows saved before PDD mode was removed still send "PDD 8-step"."""
    if is_legacy_accel_mode(accel_mode):
        _LOG.warning("accel_mode %r was removed; running HyperFlow 8-step instead", accel_mode)
        return HYPERFLOW_ACCEL_MODE
    return accel_mode


def is_hyperflow_accel_mode(accel_mode):
    """True for the legacy HyperFlow 8-step engine in any spelling (plain, dual sampling, PDD)."""
    return str(accel_mode).lower().startswith(("pdd", "hyperflow 8-step"))


def resolve_accel_mode(accel_mode, pass2_chunk_frames=124):
    """Split the engine combo into (engine mode, force dual sampling, pass-2 chunk frames).

    "HyperFlow 8-step . dual sampling" is plain HyperFlow with dual sampling forced on and pass 2 over the whole
    clip (chunk 0, no window seams). It resolves to "HyperFlow 8-step" so pass-1 fingerprints and every engine
    check see the same mode as before; every other value passes through untouched."""
    accel_mode = normalize_accel_mode(accel_mode)
    if accel_mode == DUAL_SAMPLING_ACCEL_MODE:
        return HYPERFLOW_ACCEL_MODE, True, 0
    return accel_mode, False, pass2_chunk_frames


def _hyperflow_files():
    """Converted HyperFlow builds in models/hyperflow (registered by the ComfyUI-HyperFlow-H3 pack)."""
    try:
        names = [n for n in folder_paths.get_filename_list("hyperflow")
                 if not n.replace("\\", "/").startswith("curve_fits/")]
    except Exception:
        names = []
    return names or [HYPERFLOW_DEFAULT_FILE]


def _legacy_int(value, default):
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def _flash_files():
    """HyperFlow Flash builds: .gguf and .safetensors files with 'hyperflow_flash' in the name, in diffusion_models / unet."""
    scanned = set()
    for key in ("unet_gguf", "diffusion_models", "unet"):
        try:
            scanned.update(folder_paths.get_filename_list(key))
        except Exception:
            pass
    return flash_file_list(flash_pack_module(), sorted(scanned)) or [FLASH_DEFAULT_FILE]


def _pih3_base_files():
    """pi-H3 runs on the model input; the only choice left is that one. Saved values (file names) are accepted and ignored."""
    return [PIH3_BASE_FROM_INPUT]


class MiniMaxH3MasterExtender:
    """Master node for MiniMax H3 multishot video generation with the Master engine."""

    @classmethod
    def INPUT_TYPES(cls):
        # Scan available 3D upscaler models
        upscaler_files = []
        if "latent_upscale_models" in folder_paths.folder_names_and_paths:
            upscaler_files.extend(folder_paths.get_filename_list("latent_upscale_models"))
        if not upscaler_files:
            upscaler_files = [
                "minimax_h3_latent_upscaler_3d_fp16.safetensors",
                "minimax_h3_latent_upscaler_3d_fp32.pth",
            ]

        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Base MiniMax H3 Ref2VA diffusion model"}),
                "clip": ("CLIP", {"tooltip": "Qwen3-VL text encoder"}),
                "vae": ("VAE", {"tooltip": "MiniMax H3 Video VAE"}),
                "audio_vae": ("VAE", {"tooltip": "MiniMax H3 Audio VAE"}),
                "pdd_file": ("STRING", {"default": "", "tooltip": "Retired (PDD mode was removed). Kept only so saved workflows keep their widget order; any saved value is accepted and ignored."}),
                "upscaler_model": (upscaler_files, {"default": upscaler_files[0], "tooltip": "Minimax H3 3D Latent Upscaler weights"}),
                "run_mode": (["clip_by_clip", "full_batch", "prompts_only"], {"default": "clip_by_clip", "tooltip": "clip_by_clip renders 1 clip then pauses for validation; full_batch renders all pending clips; prompts_only imports clips_in, plans and rewrites the prompts, writes them to the panel and the saved metadata, and stops before H3 is loaded (nothing is rendered; cache and last_frame are blocked so a Final Decode after it simply does not run)."}),
                "pass1_resolution": (
                    ["608x352 (16:9)", "352x608 (9:16)", "512x512 (1:1)", "704x384", "896x576",
                     "256x128 (audio screen)", "128x64 (audio screen)", "64x32 (audio screen)", "32x32 (audio screen)",
                     "1056x608 (16:9)", "608x1056 (9:16)", "864x480 (16:9)", "480x864 (9:16)",
                     "736x416 (16:9)", "416x736 (9:16)", "672x384 (16:9)", "384x672 (9:16)", "640x384 (16:9)", "384x640 (9:16)",
                     "1280x720 (16:9)", "720x1280 (9:16)",
                     "1920x1088 (16:9)", "1088x1920 (9:16)"],
                    {"default": "608x352 (16:9)", "tooltip": "Stage 1 (Pass 1) draft generation resolution. 1280x720 / 720x1280: a SINGLE pass (pass2_resolution off), e.g. the pure pi-H3 720p preset, OR a same-size refine (pass2_resolution 1280x720): pass 2 then refines pass 1's latent directly, no upscaler. Rendered at 1280x736 like pass 2. 1920x1088 / 1088x1920: native 1080p single pass (pass2_resolution off) on tela with Spark-Attn and Spectral Tracing."},
                ),
                "pass2_resolution": (
                    ["1056x608 (16:9)", "608x1056 (9:16)",
                     "1280x720", "720x1280 (9:16)",
                     "1280x768 (16:9)", "768x1280 (9:16)",
                     "1344x768 (16:9)", "768x1344 (9:16)",
                     "1920x1088 (16:9)", "1088x1920 (9:16)",
                     "2560x1440 (16:9)", "1440x2560 (9:16)",
                     "1024x1024 (1:1)",
                     PASS2_OFF],
                    {"default": "1344x768 (16:9)", "tooltip": "Stage 2 (Pass 2) target resolution. 1920x1088 is 1080p on H3's 32-px grid; it needs ~2x the VRAM of 1344x768, so keep clips shorter (~5-8 s) at 1080p on a 32 GB card. 'off (pass 1 only)' skips pass 2 and decodes the pass-1 result at the pass-1 size (2x with the X2 final decode). Pass-1 results stay cached, so switching pass 2 back on later only runs pass 2."},
                ),
                "pass2_denoise": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 1.0, "step": 0.01, "tooltip": "Quality tail refinement denoise factor (trained at 0.25)"}),
                "pdd_nfe": (["8", "4", "6", "5", "10", "12", "16", "20"], {"default": "6", "tooltip": "Turbo LoRA steps: the turbo step count (6 for the Pika LoRA, 4 for a 4-step LoRA, 8 for an 8-step one). HyperFlow Flash uses its own steps."}),
                "context_length": (["22", "5", "39", "56"], {"default": "22", "tooltip": "Number of video motion context frames passed to subsequent clips"}),
                "audio_context_length": ("INT", {"default": 0, "min": 0, "max": 240, "step": 1, "tooltip": "Audio context frames (0 = auto-match video context)"}),
                "identity_continuity": ("BOOLEAN", {"default": True, "tooltip": "Use an empty picture slot for the previous clip's last frame. With all nine pictures attached, motion continuity still applies but no extra guide is inserted."}),
                "smart_offload": ("BOOLEAN", {"default": True, "tooltip": "Offload upscaler from VRAM immediately after inference to conserve GPU memory"}),
                "clips_json": ("STRING", {"default": json.dumps(_default_clips(), indent=2), "multiline": True}),
                "refs_json": ("STRING", {"default": json.dumps(_default_refs(), indent=2), "multiline": True}),
            },
            "optional": {
                "ref_image_1": ("IMAGE",),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "ref_image_4": ("IMAGE",),
                "ref_image_5": ("IMAGE",),
                "ref_image_6": ("IMAGE",),
                "ref_image_7": ("IMAGE",),
                "ref_image_8": ("IMAGE",),
                "ref_image_9": ("IMAGE",),
                "attention_backend": (["comfy kitchen attention", "sage attention 2.2", "pytorch attention"], {"default": "comfy kitchen attention", "tooltip": "Attention backend for both sampling passes. Sage uses the installed SageAttention package. Validated clips remain cached."}),
                # --- Block-sparse attention (core BlockSparseAttention, ComfyUI >= 0.35) ---
                "sla_enabled": ("BOOLEAN", {"default": False, "tooltip": "Block-sparse attention on both passes via core's BlockSparseAttention node (ComfyUI >= 0.35). The dense backend above stays the fall-through. Roughly halves pass-2 step time on long clips."}),
                "sla_sparsity": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 0.95, "step": 0.05, "tooltip": "Fraction of key blocks skipped for the sla / vsa methods (0.9 = keep 10%). 0.9 is the validated fast setting; below ~0.6 sparse attention is slower than dense. spark-attn: topk_ratio = 1 - sla_sparsity (0.90 = 10% exact blocks, fastest; 0.85 = 15%; 0.80 = 20%, balanced). Ignored by sol-attn (uses tau)."}),
                # --- Pass-2 temporal windows + background decode ---
                "pass2_chunk_frames": ("INT", {"default": 124, "min": 0, "max": 3600, "step": 1, "tooltip": "Refine pass 2 in overlapping temporal windows of this many frames (snapped to H3's 17k+5 grid) via MMH3SplitUpscale, so long/HD clips never outgrow VRAM. 124 = 5 s windows. 0 = refine the whole clip in one pass (original behaviour). Clips at or below the window size are unaffected."}),
                "pass2_chunk_overlap": ("INT", {"default": 22, "min": 0, "max": 240, "step": 1, "tooltip": "Overlap between pass-2 windows, in frames."}),
                "async_decode": (["off", "auto", "on"], {"default": "off", "tooltip": "EXPERIMENTAL, full_batch only: decode/cache the finished clip in a background thread while the next clip encodes and drafts; the identity guide frame is taken from the latent tail so the next clip never waits. Not available with dynamic VRAM (comfy-aimdo cannot stream weights from two threads) and unsafe if the decode triggers model eviction, so it defaults to off. auto = on only when the decode is small enough to sit beside the resident UNet."}),
                "sparse_method": (["sla", "sol-attn", "vsa", "spark-attn"], {"default": "sla", "tooltip": "Selection method for core BlockSparseAttention when sla_enabled is on. sla: keep a fixed top-k percent of key blocks (1 - sla_sparsity). sol-attn: training-free adaptive threshold per head/query block (tau). vsa: FastVideo cube attention, only with FastH3-VSA weights. With sol-attn, pi-H3 models (pi-H3 pass 1 and the pi-H3 refine) use piFlow's own sol-attn recipe (tau 1.0, dense blocks 0,1, no dense start); with sla / vsa they follow these settings like every other model. spark-attn: block sparse attention, the closest to dense attention for MiniMax-H3. Runs on core's native BlockSparseAttention (ComfyUI >= 0.48, selection spark-attn, every step sparse, conditioning rows dense and exact, dense backend inherited); on older cores it falls back to the ComfyUI-Spark-H3 custom node (v0.2.0+; picks the node for this GPU: SM120 / SM89 / SM86, Lakonik's speed settings); the exact fraction follows sla_sparsity (topk_ratio = 1 - sla_sparsity: 0.90 -> 0.10 fastest, 0.80 -> 0.20 balanced; pass2_sla_sparsity overrides it for pass 2); sparse_start_percent > 0 delays it, sparse_dense_blocks 0, 1 keeps the first 2 layers dense. Neither available: continues dense."}),
                "sparse_tau": ("FLOAT", {"default": 1.3, "min": 0.0, "max": 4.0, "step": 0.05, "tooltip": "sol-attn threshold in score sigmas. Higher = sparser: 1.0 keeps ~16% of key blocks, 1.5 ~7%, 2.0 ~2.7%."}),
                # --- Acceleration: Turbo LoRA (default: Pika) or HyperFlow Flash ---
                "accel_mode": (ACCEL_MODES, {"default": "Turbo LoRA", "tooltip": "Turbo LoRA (default): a plain step-distilled LoRA (Pika, turbo, lightning, lightx2v) with a regular scheduler; 'Turbo LoRA steps' becomes the turbo step count. HyperFlow Flash (GGUF): Video Rebirth's compressed few-step transformer for pass 1 (needs ComfyUI-HyperFlow-Flash). Pika \u2192 Flash hand-off: Pika (turbo_lora) runs the first handoff_step steps of pass 1, then Flash finishes from that noise level (needs a turbo_lora and the Flash inputs). Base + CFG (undistilled): pass 1 runs the base model with no turbo LoRA, a regular scheduler, cfg_steps steps and real classifier-free guidance (pass1_cfg, negative_prompt); pass 2 is unchanged. CFG \u2192 Pika hand-off: the first cfg_handoff_steps of those cfg_steps run with CFG, then the turbo_lora (Pika) finishes from that noise level. The two HyperFlow 8-step options are legacy (the engine was retired 2026-11-17): they exist so workflows saved before then re-render as saved, and are not for new work."}),
                "turbo_lora": (["none"] + folder_paths.get_filename_list("loras"), {"default": PIKA_LORA if PIKA_LORA in folder_paths.get_filename_list("loras") else "none", "tooltip": "Turbo LoRA file (models/loras). Used only in Turbo LoRA mode. Default: the Pika H3 flex ref2va LoRA."}),
                "turbo_lora_strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01, "tooltip": "Turbo LoRA strength."}),
                "turbo_sampler": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler", "tooltip": "Sampler for Turbo LoRA mode (HyperFlow Flash always uses euler)."}),
                "turbo_scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple", "tooltip": "Scheduler for Turbo LoRA mode. Pass 2 runs the last round(steps x pass2_denoise) steps of this schedule."}),
                # --- Refine pass (pass 2) LoRA: a different LoRA for the high-res tail ---
                "pass2_lora": (["none"] + folder_paths.get_filename_list("loras"), {"default": PASS2_LORA_DEFAULT if PASS2_LORA_DEFAULT in folder_paths.get_filename_list("loras") else "none", "tooltip": "LoRA applied only on the pass-2 refine tail. 'none' keeps the pass-1 model."}),
                "pass2_lora_strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01, "tooltip": "Strength of the pass-2 LoRA."}),
                "pass2_lora_mode": (["stack on engine LoRA", "replace engine LoRA"], {"default": "replace engine LoRA", "tooltip": "stack: pass-2 LoRA on top of the turbo LoRA. replace: pass 2 samples base model + pass-2 LoRA only (use for step-distilled LoRAs, e.g. a 3-step turbo)."}),
                "pass2_steps": ("INT", {"default": 4, "min": 0, "max": 50, "step": 1, "tooltip": "Full schedule length pass 2's tail is cut from when a pass-2 LoRA is set (tail = round(steps x pass2_denoise)). 0 = same as the engine steps."}),
                # --- Semantic bridge (BUNNY H3 Conditioning Bridge, optional dependency) ---
                "semantic_bridge": (["none"] + _semantic_bridge_adapters(), {"default": SEMANTIC_BRIDGE_DEFAULT if SEMANTIC_BRIDGE_DEFAULT in _semantic_bridge_adapters() else "none", "tooltip": "BUNNY H3 Conditioning Bridge adapter applied to the text conditioning of both passes (needs the BUNNY_H3_Conditioning_Bridge custom node). Improves who-does-what-to-whom, object ownership and state continuity in complex multi-character action. Default: ActionLogic V2 (V1 is retired; workflows naming it run on V2). none = off."}),
                "semantic_bridge_alpha": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Residual strength of the semantic bridge. 0.10-0.15 recommended by the author; higher is not better."}),
                "semantic_bridge_match": (["per_token", "global", "none"], {"default": "per_token", "tooltip": "How the bridge output is rescaled to the original conditioning magnitude before blending. per_token is the recommended setting."}),
                # --- External prompt inputs: wire a STRING into a clip instead of typing it ---
                "clip_prompt_1": ("STRING", {"forceInput": True, "multiline": True, "tooltip": "Optional: feed Clip 1's prompt from another node (a prompter, a text box). When connected and non-empty it replaces the prompt typed in the panel for that clip."}),
                "clip_prompt_2": ("STRING", {"forceInput": True, "multiline": True, "tooltip": "Optional: feed Clip 2's prompt from another node (a prompter, a text box). When connected and non-empty it replaces the prompt typed in the panel for that clip."}),
                "clip_prompt_3": ("STRING", {"forceInput": True, "multiline": True, "tooltip": "Optional: feed Clip 3's prompt from another node (a prompter, a text box). When connected and non-empty it replaces the prompt typed in the panel for that clip."}),
                "clip_prompt_4": ("STRING", {"forceInput": True, "multiline": True, "tooltip": "Optional: feed Clip 4's prompt from another node (a prompter, a text box). When connected and non-empty it replaces the prompt typed in the panel for that clip."}),
                # --- Built-in prompt rewriter (MiniMax-H3-Prompt-Rewriter-ComfyUI, optional dependency).
                #     Appended last so saved workflows keep their widget order; 'off' = old behaviour.
                "rewrite_mode": (prompt_rewriter.MODES, {"default": "off", "tooltip": "Rewrite the clip prompts into the MiniMax-H3 format at the start of the run, on a local GGUF via llama.cpp (needs the MiniMax-H3-Prompt-Rewriter-ComfyUI pack). 'pending clips' rewrites only clips not rewritten yet (new or restored to raw); 'all clips' rewrites every clip from its raw text again. Reference pictures are described once and cached."}),
                "rewrite_task": (prompt_rewriter.TASKS, {"default": "auto", "tooltip": "auto: Ref2VA (six sections, references described and labelled <Picture N> in slot order) when reference pictures are connected, otherwise T2VA."}),
                "rewrite_writer_model": (prompt_rewriter.writer_choices(), {"tooltip": "The ONE model for the prompt rewriter: it looks at the reference pictures and writes the prompts in one call per clip (the rewriter pack's writer list). A model that can see (the pack's multimodal entries, which ship an mmproj or a vision tower; and 'Strata - Qwen3.8-Flash-Next', the last entry, when its config has the vision section) gets the pictures themselves, downscaled to 896 px on the long side, first in the planner call and in every clip's call, in a fixed order labelled Picture 1..N, on one server session; there is no caption step, and thinking is available. A model without vision (a plain GGUF) writes text-only: the pictures are only labelled <Picture N>, planner_refs degrades to the story text, and a log line says so. Strata runs on the local Strata server: attached if it is already running on 127.0.0.1:8095 (or at MINIMAX_H3_STRATA_URL), otherwise started from the GPU gateway's strata command for the rewrite and stopped after."}),
                "rewrite_caption_length": (prompt_rewriter.CAPTION_LENGTHS, {"default": "standard"}),
                "rewrite_greedy": ("BOOLEAN", {"default": True, "tooltip": "Deterministic decoding for the writer. Off samples at rewrite_temperature."}),
                "rewrite_temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01}),
                "rewrite_max_new_tokens": ("INT", {"default": 4096, "min": 256, "max": 16384, "step": 64, "tooltip": "Output budget per clip prompt. The context is sized from the guide plus this automatically."}),
                "rewrite_seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
                "rewrite_thinking": ("BOOLEAN", {"default": False, "tooltip": "Let a thinking model (Qwen3.x, Swift) deliberate before writing each prompt. Writer only. Needs a writer with vision (one server session) or the Strata writer. Strata gets reasoning_budget_tokens from the budget below."}),
                "rewrite_reasoning_budget": (prompt_rewriter.REASONING_BUDGETS, {"default": "4096", "tooltip": "Thinking tokens at most, per call (added on top of rewrite_max_new_tokens): 1024, 2048 or 4096. llama.cpp --reasoning-budget / Strata reasoning_budget_tokens. Older workflows and API graphs that send another number are mapped to the nearest of these (-1 and 0 become 4096)."}),
                "rewrite_reasoning_budget_message": ("STRING", {"default": "", "multiline": True, "tooltip": "llama.cpp --reasoning-budget-message: injected when the thinking budget runs out, e.g. 'Time is up, write the answer now.'"}),
                "rewrite_parallel": ("INT", {"default": 0, "min": 0, "max": 12, "tooltip": "How many clip prompts (and reference-video captions) are generated at the same time on the server (one slot each; the KV pool grows with it). 0 = auto (Strata - Qwen4 up to 4 slots matching clips to write; other writers 3). Strata - Qwen4 starts with that many batch slots (at most 12, 32768 tokens each); Flash-Next Strata runs one at a time."}),
                "rewrite_system_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Replace MiniMax's writing guide with your own system prompt (the H3 format lives in that text). Empty = the official guide for the task. The rewrite_system_prompt_in socket overrides this while connected."}),
                "rewrite_system_prompt_in": ("STRING", {"forceInput": True, "multiline": True, "tooltip": "Optional: the rewriter's system prompt from another node. Overrides rewrite_system_prompt while connected and non-empty."}),
                # --- Video / audio references (core MiniMaxH3ReferenceToVideo: <Video k>, <Audio j> after the pictures) ---
                "ref_video_1": ("IMAGE,VIDEO", {"tooltip": "Reference video 1: a Load Video output directly (frames are resampled to 24 fps and its soundtrack is used unless ref_video_audio_1 is wired), or an IMAGE frame batch at 24 fps (2-15 s). Labelled <Video 1> in the prompt; the rewriter describes it from sampled frames."}),
                "ref_video_2": ("IMAGE,VIDEO", {"tooltip": "Reference video 2 (VIDEO or 24 fps frames). <Video 2>."}),
                "ref_video_3": ("IMAGE,VIDEO", {"tooltip": "Reference video 3 (VIDEO or 24 fps frames). <Video 3>."}),
                "ref_video_audio_1": ("AUDIO", {"tooltip": "Soundtrack of reference video 1. Gets its own <Audio j> label, emitted right before <Video 1>."}),
                "ref_video_audio_2": ("AUDIO", {"tooltip": "Soundtrack of reference video 2."}),
                "ref_video_audio_3": ("AUDIO", {"tooltip": "Soundtrack of reference video 3."}),
                "ref_audio_1": ("AUDIO", {"tooltip": "Standalone reference audio (a voice or sound to reuse). <Audio j>, numbered after the video soundtracks."}),
                "ref_audio_2": ("AUDIO", {"tooltip": "Standalone reference audio 2."}),
                "ref_audio_3": ("AUDIO", {"tooltip": "Standalone reference audio 3."}),
                "rewrite_previous_clips": (prompt_rewriter.CONTINUITY, {"default": "raw asks", "tooltip": "What the writer is told about the earlier clips when it writes clip N: 'raw asks' puts clips 1..N-1 as you typed them into the task message (previous_clips), so clip N continues where N-1 ends; clips can be written in parallel. 'final prompts' gives the writer the FULL final (rewritten) prompt of clip N-1 plus the raw asks of clips 1..N-2 as short memory, so clip N continues from what N-1 actually became; clips are then written one after another, and clip N is rewritten again when N-1's final prompt changes (re-rewritten or hand-edited). Editing an earlier clip's ask re-invalidates the later clips in both modes. off = no earlier clips shown."}),
                # --- Audio-only refine (ComfyUI-H3-AudioRefine, optional dependency; appended last) ---
                "audio_refine_steps": ("INT", {"default": 0, "min": 0, "max": 50, "step": 1, "tooltip": "Extra denoising steps on the AUDIO only, run on the finished clip after pass 2 with the video frozen (needs the ComfyUI-H3-AudioRefine pack). Runs on the undistilled base model, without the acceleration LoRA / Flash, so it recovers the audio quality a few-step pass loses. 0 = off. 4-6 typical. The refined audio also feeds the next clip's audio context."}),
                "audio_refine_denoise": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "How far the audio is re-noised before refining. 0.3-0.6 keeps the pass-2 audio and cleans it up; 1.0 regenerates it against the finished video."}),
                "audio_refine_cache": ("BOOLEAN", {"default": True, "tooltip": "Use the pack's H3 Frozen Video Cache (hidden / int4, RAM or VRAM, freed after each clip): the first refine step builds it, later steps are ~5x cheaper. Costs about 1 GB of RAM per clip-second at 720p-1344p. Off = exact but every step costs a full model pass."}),
                # --- One text-encoder pass per clip (appended last) ---
                # --- X2 detail final decode (appended last) ---
                "final_decode": (final_decode_options(), {"default": "standard", "tooltip": "standard = decode with the connected VAE. A 2x VAE (e.g. MiniMax-H3-X2-Detail) decodes the final video at 2x resolution, ~+23 s per 15 s clip; needs ComfyUI-MiniMaxH3_LatentUpscaler."}),
                # --- Film story for the rewriter (appended last; old workflows' trailing master_ui '' lands here = empty) ---
                "rewrite_story": ("STRING", {"default": "", "multiline": True, "tooltip": "The whole film's story, start to end (optional). When filled, every clip's writer gets it as a 'story:' block and is told to use it only to pick what THIS clip covers: the next beat after where the previous clips end (clip 1 = the opening beat), not later events, not the whole story squeezed in, not its wording unless the clip's ask calls for it. The clip's own ask wins over the story. Works with every continuity mode. Changing it does not mark already rewritten clips stale; it applies to clips rewritten from then on."}),
                # --- Story planner (appended last) ---
                "auto_clips": ("INT", {"default": 0, "min": 0, "max": 40, "step": 1, "tooltip": "0 = off. With rewrite_mode on and a rewrite_story set, plan the story ONCE into exactly this many clips of auto_clip_seconds each (15 s by default) before rewriting (the Studio's one-call chapter-breakdown planner, run on the writer GGUF): each planned clip's shot list is written into the clip list as its raw ask, flagged 'planned', and editable in the panel; then the normal rewrite runs. Clips you typed are kept and planned around: the planner sees them and fills only the empty ones (a gap between typed clips is bridged, clips after the last typed one continue it); they are never overwritten. Changing the story or lowering this number never replans (it would throw away rendered takes). Raise it to plan more clips after the existing ones: only the difference is planned (continuing from where the last existing clip ends, with the state carried over), existing clips typed or planned are never touched, and lowering it or editing the story does nothing. To plan the whole story again use 'Replan from story' in the Prompt Rewriter section."}),
                "planner_refs": (prompt_rewriter.PLANNER_REFS, {"default": "images", "tooltip": "What the story planner (auto_clips) is shown of the reference pictures. images (default): the pictures themselves, each labelled 'Picture N:' (the same images, in the same order, as the clip writers get), plus a rule to stage the story only with them (needs a rewriter model with vision; without vision the planner gets the story text alone). captions: the old name for images, now the same. off: the story text alone. Videos are always caption lines. Only used when a plan is made."}),
                "auto_clip_seconds": ("INT", {"default": 15, "min": 5, "max": 15, "step": 1, "tooltip": "Length of each clip the story planner (auto_clips) plans, in seconds. 15 = the old fixed length. The planner is told to budget the beats and shots (they must sum to this) for that length, and each planned clip is created with this duration. Typed clips keep their own duration. Only used when a plan is made; changing it never replans clips already planned (use 'Replan from story'). 5-15 is the clip slider's range without 'go beyond'."}),
                # --- Story engine (appended last; old workflows' trailing master_ui '' lands in story_engine and is repaired to builder) ---
                "story_engine": (prompt_rewriter.STORY_ENGINES, {"default": "builder", "tooltip": "builder (default): story mode as it always was (planner.md plans, builder.md writes every clip). e4.10 or e4.11: the E4.10 / E4.11.1 story-to-film pipeline plans (it also carries a visible state change, a tear or a torn sleeve, into every later clip) the whole film and writes every clip's FINAL prompt (builder.md is not run for them): film bible, a staging and reference decision per clip, per-speaker ids, every spoken word verbatim, off-screen voices, a checked and repaired writer, and a ledger that carries continuity from clip to clip. Needs Node.js 18+ (e4_node.txt or MINIMAX_H3_E4_NODE), a server-backed rewriter (a vision model from the pack, or Strata), at least one reference picture, and an empty clip list with auto_clips > 0 (a first plan). The model decides how many clips the story needs and plans 15 s clips; the connected pictures are bound to the film's characters, props and locations by one extra call in which the model looks at them. e4.11 is E4.10 built for few repair calls: deterministic fixes in code before any retry, and up to rewrite_parallel (at most 4) requests in flight. See README: story_engine=e4.10 / e4.11."}),
                "e4_language": ("STRING", {"default": "English", "tooltip": "story_engine=e4.10: the language every spoken line is written in (the planner and the writer are told it). Empty = English."}),
                "e4_score": (prompt_rewriter.E4_SCORES, {"default": "off", "tooltip": "story_engine=e4. off: non_diegetic_music is N/A in every clip and music-like words (hum, drone, resonance...) are swept out of the sound design. on: the film bible writes one instrumental score that every clip carries."}),
                "e4_decision_budget": (prompt_rewriter.E4_DECISION_BUDGETS, {"default": "off", "tooltip": "story_engine=e4.10: thinking of each per-clip decision call (who is on screen, staging, the picture binding). off (default): no thinking (measured on 1,937 decision questions: 0.6 points below thinking 2048, not significant, and about 4.7 times faster); or 1024 / 2048 / 4096 thinking tokens at most (1024 measured worse than both). The planner, the film bible and the writer always think up to 4096."}),
                "e4_picture_notes": ("STRING", {"default": "", "multiline": True, "tooltip": "story_engine=e4.10, optional. One line per connected picture: '2: the old tailor in a grey kurta'. With a model that sees, the lines are a hint beside the picture; with a model that cannot see, they are all it has to bind a picture to a character, prop or location (without them every entity is described in words only)."}),
                # --- Core BlockSparseAttention recipe (appended last; 'auto' = the long-standing fixed values) ---
                "sparse_start_percent": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": "Fraction of the schedule that stays dense before sparse attention starts. -1 = auto: 0.20 (the long-standing value). Any value 0-1 overrides."}),
                "sparse_dense_blocks": ("STRING", {"default": "auto", "multiline": False, "tooltip": "Transformer blocks that stay dense, e.g. 0,1. auto = none. Empty = no dense blocks; any list overrides."}),
                "sparse_sink": (["auto", "exact_kv_and_rows", "exact_kv", "off"], {"default": "auto", "tooltip": "Sink conditioning of core BlockSparseAttention. auto = exact_kv_and_rows (the long-standing value). Any other choice overrides."}),
                "pass2_chunk_when": (["above 720p", "always"], {"default": "above 720p", "tooltip": "When pass 2 is refined in temporal windows (pass2_chunk_frames). above 720p = only when the pass-2 short side is over 800 px (1080p-class); 720p-class output refines the whole clip in one pass, which is faster with sparse attention because the window overlaps are not recomputed. always = window whenever the clip is longer than pass2_chunk_frames. pass2_chunk_frames 0 = never window."}),
                "pass2_sla_sparsity": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "Pass-2-only sparsity for the sla / vsa / spark-attn methods when sla_enabled is on (spark-attn: topk_ratio = 1 - this). 0 = same as sla_sparsity (the long-standing behaviour). Otherwise 0.5-0.99 (0.95 = keep 5% of key blocks in pass 2) while pass 1 keeps sla_sparsity. Ignored by sol-attn."}),
                "pass2_scheduler": (["same as pass 1"] + list(comfy.samplers.KSampler.SCHEDULERS), {"default": "same as pass 1", "tooltip": "Scheduler for pass 2's tail sigmas (BasicScheduler over round(steps x pass2_denoise) steps at pass2_denoise). 'same as pass 1' = turbo_scheduler (the long-standing behaviour). Applies in Turbo LoRA mode and with a pass-2 LoRA; Flash's own grid tail ignores it."}),
                "pass2_audio": (["pass 2 (refined)", "pass 1"], {"default": "pass 2 (refined)", "tooltip": "Which audio the clip keeps. 'pass 2 (refined)' = the audio pass 2 re-sampled (the long-standing behaviour). 'pass 1' = the pass-1 audio latent is swapped back in after pass 2, so only the video comes from pass 2 (the '10Eros-Max' sample workflow's 'Use first pass audio')."}),
                # --- HyperFlow Flash (GGUF) (appended last so saved workflows keep their widget order) ---
                "hyperflow_flash_file": (_flash_files(), {"default": default_flash_file(_flash_files()), "tooltip": "HyperFlow Flash (GGUF) mode only: the Flash transformer for pass 1: a GGUF build (needs ComfyUI-GGUF) or an INT8 convrot .safetensors build (needs ComfyUI-HyperFlow-Flash >= 1.1.0), from diffusion_models. The default is the INT8 ref2va build when installed, else the Q8_0 GGUF. The extender renders Ref2VA, so pick a ref2va build; an fl2va pick is swapped for its ref2va sibling when installed, otherwise the job stops. The base model input is used for pass 2 only in this mode."}),
                "hyperflow_flash_steps": ("INT", {"default": 6, "min": 4, "max": 8, "step": 2, "tooltip": "HyperFlow Flash (GGUF) mode only: 4 = fastest, 6 = balanced (default), 8 = best quality. Euler, CFG 1, the checkpoint's own sigma grid."}),
                "hyperflow_flash_lora": (["none"] + folder_paths.get_filename_list("loras"), {"default": "none", "tooltip": "HyperFlow Flash (GGUF) mode only: a LoRA applied to the Flash pass-1 model (e.g. the Pika-for-Flash companion of a pikafold checkpoint, h3\\pika_h3_flex_ref2va_for_flash.safetensors). The normal LoRA stack only reaches pass 2."}),
                "hyperflow_flash_lora_strength": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05, "tooltip": "HyperFlow Flash (GGUF) mode only: strength of hyperflow_flash_lora on the Flash pass-1 model."}),
                "handoff_step": (HANDOFF_STEP_OPTIONS, {"default": HANDOFF_STEP_DEFAULT_LABEL, "tooltip": "Pika \u2192 Flash hand-off only: how many of Pika's 6 pass-1 steps run before Flash takes over; the decimal is the noise level left at the hand-off (measured for pdd_nfe 6, simple scheduler, shift 12). With other pdd_nfe values the decimal is approximate, and the step is clamped to pdd_nfe - 1."}),
                # --- Undistilled pass 1 with real CFG (appended after handoff_step, before the clips_in socket) ---
                "pass1_cfg": ("FLOAT", {"default": PASS1_CFG_DEFAULT, "min": 1.0, "max": 20.0, "step": 0.1, "tooltip": "Base + CFG and CFG \u2192 Pika hand-off only: classifier-free guidance scale of the undistilled pass 1. 1.0 = no guidance (the plain positive-only path, no negative encode, no second forward pass). Above 1 every CFG step runs the prompt and the negative_prompt branch, about twice the cost of a step at CFG 1. Pass 2 always runs at CFG 1."}),
                "cfg_steps": ("INT", {"default": CFG_STEPS_DEFAULT, "min": 2, "max": 100, "step": 1, "tooltip": "Base + CFG and CFG \u2192 Pika hand-off only: number of steps of the undistilled schedule (turbo_sampler / turbo_scheduler, no turbo LoRA). In the hand-off mode this is the length of the schedule whose first cfg_handoff_steps steps run."}),
                "negative_prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Base + CFG and CFG \u2192 Pika hand-off only, and only with pass1_cfg above 1: the text of the unconditional branch. It is encoded with the same reference pictures / videos / audio and the same motion context as the positive prompt (so the two branches have the same layout and CFG amplifies only the text difference); it is not rewritten and not bridged. Empty = unconditional on the references alone. Describe what to avoid as plain things (\"blurry, flat lighting, extra fingers\"), not as \"no X\"."}),
                "cfg_handoff_steps": ("INT", {"default": CFG_HANDOFF_STEPS_DEFAULT, "min": 1, "max": 99, "step": 1, "tooltip": "CFG \u2192 Pika hand-off only: how many of the cfg_steps steps run with CFG before Pika takes over (clamped to cfg_steps - 1). Pika then continues on its own pdd_nfe-step grid from the noise level the CFG segment stopped at, with no added noise. Fewer = more of the clip is Pika; more = more undistilled variety and prompt response."}),
                # --- YoYo H3 Temporal State Transport (appended after cfg_handoff_steps, before the clips_in socket) ---
                "tst_enabled": ("BOOLEAN", {"default": True, "tooltip": "YoYo H3 Temporal State Transport (TST, arXiv:2609.08505; needs the ComfyUI-YoYo-H3-TST node): a training-free per-head correction of the frame-to-frame attention, aimed at flicker, identity / outfit drift and implausible motion. Pass 1 only, strongest in the early steps. With SLA on it acts on the dense steps (core's sparse H3 path bypasses it), which are the early ones. Costs a little per attention call. Off = the model is untouched. Workflows and videos made before TST existed load with it off, so they re-render as before."}),
                "tst_tau": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "TST correction strength. 0.2 is the paper setting; 0.5 is usually too strong. 0 = off."}),
                # --- Legacy HyperFlow 8-step (workflows saved before 2026-11-17; appended after tst_tau, before the clips_in socket) ---
                "hyperflow_file": (_hyperflow_files(), {"default": HYPERFLOW_DEFAULT_FILE, "tooltip": "Legacy HyperFlow 8-step (workflows saved before 2026-11-17). Converted HyperFlow build (models/hyperflow), used only in HyperFlow 8-step mode. Full MiniMax-H3 bases need the file without '_pruned'; pruned bases (e.g. Singularity) need the '_pruned' build."}),
                "hyperflow_curve_refit": ("BOOLEAN", {"default": True, "tooltip": "Legacy HyperFlow 8-step (workflows saved before 2026-11-17). HyperFlow 8-step on a pruned base: restore most of the two-time (t, r) conditioning with the bundled curve fit for that exact checkpoint (Singularity ref2va pruned v1.3 is covered). Off = LoRA-only. Ignored on a full base."}),
                "hyperflow_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Legacy HyperFlow 8-step (workflows saved before 2026-11-17). HyperFlow adapter strength. 1.0 is the released model; the curve refit needs 1.0."}),
                "hyperflow_lora_mode": (["bypass", "merge"], {"default": "bypass", "tooltip": "Legacy HyperFlow 8-step (workflows saved before 2026-11-17). HyperFlow LoRA application. bypass (default): computed on top of the model at every step, the reference behaviour. merge: folded into the weights once, so each step costs about the same as the plain model (faster), but merging into quantized (int8) weights can change numerical results. The two small base time projections stay in bypass either way."}),
                "dual_sampling": ("BOOLEAN", {"default": False, "tooltip": "Legacy HyperFlow 8-step (workflows saved before 2026-11-17). HyperFlow 8-step only. Pass 2 becomes the tail of HyperFlow's trained 8-step grid starting at dual_split_step (2 -> 6 steps from sigma 0.9843): the image is generated at the pass-2 size and pass 1 only sets the layout. No pass-2 LoRA is used (pass2_lora is ignored) and pass2_denoise is ignored. Pair it with a small pass 1 (1056x608) and a larger pass 2 (1344x768). Off = the normal refine pass. Ignored in Turbo LoRA mode."}),
                "dual_split_step": ("INT", {"default": 2, "min": 1, "max": 7, "step": 1, "tooltip": "Legacy HyperFlow 8-step (workflows saved before 2026-11-17). Dual sampling: the grid index where pass 2 takes over, so pass 2 runs 8 minus this many steps (2 -> 6 steps, 6 -> 2 steps). Higher = pass 2 changes less of pass 1's image."}),
                "pass1_early_stop": ("BOOLEAN", {"default": False, "tooltip": "Legacy HyperFlow 8-step (workflows saved before 2026-11-17). EXPERIMENTAL, dual sampling only. Pass 1 runs only the first dual_split_step steps instead of all 8; its clean estimate is upscaled and pass 2 re-noises it to the split sigma and continues. Saves most of pass 1, but the 3D latent upscaler was trained on clean latents, so quality is not validated. Off keeps the full 8-step pass 1."}),
                "pass1_steps": ("INT", {"default": 0, "min": 0, "max": 8, "step": 1, "tooltip": "Early stop of pass 1. HyperFlow 8-step (legacy, workflows saved before 2026-11-17), AnyFlow 2.0 and a two-pass pi-H3 (pi-H3 refine as pass 2; not UltraFrame, which already stops at pih3_steps - pih3_refine_tail) only (ignored with dual sampling and in every other mode). 0 = the full pass 1. k: pass 1 stops after k steps of its grid, its clean x0 estimate is upscaled, and the normal pass-2 refine runs on the rest. HyperFlow: k = 1..7 of 8, the refine runs unchanged (same LoRA, windows and denoise). pi-H3: k below pih3_steps (3 for a 3+1 with pih3_steps 4 and pih3_refine_tail 1; k >= pih3_steps is an error). AnyFlow 2.0: k = 1..3 of 4, e.g. 2 for a 2+2 with pass2_denoise 0.5 (pass 2 = the last 2 steps of AnyFlow's grid, re-noised with its own seed). Saves the skipped pass-1 steps."}),
                "chain_memory": (["off", "picture", "context", "picture + context"], {"default": "picture + context", "tooltip": "Carry the state of the scene across a cut-away. picture: the previous clip's last frame that shows the people becomes one extra reference picture with a generic continuity line in the prompt (one picture slot, a face-detection pass per clip). context: the motion context is taken from the latest shot that shows the people, dropping a trailing insert from the previous clip's end (in whole 17-frame steps). picture + context: both (the default for a new node). off turns it off. Workflows saved before this input existed, and API graphs that do not send it, render with it off, so their cached clips stay valid."}),
                # --- pi-H3 (appended after chain_memory, before the time_gate_json socket) ---
                "pih3_base_file": (_pih3_base_files(), {"default": PIH3_BASE_DEFAULT, "tooltip": "Fixed: pi-H3 patches its adapter onto the diffusion model wired into the model input (the UNETLoader), for pass 1, the pi-H3 refine and audio refine. To change the pi-H3 base, load a different file in that node. A file name saved here by an older workflow is ignored."}),
                "pih3_steps": ("INT", {"default": 2, "min": 2, "max": 4, "step": 1, "tooltip": "pi-H3 mode only: 2 or 4 steps (3 for the UltraFrame version only). Picks the adapter (pi_h3_2step_dwd_adapter_int8_convrot / pi_h3_4step_dwd_adapter_int8_convrot) and the pi-Flow schedule (max_raw_t 0.93 / 0.96, final step scale 0.6). Euler, CFG 1. pdd_nfe does not apply."}),
                "pass2_engine": (PASS2_ENGINES, {"default": PASS2_ENGINE_LORA, "tooltip": "Pass-2 refine engine. LoRA refine (default): the base model + the pass-2 LoRA (DMAD), then the video VAE decodes the clip. pi-H3 refine (DWD, no VAE decode): pass 2 is ONE step, the last step of the pi-H3 2-step pi-Flow grid, on the diffusion model wired into the model input + pi_h3_2step_dwd_adapter_int8_convrot with its DWD head kept; the head's pixels are the clip's frames and the video VAE decode is skipped (the audio VAE still decodes the audio; the latent is stored as always, so chaining and caches work). Pass 1 is independent. Needs ComfyUI-piFlow. pass2_denoise, pass2_steps, the pass-2 LoRA and windowed pass 2 do not apply; an X2 final_decode is rejected. upscale only (no Pass 2): pass 1 runs to sigma 0, the latent upscaler (Steppe or the 3D upscaler) takes it to the pass-2 size and the video VAE decodes it: NO pass-2 sampling, no pass-2 model load and no pass-2 text encode (fast draft / preview; with pi-H3 the pass-1 model stays resident between clips). Not combinable with handover_pass1_steps, pass1_steps or dual sampling."}),
                "pih3_refine_steps": ("INT", {"default": 2, "min": 2, "max": 4, "step": 1, "tooltip": "pi-H3 refine only (pass2_engine): which pi-H3 DWD adapter pass 2 runs, 2 or 4 steps (3 for UltraFrame only; UltraFrame 3+1 / 2+1 needs the same value as pih3_steps and tail 1) (pi_h3_2step_dwd_adapter_int8_convrot / pi_h3_4step_dwd_adapter_int8_convrot). Its pi-Flow grid is computed on the shifted pass-2 model: 2-step [0.9938, 0.8653, 0], 4-step [0.9965, 0.9645, 0.8993, 0.6957, 0] on the box."}),
                "pih3_refine_tail": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1, "tooltip": "pi-H3 refine only: pass 2 runs the LAST this-many steps of the refine adapter's grid (1..steps), re-noising the upscaled pass-1 latent to the first sigma of that tail. 2-step/1 = [0.8653, 0]; 4-step/1 = [0.6957, 0]; 4-step/2 = [0.8993, 0.6957, 0]. The DWD head fires once, on the last step."}),
                "diversity_lora": (["none"] + folder_paths.get_filename_list("loras"), {"default": "none", "tooltip": "First-step diversity LoRA (e.g. ReDiverse-Pika-H3-Flex): applied ON TOP of turbo_lora for the first diversity_steps steps of pass 1 only, then the turbo LoRA alone finishes the schedule from that noise level (same seed, no added noise). It restores generation diversity that distillation removes. Turbo LoRA mode only (ignored, with a log line, in every other accel_mode). none = off, and the render is exactly as before. Part of the pass-1 cache key when on."}),
                "diversity_lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Strength of the diversity LoRA (diversity_lora). 1.0 is the author's setting."}),
                "diversity_steps": ("INT", {"default": 1, "min": 1, "max": 7, "step": 1, "tooltip": "How many of the first pass-1 steps run with the diversity LoRA on top of the turbo LoRA (clamped to the turbo step count - 1). 1 is the author's recipe: sigma 1.0 -> 0.973 of the 6-step Pika grid."}),
                # --- Clip caching (appended after diversity_steps, before the time_gate_json socket) ---
                "cache_clips": ("BOOLEAN", {"default": False, "label_on": "Cache clips: ON", "label_off": "Cache clips: OFF", "tooltip": "Cache clips: keep rendered clips on disk (output/MasterExtender_cache) and reuse them on the next run when the inputs match (validated clips, re-rolls, BUST). OFF (default): nothing is reused or kept across runs; the run chains through a scratch folder that is wiped at the start of every run. Read once when the run starts; set it before queueing."}),
                "handover_pass1_steps": ("INT", {"default": 0, "min": 0, "max": 8, "step": 1, "tooltip": "Mid-run handover (Turbo LoRA pass 1 + pi-H3 refine only). 0 = off. N = pass 1 (Pika) runs N steps from sigma 1.0 and stops at the first sigma of pih3_refine_tail's grid (tail 2 of the 4-step grid -> 0.8993, tail 1 -> 0.6957) WITHOUT decoding or cleaning; the pi-H3 refine continues from that still-noisy video+audio latent for the last pih3_refine_tail steps (no re-noising). Pass 1 must be at the pass-2 size (no upscaler). Structure from Pika, detail from pi-H3. Clips chain from the previous clip's DWD pixels re-encoded by the VAE (never the noisy latent). Part of the pass-1 cache key when on."}),
                "pih3_version": (list(PIH3_VERSIONS), {"default": PIH3_VERSION_DEFAULT, "tooltip": "pi-H3 mode and pi-H3 refine: which pi-H3 release runs. 1.0 DWD (default, our adapters so far) / 1.5 DWD: Lakonik's int8 ConvRot DWD adapters (pi_h3[_1_5]_Nstep_dwd_adapter_int8_convrot), frames from the DWD head. 1.5 / 1.0 LoRA (Kijai, VAE decode): Kijai's ComfyUI LoRAs of Lakonik's NON-DWD adapters (loras/pi-H3/minimax_pi_h3[_1_5]_Nstep_fl2va_pruned_rank_64_fp16), no pixel head, the clip is decoded by the video VAE. 1.5 uses the 1.5 schedule (max_raw_t 1.0, final step 0.5: 4-step grid 1.0, 0.968, 0.900, 0.667, 0). UltraFrame DWD (Ref2VA): DWD_Ultraframe.safetensors on the Ref2VA base, 2 / 3 / 4 steps, audio shift 6 (set automatically), closed-loop overlap stabilizer on by default; with pi-H3 refine and the same steps on both passes it runs the early-stop 3+1 / 2+1 two-pass. Part of the pass-1 cache key."}),
                "pih3_recipe": (list(PIH3_RECIPES), {"default": "stock (adapter as shipped)", "tooltip": "Built-in pi-H3 adapter recipe (used when the pih3_adapter_json socket is left unconnected; a wired pih3_adapter_json socket overrides this)."}),
                # --- CodecOPSD reference pictures (appended after pih3_recipe, before the time_gate_json socket) ---
                "ref_image_size": (["match", "max"], {"default": "max", "tooltip": "Size of the reference pictures for the VAE reference latents. max (default): 2048 px short edge (never upscaled), full-detail reference tokens, made affordable by ref_codec_prune; Qwen3-VL still sees the pictures at match size, so only the VAE latents use max. match: each picture is scaled down to the generation's pixel area, as the core node does. Part of the clip cache key when not match."}),
                "ref_codec_prune": ("BOOLEAN", {"default": True, "tooltip": "CodecOPSD (default on): drop the reference-picture tokens an H.264 codec predicts for free (flat and static regions). Kept tokens keep their original position, so the sequence just gets shorter. Pairs with ref_image_size max (also the default). Auto-gated: it only runs with >= 5,000 reference-picture tokens or a reference video, and never prunes small or smooth pictures (portraits) or the continuity frames. Needs bin/codec_reader.exe next to the extender (the render errors out if it is missing); turn it off to render without it. Off = the core behaviour, nothing patched. Part of the clip cache key when on."}),
                # --- tela backend (appended after ref_codec_prune, before the time_gate_json socket) ---
                "render_backend": (tela_engine.RENDER_BACKENDS, {"default": tela_engine.BACKEND_AUTO, "tooltip": "auto (tela, default): Sfumato's tela CLI renders every run it supports and ComfyUI renders the rest. Supported: single-pass (pass 2 off) pi-H3 1.5 DWD 2/4-step, Turbo LoRA and AnyFlow 2.0 with a .safetensors LoRA; presets' ref_codec_prune, chain_memory and the opt_v1_chain recipe are allowed (tela chains through first_frame + references and runs the stock DWD adapter). tela: the same, but a run tela cannot render stops with the reason. comfyui: never use tela. Needs the tela binary (TELA_BIN, PATH, %LOCALAPPDATA%\\tela\\bin or ~/.local/bin). Workflows saved before this input load with auto (tela). Part of the clip cache key when tela renders."}),
                "tela_attn": (tela_engine.TELA_ATTN_MODES, {"default": tela_engine.DEFAULT_TELA_ATTN, "tooltip": "tela only: attention precision. fp4 (default) needs a Blackwell GPU (SM120) and steps down to fp8 on older cards; fp8 and int8 are the wider-compatibility choices. Part of the clip cache key when tela renders."}),
                "tela_spectral_trace": (tela_engine.TELA_SPECTRAL_MODES, {"default": tela_engine.DEFAULT_TELA_SPECTRAL, "tooltip": "tela only (3+ steps): Spectral Tracing (arXiv:2612.12113) coarse-to-fine DCT denoising. balanced (1.4x): 2 coarse + 2 full steps on 4-step pi-H3 (30x52 -> 46x80 at 720p), matching full-res detail and cleaner F1 audio. fast (1.75x): 3 coarse + 1 full step (draft/preview speed, slightly grittier). online (auto): Bayesian Algorithm 1 using calibrated h3-spectral-calib.json. off = full resolution every step. Ignored on 2-step runs. Part of the clip cache key when enabled."}),
                "time_gate_json": ("STRING", {"default": "", "forceInput": True, "tooltip": "Per-frame time-gated LoRA on pass 1 only. Empty = off. {\"lora\": \"h3\\\\action\\\\X.safetensors\", \"other_tokens\": 1.0, \"clips\": {\"0\": [[start_s, end_s, strength], ...]}}: clip index (0-based, clips_json order), spans in that clip's own seconds (0 = first new frame), strength per span. Clips not listed render without the LoRA. other_tokens = the LoRA scale on text and reference tokens; motion-context tokens get 0."}),
                # --- Clips from the H3 Shot Writer (appended last; a socket, so it adds no widget value) ---
                "pih3_adapter_json": ("STRING", {"default": "", "forceInput": True, "tooltip": "pi-H3 adapter experiments (socket, empty = the adapter as shipped). JSON: strength (scales the adapter's LoRA tensors), blocks (\"0-24\" / \"0-9,40-49\": only these transformer blocks get adapter weights, the rest keep the base model's), keep_base_audio_out (keep the base model's audio output layer), keep_base_final_layer, final_layer_mix (0-1: 1 = the adapter's final_layer as shipped, 0 = the base's, between = blend; audio_out excluded), final_layer_mix_parts (subset of adaln_proj, norm, video_out; default all), pre_loras ([[lora, strength], ...] merged into the base before the adapter), block_strength ({'0-24': 0.8}: factor on the adapter LoRA in those blocks), audio_channel_mix ({'k': 256, 'mix': 0}: on the k final-layer channels that feed audio most and video least, blend the adapter's adaln shift/scale toward the base), audio_mod_mix ({'blocks': '0-49', 'mix': 0, 'parts': ['shift','scale','gate']}: blend the adapter's AUDIO-modality block adaln rows toward the base), activation_probe ({'out': 'map.json'}: record per-block mean MLP activations on audio vs video tokens to ComfyUI/output/activation_probe/, pi-H3 pass 1 only, feed-forward chunking off), audio_neuron_mask ({'map': 'map.json', 'top': 0.05, 'ratio_min': 4, 'blocks': '17-49', 'factor': 0}: scale the adapter's LoRA on the audio-dominant MLP neurons of that probe map). Applies to the pi-H3 pass 1 and the pi-H3 refine."}),
                "clips_in": ("STRING", {"forceInput": True, "lazy": True, "tooltip": "The H3 Shot Writer's clips output. Evaluated only when the clip list has no clip with a prompt: then every clip becomes a raw prompt (its shot list, not yet rewritten) with a fixed seed, and the planner (auto_clips) is skipped. With clips in the list it is ignored and the writer does not run. References, per-clip refs, the rewriter and rendering work as for typed clips."}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = (CACHE_TYPE, "INT", "INT", "STRING", "IMAGE")
    RETURN_NAMES = ("cache", "clip_count", "validated_count", "status", "last_frame")
    FUNCTION = "extend"
    CATEGORY = "MiniMax H3 Master"
    OUTPUT_NODE = False

    @classmethod
    def VALIDATE_INPUTS(cls, hyperflow_file=None, final_decode=None, rewrite_reasoning_budget=None, semantic_bridge=None, accel_mode=None,
                        hyperflow_flash_file=None, hyperflow_flash_steps=None, hyperflow_flash_lora=None, turbo_lora=None,
                        pih3_base_file=None, pih3_steps=None, pass2_engine=None, render_backend=None, tela_attn=None, tela_spectral_trace=None,
                        pih3_refine_steps=None, pih3_refine_tail=None, diversity_lora=None, pih3_version=None, pih3_recipe=None):
        # render_backend / tela_attn are appended after ref_codec_prune: an older workflow carries master_ui's "" in those slots, which means the
        # defaults (auto (tela) / fp4). Naming them here skips core's combo check, so unknown non-empty names are rejected below.
        if render_backend not in (None, "") and render_backend not in tela_engine.RENDER_BACKENDS:
            return f"render_backend: '{render_backend}' not in {tela_engine.RENDER_BACKENDS}"
        if tela_attn not in (None, "") and tela_attn not in tela_engine.TELA_ATTN_MODES:
            return f"tela_attn: '{tela_attn}' not in {tela_engine.TELA_ATTN_MODES}"
        if tela_spectral_trace not in (None, "") and tela_spectral_trace not in tela_engine.TELA_SPECTRAL_MODES:
            return f"tela_spectral_trace: '{tela_spectral_trace}' not in {tela_engine.TELA_SPECTRAL_MODES}"
        # pih3_recipe: a retired UltraFrame recipe name (see PIH3_RECIPE_ALIASES) is accepted and resolved to its replacement at run time.
        # Naming the input here skips core's combo check, so unknown non-empty names are rejected below.
        if pih3_recipe not in (None, "") and pih3_recipe not in PIH3_RECIPES and pih3_recipe not in PIH3_RECIPE_ALIASES:
            return f"pih3_recipe: '{pih3_recipe}' not in {list(PIH3_RECIPES)}"
        # accel_mode: API graphs saved before PDD mode was removed still send "PDD 8-step"; normalize_accel_mode maps
        # it to HyperFlow 8-step at run time. Naming it here skips core's combo check, so anything else unknown is rejected.
        if accel_mode is not None and accel_mode not in ACCEL_MODES and not is_legacy_accel_mode(accel_mode):
            return f"accel_mode: '{accel_mode}' not in {ACCEL_MODES}"
        # semantic_bridge: a retired adapter (V1) is accepted and mapped to its replacement at run time. Naming the
        # input here skips core's combo check, so an unknown adapter is rejected below instead.
        if semantic_bridge is not None and semantic_bridge != "none" and semantic_bridge not in SEMANTIC_BRIDGE_RETIRED:
            adapters = _semantic_bridge_adapters()
            if semantic_bridge not in adapters:
                return f"semantic_bridge: '{semantic_bridge}' not in {['none'] + adapters}"
        # rewrite_reasoning_budget was an INT: API graphs (render_clip.py) still send 4096 as a number, which the
        # combo check would reject. Naming it here skips that check; prompt_rewriter.reasoning_budget maps it.
        # The Flash inputs are appended last, so an older workflow can carry master_ui's "" in the file slot: it means the default.
        # turbo_lora is named here only for the hand-off check; naming it skips core's combo check, so repeat it.
        if isinstance(turbo_lora, str) and turbo_lora != "none" and turbo_lora not in folder_paths.get_filename_list("loras"):
            return f"turbo_lora: '{turbo_lora}' not in loras"
        if isinstance(diversity_lora, str) and diversity_lora not in ("", "none") and diversity_lora not in folder_paths.get_filename_list("loras"):
            return f"diversity_lora: '{diversity_lora}' not in loras"
        if normalize_accel_mode(accel_mode) == HANDOFF_ACCEL_MODE and turbo_lora in ("", "none"):
            return "accel_mode: Pika \u2192 Flash hand-off needs a turbo_lora (the Pika LoRA), not none"
        if normalize_accel_mode(accel_mode) == CFG_HANDOFF_ACCEL_MODE and turbo_lora in ("", "none"):
            return "accel_mode: CFG \u2192 Pika hand-off needs a turbo_lora (the Pika LoRA), not none"
        if accel_mode == ANYFLOW2_ACCEL_MODE and turbo_lora in ("", "none"):
            return "accel_mode: AnyFlow 2.0 needs a turbo_lora (the AnyFlow2 checkpoint, e.g. h3\\AnyFlow2-H3-Ref2VA-33B-4step.pt), not none"
        if normalize_accel_mode(accel_mode) in (FLASH_ACCEL_MODE, HANDOFF_ACCEL_MODE):
            if hyperflow_flash_file and hyperflow_flash_file not in _flash_files():
                return f"hyperflow_flash_file: '{hyperflow_flash_file}' not in {_flash_files()}"
            if isinstance(hyperflow_flash_steps, (int, float)) and int(hyperflow_flash_steps) not in FLASH_STEPS:
                return f"hyperflow_flash_steps: {hyperflow_flash_steps!r} not in {list(FLASH_STEPS)}"
            if hyperflow_flash_lora and hyperflow_flash_lora != "none" and hyperflow_flash_lora not in folder_paths.get_filename_list("loras"):
                return f"hyperflow_flash_lora: '{hyperflow_flash_lora}' not in loras"
        # pi-H3 inputs are appended after chain_memory, so an older workflow can carry master_ui's "" in the file slot: it means the default.
        # They are named here (which skips core's combo check), so they are only checked in pi-H3 mode.
        # pih3_version is named here to see which step counts it offers (3 is UltraFrame only); naming it skips core's combo check, so repeat it.
        if pih3_version not in (None, "") and pih3_version not in PIH3_VERSIONS:
            return f"pih3_version: '{pih3_version}' not in {list(PIH3_VERSIONS)}"
        version = pih3_version if pih3_version in PIH3_VERSIONS else PIH3_VERSION_DEFAULT
        version_steps = list(pih3_steps_for(version))
        if normalize_accel_mode(accel_mode) == PIH3_ACCEL_MODE:
            if isinstance(pih3_steps, (int, float)) and not isinstance(pih3_steps, bool) and int(pih3_steps) not in version_steps:
                return f"pih3_steps: {pih3_steps!r} not in {version_steps}"
        # pass2_engine is appended after pih3_steps: "" (master_ui's slot in an older workflow) / None = LoRA refine.
        if pass2_engine not in (None, "") and pass2_engine not in PASS2_ENGINES:
            return f"pass2_engine: '{pass2_engine}' not in {PASS2_ENGINES}"
        if pass2_engine == PASS2_ENGINE_PIH3:
            if final_decode not in (None, "", "standard") and normalize_final_decode(final_decode) != "standard":
                return ("pass2_engine: pi-H3 refine outputs the DWD head's 1x pixels and skips the video VAE decode, so it cannot "
                        f"be combined with final_decode '{final_decode}' (X2 / upscaling decodes). Set final_decode to standard.")
            num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
            if num(pih3_refine_steps) and int(pih3_refine_steps) not in version_steps:
                return f"pih3_refine_steps: {pih3_refine_steps!r} not in {version_steps}"
            if num(pih3_refine_tail):
                refine_steps = int(pih3_refine_steps) if num(pih3_refine_steps) else 2
                if not 1 <= int(pih3_refine_tail) <= refine_steps:
                    return f"pih3_refine_tail: {pih3_refine_tail!r} must be between 1 and pih3_refine_steps ({refine_steps})"
        # hyperflow_file is checked only for the legacy HyperFlow 8-step engine: a Turbo / Flash workflow must never fail
        # because models/hyperflow is empty. "" (a workflow from before HyperFlow existed, or master_ui's slot) = the default.
        if not is_hyperflow_accel_mode(accel_mode) or not hyperflow_file:
            return True
        files = _hyperflow_files()
        if hyperflow_file not in files:
            return (f"hyperflow_file '{hyperflow_file}' is not installed in models/hyperflow. This workflow uses the legacy "
                    "HyperFlow 8-step engine (removed 2026-11-17); reinstall the file or switch accel_mode to Turbo LoRA "
                    "(Pika + DMAD)")
        return True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def check_lazy_status(self, clips_json=None, clips_in=None, unique_id=None, prompt=None, **kwargs):
        """Ask for ``clips_in`` (so the Shot Writer upstream runs) only when it is wired and the clip list has no clip with a prompt."""
        if clips_in is not None or shot_writer.has_prompt(clips_json):
            return []
        wired = ((prompt or {}).get(str(unique_id)) or {}).get("inputs", {}).get("clips_in")
        return ["clips_in"] if isinstance(wired, list) else []

    def extend(
        self,
        model,
        clip,
        vae,
        audio_vae,
        upscaler_model,
        run_mode,
        pass1_resolution,
        pass2_resolution,
        pass2_denoise,
        context_length,
        audio_context_length,
        identity_continuity,
        smart_offload,
        clips_json,
        refs_json,
        unique_id=None,
        prompt=None,
        extra_pnginfo=None,
        pdd_nfe="6",
        attention_backend="comfy kitchen attention",
        accel_mode="Turbo LoRA",
        turbo_lora=PIKA_LORA,
        turbo_lora_strength=1.0,
        turbo_sampler="euler",
        turbo_scheduler="simple",
        sla_enabled=False,
        sla_sparsity=0.9,
        pass2_chunk_frames=124,
        pass2_chunk_overlap=22,
        async_decode="off",
        sparse_method="sla",
        sparse_tau=1.3,
        sparse_start_percent=-1.0,
        sparse_dense_blocks="auto",
        sparse_sink="auto",
        pass2_sla_sparsity=0.0,
        clips_in=None,
        **kwargs,
    ):
        accel_mode, dual_mode, pass2_chunk_frames = resolve_accel_mode(accel_mode, pass2_chunk_frames)
        pack_errors = []
        if accel_mode == HYPERFLOW_ACCEL_MODE:
            _LOG.info("Legacy HyperFlow 8-step engine (retired 2026-11-17) is rendering this workflow as saved: %s%s",
                      kwargs.get("hyperflow_file") or HYPERFLOW_DEFAULT_FILE,
                      ", dual sampling" if dual_mode or kwargs.get("dual_sampling") else "")
        flash_file, flash_steps = FLASH_DEFAULT_FILE, 6
        flash_lora, flash_lora_strength = "none", 1.0
        if accel_mode in (FLASH_ACCEL_MODE, HANDOFF_ACCEL_MODE):
            flash_lora = kwargs.get("hyperflow_flash_lora") or "none"
            strength = kwargs.get("hyperflow_flash_lora_strength")
            flash_lora_strength = float(strength) if isinstance(strength, (int, float)) else 1.0
            flash_steps = check_flash_steps(kwargs.get("hyperflow_flash_steps") or 6)
            pack = flash_pack_module()
            if pack is None:
                raise RuntimeError("HyperFlow Flash needs the ComfyUI-HyperFlow-Flash node pack (and ComfyUI-GGUF for GGUF builds) in custom_nodes: "
                                   "git clone https://github.com/Video-Rebirth/ComfyUI-HyperFlow-Flash, then restart ComfyUI.")
            check_flash_file_supported(pack, kwargs.get("hyperflow_flash_file"))
            flash_file, flash_note = resolve_flash_file(kwargs.get("hyperflow_flash_file"), _flash_files())
            if flash_note:
                _LOG.warning("HyperFlow Flash: %s", flash_note)
            if dual_mode or kwargs.get("dual_sampling") or kwargs.get("pass1_steps"):
                _LOG.warning("HyperFlow Flash: dual sampling and pass1_steps are HyperFlow 8-step features and are ignored")
        if accel_mode == ANYFLOW2_ACCEL_MODE:
            if turbo_lora in (None, "", "none"):
                raise ValueError("AnyFlow 2.0 needs a turbo_lora (the AnyFlow2 checkpoint, e.g. %s); it is none" % ANYFLOW2_LORA)
            missing = anyflow2_missing_nodes()
            if missing:
                # Not an error when tela renders this run (it needs no ComfyUI node pack): raised below if ComfyUI has to.
                pack_errors.append(RuntimeError(f"{ANYFLOW2_INSTALL_HINT} (missing: {', '.join(missing)})"))
        pih3_base, pih3_steps = PIH3_BASE_DEFAULT, 2
        pih3_version = check_pih3_version(kwargs.get("pih3_version") or PIH3_VERSION_DEFAULT)
        # A wired pih3_adapter_json socket wins; otherwise the built-in recipe picked in the pih3_recipe dropdown.
        _adapter_socket = kwargs.get("pih3_adapter_json")
        effective_pih3_adapter_json = resolve_pih3_adapter_json(_adapter_socket, kwargs.get("pih3_recipe"))
        pass2_engine = kwargs.get("pass2_engine") if kwargs.get("pass2_engine") in PASS2_ENGINES else PASS2_ENGINE_LORA
        refine_steps, refine_tail = 2, 1
        pih3_refine = pass2_engine == PASS2_ENGINE_PIH3
        if pih3_refine:
            pack = pih3_pack_module()
            if pack is None or not hasattr(pack, "LakonLabAdapterLoader") or not hasattr(pack, "get_dwd_pixels"):
                raise pih3_missing_pack_error()
            if normalize_final_decode(kwargs.get("final_decode")) != "standard":
                raise ValueError("pass2_engine pi-H3 refine skips the video VAE decode, so final_decode must be standard "
                                 "(an X2 / upscaling final decode needs the VAE decode)")
            pih3_base = pih3_base_name(model)
            refine_steps = check_pih3_steps(kwargs.get("pih3_refine_steps") or 2, pih3_version)
            refine_tail = check_pih3_tail(kwargs.get("pih3_refine_tail") or 1, refine_steps)
            _LOG.info("pi-H3 refine: pass 2 is the last %d step(s) of the %d-step DWD adapter's grid; pass2_denoise, pass2_steps, the pass-2 LoRA and windowed pass 2 are ignored", refine_tail, refine_steps)
        if accel_mode == PIH3_ACCEL_MODE:
            if pih3_pack_module() is None:
                pack_errors.append(pih3_missing_pack_error())
            pih3_base = pih3_base_name(model)
            pih3_steps = check_pih3_steps(kwargs.get("pih3_steps") or 2, pih3_version)
            if dual_mode or kwargs.get("dual_sampling") or kwargs.get("pass1_steps"):
                _LOG.warning("pi-H3: dual sampling and pass1_steps are HyperFlow 8-step features and are ignored")
        handoff_step = HANDOFF_STEP_DEFAULT
        if accel_mode == HANDOFF_ACCEL_MODE:
            if turbo_lora in (None, "", "none"):
                raise ValueError("Pika \u2192 Flash hand-off needs a turbo_lora (the Pika LoRA); it is none")
            handoff_step = clamp_handoff_step(parse_handoff_step(kwargs.get("handoff_step")), int(pdd_nfe))
        pass1_cfg = float(kwargs.get("pass1_cfg", PASS1_CFG_DEFAULT) or PASS1_CFG_DEFAULT)
        cfg_steps = int(kwargs.get("cfg_steps") or CFG_STEPS_DEFAULT)
        negative_prompt = str(kwargs.get("negative_prompt") or "")
        cfg_handoff_steps = int(kwargs.get("cfg_handoff_steps") or CFG_HANDOFF_STEPS_DEFAULT)
        if accel_mode == CFG_HANDOFF_ACCEL_MODE:
            if turbo_lora in (None, "", "none"):
                raise ValueError("CFG \u2192 Pika hand-off needs a turbo_lora (the Pika LoRA); it is none")
            cfg_handoff_steps = clamp_cfg_handoff_steps(cfg_handoff_steps, cfg_steps)
        owner = str(unique_id if unique_id is not None else "master_extender")
        export_profile = None
        for config in (prompt or {}).values():
            if config.get("class_type") != "MiniMaxH3MasterFinalDecode":
                continue
            inputs = config.get("inputs", {})
            if inputs.get("cache") != [owner, 0]:
                continue
            profile = {key: inputs.get(key, default) for key, default in
                       (("codec", "H.264"), ("crf", 17), ("preset", "fast"))}
            if not any(isinstance(value, list) for value in profile.values()):
                export_profile = profile
            break

        # Parse clips configuration
        clips = json.loads(clips_json) if isinstance(clips_json, str) else clips_json
        imported = False
        if isinstance(clips_in, str) and clips_in.strip() and not shot_writer.has_prompt(clips):
            written = shot_writer.import_clips(clips_in)
            if not written:
                raise ValueError("clips_in is not the H3 Shot Writer's clips output (a JSON list of clips with a 'raw' shot list).")
            clips, imported = written, True
            _LOG.info("clips_in: the clip list was empty, imported %d clip(s) from the Shot Writer", len(clips))
        if not isinstance(clips, list) or not clips:
            raise ValueError("Add a clip and enter its prompt before running this project.")

        # External prompt inputs override the panel text for that clip. A changed
        # prompt invalidates the clip so a validated clip is not reused with stale text.
        for index in range(1, 4 + 1):
            external = kwargs.get(f"clip_prompt_{index}")
            if not isinstance(external, str) or not external.strip() or index - 1 >= len(clips):
                continue
            clip_cfg = clips[index - 1]
            if not isinstance(clip_cfg, dict):
                continue
            if clip_cfg.get("prompt", "") != external:
                clip_cfg["prompt"] = external
                clip_cfg["validated"] = False
                clip_cfg["prompt_source"] = f"clip_prompt_{index}"
                # New text from the socket is raw again as far as the rewriter is concerned.
                clip_cfg["prompt_rewritten"] = False
                clip_cfg.pop("prompt_raw", None)
                clip_cfg.pop("rewrite_meta", None)
                clip_cfg.pop("rewrite_text", None)

        if imported:
            _send_plan(owner, clips, range(len(clips)))
            clips_metadata.embed_clips(unique_id, prompt, extra_pnginfo, clips)
            # The clips exist now: the story planner must not plan more of them.
            kwargs["auto_clips"] = 0

        # Parse resolution settings
        w1, h1 = parse_resolution(pass1_resolution, 608, 352)
        # Same 32-px grid as pass 2 (1280x720 -> 1280x736); every older pass-1 size is already a multiple of 32.
        w1, h1 = ((w1 + 31) // 32) * 32, ((h1 + 31) // 32) * 32
        pass2_enabled = not str(pass2_resolution).lower().startswith("off")
        if pass2_enabled:
            w2, h2 = parse_resolution(pass2_resolution, 1344, 768)
        else:
            w2, h2 = w1, h1
        # H3's 2x2 latent patch grid requires pixel dimensions divisible by 32.
        w2, h2 = ((w2 + 31) // 32) * 32, ((h2 + 31) // 32) * 32

        # Collect reference images (up to 9 slots)
        refs = load_reference_images(refs_json)
        for idx in range(1, 10):
            ref_k = f"ref_image_{idx}"
            if f"ref_image_{idx - 1}" not in refs and ref_k in kwargs and kwargs[ref_k] is not None:
                refs[f"ref_image_{idx - 1}"] = kwargs[ref_k]
        # Slot order is <Picture i> order for the text encoder and the rewriter alike.
        refs = dict(sorted(refs.items(), key=lambda item: int(item[0].rsplit("_", 1)[1])))

        # "Fill from story so far" (panel button): the empty clips the panel flagged for this one run are written as raw shot lists from the clips around them, then the
        # run ends like prompts_only (nothing is rewritten, nothing rendered), so the founder reads them before the rewrite. Every other clip is left exactly as it is.
        if any(isinstance(c, dict) and c.get(shot_writer.FILL_FLAG) is True for c in clips):
            filled = shot_writer.fill_empty_clips(
                clips, refs, writer_model=str(kwargs.get("rewrite_writer_model") or ""), thinking_budget=kwargs.get("rewrite_reasoning_budget", "4096"),
                language=str(kwargs.get("e4_language") or "English").strip() or "English", seed=int(kwargs.get("rewrite_seed", 42) or 42),
                say=lambda message: _LOG.info("Fill empty clips: %s", message))
            for clip_cfg in clips:
                if isinstance(clip_cfg, dict):
                    clip_cfg.pop(shot_writer.FILL_FLAG, None)
            if filled:
                _send_plan(owner, clips, filled, fill=True)
            clips_metadata.embed_clips(unique_id, prompt, extra_pnginfo, clips)
            note = (f"filled empty clip(s) {', '.join(str(i + 1) for i in filled)} from the story so far" if filled
                    else "fill from story: no empty clip had a clip with text to continue from; nothing written")
            return self._prompts_only(owner, clips, [note], False)

        # Video / audio references (sockets only): ref_video_N -> <Video k>, soundtracks and
        # standalone audio -> <Audio j>. Keys are 0-based like the pictures, so the core
        # node pairs ref_video_audio_N with ref_video_N.
        def _socket_refs(prefix, count):
            found = {}
            for idx in range(1, count + 1):
                value = kwargs.get(f"{prefix}_{idx}")
                if value is not None:
                    found[f"{prefix}_{idx - 1}"] = value
            return found
        ref_videos = _socket_refs("ref_video", 3)
        ref_video_audios = _socket_refs("ref_video_audio", 3)
        ref_audios = _socket_refs("ref_audio", 3)
        # A VIDEO object straight from Load Video: take its frames (resampled to H3's
        # 24 fps) and, unless a soundtrack socket is wired for it, its own audio.
        for key, value in list(ref_videos.items()):
            if not hasattr(value, "get_components"):
                continue
            comps = value.get_components()
            frames = comps.images
            fps = float(comps.frame_rate) if comps.frame_rate else 24.0
            count = int(frames.shape[0])
            if fps > 0 and abs(fps - 24.0) > 0.25 and count > 1:
                wanted = max(1, int(round(count * 24.0 / fps)))
                index = torch.clamp((torch.arange(wanted, dtype=torch.float64) * (fps / 24.0)).round().long(), 0, count - 1)
                frames = frames[index]
            ref_videos[key] = frames
            audio_key = key.replace("ref_video_", "ref_video_audio_")
            if audio_key not in ref_video_audios and getattr(comps, "audio", None) is not None:
                ref_video_audios[audio_key] = comps.audio
            _LOG.info("%s: VIDEO input -> %d frames at %.3g fps resampled to %d frames at 24 fps%s",
                      key, count, fps, int(frames.shape[0]), ", soundtrack taken from the video" if audio_key in ref_video_audios else "")
        for key in list(ref_video_audios):
            if key.replace("ref_video_audio_", "ref_video_") not in ref_videos:
                _LOG.warning("%s has no matching video; ignored (a standalone sound goes on ref_audio_N)", key)
                ref_video_audios.pop(key)
        if ref_videos or ref_audios:
            _LOG.info("References: %d picture(s), %d video(s) (%d with soundtrack), %d audio",
                      len(refs), len(ref_videos), len(ref_video_audios), len(ref_audios))

        # Built-in prompt rewriter: pending clip prompts become H3 descriptions
        # before anything is rendered; the panel gets the result back.
        rewrite_notes = []
        if str(kwargs.get("rewrite_mode", "off")) != "off":
            def rewrite_progress(stage, message, pct):
                _send_progress(owner, 0, len(clips), stage, message, pct)
            def rewrite_stream(index, clip_id, phase, text, source=""):
                _send_rewrite(owner, index, clip_id, phase, text, source)
            try:
                rewrite_notes = prompt_rewriter.rewrite_clips(
                    clips, refs, kwargs, aspect_text=str(pass2_resolution if pass2_enabled else pass1_resolution),
                    progress_cb=rewrite_progress, stream_cb=rewrite_stream,
                    videos=ref_videos, video_audios=ref_video_audios, audios=ref_audios,
                    plan_cb=lambda planned_clips, positions: _send_plan(owner, planned_clips, positions),
                )
            except BaseException:
                shared_server.close()
                raise
            for note in rewrite_notes:
                _LOG.info("Rewriter: %s", note)
            _send_clips(owner, clips, fields=["prompt", "prompt_raw", "prompt_rewritten", "rewrite_text", "rewrite_meta", "validated"])
            clips_metadata.embed_clips(unique_id, prompt, extra_pnginfo, clips)
        # A model server the Shot Writer left running is the rewriter's to attach to and close; whatever is still held (rewrite off, nothing to write,
        # another model) goes now, before H3 loads or a prompts_only run ends.
        shared_server.close()

        if str(run_mode) == "prompts_only":
            return self._prompts_only(owner, clips, rewrite_notes, imported)

        # Render backend: tela renders every run it supports (default), ComfyUI the rest. Decided after the rewrite, before anything is loaded.
        render_backend = kwargs.get("render_backend") if kwargs.get("render_backend") in tela_engine.RENDER_BACKENDS else tela_engine.BACKEND_AUTO
        tela_attn = kwargs.get("tela_attn") if kwargs.get("tela_attn") in tela_engine.TELA_ATTN_MODES else tela_engine.DEFAULT_TELA_ATTN
        tela_spectral_trace = kwargs.get("tela_spectral_trace") if kwargs.get("tela_spectral_trace") in tela_engine.TELA_SPECTRAL_MODES else tela_engine.DEFAULT_TELA_SPECTRAL
        eff_spectral = tela_engine.effective_spectral_trace(tela_spectral_trace, accel_mode, pih3_steps=pih3_steps, pdd_nfe=pdd_nfe)
        use_tela = False
        if render_backend != tela_engine.BACKEND_COMFYUI:
            tela_ok, tela_why = tela_engine.can_use_tela(
                accel_mode, pass2_enabled, pass2_engine, pih3_version,
                _legacy_int(kwargs.get("pass1_steps"), 0) if pass2_enabled else 0, clips,
                turbo_lora=turbo_lora, turbo_sampler=turbo_sampler, turbo_scheduler=turbo_scheduler,
                diversity_lora=kwargs.get("diversity_lora", "none"), final_decode=kwargs.get("final_decode", "standard") or "standard",
                pih3_steps=pih3_steps, time_gate=kwargs.get("time_gate_json", ""), pih3_adapter_json=_adapter_socket,
                audio_refine_steps=kwargs.get("audio_refine_steps", 0), semantic_bridge=kwargs.get("semantic_bridge", "none"),
                upstream_loras=tela_engine.resolve_upstream_loras(prompt, unique_id),
                pass1_cfg=kwargs.get("pass1_cfg", 1.0) if accel_mode in (CFG_ACCEL_MODE, CFG_HANDOFF_ACCEL_MODE) else 1.0)
            use_tela = tela_engine.use_tela(render_backend, tela_ok, tela_why)
            _LOG.info("Render backend %s: %s (%s)", render_backend, "tela" if use_tela else "ComfyUI", tela_why)
        if not use_tela:
            tela_engine.free_serve_vram()      # a resident tela serve gives its ~30 GiB back before ComfyUI loads anything
        if not use_tela and pack_errors:
            raise pack_errors[0]

        # Clip caching is opt-in: a missing or non-boolean value (an old API graph, master_ui's "" in an old workflow) is OFF.
        # Read once, here.
        cache_clips = kwargs.get("cache_clips") is True
        extender_ids = {str(k) for k, v in (prompt or {}).items() if isinstance(v, dict) and v.get("class_type") == "MiniMaxH3MasterExtender"}
        removed = motion_context_disk.wipe_scratch(extender_ids - {str(unique_id)})
        if removed:
            _LOG.info("Scratch chains of earlier runs removed: %d", len(removed))
        chain_key = _chain_key(clips)
        if cache_clips:
            cache_owner = f"master_v2_{chain_key}"
            _LOG.info(f"Disk cache chain: {cache_owner} (keyed by clip 1's prompt, duration and LoRAs)")
        else:
            cache_owner = motion_context_disk.scratch_owner(unique_id)
            _LOG.info("Cache clips is OFF: every clip is rendered; the chain lives in a scratch folder (%s) wiped at the start of each run", cache_owner)
            if str(run_mode) == "clip_by_clip":
                _LOG.warning("run_mode clip_by_clip continues a chain from the previous run's cache; with Cache clips OFF each run starts "
                             "from clip 1. Turn Cache clips ON, or use full_batch.")
        draft_owner = f"{cache_owner}_draft"
        data_path, manifest_path, manifest = _manifest_for_first(cache_owner, FPS)
        draft_path, draft_manifest_path, draft_manifest = _manifest_for_first(draft_owner, FPS)
        # X2 detail only changes the final clips. The record lives in the chain
        # manifest so Final Decode and every cache-repair path honour it; standard
        # leaves the manifest (and the final-clip cache signature) untouched.
        final_decode = normalize_final_decode(kwargs.get("final_decode"))
        decode_record = None
        if final_decode != "standard":
            load_final_vae(final_decode)
            decode_record = _final_decode_record(FINAL_DECODE_X2, final_decode)
            _LOG.info("Final decode: 2x with %s; guide frames and previews stay at 1x", final_decode)
            if export_profile is not None:
                export_profile = _apply_final_decode_record(export_profile, decode_record)
            if str(async_decode).lower() != "off":
                _LOG.info("Background decode: disabled for X2 detail final decode")
                async_decode = "off"
        if decode_record is not None or manifest.get("final_decode") is not None:
            manifest = set_manifest_final_decode(data_path, manifest_path, decode_record)
        # Only the latent size makes cached clips unusable: every clip continues from
        # the previous clip's latents, so the chain must keep one geometry. Every other
        # setting (LoRAs, turbo/accel, SLA, pass 2, semantic bridge, context lengths,
        # references) applies to the clips rendered from now on and keeps what is on disk.
        # The draft chain holds pass-1 results, which only depend on the pass-1 size: it
        # survives any change to pass 2 (resolution, LoRA, off/on) and the final decode.
        for dp, mp, state, (w, h), resolution in (
                (data_path, manifest_path, manifest, (w2, h2), [int(w1), int(h1), int(w2), int(h2)]),
                (draft_path, draft_manifest_path, draft_manifest, (w1, h1), [int(w1), int(h1)])):
            stored = state.get("chain_resolution")
            geom = state.get("geometry") or {}
            if stored is not None:
                changed = list(stored)[:len(resolution)] != resolution
            else:  # chains from before chain_resolution: judge by the latents on disk
                changed = bool(geom) and not (
                    int(geom.get("video_w", 0)) in (w // 16, -(-w // 16))
                    and int(geom.get("video_h", 0)) in (h // 16, -(-h // 16)))
            if changed:
                if dp == draft_path:
                    _LOG.info(f"Disk cache chain: pass-1 resolution changed to {w1}x{h1}; pass-1 cache dropped, re-rendering from clip 1")
                else:
                    _LOG.info(f"Disk cache chain: output resolution changed to {w2}x{h2}; final clips dropped, pass-1 cache kept")
                state = _truncate_chain(dp, mp, state, 0)
            if state.get("chain_resolution") != resolution:
                state["chain_resolution"] = resolution
                _write_json_atomic(mp, state)
        manifest = _load_manifest_from_paths(data_path, manifest_path)
        # A chain belongs to one backend (and one tela attention): clips are not mixed across a switch, as the fingerprints already say.
        try:
            _fold_opts = json.loads(effective_pih3_adapter_json) if str(effective_pih3_adapter_json or "").strip() else None
        except ValueError:
            _fold_opts = None
        chain_backend = tela_engine.backend_signature(use_tela, tela_attn, f1_audio=use_tela and tela_engine.f1_audio_enabled(accel_mode, pih3_steps),
                                                      dwd_rgb_fold=tela_engine.extract_dwd_rgb_fold(_fold_opts) if use_tela else None,
                                                      upstream_loras=tela_engine.resolve_upstream_loras(prompt, unique_id) if use_tela else (),
                                                      spectral_trace=eff_spectral)
        if (manifest.get("render_backend") or None) != chain_backend:
            if manifest.get("segments"):
                _LOG.info("Disk cache chain: render backend changed (%s -> %s); cached clips dropped, re-rendering from clip 1",
                          manifest.get("render_backend") or "comfyui", chain_backend or "comfyui")
                manifest = _truncate_chain(data_path, manifest_path, manifest, 0)
            manifest = dict(manifest)
            if chain_backend:
                manifest["render_backend"] = chain_backend
            else:
                manifest.pop("render_backend", None)
            _write_json_atomic(manifest_path, manifest)
        draft_manifest = _load_manifest_from_paths(draft_path, draft_manifest_path)
        # Recover interrupted paired writes and removed clips together.
        # The draft chain may run ahead of the final chain (pass-1 results kept while the
        # final clips were dropped); the final chain never runs ahead of it.
        for dp, mp, state, limit in (
                (data_path, manifest_path, manifest,
                 min(len(manifest["segments"]), len(clips)) if use_tela else
                 min(len(manifest["segments"]), len(draft_manifest["segments"]), len(clips))),
                (draft_path, draft_manifest_path, draft_manifest, len(clips))):
            if len(state["segments"]) > limit:
                _truncate_chain(dp, mp, state, limit)
        manifest = _load_manifest_from_paths(data_path, manifest_path)

        # If clips were removed in the UI, truncate disk cache
        if len(manifest.get("segments", [])) > len(clips):
            manifest = _truncate_chain(data_path, manifest_path, manifest, len(clips))

        if use_tela:
            return self._extend_tela(
                owner=owner, unique_id=unique_id, prompt=prompt, extra_pnginfo=extra_pnginfo, clips=clips, run_mode=str(run_mode),
                refs=refs, refs_json=refs_json, ref_videos=ref_videos, ref_video_audios=ref_video_audios, ref_audios=ref_audios,
                size=(w1, h1), data_path=data_path, manifest_path=manifest_path, chain_key=chain_key, export_profile=export_profile,
                accel_mode=accel_mode, pih3_steps=pih3_steps, turbo_lora=turbo_lora, turbo_lora_strength=turbo_lora_strength, turbo_sampler=turbo_sampler,
                pdd_nfe=pdd_nfe, sla_enabled=sla_enabled, sparse_method=sparse_method, sla_sparsity=sla_sparsity, tela_attn=tela_attn,
                tela_spectral_trace=tela_spectral_trace, rewrite_notes=rewrite_notes, semantic_bridge=kwargs.get("semantic_bridge", "none"),
                sparse_start_percent=sparse_start_percent, recipe_json=effective_pih3_adapter_json,
                context_length=context_length, audio_context_length=audio_context_length)

        disk_join = MiniMaxH3MotionContextDiskJoin()

        # Background decode of the previous clip (full_batch only). The manifest
        # is shared, so anything that writes it -- the next clip's disk join,
        # a validated-clip reuse -- must wait for the worker first, and the
        # engine waits before any large sampling pass.
        background = {"worker": None}

        def _finish_background():
            worker = background["worker"]
            if worker is None:
                return None
            background["worker"] = None
            return worker.wait()

        motion_context_disk.clear_dwd_frames()

        # Instantiate the Master Engine
        engine = MasterEngine(
            model=model,
            clip=clip,
            vae=vae,
            audio_vae=audio_vae,
            upscaler_model=upscaler_model,
            turbo_steps=pdd_nfe,
            shift_video=12.0,
            shift_audio=pih3_shift_audio_for(pih3_version) if accel_mode == PIH3_ACCEL_MODE else 3.0,
            attention_backend=attention_backend,
            smart_offload=smart_offload,
            accel_mode=accel_mode,
            turbo_lora=turbo_lora,
            turbo_lora_strength=turbo_lora_strength,
            sampler_name=turbo_sampler,
            scheduler_name=turbo_scheduler,
            sla_enabled=sla_enabled,
            sla_sparsity=sla_sparsity,
            pass2_chunk_frames=pass2_chunk_frames,
            pass2_chunk_overlap=pass2_chunk_overlap,
            pass2_chunk_when=kwargs.get("pass2_chunk_when", "above 720p"),
            sparse_method=sparse_method,
            sparse_tau=sparse_tau,
            hyperflow_file=kwargs.get("hyperflow_file") or HYPERFLOW_DEFAULT_FILE,
            hyperflow_curve_refit=kwargs.get("hyperflow_curve_refit", True),
            hyperflow_strength=kwargs.get("hyperflow_strength", 1.0),
            hyperflow_lora_mode=kwargs.get("hyperflow_lora_mode") or "bypass",
            sparse_start_percent=sparse_start_percent,
            sparse_dense_blocks=sparse_dense_blocks,
            sparse_sink=sparse_sink,
            pass2_sla_sparsity=pass2_sla_sparsity,
            hyperflow_flash_file=flash_file,
            hyperflow_flash_steps=flash_steps,
            hyperflow_flash_lora=flash_lora,
            hyperflow_flash_lora_strength=flash_lora_strength,
            pih3_base_file=kwargs.get("pih3_base_file"),
            pih3_steps=pih3_steps,
            pass2_engine=pass2_engine,
            pih3_refine_steps=refine_steps,
            pih3_refine_tail=refine_tail,
            pih3_version=pih3_version,
            pih3_adapter_json=effective_pih3_adapter_json,
            handoff_step=handoff_step,
            pass1_cfg=pass1_cfg,
            cfg_steps=cfg_steps,
            negative_prompt=negative_prompt,
            cfg_handoff_steps=cfg_handoff_steps,
            background_busy=lambda: background["worker"] is not None and background["worker"].busy(),
            wait_background=lambda: _finish_background(),
        )
        div_lora = kwargs.get("diversity_lora", "none")
        div_lora = div_lora if isinstance(div_lora, str) and div_lora else "none"
        div_strength = kwargs.get("diversity_lora_strength", 1.0)
        div_strength = float(div_strength) if isinstance(div_strength, (int, float)) and not isinstance(div_strength, bool) else 1.0
        div_steps = kwargs.get("diversity_steps", 1)
        div_steps = int(div_steps) if isinstance(div_steps, (int, float)) and not isinstance(div_steps, bool) and int(div_steps) >= 1 else 1
        engine.configure_diversity(div_lora, div_strength, div_steps)
        engine.configure_pass2_lora(
            kwargs.get("pass2_lora", "none"),
            kwargs.get("pass2_lora_strength", 1.0),
            kwargs.get("pass2_lora_mode", "replace engine LoRA"),
            kwargs.get("pass2_steps", 4),
        )
        dual_requested = bool(kwargs.get("dual_sampling", False)) or dual_mode
        dual_active = dual_requested and accel_mode == HYPERFLOW_ACCEL_MODE
        dual_split = _legacy_int(kwargs.get("dual_split_step"), 2)
        engine.configure_dual_sampling(dual_requested, dual_split, bool(kwargs.get("pass1_early_stop", False)))
        engine.configure_pass1_steps(_legacy_int(kwargs.get("pass1_steps"), 0) if pass2_enabled else 0)
        _ho = _legacy_int(kwargs.get("handover_pass1_steps"), 0)
        if _ho > 0 and pass2_engine == PASS2_ENGINE_UPSCALE_ONLY and pass2_enabled:
            raise ValueError(f"handover_pass1_steps={_ho} cannot be combined with pass2_engine '{PASS2_ENGINE_UPSCALE_ONLY}' (a hand-over passes a "
                             "noisy latent to pass 2; upscale-only has no pass 2). Set handover_pass1_steps to 0.")
        if _ho > 0 and (w1, h1) != (w2, h2):
            # A handover hands a NOISY latent to pass 2, so both passes must be the same size (no upscaler on noise).
            # A preset/workflow that left handover_pass1_steps on with a smaller pass 1 runs normally instead of failing.
            _LOG.warning(f"handover_pass1_steps={_ho} ignored: pass 1 {w1}x{h1} differs from pass 2 {w2}x{h2} "
                         "(a handover needs both at the same size); running pass 1 + pass 2 normally")
            _ho = 0
        engine.configure_handover(_ho, pass2_enabled)
        engine.configure_pass2_extras(
            kwargs.get("pass2_scheduler", "same as pass 1"),
            kwargs.get("pass2_audio", "pass 2 (refined)"),
        )
        pass2_audio_p1 = engine.pass2_audio_from_p1 and pass2_enabled
        audio_refine = _audio_refine_signature(
            kwargs.get("audio_refine_steps", 0), kwargs.get("audio_refine_denoise", 0.5),
            kwargs.get("audio_refine_cache", True))
        engine.configure_audio_refine(
            kwargs.get("audio_refine_steps", 0),
            kwargs.get("audio_refine_denoise", 0.5),
            kwargs.get("audio_refine_cache", True),
        )
        # Always one text-encoder pass per clip (founder 2026-10-07; the input was removed). Pass 1 reuses the
        # pass-2 text embedding and only its reference latents are re-encoded at the pass-1 size.
        single_te = True
        engine.single_text_encode = single_te
        ref_image_size = kwargs.get("ref_image_size")
        engine.ref_image_size = ref_image_size if ref_image_size in ("match", "max") else "match"
        engine.ref_codec_prune = kwargs.get("ref_codec_prune") is True
        ref_codec_key = [engine.ref_image_size, True] if engine.ref_codec_prune else ([engine.ref_image_size, False] if engine.ref_image_size != "match" else None)
        bridge = kwargs.get("semantic_bridge", "none")
        if bridge in SEMANTIC_BRIDGE_RETIRED:
            _LOG.info("Semantic bridge %s is retired; using %s", bridge, SEMANTIC_BRIDGE_RETIRED[bridge])
            bridge = SEMANTIC_BRIDGE_RETIRED[bridge]
        engine.configure_semantic_bridge(
            bridge,
            kwargs.get("semantic_bridge_alpha", 0.12),
            kwargs.get("semantic_bridge_match", "per_token"),
        )
        # TST: a new node defaults it on in the UI. A graph made before the input existed renders exactly as it did: a missing
        # tst_enabled (old API prompt) or a non-bool one (old workflow's trailing master_ui "") is OFF.
        tst_on = kwargs.get("tst_enabled", False) is True
        # Chain memory: a missing key (old API prompt) or a value not in the list is OFF; a literal True (older boolean input) is "picture".
        cm_mode = chain_memory.parse_mode(kwargs.get("chain_memory", "off"))
        chain_memory_on = cm_mode != "off"
        cm_picture = chain_memory.uses_picture(cm_mode)
        cm_context = chain_memory.uses_context(cm_mode)
        motion_context_disk.CHAIN_MEMORY = chain_memory_on
        tst_tau_raw = kwargs.get("tst_tau", 0.2)
        tst_tau = float(tst_tau_raw) if isinstance(tst_tau_raw, (int, float)) and not isinstance(tst_tau_raw, bool) else 0.2
        engine.configure_tst(tst_on, tst_tau)
        time_gate_cfg = time_gate_lora.parse_time_gate(kwargs.get("time_gate_json", ""))
        engine.configure_time_gate(time_gate_cfg)

        p1_settings = {
            # pdd_file is inert now but stays in the fingerprint so pass-1 caches written before PDD's removal still hit.
            # The hyperflow entry carries the saved values; at their defaults (every Turbo / Flash workflow since 2026-11-17)
            # it equals the constant that fingerprint used while the inputs were gone.
            "p1_res": [int(w1), int(h1)], "pdd_file": str(kwargs.get("pdd_file", "")), "pdd_nfe": str(pdd_nfe),
            "accel_mode": str(accel_mode), "turbo_lora": str(turbo_lora), "turbo_lora_strength": float(turbo_lora_strength),
            "sampler": str(turbo_sampler), "scheduler": str(turbo_scheduler),
            "attention": str(attention_backend), "sla": [bool(sla_enabled), float(sla_sparsity)],
            "sparse": [str(sparse_method), float(sparse_tau), float(sparse_start_percent), str(sparse_dense_blocks), str(sparse_sink)],
            "hyperflow": [str(kwargs.get("hyperflow_file") or HYPERFLOW_DEFAULT_FILE), bool(kwargs.get("hyperflow_curve_refit", True)),
                          float(kwargs.get("hyperflow_strength", 1.0)), str(kwargs.get("hyperflow_lora_mode") or "bypass")],
            "context": [str(context_length), int(audio_context_length), bool(identity_continuity)],
            "bridge": [str(bridge), kwargs.get("semantic_bridge_alpha", 0.12), str(kwargs.get("semantic_bridge_match", "per_token"))],
            "single_te": bool(single_te),
            "refs": _media_digest([refs, ref_videos, ref_video_audios, ref_audios]),
        }
        if engine.ref_image_size != "match" or engine.ref_codec_prune:
            # Only when not the default, so every clip cached before these inputs existed keeps its fingerprint.
            p1_settings["ref_codec"] = [engine.ref_image_size, bool(engine.ref_codec_prune)]
        if time_gate_cfg:
            # Only when set, so every pass-1 cache written without a time gate keeps its fingerprint.
            p1_settings["time_gate"] = hashlib.sha256(json.dumps(time_gate_cfg, sort_keys=True).encode()).hexdigest()[:16]
        if engine._tst_active():
            # Only when on, so pass-1 caches written with TST off (and before it existed) keep their fingerprint.
            p1_settings["tst"] = [round(engine.tst_tau, 4)]

        if accel_mode == FLASH_ACCEL_MODE:
            # Only in Flash mode, so pass-1 caches of every other mode keep their fingerprint.
            p1_settings["flash"] = [flash_file, flash_steps]
            if flash_lora != "none":
                p1_settings["flash"] += [flash_lora, flash_lora_strength]

        if accel_mode == PIH3_ACCEL_MODE:
            # Only in pi-H3 mode, so pass-1 caches of every other mode keep their fingerprint. The pass-1 step-count and
            # sampler fields do not apply here, so they are taken out of the key: changing them must not re-render the draft.
            p1_settings["pih3"] = [pih3_base, pih3_steps] + ([pih3_version] if pih3_version != PIH3_VERSION_DEFAULT else [])
            p1_settings["pdd_nfe"] = "pi-h3"
            p1_settings["turbo_lora"], p1_settings["turbo_lora_strength"] = "none", 1.0
            p1_settings["sampler"], p1_settings["scheduler"] = "euler", "simple"
            if engine.pih3_audio_first:
                # Only when on, so existing pi-H3 pass-1 caches keep their fingerprint; the audio-first settings change the audio.
                p1_settings["audio_first"] = engine.pih3_audio_first
            if engine.pih3_audio_post:
                # Only when on (existing caches keep their fingerprint); the audio-post settings change the audio.
                p1_settings["audio_post"] = engine.pih3_audio_post

        if accel_mode == HANDOFF_ACCEL_MODE:
            # Only in hand-off mode (the Pika parts are already in the base keys): a different Flash file / steps /
            # LoRA or hand-off step never shares a cached pass 1.
            p1_settings["handoff"] = [flash_file, flash_steps, flash_lora, flash_lora_strength, handoff_step]

        div_entry = diversity_p1_settings(accel_mode, div_lora, div_strength, engine.diversity_steps) if engine._diversity_active() else None
        if div_entry is not None:
            # Only when the diversity LoRA is active, so every pass-1 cache written without it keeps its fingerprint.
            p1_settings["diversity"] = div_entry

        cfg_entry = cfg_pass1_settings(accel_mode, pass1_cfg, cfg_steps, negative_prompt, cfg_handoff_steps)
        if cfg_entry is not None:
            # Only in the undistilled modes, so every other mode keeps its fingerprint. accel_mode is already a base key, so a
            # CFG clip never matches a CFG-1 one; these separate two CFG renders that differ in guidance, steps, negative or hand-off.
            p1_settings["cfg"] = cfg_entry

        p1_settings = with_dual_p1_settings(
            p1_settings, dual_active and pass2_enabled, dual_split, bool(kwargs.get("pass1_early_stop", False)))
        p1_settings = with_pass1_steps_p1_settings(p1_settings, engine.pass1_steps)
        if engine._uf_two_pass_active(pass2_enabled):
            # The UltraFrame early-stop pass-1 latent is a half-denoised x0 estimate: never a clean full pass-1 cache hit.
            p1_settings["uf_two_pass"] = [engine.pih3_steps, engine.pih3_refine_tail]
        if engine.handover_steps > 0:
            # A handover pass-1 latent is still noisy: it must never match a clean pass-1 cache entry (or a different split).
            p1_settings["handover"] = [engine.handover_steps, refine_steps, refine_tail, pih3_base] + (
                [pih3_version] if pih3_version != PIH3_VERSION_DEFAULT else [])

        def clip_p1_settings(index):
            if chain_memory_on and index > 0:
                return {**p1_settings, "chain_memory": f"v1:{cm_mode}"}
            return p1_settings

        clip_pictures = [clip_picture_keys(c, refs, n + 1) for n, c in enumerate(clips)]
        if any(p is not None for p in clip_pictures):
            if str(kwargs.get("rewrite_mode", "off")) != "off":
                _LOG.warning("Per-clip refs: the prompt rewriter still writes every clip against all %d job pictures", len(refs))
            for n, c in enumerate(clips):
                if clip_pictures[n] is not None:
                    _LOG.info("Clip %d: per-clip refs %s -> %d of %d job pictures (<Picture 1..%d> in that order)",
                              n + 1, c.get("refs"), len(clip_pictures[n]), len(refs), len(clip_pictures[n]))

        previous_handle = None
        previous_proxy = None
        draft_handle = None
        previous_draft = None
        last_frame_tensor = torch.zeros([1, h2, w2, 3], dtype=torch.float32)
        memory_frame_tensor = None
        memory_tail_frames = 0
        rendered_count = 0
        validated_count = 0

        _LOG.info(
            f"MiniMax H3 Master Extender starting: {len(clips)} total clips, mode={run_mode}"
        )

        fingerprints = {}
        p1_fingerprints = {}
        previous_fp = None
        previous_p1_fp = None
        unvalidated_any = False

        # Multi-clip single-load text pre-encoding (full_batch with fixed per-clip refs):
        # When clips > 1 and no clip injects a dynamically-generated frame from clip i-1
        # (identity_continuity=False and chain_memory doesn't add a picture), pre-encode all
        # uncached clips while Qwen 32B (25.9 GB) is loaded ONCE, avoiding a ~10s reload per clip.
        preencoded_clips = {}
        if (
            str(run_mode) == "full_batch"
            and len(clips) > 1
            and not identity_continuity
            and not cm_picture
            and os.environ.get("H3_MASTER_PREENCODE_CLIPS", "1") != "0"
        ):
            init_manifest = _load_manifest_from_paths(data_path, manifest_path)
            init_existing = len(init_manifest.get("segments", [])) if init_manifest else 0
            init_stored = _stored_fingerprints(data_path, manifest_path)
            to_preencode = _pending_preencode_indices(
                clips, init_existing, init_stored, audio_refine, single_te,
                pass2_audio_p1, cm_mode, chain_memory_on, ref_codec=ref_codec_key,
            )
            if len(to_preencode) >= 2:
                _LOG.info(
                    "MiniMax H3 Master Extender: pre-encoding %d pending clips in a single text-encoder load pass",
                    len(to_preencode),
                )
                for pre_i in to_preencode:
                    c_cfg = clips[pre_i]
                    preencoded_clips[pre_i] = engine.preencode_clip(
                        clip_index=pre_i,
                        prompt=c_cfg.get("prompt", ""),
                        duration_sec=float(c_cfg.get("duration", 15)),
                        pass1_res=(w1, h1),
                        pass2_res=(w2, h2),
                        ref_images=refs if clip_pictures[pre_i] is None else clip_pictures[pre_i],
                        ref_videos=ref_videos,
                        ref_video_audios=ref_video_audios,
                        ref_audios=ref_audios,
                        pass2_enabled=pass2_enabled,
                        p1_text_size=_nominal_final_size(w1, h1),
                    )

        for i, clip_cfg in enumerate(clips):
            current_manifest = _load_manifest_from_paths(data_path, manifest_path)
            existing_count = len(current_manifest.get("segments", [])) if current_manifest else 0
            is_on_disk = i < existing_count
            is_validated = str(clip_cfg.get("validated", False)).lower() == "true"
            rerolls = str(clip_cfg.get("seed_mode", "fixed")).lower() in ("randomize", "increment", "decrement")

            # A cached clip is reused whenever it was rendered from the same inputs
            # (prompt, duration, LoRAs, seed and every earlier clip), validated or not.
            # A seed mode that changes the seed each run is a re-roll, unless the clip
            # is validated. Validated clips cached before fingerprints existed pass.
            reuse = False
            if is_on_disk and (is_validated or not rerolls):
                try:
                    expected_fp = _clip_fingerprint(previous_fp, clip_cfg, clip_cfg.get("seed", 42), audio_refine, single_te, pass2_audio_p1,
                                                    chain_memory=cm_mode if (chain_memory_on and i > 0) else False, ref_codec=ref_codec_key)
                except (TypeError, ValueError):
                    expected_fp = None
                stored = _stored_fingerprints(data_path, manifest_path)
                stored_fp = stored[i] if i < len(stored) else None
                reuse = bool(expected_fp) and (stored_fp == expected_fp or (is_validated and not stored_fp))
                if is_validated and not reuse:
                    _LOG.warning(
                        f"Clip {i + 1}: marked validated, but the cached clip was rendered from "
                        f"different inputs (prompt, seed, duration, LoRAs or an earlier clip changed) - re-rendering."
                    )
                    clip_cfg["validated"] = False
                    is_validated = False
                    unvalidated_any = True
                elif reuse:
                    fingerprints[i] = expected_fp
                    previous_fp = expected_fp
            elif is_validated:
                _LOG.warning(f"Clip {i + 1} marked validated but not on disk; will re-render.")
                clip_cfg["validated"] = False
                unvalidated_any = True

            # 1. Reuse the cached clip
            if reuse:
                _finish_background()
                expected_p1 = _pass1_fingerprint(previous_p1_fp, clip_cfg, clip_cfg.get("seed", 42), clip_p1_settings(i))
                stored_p1 = _stored_fingerprints(draft_path, draft_manifest_path)
                if i < len(stored_p1) and stored_p1[i] == expected_p1:
                    p1_fingerprints[i] = expected_p1
                    previous_p1_fp = expected_p1
                else:
                    previous_p1_fp = f"unverified-{i}"
                _LOG.info(f"Clip {i + 1}: {'validated, ' if is_validated else ''}unchanged since it was rendered - reusing disk cache")
                result = disk_join.join(
                    samples=None,
                    trim_frames=None,
                    validated=True,
                    run_mode=str(run_mode),
                    fps=float(FPS),
                    previous_cache=previous_handle,
                    unique_id=cache_owner,
                )
                previous_handle = result[0]
                previous_proxy = result[1]
                draft_result = disk_join.join(
                    samples=None, validated=True, run_mode=str(run_mode),
                    fps=float(FPS), previous_cache=draft_handle, unique_id=draft_owner,
                )
                draft_handle, previous_draft = draft_result[:2]
                if identity_continuity:
                    state = _load_manifest_from_paths(data_path, manifest_path)
                    last_frame_tensor = _load_guide_frame(data_path, state["segments"][i])
                    if last_frame_tensor is None:
                        # One-time upgrade for clips saved before guide caching.
                        decoded, _ = _render_one_final_video_segment(
                            data_path, state["segments"], i, vae,
                        )
                        _cache_guide_frame(data_path, manifest_path, state, i, decoded)
                        last_frame_tensor = decoded[-1:].clone()
                        del decoded
                if chain_memory_on:
                    state = _load_manifest_from_paths(data_path, manifest_path)
                    memory_frame_tensor = _load_memory_frame(data_path, state["segments"][i])
                    memory_tail = _load_memory_tail(state["segments"][i])
                    if memory_frame_tensor is None or (cm_context and memory_tail is None):
                        # One-time upgrade for clips saved before memory-frame caching.
                        decoded, _ = _render_one_final_video_segment(
                            data_path, state["segments"], i, vae,
                        )
                        state = _cache_memory_frame(data_path, manifest_path, state, i, decoded)
                        memory_frame_tensor = _load_memory_frame(data_path, state["segments"][i])
                        memory_tail = _load_memory_tail(state["segments"][i])
                        del decoded
                    memory_tail_frames = memory_tail or 0
                validated_count += 1
                continue

            # 2. Check if we should render this clip
            # Drop both suffixes before starting so a failed replacement cannot
            # leave a new draft paired with an old final checkpoint.
            state = _load_manifest_from_paths(data_path, manifest_path)
            if len(state["segments"]) > i:
                _truncate_chain(data_path, manifest_path, state, i)
            _LOG.info(f"Rendering Clip {i + 1}/{len(clips)}: '{clip_cfg.get('prompt', '')[:60]}...'")

            def progress_hook(stage, msg, pct):
                _send_progress(owner, i, len(clips), stage, msg, pct)

            # Resolve seed based on seed_mode
            seed_val = int(clip_cfg.get("seed", 42))
            seed_mode = str(clip_cfg.get("seed_mode", "fixed")).lower()
            if seed_mode == "randomize":
                seed_val = secrets.randbelow(10**14)
                clip_cfg["seed"] = seed_val
            elif seed_mode == "increment":
                seed_val = seed_val + 1
                clip_cfg["seed"] = seed_val
            elif seed_mode == "decrement":
                seed_val = max(0, seed_val - 1)
                clip_cfg["seed"] = seed_val
            clip_fp = _clip_fingerprint(previous_fp, clip_cfg, seed_val, audio_refine, single_te, pass2_audio_p1,
                                        chain_memory=cm_mode if (chain_memory_on and i > 0) else False, ref_codec=ref_codec_key)
            clip_p1_fp = _pass1_fingerprint(previous_p1_fp, clip_cfg, seed_val, clip_p1_settings(i))

            # A pass-1 result rendered from exactly these pass-1 inputs is loaded instead of
            # re-sampled, whatever pass 2 / the final decode did or will do with it.
            cached_p1, cached_trim = None, 0
            draft_state = _load_manifest_from_paths(draft_path, draft_manifest_path)
            stored_p1 = _stored_fingerprints(draft_path, draft_manifest_path)
            if i < len(draft_state["segments"]) and i < len(stored_p1) and stored_p1[i] == clip_p1_fp:
                cached_p1 = _proxy_at(draft_path, draft_state, i)
                cached_trim = int(draft_state["segments"][i].get("trim_frames", 0))
                _LOG.info(f"Clip {i + 1}: PASS 1 LOADED FROM CACHE (pass-1 fingerprint {clip_p1_fp}, {w1}x{h1}); "
                          + (f"running pass 2 at {w2}x{h2} only" if pass2_enabled else "pass 2 is off, decoding the cached pass-1 result"))
            else:
                if i < len(draft_state["segments"]):
                    _LOG.info(f"Clip {i + 1}: pass-1 cache not reusable (stored pass-1 fingerprint "
                              f"{stored_p1[i] if i < len(stored_p1) else None}, wanted {clip_p1_fp}); sampling pass 1")
                state = _load_manifest_from_paths(draft_path, draft_manifest_path)
                if len(state["segments"]) > i:
                    _truncate_chain(draft_path, draft_manifest_path, state, i)

            # Context mode: the next clip continues from the latest shot that shows the people, so the previous clip's trailing
            # insert is cut off the CONTEXT latents only. previous_proxy / previous_draft stay whole (they feed the disk join
            # and the final decode); the clip itself is kept whole and joined exactly as before.
            ctx_latent, ctx_draft = previous_proxy, previous_draft
            engine._uf_ctx_tail = None          # per clip: set only when this clip's context was truncated (see below)
            engine._uf_ctx_truncated = False
            if cm_context and i > 0:
                ctx_latent, cinfo = chain_memory.truncate_context_latent_info(previous_proxy, memory_tail_frames, int(context_length))
                if cinfo["applied"]:
                    # The truncated latent is a new tensor: register the DWD frames that END at its last frame under its key, or the clean
                    # context (the DWD pixels re-encoded, issue #21) would fall back to the raw uncleaned DWD latent.
                    try:
                        trunc_tail = motion_context_disk.register_dwd_truncated_tail(
                            _streams_from_latent(previous_proxy, "previous_proxy")[0], _streams_from_latent(ctx_latent, "ctx_latent")[0],
                            int(cinfo["context_end_frame"]))
                    except Exception as exc:
                        trunc_tail = None
                        _LOG.warning("Clip %d: could not register the truncated DWD tail (%s)", i + 1, exc)
                    if trunc_tail is not None:
                        _LOG.info("Clip %d: pi-H3 context: registered %d truncated DWD tail frames ending at frame %d for chain memory context",
                                  i + 1, int(trunc_tail.shape[0]), int(cinfo["context_end_frame"]))
                        engine._uf_ctx_tail = trunc_tail
                        engine._uf_ctx_truncated = True
                if previous_draft is not None and cinfo["applied"]:
                    ctx_draft = chain_memory.truncate_context_latent(previous_draft, memory_tail_frames, int(context_length))
                _LOG.info("Clip %d: chain memory %s: context from the previous clip's frames up to %d (tail asked %d frames, dropped %d frames = %d latent steps)%s",
                          i + 1, cm_mode, cinfo["context_end_frame"], cinfo["requested"], cinfo["dropped_frames"], cinfo["dropped_steps"],
                          "" if cinfo["applied"] else f"; unchanged: {cinfo['reason']}")
            elif chain_memory_on and i > 0:
                _LOG.info("Clip %d: chain memory %s", i + 1, cm_mode)

            # The 8-bit copy of this clip's DWD pixels is read only by register_dwd_truncated_tail on a LATER clip of THIS run (the registry is
            # cleared when execute() starts and ends, and clip_by_clip stops after this clip): keep it only when such a clip can follow.
            engine.keep_dwd_full_u8 = bool(cm_context and str(run_mode) != "clip_by_clip" and i < len(clips) - 1)
            engine.chain_memory_pick = chain_memory_on and i < len(clips) - 1
            motion_context_disk.EARLY_MEMORY_PICK = None
            # chain_memory picture + 22 frames of motion context already carry the previous clip: also feeding identity_continuity's last frame
            # would put TWO degraded generation k-1 pictures in the reference slots, so the redundant last_frame_guide is dropped.
            _lfg_on = bool(identity_continuity and i > 0)
            if _lfg_on and cm_picture and memory_frame_tensor is not None:
                _LOG.info("Clip %d: chain_memory picture active — suppressing redundant identity_continuity last_frame_guide to avoid double feedback", i + 1)
                _lfg_on = False
            # Render clip through Master Engine
            sampled_latent, _ = engine.render_clip(
                clip_index=i,
                prompt=clip_cfg.get("prompt", ""),
                duration_sec=float(clip_cfg.get("duration", 15)),
                seed=seed_val,
                pass1_res=(w1, h1),
                pass2_res=(w2, h2),
                pass2_denoise=float(pass2_denoise),
                ref_images=refs if clip_pictures[i] is None else clip_pictures[i],
                previous_latent=ctx_latent,
                previous_draft=ctx_draft,
                context_length=str(context_length),
                audio_context_length=int(audio_context_length),
                last_frame_guide=last_frame_tensor if _lfg_on else None,
                memory_frame=memory_frame_tensor if (cm_picture and i > 0) else None,
                progress_cb=progress_hook,
                ref_videos=ref_videos,
                ref_video_audios=ref_video_audios,
                ref_audios=ref_audios,
                pass2_enabled=pass2_enabled,
                cached_pass1=cached_p1,
                cached_trim=cached_trim,
                p1_text_size=_nominal_final_size(w1, h1),
                preencoded=preencoded_clips.pop(i, None),
            )

            motion_context_disk.EARLY_MEMORY_PICK = getattr(engine, "memory_pick", None) if engine.chain_memory_pick else None
            engine.memory_pick = None
            # Save clip to disk cache (the manifest is shared with a running
            # background decode, so that must be finished first).
            _finish_background()
            trim_frames = engine.last_trim_frames
            if cached_p1 is not None:
                draft_result = disk_join.join(
                    samples=None, validated=True, run_mode=str(run_mode),
                    fps=float(FPS), previous_cache=draft_handle, unique_id=draft_owner,
                )
            else:
                draft_result = disk_join.join(
                    samples=engine.last_draft, trim_frames=trim_frames, validated=False,
                    run_mode=str(run_mode), fps=float(FPS), previous_cache=draft_handle,
                    unique_id=draft_owner, computed=(str(run_mode) == "full_batch"),
                )
            draft_handle, previous_draft = draft_result[:2]
            engine.last_draft = None
            p1_fingerprints = {k: v for k, v in p1_fingerprints.items() if k < i}
            p1_fingerprints[i] = clip_p1_fp
            previous_p1_fp = clip_p1_fp
            _store_fingerprints(draft_path, draft_manifest_path, p1_fingerprints)
            join_result = disk_join.join(
                samples=sampled_latent,
                trim_frames=trim_frames,
                validated=False,
                run_mode=str(run_mode),
                fps=float(FPS),
                previous_cache=previous_handle,
                unique_id=cache_owner,
                computed=(str(run_mode) == "full_batch"),
            )
            previous_handle = join_result[0]
            previous_proxy = join_result[1]
            fingerprints = {k: v for k, v in fingerprints.items() if k < i}
            fingerprints[i] = clip_fp
            previous_fp = clip_fp
            _store_fingerprints(data_path, manifest_path, fingerprints)
            progress_hook("decode", f"Clip {i + 1} - Decoding and caching preview...", 0.9)
            more_clips_pending = any(
                not bool(c.get("validated", False)) for c in clips[i + 1:]
            )
            go_async = (
                str(run_mode) == "full_batch" and more_clips_pending
                and not chain_memory_on
                and _async_decode_allowed(async_decode, vae, sampled_latent)
            )
            if go_async:
                # The next clip only needs the last frame as its identity guide;
                # take it from the latent tail now and decode the rest while
                # the next clip encodes and drafts.
                video_latent = _streams_from_latent(sampled_latent, "samples")[0]
                last_frame_tensor = decode_guide_frame(vae, video_latent)
                del video_latent
                background["worker"] = _DecodeWorker(
                    lambda idx=i: cache_full_batch_ref2va_segment(
                        data_path, manifest_path, idx, vae, audio_vae, FPS,
                        export_profile=export_profile,
                    ),
                    label=f"clip {i + 1}",
                )
                progress_hook("done", f"Clip {i + 1} sampled; decoding in background", 1.0)
            else:
                motion_context_disk.DECODE_ALLOW_RECLAIM = True
                # Pick the memory frame only when a later clip in this job will use it (the reuse path builds it on demand
                # if the chain is extended later), so the last clip pays no face-detection pass.
                motion_context_disk.CHAIN_MEMORY = chain_memory_on and i < len(clips) - 1
                state, _ = cache_full_batch_ref2va_segment(
                    data_path, manifest_path, i, vae, audio_vae, FPS,
                    export_profile=export_profile,
                )
                last_frame_tensor = _load_guide_frame(data_path, state["segments"][i])
                if chain_memory_on:
                    memory_frame_tensor = _load_memory_frame(data_path, state["segments"][i])
                    memory_tail_frames = _load_memory_tail(state["segments"][i]) or 0
                progress_hook("done", f"Clip {i + 1} completed!", 1.0)
            motion_context_disk.EARLY_MEMORY_PICK = None
            rendered_count += 1

            # In clip_by_clip mode: stop after rendering the first pending clip so user can validate!
            if str(run_mode) == "clip_by_clip":
                _LOG.info(f"Clip-by-clip mode: paused after rendering Clip {i + 1} for user validation.")
                break

        _finish_background()
        # Re-apply after any background decode rewrote the manifest.
        motion_context_disk.clear_dwd_frames()
        _store_fingerprints(data_path, manifest_path, fingerprints)
        _store_fingerprints(draft_path, draft_manifest_path, p1_fingerprints)
        status_msg = f"Rendered {rendered_count} clip(s), reused {validated_count}/{len(clips)} from cache"
        if rewrite_notes:
            status_msg += " | " + "; ".join(rewrite_notes)
        _send_clips(owner, clips, fields=["seed", "validated"] if unvalidated_any else ["seed"], chain=chain_key)
        clips_metadata.embed_clips(unique_id, prompt, extra_pnginfo, clips)
        return (
            previous_handle,
            len(clips),
            validated_count,
            status_msg,
            last_frame_tensor,
        )

    def _extend_tela(self, *, owner, unique_id, prompt, extra_pnginfo, clips, run_mode, refs, refs_json, ref_videos, ref_video_audios,
                     ref_audios, size, data_path, manifest_path, chain_key, export_profile, accel_mode, pih3_steps, turbo_lora,
                     turbo_lora_strength, turbo_sampler, pdd_nfe, sla_enabled, sparse_method, sla_sparsity, tela_attn, rewrite_notes, semantic_bridge="none",
                     sparse_start_percent=-1.0, recipe_json="", tela_spectral_trace=tela_engine.DEFAULT_TELA_SPECTRAL, context_length="22",
                     audio_context_length=0):
        """Render the pending clips with the tela CLI and store each as a decoded chain segment (no ComfyUI model is loaded).

        The clip loop mirrors the ComfyUI path: a clip rendered from the same inputs is reused, the first miss and everything after it
        re-renders (clip_by_clip: that one clip). Several pending clips go to ONE warm tela process as a storyboard; the batch is cut into
        exact per-clip files so every clip keeps its own cache entry, fingerprint and last frame.
        """
        w, h = size
        f1_audio = tela_engine.f1_audio_enabled(accel_mode, pih3_steps)
        # The recipe (dropdown or socket; a wired socket never reaches tela, see can_use_tela) says whether the token-gated video MLP and the
        # RGB fold are wanted; they are only SENT when the running tela reports the capability, so an older tela.exe renders as before.
        try:
            recipe_opts = json.loads(recipe_json) if str(recipe_json or "").strip() else None
        except ValueError:
            recipe_opts = None
        chain_stab = tela_engine.tela_chain_stab_enabled(accel_mode)
        dwd_fold = tela_engine.extract_dwd_rgb_fold(recipe_opts)
        clip_loras_notes = []
        upstream_loras = tela_engine.resolve_upstream_loras(prompt, unique_id, notes=clip_loras_notes)
        eff_spectral = tela_engine.effective_spectral_trace(tela_spectral_trace, accel_mode, pih3_steps=pih3_steps, pdd_nfe=pdd_nfe)
        # Motion context (true multi-frame chaining) needs tela serve: the CLI has no context-video. A resident tela that predates the
        # capability renders with first_frame, so it must not invalidate caches that never used motion context.
        wanted_mctx = tela_engine.motion_context_wanted(context_length)
        sig_mctx = wanted_mctx if tela_engine.serve_enabled() else 0
        live_caps = tela_engine.live_serve_capabilities()
        if sig_mctx and live_caps is not None and tela_engine.motion_context_enabled(context_length, live_caps) == 0:
            sig_mctx = 0
        # split_b46_lora / x0 context (opt_v1_chain*): counted in the cache signature only when the running tela can honour them.
        # can_use_tela guarantees pi-H3 1.5 DWD.
        split_b46_path = tela_engine.split_b46_lora_path(accel_mode, tela_engine.PIH3_VERSION_15, pih3_steps, recipe_opts)
        sig_sb46 = bool(split_b46_path) and (live_caps is None or live_caps.get("pih3_split_b46") is True)
        sig_x0 = bool(sig_mctx) and accel_mode == tela_engine.PIH3_ACCEL_MODE and isinstance(recipe_opts, dict) \
            and recipe_opts.get("context_source") == "x0_prev" \
            and (live_caps is None or tela_engine.x0_context_enabled(accel_mode, recipe_opts, live_caps))
        backend = tela_engine.backend_signature(True, tela_attn, f1_audio=f1_audio, dwd_rgb_fold=dwd_fold, upstream_loras=upstream_loras,
                                                spectral_trace=eff_spectral, motion_context=sig_mctx,
                                                audio_context=int(audio_context_length or 0) if sig_mctx else 0,
                                                split_b46=sig_sb46, x0_context=sig_x0)
        tela_bin = tela_engine.find_tela_bin()
        ffmpeg = motion_context_disk._find_ffmpeg()
        models_root = tela_engine.resolve_comfyui_models_root()
        checkpoint = tela_engine.resolve_checkpoint_name(prompt, unique_id)
        text_encoder = tela_engine.resolve_text_encoder_name(prompt, unique_id)
        _LOG.info("tela backend: %d clip(s) at %dx%d, checkpoint %s, text encoder %s, attention %s. tela chains clips through %s + references "
                  "and runs the stock DWD adapter (F1 audio fix %s): it does not apply chain_memory, identity_continuity, ref_codec_prune, TST%s.",
                  len(clips), w, h, checkpoint, text_encoder or "(tela default)", tela_attn,
                  "motion_context=%df (when the running tela reports it; first_frame otherwise)" % sig_mctx if sig_mctx else "first_frame",
                  "on" if f1_audio else "off",
                  ", semantic_bridge (%s)" % semantic_bridge if semantic_bridge not in (None, "", "none") else "")

        if eff_spectral != tela_engine.TELA_SPECTRAL_OFF:
            _LOG.info("tela: Spectral Tracing %s", eff_spectral)
        if upstream_loras:
            _LOG.info("tela: forwarding %d upstream LoRA(s): %s", len(upstream_loras),
                      ", ".join(f"{name} x{strength:g}" for name, strength in upstream_loras))
        for note in clip_loras_notes:
            _LOG.warning("tela: %s", note)

        def fingerprint(previous, clip_cfg, seed):
            return _clip_fingerprint(previous, clip_cfg, seed, None, True, False, chain_memory=False, ref_codec=None, backend=backend)

        fingerprints, previous_fp = {}, None
        reused, pending_start, unvalidated_any = [], None, False
        for i, clip_cfg in enumerate(clips):
            state = _load_manifest_from_paths(data_path, manifest_path)
            on_disk = i < len(state.get("segments", []))
            is_validated = str(clip_cfg.get("validated", False)).lower() == "true"
            rerolls = str(clip_cfg.get("seed_mode", "fixed")).lower() in ("randomize", "increment", "decrement")
            reuse = False
            if on_disk and (is_validated or not rerolls):
                try:
                    expected = fingerprint(previous_fp, clip_cfg, clip_cfg.get("seed", 42))
                except (TypeError, ValueError):
                    expected = None
                stored = _stored_fingerprints(data_path, manifest_path)
                stored_fp = stored[i] if i < len(stored) else None
                reuse = bool(expected) and (stored_fp == expected or (is_validated and not stored_fp))
                if is_validated and not reuse:
                    _LOG.warning(f"Clip {i + 1}: marked validated, but the cached clip was rendered from different inputs "
                                 "(prompt, seed, duration or an earlier clip changed) - re-rendering.")
                    clip_cfg["validated"] = False
                    unvalidated_any = True
                elif reuse:
                    fingerprints[i] = previous_fp = expected
            elif is_validated:
                _LOG.warning(f"Clip {i + 1} marked validated but not on disk; will re-render.")
                clip_cfg["validated"] = False
                unvalidated_any = True
            if not reuse:
                pending_start = i
                break
            reused.append(i)
            _LOG.info(f"Clip {i + 1}: unchanged since it was rendered - reusing disk cache")

        if reused:
            state = _load_manifest_from_paths(data_path, manifest_path)
            segments = [dict(x) for x in state["segments"]]
            for i in reused:
                segments[i]["validated"] = True
                segments[i].pop("computed", None)
            state = dict(state)
            state["segments"] = segments
            _write_json_atomic(manifest_path, state)

        rendered = 0
        if pending_start is not None:
            pending = list(range(pending_start, len(clips) if run_mode != "clip_by_clip" else pending_start + 1))
            state = _load_manifest_from_paths(data_path, manifest_path)
            if len(state["segments"]) > pending_start:
                _truncate_chain(data_path, manifest_path, state, pending_start)
            jobs = []
            for i in pending:
                clip_cfg = clips[i]
                seed_val = int(clip_cfg.get("seed", 42))
                seed_mode = str(clip_cfg.get("seed_mode", "fixed")).lower()
                if seed_mode == "randomize":
                    seed_val = secrets.randbelow(10**14)
                elif seed_mode == "increment":
                    seed_val += 1
                elif seed_mode == "decrement":
                    seed_val = max(0, seed_val - 1)
                if seed_mode in ("randomize", "increment", "decrement"):
                    clip_cfg["seed"] = seed_val
                if i != pending_start and str(clip_cfg.get("validated", False)).lower() == "true":
                    _LOG.warning(f"Clip {i + 1} marked validated but its cached clip was dropped with the clip before it; re-rendering.")
                    clip_cfg["validated"] = False
                    unvalidated_any = True
                previous_fp = fingerprint(previous_fp, clip_cfg, seed_val)
                fingerprints[i] = previous_fp
                jobs.append({"prompt": str(clip_cfg.get("prompt", "")), "duration": float(clip_cfg.get("duration", 15)), "seed": seed_val,
                             "index": i})
                _LOG.info("tela: clip %d/%d, %.3g s, seed %d", i + 1, len(clips), jobs[-1]["duration"], seed_val)

            work = tela_engine.new_work_dir(motion_context_disk._ensure_cache_root())
            try:
                ref_paths = tela_engine.resolve_picture_paths(refs_json, refs, work / "refs")
                for job in jobs:
                    clip_cfg = clips[job["index"]]
                    job["refs"] = tela_engine.picture_list(ref_paths, clip_cfg) if clip_cfg.get("refs") is not None else None
                    if clip_cfg.get("refs") is not None:
                        _LOG.info("Clip %d: per-clip refs %s -> %d of %d job pictures", job["index"] + 1, clip_cfg.get("refs"), len(job["refs"]), len(ref_paths))
                media = tela_engine.resolve_media_refs(refs_json, ref_videos, ref_video_audios, ref_audios, work / "refs", ffmpeg)
                flags = (tela_engine.mode_flags(accel_mode, pih3_steps=pih3_steps, turbo_lora=turbo_lora, turbo_lora_strength=turbo_lora_strength,
                                                turbo_sampler=turbo_sampler, pdd_nfe=pdd_nfe, checkpoint_name=checkpoint, resolve_lora=_resolve_lora_path,
                                                f1_audio=f1_audio,
                                                video_mlp=tela_engine.video_mlp_enabled(accel_mode, pih3_steps, recipe_opts),
                                                dwd_rgb_fold=dwd_fold, split_b46_lora=split_b46_path)
                         + tela_engine.upstream_lora_flags(upstream_loras, checkpoint_name=checkpoint, resolve_lora=_resolve_lora_path)
                         + tela_engine.quant_flags(checkpoint, models_root, tela_attn, text_encoder)
                         + tela_engine.spark_flags(sla_enabled, sparse_method, sla_sparsity, sparse_start_percent)
                         + tela_engine.spectral_flags(tela_spectral_trace, accel_mode, pih3_steps=pih3_steps, pdd_nfe=pdd_nfe))
                first_frame_png = None
                if pending_start > 0:
                    previous = _load_manifest_from_paths(data_path, manifest_path)["segments"][pending_start - 1]
                    guide = _load_guide_frame(data_path, previous)
                    if guide is not None:
                        first_frame_png = tela_engine.save_frame_png(guide, work / "first_frame.png")
                    else:
                        _LOG.warning("Clip %d: the cached clip before it has no last frame; tela starts it without a first_frame", pending_start + 1)
                prev_ctx_mp4 = prev_ctx_pcm = None
                if sig_mctx and pending_start > 0:
                    # resume: tela continues from the cached clip before it (its blob is already trimmed + stabilized)
                    try:
                        previous = _load_manifest_from_paths(data_path, manifest_path)["segments"][pending_start - 1]
                        if isinstance(previous.get("decoded_mp4_blob"), dict):
                            prev_ctx_mp4 = work / "prev_ctx.mp4"
                            motion_context_disk._copy_blob_to_file(data_path, previous["decoded_mp4_blob"], prev_ctx_mp4)
                        cached_audio = motion_context_disk._load_cached_decoded_audio(data_path, previous) if prev_ctx_mp4 else None
                        if cached_audio is not None:
                            wave = cached_audio["waveform"].detach().to(device="cpu", dtype=torch.float32)[0]
                            if wave.shape[0] == 2:
                                prev_ctx_pcm = work / "prev_ctx.f32"
                                wave.t().contiguous().numpy().astype("<f4").tofile(str(prev_ctx_pcm))
                    except Exception as exc:
                        _LOG.warning("Clip %d: cannot extract the cached clip before it as motion context (%s); falling back to first_frame",
                                     pending_start + 1, exc)
                        prev_ctx_mp4 = prev_ctx_pcm = None
                current = {"i": pending_start}

                def progress_hook(stage, message, pct):
                    if stage == "shot":
                        current["i"] = min(len(clips) - 1, pending_start + int(message.split()[1].split("/")[0]) - 1)
                    _send_progress(owner, current["i"], len(clips), stage, message, pct)

                results = tela_engine.render_pending_rich(
                    tela_bin, ffmpeg, serve=tela_engine.get_serve_manager() if tela_engine.serve_enabled() else None, jobs=jobs, work_dir=work / "render", models_root=models_root, first_frame_png=first_frame_png,
                    settings={"checkpoint": checkpoint, "width": w, "height": h, "flags": flags, "pictures": list(ref_paths.values()),
                              "media_refs": media, "text_encoder": text_encoder, "chain_stab": chain_stab,
                              "accel_mode": accel_mode, "recipe_opts": recipe_opts,
                              "context_length": int(wanted_mctx), "audio_context_length": int(audio_context_length or 0)},
                    progress_hook=progress_hook, context_video_mp4=prev_ctx_mp4, context_audio_pcm=prev_ctx_pcm)
                for job, result in zip(jobs, results):
                    i = job["index"]
                    info = result.get("media_info") or {}
                    # A motion-context clip arrives already stabilized and trimmed of its overlap (video AND PCM): trim_frames stays 0.
                    _send_progress(owner, i, len(clips), "decode", f"Clip {i + 1} - caching the decoded clip...", 0.9)
                    store_predecoded_mp4_segment(
                        data_path, manifest_path, i, result["mp4"], float(FPS), export_profile=export_profile, trim_frames=0, validated=False,
                        computed=(run_mode == "full_batch"), video_passthrough=True, media_info=result.get("media_info"),
                        last_frame_png=result.get("last_frame_png"), audio_pcm_f32=result.get("audio_pcm_f32"),
                        audio_pcm_rate=info.get("sample_rate") or None)
                    _store_fingerprints(data_path, manifest_path, fingerprints)
                    rendered += 1
                    _send_progress(owner, i, len(clips), "done", f"Clip {i + 1} completed!", 1.0)
            finally:
                shutil.rmtree(work, ignore_errors=True)
            if run_mode == "clip_by_clip":
                _LOG.info(f"Clip-by-clip mode: paused after rendering Clip {pending_start + 1} for user validation.")

        state = _load_manifest_from_paths(data_path, manifest_path)
        segments = state.get("segments", [])
        _store_fingerprints(data_path, manifest_path, fingerprints)
        last_frame = _load_guide_frame(data_path, segments[-1]) if segments else None
        if last_frame is None:
            last_frame = torch.zeros([1, h, w, 3], dtype=torch.float32)
        spectral_note = f", spectral {eff_spectral}" if eff_spectral != tela_engine.TELA_SPECTRAL_OFF else ""
        status_msg = f"Rendered {rendered} clip(s) via tela ({tela_engine.effective_attn(tela_attn)}{spectral_note}), reused {len(reused)}/{len(clips)} from cache"
        if rewrite_notes:
            status_msg += " | " + "; ".join(rewrite_notes)
        handle = _make_handle(data_path, manifest_path, state, run_mode, stop=bool(run_mode == "clip_by_clip" and rendered), status=status_msg,
                              next_index=len(segments))
        _send_clips(owner, clips, fields=["seed", "validated"] if unvalidated_any else ["seed"], chain=chain_key)
        clips_metadata.embed_clips(unique_id, prompt, extra_pnginfo, clips)
        return (handle, len(clips), len(reused), status_msg, last_frame)

    def _prompts_only(self, owner, clips, rewrite_notes, imported):
        """run_mode prompts_only: the clips and their prompts are written (panel, saved metadata) and nothing is loaded or rendered.

        ``cache`` and ``last_frame`` are blocked: Final Decode (which needs a cache to decode) and anything fed by the last frame are skipped by ComfyUI
        instead of failing on an empty chain, and the run ends with no error. The counts and the status string are real values.
        """
        _send_clips(owner, clips, fields=["prompt", "prompt_raw", "prompt_rewritten", "rewrite_text", "rewrite_meta", "validated", "seed"])
        status_msg = f"prompts only: {len(clips)} clips written, nothing rendered"
        if not rewrite_notes:
            status_msg += " (rewrite_mode is off: raw prompts only)"
        else:
            status_msg += " | " + "; ".join(rewrite_notes)
        _LOG.info(status_msg)
        return (_blocked(), len(clips), 0, status_msg, _blocked())


def _resolve_lora_path(name):
    """The absolute file of a LoRA picked in a loras dropdown (tela takes a path), else the name as it is."""
    try:
        return folder_paths.get_full_path("loras", name) or str(name)
    except Exception:
        return str(name)


def _pending_preencode_indices(
    clips,
    existing_count,
    stored_fps,
    audio_refine,
    single_te,
    pass2_audio_p1,
    cm_mode,
    chain_memory_on,
    ref_codec=None,
):
    """Return clip indices that will NOT be reused from disk cache in this run.
    Once any clip misses the cache, all subsequent clips will also re-render because
    their upstream chain fingerprint changes."""
    prev_fp = None
    for i, clip_cfg in enumerate(clips):
        is_on_disk = i < existing_count
        is_validated = str(clip_cfg.get("validated", False)).lower() == "true"
        rerolls = str(clip_cfg.get("seed_mode", "fixed")).lower() in ("randomize", "increment", "decrement")
        reuse = False
        if is_on_disk and (is_validated or not rerolls):
            try:
                expected_fp = _clip_fingerprint(
                    prev_fp, clip_cfg, clip_cfg.get("seed", 42), audio_refine, single_te, pass2_audio_p1,
                    chain_memory=cm_mode if (chain_memory_on and i > 0) else False, ref_codec=ref_codec,
                )
            except (TypeError, ValueError):
                expected_fp = None
            stored_fp = stored_fps[i] if i < len(stored_fps) else None
            reuse = bool(expected_fp) and (stored_fp == expected_fp or (is_validated and not stored_fp))
            if reuse:
                prev_fp = expected_fp
        if not reuse:
            return list(range(i, len(clips)))
    return []


def _blocked():
    """An output that stops every node fed by it from running, without an error (comfy_execution's ExecutionBlocker; None = no message)."""
    try:
        from comfy_execution.graph_utils import ExecutionBlocker
    except ImportError:  # a ComfyUI too old to have it: an empty value is the next best thing
        return None
    return ExecutionBlocker(None)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3MasterExtender": MiniMaxH3MasterExtender,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3MasterExtender": "MiniMax H3 Master Extender",
}
