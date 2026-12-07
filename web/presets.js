// Engine presets for the panel's Preset dropdown. One entry per preset: add a row here and it appears.
// `values` are real widget values; the dropdown itself is never serialized, only these widgets are.
const PIKA = "h3\\pika_h3_flex_ref2va_comfy_bf16.safetensors";
const DMAD = "h3\\minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors";

// ReDiverse (first-step diversity LoRA) is OPT-IN (founder 2026-12-03): every preset sets diversity_lora "none", so picking a
// preset always gives it OFF. Pick h3\\rediverse_pika_h3_flex_ft_comfyui.safetensors in diversity_lora afterwards to turn it on
// (the dropdown then shows Custom).

// pih3_recipe (the Master node's built-in pi-H3 adapter recipe dropdown): every preset sets it, so picking a preset always resets it.
const NO_RECIPE = "stock (adapter as shipped)";
const AUDIO_POST = "1.5 DWD 4-step \u00b7 Audio-Post 384p CFG4 + balanced look (recommended)";
const AUDIO_POST_FAST = "1.5 DWD 4-step \u00b7 Audio-Post 320p 8-step CFG4 + balanced look (fast)";

// UltraFrame DWD (Ref2VA) (2026-12-07). The audio shift (6 for UltraFrame, 3 for everything else) is derived from pih3_version by the node,
// so it needs no widget and switching to another preset resets it. The Ref2VA base, refine steps / tail and the refine engine are set
// by every UltraFrame preset; leaving UltraFrame resets the ones the other presets do not set (see presetValuesToApply).
const UF = "UltraFrame DWD (Ref2VA)";
const UF_BASE = "minimax_h3_ref2va_pruned_int8_convrot.safetensors";
const REFINE = "pi-H3 refine (DWD, no VAE decode)";
const UF_LMS = "h3_upscaler_lms_v0.1.safetensors";
const UF_STOCK = "UltraFrame \u00b7 stock (Ref2VA, overlap stab)";
const UF_MERGE = "UltraFrame \u00b7 70/30 pi-H3 1.5 action merge (blocks 0-45)";
const UF_MERGE_AP = "UltraFrame \u00b7 70/30 pi-H3 1.5 action merge + Audio-Post 320p 8-step CFG4";
const UF_SPARSE = { sla_enabled: true, sparse_method: "sol-attn", sparse_tau: 1, sparse_start_percent: 0, sparse_dense_blocks: "0, 1", sparse_sink: "exact_kv_and_rows" };
const UF_COMMON = { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: UF, pih3_base_file: UF_BASE, accel_mode: "pi-H3 (FL2VA adapter)", ...UF_SPARSE };
const UF_SINGLE = { ...UF_COMMON, pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine" };
const UF_TWO_PASS = { ...UF_COMMON, pass1_resolution: "608x352 (16:9)", pass2_resolution: "1280x720", pass2_engine: REFINE, upscaler_model: UF_LMS, pih3_refine_tail: 1 };
// What leaving an UltraFrame preset puts back (widgets the non-UltraFrame presets do not set themselves).
export const UF_EXIT_RESETS = { pih3_base_file: "minimax_h3_fl2va_pruned_int8_convrot.safetensors", pih3_refine_steps: 2, pih3_refine_tail: 1, pass2_engine: "LoRA refine" };

// sol-attn on both passes, tuned on CHOODI c35 (founder 2026-11-30): tau 1.3 and no dense blocks saved 4.8 s per clip
// (85.9 -> 81.1 s) with no measurable detail loss vs piFlow's tau 1.0 / dense blocks 0,1. Start / sink stay piFlow's (auto).
const SOL = { sla_enabled: true, sparse_method: "sol-attn", sparse_tau: 1.3, sparse_dense_blocks: "" };
export const MASTER_PRESETS = [
    {
        id: "pih3_15_dwd_single_4_720_audiopost",
        group: "primary",
        label: "pi-H3 1.5 \u00b7 Best Audio (384p 12-step CFG4) \u00b7 ~110 s",
        hint: "Best audio quality. Single-pass 720p pi-H3 1.5 DWD 4-step video (sol-attn tau 1.3), then Audio-Post re-samples the audio on the undistilled base at CFG 4 against the finished clip shrunk to 384x224 and swaps it in; video untouched. Slowest of the four pi-H3 presets, cleanest voice and sound. Needs ComfyUI-H3-AudioRefine; pick the base in pih3_base_file. ~110 s per 15 s 720p clip (RTX 5090).",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 DWD", accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL, pih3_recipe: AUDIO_POST },
    },
    {
        id: "standard_sol",
        group: "primary",
        label: "Standard \u00b7 Pika + DMAD + Sol \u00b7 ~84 s",
        hint: "Standard (Pika 6 steps + DMAD refine) with piFlow's sol-attn on both passes: tau 1.0, no dense start, dense blocks 0,1, exact sink. CHOODI c35: 83.8 s vs 79.1 s with SLA, whole-frame detail 27.4 vs 23.4; the only arm that followed the prompt's quilt beat. (tau 1.3 / no dense blocks / auto start measured 80.2 s but detail 23.5, back to SLA's.)",
        values: {
            diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
            accel_mode: "Turbo LoRA",
            turbo_lora: PIKA,
            turbo_lora_strength: 1,
            pdd_nfe: "6",
            turbo_sampler: "euler",
            turbo_scheduler: "simple",
            pass2_lora: DMAD,
            pass2_lora_mode: "replace engine LoRA",
            pass2_steps: 4,
            pass2_denoise: 0.25,
            pass1_resolution: "608x352 (16:9)",
            pass2_resolution: "1280x720",
            pass2_chunk_frames: 124,
            pass2_engine: "LoRA refine",
            sla_enabled: true,
            sparse_method: "sol-attn",
            sparse_tau: 1,
            sparse_start_percent: 0,
            sparse_dense_blocks: "0, 1",
            sparse_sink: "exact_kv_and_rows",
        },
    },
    {
        id: "pika_single_4_720",
        group: "primary",
        label: "Pika \u00b7 Single-Pass 720p (4-step, tau 1.6) \u00b7 ~95 s",
        hint: "Pika H3 flex ref2va LoRA straight at 1280x720 (rendered 1280x736), 4 steps, euler / simple, ONE pass, with sol-attn tau 1.6 (fast, no dense blocks): no DMAD refine, no upscaler, standard video VAE decode. The faster 4-step sibling of Pika Single-Pass 6-step; it chains cleanly without pi-H3's join-by-join degradation. The model input is the UNET Pika runs on. ReDiverse stays off unless you pick it in diversity_lora.",
        values: {
            diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
            accel_mode: "Turbo LoRA",
            turbo_lora: PIKA,
            turbo_lora_strength: 1,
            pdd_nfe: "4",
            turbo_sampler: "euler",
            turbo_scheduler: "simple",
            pass1_resolution: "1280x720 (16:9)",
            pass2_resolution: "off (pass 1 only)",
            pass2_engine: "LoRA refine",
            ...SOL, sparse_tau: 1.6,
        },
    },
    {
        id: "pih3_15_dwd_single_4_720_fast_audiopost",
        group: "primary",
        label: "pi-H3 1.5 \u00b7 Fast Audio (320p 8-step CFG4) \u00b7 ~95 s",
        hint: "Faster Audio-Post. Same single-pass 720p pi-H3 1.5 video as Best Audio but sol-attn tau 1.6 and a lighter audio pass (320x192, 8 steps): ~15 s quicker, slightly less clean audio and a small quiet-floor trade-off on long 30 s fight chains. Needs ComfyUI-H3-AudioRefine. ~95 s per 15 s 720p clip (RTX 5090).",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 DWD", accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL, sparse_tau: 1.6, pih3_recipe: AUDIO_POST_FAST },
    },
    {
        id: "pih3_15_dwd_single_4_720",
        group: "primary",
        label: "pi-H3 1.5 \u00b7 Stock Audio (no audio-post) \u00b7 ~88 s",
        hint: "Stock audio, no Audio-Post pass. Single-pass 720p pi-H3 1.5 DWD 4-step (sol-attn tau 1.3); the audio is whatever the 4-step adapter produces. Use when you do not need the cleaner Audio-Post voice. Pick the base in pih3_base_file; a wired pih3_adapter_json recipe still overrides. ~88 s per 15 s 720p clip (RTX 5090).",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 DWD", pih3_recipe: NO_RECIPE, accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL },
    },
    {
        id: "pih3_15_dwd_single_4_720_fast",
        group: "primary",
        label: "pi-H3 1.5 \u00b7 Stock Audio Fast (tau 1.6, no audio-post) \u00b7 ~81 s",
        hint: "Fastest pi-H3 1.5 preset: stock audio (no Audio-Post) with sol-attn tau 1.6, ~7 s quicker than Stock Audio at a small quiet-floor trade-off on long 30 s fight chains. Pick the base in pih3_base_file. ~81 s per 15 s 720p clip (RTX 5090).",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 DWD", pih3_recipe: NO_RECIPE, accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL, sparse_tau: 1.6 },
    },
    {
        id: "uf_70_30_full720",
        group: "primary",
        label: "UltraFrame + 1.5 (70/30) \u00b7 Single-Pass 720p (4-step) \u00b7 ~100 s",
        hint: "UltraFrame DWD (Ref2VA) 4-step at 1280x720, ONE pass, with 30 % of pi-H3 1.5's action adapter merged into blocks 0-45 (attn + mlp LoRA deltas only; adaln, blocks 46-49, pixel refiner and audio_out stay UltraFrame). Audio shift 6 is automatic; closed-loop overlap stabilizer on. Needs DWD_Ultraframe.safetensors and the Ref2VA base. ~100 s per 15 s 720p clip.",
        values: { ...UF_SINGLE, pih3_recipe: UF_MERGE },
    },
    {
        id: "uf_70_30_3p1",
        group: "primary",
        label: "UltraFrame + 1.5 (70/30) \u00b7 Fast 3+1 720p \u00b7 ~72 s",
        hint: "UltraFrame 3+1: pass 1 runs 3 of 4 steps at 608x352, the x0 estimate goes through the 3D latent upscaler (h3_upscaler_lms), and the same hot model finishes the last step at 1280x720 (DWD pixels). 70/30 pi-H3 1.5 action merge on blocks 0-45. Audio shift 6 automatic. ~72 s per 15 s 720p clip.",
        values: { ...UF_TWO_PASS, pih3_steps: 4, pih3_refine_steps: 4, pih3_recipe: UF_MERGE },
    },
    {
        id: "uf_70_30_3p1_audiopost",
        group: "primary",
        label: "UltraFrame + 1.5 (70/30) \u00b7 Fast 3+1 + Audio-Post \u00b7 ~85 s",
        hint: "As Fast 3+1 plus Audio-Post (320x192, 8 steps, CFG 4): the audio is re-sampled on the undistilled base against the finished clip and swapped in; video untouched. Needs ComfyUI-H3-AudioRefine. ~85 s per 15 s 720p clip.",
        values: { ...UF_TWO_PASS, pih3_steps: 4, pih3_refine_steps: 4, pih3_recipe: UF_MERGE_AP },
    },
    {
        id: "standard",
        group: "other",
        label: "Standard \u00b7 Pika + DMAD (SLA, no Sol) \u00b7 ~70 s",
        hint: "Pika H3 flex ref2va LoRA, 6 steps, euler / simple; DMAD refiner, replace mode, 1 refine step (pass2_steps 4 x denoise 0.25). About 65-71 s per 15 s 720p clip.",
        values: {
            diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
            accel_mode: "Turbo LoRA",
            turbo_lora: PIKA,
            turbo_lora_strength: 1,
            pdd_nfe: "6",
            turbo_sampler: "euler",
            turbo_scheduler: "simple",
            pass2_lora: DMAD,
            pass2_lora_mode: "replace engine LoRA",
            pass2_steps: 4,
            pass2_denoise: 0.25,
            pass1_resolution: "608x352 (16:9)",
            pass2_resolution: "1280x720",
            pass2_chunk_frames: 124,
            pass2_engine: "LoRA refine",
            sparse_method: "sla",
        },
    },
    {
        id: "pika_single_720",
        group: "other",
        label: "Pika \u00b7 Single-Pass 720p (6-step, no DMAD) \u00b7 ~155 s",
        hint: "Pika H3 flex ref2va LoRA straight at 1280x720 (rendered 1280x736), 6 steps, euler / simple, ONE pass: no DMAD refine, no upscaler, standard video VAE decode. Structure, action and detail all from Pika at full size (founder 2026-12-03). The model input is the UNET Pika runs on. ReDiverse stays off unless you pick it in diversity_lora.",
        values: {
            diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
            accel_mode: "Turbo LoRA",
            turbo_lora: PIKA,
            turbo_lora_strength: 1,
            pdd_nfe: "6",
            turbo_sampler: "euler",
            turbo_scheduler: "simple",
            pass1_resolution: "1280x720 (16:9)",
            pass2_resolution: "off (pass 1 only)",
            pass2_engine: "LoRA refine",
            sparse_method: "sla",
        },
    },
    {
        id: "pih3_15_lora_single_4_720",
        group: "other",
        label: "pi-H3 1.5 LoRA (Kijai 4-step, VAE decode) \u00b7 ~95 s",
        hint: "ONE pass at 1280x720, Kijai's ComfyUI LoRA of Lakonik's NON-DWD pi-H3 1.5 4-step adapter on the FL2VA base; the video VAE decodes the clip (no DWD head, so chained clips condition on a clean latent). 1.5 schedule 1.0, 0.968, 0.900, 0.667, 0. Pick the base in pih3_base_file.",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 LoRA (Kijai, VAE decode)", pih3_recipe: NO_RECIPE, accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL },
    },
    {
        id: "pih3_15_lora_single_2_720",
        group: "other",
        label: "pi-H3 1.5 LoRA (Kijai 2-step, VAE decode) \u00b7 ~62 s",
        hint: "As the 1.5 4-step LoRA preset with the 2-step LoRA (grid 1.0, 0.857, 0).",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 LoRA (Kijai, VAE decode)", pih3_recipe: NO_RECIPE, accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 2, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL },
    },
    {
        id: "uf_stock_3p1",
        group: "other",
        label: "UltraFrame \u00b7 Pure 3+1 720p (Ref2VA) \u00b7 ~65 s",
        hint: "UltraFrame as shipped (no merge), 3+1 two-pass: 3 of 4 steps at 608x352, 3D latent upscale, last step at 1280x720. Overlap stabilizer on. ~65 s per 15 s 720p clip.",
        values: { ...UF_TWO_PASS, pih3_steps: 4, pih3_refine_steps: 4, pih3_recipe: UF_STOCK },
    },
    {
        id: "uf_stock_2p1",
        group: "other",
        label: "UltraFrame \u00b7 Pure 2+1 720p (3-step, fastest) \u00b7 ~60 s",
        hint: "UltraFrame as shipped on its 3-step schedule, 2+1 two-pass: 2 of 3 steps at 608x352, 3D latent upscale, last step at 1280x720. Fastest UltraFrame preset. ~60 s per 15 s 720p clip.",
        values: { ...UF_TWO_PASS, pih3_steps: 3, pih3_refine_steps: 3, pih3_recipe: UF_STOCK },
    },
];

export const CUSTOM_PRESET_ID = "custom";

export const PRESET_SEPARATOR_LABEL = "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 Other / legacy presets \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500";

// Dropdown items in display order: Custom (if nothing matched), primary presets, a separator, then other/legacy presets.
export function presetSelectEntries(matched, presets = MASTER_PRESETS) {
    const primary = presets.filter((p) => p.group !== "other");
    const other = presets.filter((p) => p.group === "other");
    return [
        ...(matched ? [] : [{ id: CUSTOM_PRESET_ID, label: "Custom" }]),
        ...primary,
        ...(other.length && primary.length ? [{ separator: true, label: PRESET_SEPARATOR_LABEL }] : []),
        ...other,
    ];
}

// The widget values to write when `target` is picked while `previous` (the preset the widgets matched, or null) was showing:
// leaving an UltraFrame preset first puts back the widgets the target does not set itself, then the target's own values.
export function presetValuesToApply(previous, target) {
    const leavingUf = previous && previous.values.pih3_version === UF && target.values.pih3_version !== UF;
    return { ...(leavingUf ? UF_EXIT_RESETS : {}), ...target.values };
}

const same = (a, b) => (typeof b === "number" ? Number(a) === b : typeof b === "boolean" ? a === b : String(a) === String(b));

// getValue(name) -> the widget's current value. Returns the first preset whose every listed value matches, else null.
export function matchPreset(getValue, presets = MASTER_PRESETS) {
    for (const p of presets) {
        if (Object.entries(p.values).every(([name, want]) => {
            const have = getValue(name);
            return have !== undefined && have !== null && same(have, want);
        })) return p;
    }
    return null;
}
