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

const PIH3_REFINE = "pi-H3 refine (DWD, no VAE decode)";
// sol-attn on both passes, tuned on CHOODI c35 (founder 2026-11-30): tau 1.3 and no dense blocks saved 4.8 s per clip
// (85.9 -> 81.1 s) with no measurable detail loss vs piFlow's tau 1.0 / dense blocks 0,1. Start / sink stay piFlow's (auto).
const SOL = { sla_enabled: true, sparse_method: "sol-attn", sparse_tau: 1.3, sparse_dense_blocks: "" };
// The Standard pass-1 values; the pi-H3 refine presets differ only in the pass-2 engine (the pass-2 LoRA widgets are ignored there).
const PIKA_PASS1 = {
    accel_mode: "Turbo LoRA",
    turbo_lora: PIKA,
    turbo_lora_strength: 1,
    pdd_nfe: "6",
    turbo_sampler: "euler",
    turbo_scheduler: "simple",
    pass1_resolution: "608x352 (16:9)",
    pass2_resolution: "1280x720",
};


// Full pi-H3 (founder 2026-11-30): pi-H3 on BOTH passes with piFlow's sol-attn recipe. Pass 2 runs the SAME adapter as pass 1,
// so one patched model serves both passes. Sol values = piFlow workflows/pi-H3-DWD.json (the engine forces them for pi-H3 anyway).
const PIH3_FULL = {
    accel_mode: "pi-H3 (FL2VA adapter)",
    // hyb25 prism17 base (founder 2026-12-01): single pass 720p on c35 / demon huntress gave saturation 11.2 / 19.6 vs Pika's
    // 12.0 / 18.8 (stock FL2VA: 14.2 / 21.6), invented fight speech 14 s vs 25 s, more detail, same speed.
    pih3_base_file: "minimax_h3_hyb25_prism17_int8.safetensors",
    pass1_resolution: "608x352 (16:9)",
    pass2_resolution: "1280x720",
    pass2_engine: PIH3_REFINE,
    ...SOL,  // tau 1.3, no dense blocks: c35 2-step both passes 71.9 -> 62.8 s, single pass 720p 74.5 -> 68.2 s, detail held
};

export const MASTER_PRESETS = [
    {
        id: "pih3_15_dwd_single_4_720_audiopost",
        group: "primary",
        label: "pi-H3 1.5 DWD 4-step \u00b7 720p + Sol + Audio-Post 384p CFG4 (recommended)",
        hint: "One click: the single-pass 720p pi-H3 1.5 DWD 4-step preset (sol-attn tau 1.3) with the built-in 'Audio-Post 384p CFG4 + balanced look' recipe in pih3_recipe: the video comes from the 4-step pass, then the audio is sampled on the undistilled base at CFG 4 against the finished clip shrunk to 384x224 (frozen KV cache) and swapped in, video untouched. Needs ComfyUI-H3-AudioRefine. Pick the base in pih3_base_file (FL2VA pruned int8). Measured ~22 s audio-post, ~105-110 s per 15 s 720p clip. A wired pih3_adapter_json socket overrides the recipe.",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 DWD", accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL, pih3_recipe: AUDIO_POST },
    },
    {
        id: "pih3_15_dwd_single_4_720_fast_audiopost",
        group: "primary",
        label: "pi-H3 1.5 DWD 4-step \u00b7 720p + Sol fast (tau 1.6) + Audio-Post 320p 8-step CFG4 (fastest)",
        hint: "The Audio-Post preset above with sol-attn tau 1.6 (faster video pass; slight quiet-floor trade-off on long 30 s fight chains) and the lighter built-in 'Audio-Post 320p 8-step CFG4 + balanced look (fast)' recipe: 320x192, 8 steps. Measured ~95 s per 15 s 720p clip, ~13 s audio-post, because both int4 KV slots fit in VRAM on a 32 GB GPU. Needs ComfyUI-H3-AudioRefine.",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 DWD", accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL, sparse_tau: 1.6, pih3_recipe: AUDIO_POST_FAST },
    },
    {
        id: "pih3_15_dwd_single_4_720",
        group: "primary",
        label: "pi-H3 1.5 DWD 4-step · single pass 720p + Sol",
        hint: "ONE pass at 1280x720 (rendered 1280x736), pi-H3 1.5 4-step DWD adapter on the FL2VA base; DWD frames, no video VAE decode; sol-attn (tau 1.3). Pick the base in pih3_base_file (FL2VA pruned int8). Connect a 'MiniMax H3 pi-H3 Recipe' node to pih3_adapter_json: 'Audio-Post 384p CFG4 + balanced look (recommended)' for the cleanest audio, 'Audio-First CFG4 + balanced look' (cheaper, audio before video) or 'opt_v2' for the weight-edit route.",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 DWD", pih3_recipe: NO_RECIPE, accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL },
    },
    {
        id: "pih3_15_dwd_single_4_720_fast",
        group: "primary",
        label: "pi-H3 1.5 DWD 4-step · single pass 720p + Sol fast (tau 1.6)",
        hint: "Faster variant of the pi-H3 1.5 DWD 4-step single-pass 720p preset using sol-attn tau 1.6 (~82-83 s per 15 s clip vs ~88 s at tau 1.3; slight quiet-floor trade-off on long 30 s fight chains). Pick the base in pih3_base_file and connect the 'Audio-Post 384p CFG4 + balanced look (recommended)' recipe (or 'Audio-First' / 'opt_v2') to pih3_adapter_json.",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 DWD", pih3_recipe: NO_RECIPE, accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL, sparse_tau: 1.6 },
    },
    {
        id: "pika_single_720",
        group: "primary",
        label: "Pika · single pass 720p",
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
        id: "standard_sol",
        group: "primary",
        label: "Standard · Pika + DMAD + Sol",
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
        id: "standard",
        group: "other",
        label: "Standard · Pika + DMAD",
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
        id: "pih3_15_lora_single_4_720",
        group: "other",
        label: "pi-H3 1.5 4-step LoRA (Kijai) · single pass 720p + Sol",
        hint: "ONE pass at 1280x720, Kijai's ComfyUI LoRA of Lakonik's NON-DWD pi-H3 1.5 4-step adapter on the FL2VA base; the video VAE decodes the clip (no DWD head, so chained clips condition on a clean latent). 1.5 schedule 1.0, 0.968, 0.900, 0.667, 0. Pick the base in pih3_base_file.",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 LoRA (Kijai, VAE decode)", pih3_recipe: NO_RECIPE, accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL },
    },
    {
        id: "pih3_15_lora_single_2_720",
        group: "other",
        label: "pi-H3 1.5 2-step LoRA (Kijai) · single pass 720p + Sol",
        hint: "As the 1.5 4-step LoRA preset with the 2-step LoRA (grid 1.0, 0.857, 0).",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.5 LoRA (Kijai, VAE decode)", pih3_recipe: NO_RECIPE, accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 2, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL },
    },
    {
        id: "pika_pih3_refine_4",
        group: "other",
        label: "Pika + pi-H3 refine 4-step + Sol",
        hint: "Pika pass 1 as Standard; pass 2 is the last 2 steps of the pi-H3 4-step DWD grid (starts at sigma 0.8993, close to the DMAD refine strength), pixels from the DWD head, no video VAE decode.",
        values: {
            diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
            ...PIKA_PASS1,
            pass2_engine: PIH3_REFINE,
            pih3_refine_steps: 4,
            pih3_refine_tail: 2,
            pih3_base_file: "minimax_h3_hyb25_prism17_int8.safetensors",  // pinned (founder 2026-12-01); c35: = FL2VA within noise
            ...SOL,
        },
    },
    {
        id: "pika_pih3_refine_2",
        group: "other",
        label: "Pika + pi-H3 refine 2-step + Sol",
        hint: "Pika pass 1 as Standard; pass 2 is the last step of the pi-H3 2-step DWD grid, and the DWD head's pixels replace the video VAE decode; sol-attn on both passes (piFlow's recipe on the refine). Founder's pick on CHOODI c35 (2026-11-30): pi-H3's detail without its crunch. Sol tau 1.3, no dense blocks: ~81 s per 15 s 720p clip, ~+38% whole-frame detail over Standard.",
        values: {
            diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
            ...PIKA_PASS1,
            pass2_engine: PIH3_REFINE,
            pih3_refine_steps: 2,
            pih3_refine_tail: 1,
            pih3_base_file: "minimax_h3_hyb25_prism17_int8.safetensors",  // pinned (founder 2026-12-01); c35: = FL2VA within noise
            ...SOL,
        },
    },
    {
        id: "pika720_pih3_refine_4_same",
        group: "other",
        label: "Pika 720p + pi-H3 refine 4-step · no upscale + Sol",
        hint: "Structure from Pika, detail from pi-H3, no upscaling anywhere (founder 2026-12-02). Pass 1 = Pika straight at 1280x720; pass 2 = the LAST step of the pi-H3 4-step DWD grid (sigma 0.6957 -> 0) on the SAME 720p latent: the 3D latent upscaler is skipped because the sizes match. Frames from the DWD head. Raise pih3_refine_tail to 2 (sigma 0.8993) for more pi-H3 detail at more risk to faces/edges. Base for the refine = pih3_base_file (prism17 hybrid pinned).",
        values: {
            diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
            ...PIKA_PASS1,
            pass1_resolution: "1280x720 (16:9)",
            pass2_resolution: "1280x720",
            pass2_engine: PIH3_REFINE,
            pih3_refine_steps: 4,
            pih3_refine_tail: 1,
            pih3_base_file: "minimax_h3_hyb25_prism17_int8.safetensors",
            ...SOL,
        },
    },
    {
        id: "pika2_pih3_2_handover_720",
        group: "other",
        label: "Pika 2 + pi-H3 2 \u00b7 handover 720p + Sol",
        hint: "Mid-run handover (founder 2026-12-03): Pika runs only its first 2 steps (sigma 1.0 -> 0.8993), is NOT decoded or cleaned, and its noisy video+audio latent goes straight into the pi-H3 4-step adapter, which runs the last 2 steps of its grid (0.8993 -> 0.6957 -> 0) from exactly that noise level. No re-noising, no upscaler, 1280x720 throughout; frames from the DWD head. Structure (layout, motion, action) from Pika, detail from pi-H3.",
        values: {
            diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
            ...PIKA_PASS1,
            pass1_resolution: "1280x720 (16:9)",
            pass2_resolution: "1280x720",
            pass2_engine: PIH3_REFINE,
            pih3_refine_steps: 4,
            pih3_refine_tail: 2,
            handover_pass1_steps: 2,
            pih3_base_file: "minimax_h3_hyb25_prism17_int8.safetensors",
            ...SOL,
        },
    },
    {
        id: "pih3_single_4_720",
        group: "other",
        label: "pi-H3 4-step · single pass 720p + Sol",
        hint: "ONE pass, the pi-H3 4-step DWD adapter straight at 1280x720 (rendered 1280x736), no pass 2; DWD frames, no video VAE decode; sol-attn. The base model is NOT set by this preset: pick it in pih3_base_file (FL2VA pruned int8 = founder's stock-4 pick, 2026-12-02). For the audio fix, connect a 'MiniMax H3 pi-H3 Recipe' node to pih3_adapter_json.",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE, accel_mode: "pi-H3 (FL2VA adapter)", pih3_steps: 4, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine", ...SOL },
    },
    {
        id: "pih3_single_2_720",
        group: "other",
        label: "pi-H3 2-step · single pass 720p + Sol",
        hint: "Pure piFlow: ONE pass, the pi-H3 2-step DWD adapter on the FL2VA base straight at 1280x720 (rendered 1280x736), no pass 2 / no refine; the DWD head outputs the frames, no video VAE decode; piFlow's sol-attn.",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE, ...PIH3_FULL, pih3_steps: 2, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine" },
    },
    {
        id: "pih3_full_4",
        group: "other",
        label: "pi-H3 4-step · both passes + Sol",
        hint: "pi-H3 4-step DWD adapter for pass 1 (608x352) AND a ONE-step pi-H3 refine for pass 2 (the last step of the same 4-step grid, sigma 0.6957 -> 0, 1280x720); DWD frames, no video VAE decode; piFlow's sol-attn.",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE, ...PIH3_FULL, pih3_steps: 4, pih3_refine_steps: 4, pih3_refine_tail: 1 },
    },
    {
        id: "pih3_full_2",
        group: "other",
        label: "pi-H3 2-step · both passes + Sol",
        hint: "pi-H3 2-step DWD adapter on the FL2VA base for pass 1 (608x352) AND the pi-H3 refine for pass 2 (the last step of the same grid, 1280x720); the DWD head outputs the frames, no video VAE decode; piFlow's sol-attn. Demon huntress standard test (2 x 15 s): 145 s vs 164 s for Standard.",
        values: { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE, ...PIH3_FULL, pih3_steps: 2, pih3_refine_steps: 2, pih3_refine_tail: 1 },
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
