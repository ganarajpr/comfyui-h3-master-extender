// Engine presets for the panel's Preset dropdown. One entry per preset: add a row here and it appears.
// `values` are real widget values; the dropdown itself is never serialized, only these widgets are.
const PIKA = "h3\\pika_h3_flex_ref2va_comfy_bf16.safetensors";
const ANYFLOW2 = "h3\\AnyFlow2-H3-Ref2VA-33B-4step.pt";
const DMAD = "h3\\minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors";

// ReDiverse (first-step diversity LoRA) is OPT-IN (founder 2026-12-03): every preset sets diversity_lora "none", so picking a
// preset always gives it OFF. Pick h3\\rediverse_pika_h3_flex_ft_comfyui.safetensors in diversity_lora afterwards to turn it on
// (the dropdown then shows Custom).

// pih3_recipe (the Master node's built-in pi-H3 adapter recipe dropdown): every preset sets it, so picking a preset always resets it.
const NO_RECIPE = "stock (adapter as shipped)";

// UltraFrame DWD (Ref2VA) (2026-12-07). The audio shift (6 for UltraFrame, 3 for everything else) is derived from pih3_version by the node,
// so it needs no widget and switching to another preset resets it. The Ref2VA base, refine steps / tail and the refine engine are set
// by every UltraFrame preset; leaving UltraFrame resets the ones the other presets do not set (see presetValuesToApply).
const UF = "UltraFrame DWD (Ref2VA)";
const UPSCALE_ONLY = "upscale only (no Pass 2)";
const REFINE = "pi-H3 refine (DWD, no VAE decode)";
const UF_LMS = "h3_upscaler_lms_v0.1.safetensors";
const UF_V2 = "UltraFrame \u00b7 v3 clean chain + polish (recommended)";
const UF_V2_REAL = "UltraFrame \u00b7 v3 clean chain + RealismSlider (photoreal)";
// Spark-Attn (ComfyUI-Spark-H3, v0.2.0+): the default sparse attention of the 720p / 768p primary presets (falls back to dense when not installed).
// sla_sparsity 0.95 = 95% sparse = Spark topk_ratio 0.05 (the node's own sla_sparsity default stays 0.9 for the legacy sla / vsa methods).
const SPARK_SPARSE = { sla_enabled: true, sparse_method: "spark-attn", sla_sparsity: 0.95, sparse_tau: 1, sparse_start_percent: -1, sparse_dense_blocks: "auto", sparse_sink: "auto" };
const UF_SPARSE = { sla_enabled: true, sparse_method: "sol-attn", sparse_tau: 1, sparse_start_percent: 0, sparse_dense_blocks: "0, 1", sparse_sink: "exact_kv_and_rows" };
// MoreDense10: dense attention in the first 4 and last 6 blocks, later start, tighter tau (benchmarked 2+2 winner)
const UF_DENSE10 = { sla_enabled: true, sparse_method: "sol-attn", sparse_tau: 0.7, sparse_start_percent: 0.25, sparse_dense_blocks: "0, 1, 2, 3, 44, 45, 46, 47, 48, 49", sparse_sink: "exact_kv_and_rows" };
const UF_COMMON = { diversity_lora: "none", handover_pass1_steps: 0, pih3_version: UF, accel_mode: "pi-H3 (FL2VA adapter)", ref_image_size: "max", ref_codec_prune: true };
const UF_TWO_PASS = { ...UF_COMMON, pass1_resolution: "608x352 (16:9)", pass2_resolution: "1280x720", pass2_engine: REFINE, upscaler_model: UF_LMS, pih3_steps: 4, pih3_refine_steps: 4 };
// What leaving an UltraFrame preset puts back (widgets the non-UltraFrame presets do not set themselves). sparse_start_percent -1 / sink auto = piFlow's own.
// Presets never touch the base model: pi-H3 runs on the diffusion model wired into the model input, and a preset leaves that node as it is.
export const UF_EXIT_RESETS = { sparse_tau: 1.3, sparse_dense_blocks: "auto", sparse_start_percent: -1, sparse_sink: "auto", pih3_refine_steps: 2, pih3_refine_tail: 1, pass2_engine: "LoRA refine" };

// The sol-attn / spark-attn tuning widgets alone: what leaving ANY sol-attn or spark-attn preset (UltraFrame or AnyFlow 2.0 single-pass) for a sparse-less preset puts back.
export const SOL_ATTN_RESETS = { sparse_tau: 1.3, sparse_dense_blocks: "auto", sparse_start_percent: -1, sparse_sink: "auto" };

// 2-step twins of the pi-H3 1.5 presets (founder 2026-12-09): the same preset with the 2-step adapter; only the step fields change.
// No 2-step Fast Steppe: with no pass 2 the clip is the VAE-decoded pass-1 latent, and the 2-step DWD adapter's latent is not finished
// without its DWD head (issue #21); it came out distorted (founder 2026-12-09). The 4-step latent is clean enough.
function twoStep(base, id, label, hint, steps) {
    return { ...base, id, label, hint, values: { ...base.values, ...steps } };
}

const PIH3_OPT_V1_CLEAN = {
    id: "pih3_opt_v1_clean",
    group: "primary",
    label: "pi-H3 4s \u00b7 720p Chainable (tela) \u00b7 ~35 s",
    hint: "pi-H3 1.5 DWD 4-step single-pass at 1280x720 on the hyb25 hybrid base (FL2VA trunk + Ref2VA adaln_proj blocks 25-49) with opt_v1_chain (step-4 anti-carving video_token_mlp 40-49 0.5, chain-safe clean audio, smooth YCbCr chain_overlap_stab with a weak clip-1 anchor + softened feedback refs, zero-lift dwd_rgb_fold 0.96 / 0 / 0.96) and chain_memory picture + context. Best overall quality for fights, multi-ref scenes and multi-clip chains: crisp DWD detail and clean skin across clips. Spark-Attn 90% sparse with a dense first step (sparse_start_percent 0.25; ComfyUI-Spark-H3). ~105-115 s per 15 s 720p clip on ComfyUI; ~35 s with the tela backend (render_backend tela, strict: no silent ComfyUI fallback, a run tela cannot render stops with the reason; warm persistent tela serve, F1 audio fix on, Spectral Tracing balanced 1.4x: 2 coarse + 2 full steps; ~50 s with it off).",
    values: {
        ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0,
        accel_mode: "pi-H3 (FL2VA adapter)",
        pih3_version: "1.5 DWD",
        pih3_steps: 4,
        pih3_recipe: "1.5 DWD 4-step clean audio + chainable (opt_v1_chain)",
        chain_memory: "picture + context",
        pass1_steps: 0,
        // every widget tela_engine.can_use_tela reads, so an old workflow cannot leave a stale value that blocks tela;
        // render_backend "tela" is strict: anything outside the widgets (upstream LoRA stack, per-clip LoRAs) stops the run with the reason.
        render_backend: "tela", final_decode: "standard", audio_refine_steps: 0,
        tela_spectral_trace: "balanced (1.4x)",
        pass1_resolution: "1280x720 (16:9)",
        pass2_resolution: "off (pass 1 only)",
        pass2_engine: "LoRA refine",
        ...SPARK_SPARSE,
        // Spark w1: 90 % sparse with a dense first step (long chains keep shadows / highlights; opt_v1_chain also carries the zero-lift dwd_rgb_fold)
        sla_sparsity: 0.9, sparse_start_percent: 0.25,
    },
};

// Native 1080p twin of the 720p Chainable preset: same recipe and tela settings, only pass 1 is 1920x1088 (no pass 2).
const PIH3_OPT_V1_CLEAN_1080P = {
    ...PIH3_OPT_V1_CLEAN,
    id: "pih3_opt_v1_clean_1080p",
    label: "pi-H3 4s \u00b7 1080p Chainable (tela) \u00b7 ~80 s",
    hint: "pi-H3 1.5 DWD 4-step native 1080p single pass (1920x1088, no pass 2) on the same recipe as the 720p Chainable preset: hyb25 base, opt_v1_chain, chain_memory picture + context. Runs on the tela backend (render_backend tela, strict: no silent ComfyUI fallback) with Spark-Attn 90% (dense first step 0.25; 247k-token ceiling; ComfyUI-Spark-H3 on the ComfyUI path) and Spectral Tracing balanced 1.4x. 15 s chainable clips, ~80 s warm / ~85 s cold per clip on an RTX 5090.",
    values: { ...PIH3_OPT_V1_CLEAN.values, pass1_resolution: "1920x1088 (16:9)" },
};

const PIH3_FAST_4P1 = {
    id: "pih3_fast_4p1",
    group: "primary",
    label: "pi-H3 4s \u00b7 Fast 480p 3+1 Chainable (hyb25 \u00b7 cons5) \u00b7 ~75 s",
    hint: "pi-H3 1.5 DWD 3+1 early-stop on the hyb25 hybrid base (FL2VA trunk + Ref2VA adaln_proj blocks 25-49): 3 steps at 864x480 (pass1_steps 3), CONSERVATIVE_v5 3D latent upscale, then 1-step DWD refine ([0.667 -> 0]) at 1280x720 on the same hot model with opt_v1_chain (chain_overlap_stab + softened feedback refs + clean Pass-1 DWD context) and chain_memory picture + context. Spark-Attn sparse attention (ComfyUI-Spark-H3). Fast chainable preset for both fights (kunoichi ~74 s, demon_h3fight) and multi-clip skin chains (~83 s/clip). For NSFW, load H3_NSFW_PiH3_CleanB49_int8 in the diffusion model node wired into the model input.",
    values: {
        ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0,
        accel_mode: "pi-H3 (FL2VA adapter)",
        pih3_version: "1.5 DWD",
        pih3_steps: 4,
        pass1_steps: 3,
        pih3_refine_steps: 4,
        pih3_refine_tail: 1,
        pih3_recipe: "1.5 DWD 4-step clean audio + chainable (opt_v1_chain)",
        chain_memory: "picture + context",
        pass1_resolution: "864x480 (16:9)",
        pass2_resolution: "1280x720",
        pass2_engine: REFINE,
        upscaler_model: "minimax_h3_bf16_CONSERVATIVE_v5.safetensors",
        ...SPARK_SPARSE,
    },
};

const PIH3_STEPPE_FAST = {
    id: "pih3_steppe_fast",
    group: "primary",
    label: "pi-H3 4s \u00b7 Fast Steppe 768p (no Pass 2) \u00b7 ~45 s",
    hint: "pi-H3 1.5 DWD 4-step on the hyb25 base with opt_v1_chain at 672x384 (dense attention, no sparse patch at this size), exact-2x Steppe generative latent upscale (steppe_h3_video_259M_4step.safetensors, needs ComfyUI-Steppe v1.4.1+) to 1344x768, then a direct H3 video VAE decode: no Pass-2 sampling. Fast draft / preview mode, ~45 s per 15 s clip.",
    values: {
        ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0,
        accel_mode: "pi-H3 (FL2VA adapter)",
        pih3_version: "1.5 DWD",
        pih3_steps: 4,
        pih3_recipe: "1.5 DWD 4-step clean audio + chainable (opt_v1_chain)",
        chain_memory: "picture + context",
        pass1_steps: 0,
        pass1_resolution: "672x384 (16:9)",
        pass2_resolution: "1344x768 (16:9)",
        upscaler_model: "steppe_h3_video_259M_4step.safetensors",
        pass2_engine: UPSCALE_ONLY,
        sla_enabled: false,
    },
};

export const MASTER_PRESETS = [
    // pi-H3 presets first, grouped by step count: every label starts "pi-H3 4s" or "pi-H3 2s" (founder 2026-12-09).
    PIH3_OPT_V1_CLEAN,
    PIH3_OPT_V1_CLEAN_1080P,
    PIH3_FAST_4P1,
    PIH3_STEPPE_FAST,
    twoStep(PIH3_OPT_V1_CLEAN, "pih3_opt_v1_clean_2step", "pi-H3 2s \u00b7 720p Chainable (tela) \u00b7 ~30 s", "pi-H3 1.5 DWD 2-step single-pass at 1280x720: the 720p Chainable preset with the 2-step adapter (pih3_steps 2) and every other setting the same (hyb25 base in the diffusion model node, opt_v1_chain recipe, chain_memory picture + context, Spark-Attn sparse attention via ComfyUI-Spark-H3). ~71 s per 15 s 720p clip on ComfyUI (measured once on the box, 2026-12-09); ~30 s with the tela backend (render_backend tela, strict: no silent ComfyUI fallback, a run tela cannot render stops with the reason; warm persistent tela serve).", { pih3_steps: 2, tela_spectral_trace: "off" }),
    twoStep(PIH3_FAST_4P1, "pih3_fast_2step_1p1", "pi-H3 2s \u00b7 Fast 480p 1+1 Chainable (hyb25 \u00b7 cons5) \u00b7 ~67 s", "pi-H3 1.5 DWD 2-step 1+1 early-stop: the Fast 480p Chainable preset on the 2-step adapter. 1 step at 864x480 (pass1_steps 1), CONSERVATIVE_v5 3D latent upscale, then the last step of the 2-step grid as the DWD refine at 1280x720 (pih3_refine_steps 2, tail 1) on the same hot model. Every other setting the same (opt_v1_chain, chain_memory picture + context, Spark-Attn sparse attention via ComfyUI-Spark-H3). ~67 s per 15 s 720p clip (measured once on the box, 2026-12-09).", { pih3_steps: 2, pass1_steps: 1, pih3_refine_steps: 2 }),
    {
        id: "uf_best_2p2_dense10",
        group: "primary",
        label: "UltraFrame \u00b7 Best (2+2 Dense10) \u00b7 ~88 s",
        hint: "UltraFrame 2+2: 2 of 4 steps at 608x352, 3D latent upscale, the last 2 steps at 1280x720 with MoreDense10 sol-attn (tau 0.7, start 0.25, dense blocks 0-3 and 44-49) and the v3 clean chain polish (pure DWD_Ultraframe, no adapter merge). Benchmark: crispest action and portraits of the UltraFrame set; without Audio-Post the audio sits at -62 dB / -25 dB hiss. ~88 s per 15 s 720p clip.",
        values: { ...UF_TWO_PASS, ...UF_DENSE10, pih3_refine_tail: 2, pih3_recipe: UF_V2 },
    },
    {
        id: "uf_best_photoreal_2p2_dense10",
        group: "primary",
        label: "UltraFrame \u00b7 Best Photoreal (2+2 Dense10) \u00b7 ~88 s",
        hint: "Best (2+2 Dense10) plus h3\\MMH3-RealismSlider-V1 at 1.2: removes the glossy / oily skin sheen on live-action portraits and dialogue. Leave it off (use Best) for stylized CGI or anime. ~88 s per 15 s 720p clip.",
        values: { ...UF_TWO_PASS, ...UF_DENSE10, pih3_refine_tail: 2, pih3_recipe: UF_V2_REAL },
    },
    {
        id: "uf_allrounder_2p2",
        group: "primary",
        label: "UltraFrame \u00b7 All-Rounder (2+2) \u00b7 ~74 s",
        hint: "UltraFrame 2+2 with the standard UltraFrame sol-attn (tau 1, dense blocks 0,1) and the v3 clean chain polish (pure DWD_Ultraframe): fast all-rounder, sharpest dialogue edges, clean audio (-62 dB / -22 dB hiss), no fast-motion blockiness. ~74 s per 15 s 720p clip.",
        values: { ...UF_TWO_PASS, ...UF_SPARSE, pih3_refine_tail: 2, pih3_recipe: UF_V2 },
    },
    {
        id: "uf_fast_3p1",
        group: "primary",
        label: "UltraFrame \u00b7 Fast (3+1) \u00b7 ~62 s",
        hint: "UltraFrame 3+1 (3 of 4 steps at 608x352, last step at 720p) with the v3 clean chain polish (pure DWD_Ultraframe). ~62 s per 15 s 720p clip: faster than Standard (Pika + DMAD + Sol) and ahead of it on detail, shadow balance and audio.",
        values: { ...UF_TWO_PASS, ...UF_SPARSE, pih3_refine_tail: 1, pih3_recipe: UF_V2 },
    },
    {
        id: "pika_uf_refine",
        group: "primary",
        label: "Pika + UltraFrame Refine (6+1) \u00b7 ~68 s",
        hint: "Pika H3 flex ref2va LoRA (6 steps, euler / simple) at 608x352 for pass 1, 3D latent upscale, then 1-step UltraFrame DWD refine at 1280x720 (no VAE decode) with the v3 clean chain polish. ~68 s per 15 s 720p clip.",
        values: {
            ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0,
            accel_mode: "Turbo LoRA",
            turbo_lora: PIKA,
            turbo_lora_strength: 1,
            pdd_nfe: "6",
            turbo_sampler: "euler",
            turbo_scheduler: "simple",
            pass1_resolution: "608x352 (16:9)",
            pass2_resolution: "1280x720",
            upscaler_model: UF_LMS,
            pass2_engine: REFINE,
            pih3_version: UF,
           
            pih3_refine_steps: 4,
            pih3_refine_tail: 1,
            pih3_recipe: UF_V2,
            ...UF_SPARSE,
        },
    },
    {
        id: "anyflow2_uf_refine",
        group: "primary",
        label: "AnyFlow 2.0 + UltraFrame Refine (4+1)",
        hint: "AnyFlow 2.0 H3 Ref2VA (4 steps, euler, audio shift 3) at 608x352 for pass 1, 3D latent upscale, then 1-step UltraFrame DWD refine at 1280x720 (no VAE decode) with the v3 clean chain polish. Keeps Pass 1's AnyFlow 2.0 audio (pass2_audio = pass 1) so UltraFrame's audio shift 6 does not re-noise the voices. Needs the NVlabs/AnyFlow anyflow2-comfyui nodes.",
        values: {
            ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0,
            pass2_audio: "pass 1",
            accel_mode: "AnyFlow 2.0",
            turbo_lora: ANYFLOW2,
            turbo_lora_strength: 1,
            pdd_nfe: "4",
            turbo_sampler: "euler",
            turbo_scheduler: "simple",
            pass1_resolution: "608x352 (16:9)",
            pass2_resolution: "1280x720",
            upscaler_model: UF_LMS,
            pass2_engine: REFINE,
            pih3_version: UF,
           
            pih3_refine_steps: 4,
            pih3_refine_tail: 1,
            pih3_recipe: UF_V2,
            ...UF_SPARSE,
        },
    },
    {
        id: "anyflow2_4p1",
        group: "primary",
        label: "AnyFlow 2.0 \u00b7 4+1 Steppe 768p \u00b7 ~80 s",
        hint: "AnyFlow 2.0 H3 Ref2VA, 4 steps at 672x384, exact-2x Steppe generative latent upscale (steppe_h3_video_259M_4step.safetensors, needs ComfyUI-Steppe v1.4.1+) to 1344x768 with zero latent resize, then a 1-step AnyFlow 2.0 native refine ([0.605 -> 0], pass2_denoise 0.17; raise to 0.25 for the full 0.706 grid step or 0.5 for 2-step 4+2) with Spark-Attn (ComfyUI-Spark-H3), same model (no second load), decoded through the video VAE. ~80 s per 15 s clip at 768p. For the faster LMS route pick h3_upscaler_lms_v0.1.safetensors with 608x352 -> 1280x720. Needs the NVlabs/AnyFlow anyflow2-comfyui nodes.",
        values: {
            ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
            accel_mode: "AnyFlow 2.0",
            turbo_lora: ANYFLOW2,
            turbo_lora_strength: 1,
            pdd_nfe: "4",
            turbo_sampler: "euler",
            turbo_scheduler: "simple",
            pass1_resolution: "672x384 (16:9)",
            pass2_resolution: "1344x768 (16:9)",
            upscaler_model: "steppe_h3_video_259M_4step.safetensors",
            pass2_engine: "LoRA refine",
            pass2_lora: "none",
            pass2_denoise: 0.17,
            pass2_steps: 4,
            ...SPARK_SPARSE,
        },
    },
    {
        id: "anyflow2_steppe_fast",
        group: "primary",
        label: "AnyFlow 2.0 \u00b7 Fast Steppe 768p (no Pass 2) \u00b7 ~45 s",
        hint: "AnyFlow 2.0 H3 Ref2VA, 4 steps at 672x384 (dense attention, no sparse patch at this size), exact-2x Steppe generative latent upscale (steppe_h3_video_259M_4step.safetensors, needs ComfyUI-Steppe v1.4.1+) to 1344x768, then a direct video VAE decode: no Pass-2 sampling. Fast draft / preview mode, ~45 s per 15 s clip. Needs the NVlabs/AnyFlow anyflow2-comfyui nodes.",
        values: {
            ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
            accel_mode: "AnyFlow 2.0",
            turbo_lora: ANYFLOW2,
            turbo_lora_strength: 1,
            pdd_nfe: "4",
            turbo_sampler: "euler",
            turbo_scheduler: "simple",
            pass1_resolution: "672x384 (16:9)",
            pass2_resolution: "1344x768 (16:9)",
            upscaler_model: "steppe_h3_video_259M_4step.safetensors",
            pass2_engine: UPSCALE_ONLY,
            sla_enabled: false,
        },
    },
    {
        id: "anyflow2_single",
        group: "primary",
        label: "AnyFlow 2.0 \u00b7 Single-Pass (4-step)",
        hint: "AnyFlow 2.0 H3 Ref2VA, 4 steps, euler, one pass at 1280x720 (no pass 2) with Spark-Attn sparse attention (ComfyUI-Spark-H3), decoded through the video VAE. Needs the NVlabs/AnyFlow anyflow2-comfyui nodes.",
        values: {
            ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
            accel_mode: "AnyFlow 2.0",
            turbo_lora: ANYFLOW2,
            turbo_lora_strength: 1,
            pdd_nfe: "4",
            turbo_sampler: "euler",
            turbo_scheduler: "simple",
            pass1_resolution: "1280x720 (16:9)",
            pass2_resolution: "off (pass 1 only)",
            pass2_engine: "LoRA refine",
            ...SPARK_SPARSE,
        },
    },
    {
        id: "standard",
        group: "primary",
        label: "Standard \u00b7 Pika + DMAD \u00b7 ~70 s",
        hint: "Pika H3 flex ref2va LoRA, 6 steps, euler / simple; DMAD refiner, replace mode, 1 refine step (pass2_steps 4 x denoise 0.25). About 65-71 s per 15 s 720p clip.",
        values: {
            ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: NO_RECIPE,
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
// pass2_audio "pass 1" (set by anyflow2_uf_refine) must never stay on after leaving it for a preset that does not set pass2_audio itself.
export const PASS2_AUDIO_RESET = { pass2_audio: "pass 2 (refined)" };

export const SLA_ON_RESET = { sla_enabled: true };

// spark-attn presets set sla_sparsity 0.95; a target that does not set it gets the node default (0.9, what sla / vsa run at) back.
export const SPARK_EXIT_RESETS = { sla_sparsity: 0.9 };

// A preset with a dense warm-up (sparse_start_percent > 0, e.g. the opt_v1_clean presets) must not leave it on for a target that does not set it.
export const SPARSE_START_RESET = { sparse_start_percent: -1 };

// What leaving a pi-H3 refine preset that is NOT UltraFrame (pih3_fast_4p1) for a non-refine preset puts back (UltraFrame has UF_EXIT_RESETS).
export const REFINE_EXIT_RESETS = { pih3_refine_steps: 2, pih3_refine_tail: 1 };

// pass1_steps (the pi-H3 / AnyFlow early stop, set by pih3_fast_4p1) must not stay on after leaving it for a preset that does not set it.
export const PASS1_STEPS_RESET = { pass1_steps: 0 };

// opt_v1_clean presets pin render_backend "tela" (strict). A target that does not set render_backend must not inherit it: it gets the node default back.
export const TELA_ONLY_EXIT_RESET = { render_backend: "auto (tela)" };

// Spectral Tracing (tela_spectral_trace) is set by the opt_v1_clean preset; a target that does not set it gets "off" back.
export const SPECTRAL_EXIT_RESET = { tela_spectral_trace: "off" };

// `current` (optional getValue(name)) covers the Custom case: previous is null but the widget still reads "tela".
export function presetValuesToApply(previous, target, current) {
    const leavingTela = target.values.render_backend === undefined
        && ((previous && previous.values.render_backend === "tela") || (typeof current === "function" && current("render_backend") === "tela"));
    const leavingSpectral = target.values.tela_spectral_trace === undefined
        && ((previous && previous.values.tela_spectral_trace !== undefined && previous.values.tela_spectral_trace !== "off")
            || (typeof current === "function" && current("tela_spectral_trace") !== undefined && current("tela_spectral_trace") !== "off"));
    const leavingUf = previous && previous.values.pih3_version === UF && target.values.pih3_version !== UF;
    const isSparse = (m) => m === "sol-attn" || m === "spark-attn";
    const leavingSol = previous && isSparse(previous.values.sparse_method) && !isSparse(target.values.sparse_method);
    // the dense presets set sla_enabled false: a target that does not set sla_enabled gets it back on
    const leavingDense = previous && previous.values.sla_enabled === false && target.values.sla_enabled === undefined;
    const leavingSpark = previous && previous.values.sparse_method === "spark-attn" && target.values.sla_sparsity === undefined;
    const leavingP1Audio = previous && previous.values.pass2_audio === "pass 1" && target.values.pass2_audio === undefined;
    const leavingRefine = !leavingUf && previous && previous.values.pass2_engine === REFINE && target.values.pass2_engine !== REFINE;
    const leavingP1Steps = previous && previous.values.pass1_steps > 0 && !("pass1_steps" in target.values);
    // a dense warm-up (sparse_start_percent > 0, set by the opt_v1_clean presets) must not stay on for a target that does not set it
    const leavingSparseStart = !("sparse_start_percent" in target.values)
        && ((previous && previous.values.sparse_start_percent > 0) || (typeof current === "function" && Number(current("sparse_start_percent")) > 0));
    return { ...(leavingTela ? TELA_ONLY_EXIT_RESET : {}), ...(leavingSparseStart ? SPARSE_START_RESET : {}), ...(leavingSpectral ? SPECTRAL_EXIT_RESET : {}), ...(leavingSpark ? SPARK_EXIT_RESETS : {}), ...(leavingDense ? SLA_ON_RESET : {}), ...(leavingP1Steps ? PASS1_STEPS_RESET : {}), ...(leavingRefine ? REFINE_EXIT_RESETS : {}), ...(leavingP1Audio ? PASS2_AUDIO_RESET : {}), ...(leavingSol ? SOL_ATTN_RESETS : {}), ...(leavingUf ? UF_EXIT_RESETS : {}), ...target.values };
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
