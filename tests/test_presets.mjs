import assert from "node:assert/strict";
import fs from "node:fs";
import { MASTER_PRESETS, matchPreset, presetSelectEntries, presetValuesToApply, CUSTOM_PRESET_ID, UF_EXIT_RESETS, PASS2_AUDIO_RESET, REFINE_EXIT_RESETS, PASS1_STEPS_RESET, SLA_ON_RESET, SPARK_EXIT_RESETS, SPARSE_START_RESET, TELA_ONLY_EXIT_RESET, SPECTRAL_EXIT_RESET } from "../web/presets.js";

const inputs = JSON.parse(fs.readFileSync(new URL("./fixtures/master_object_info_inputs.json", import.meta.url), "utf8"));

// The dropdown is exactly five presets, all primary: the four benchmarked UltraFrame configurations and Standard (Pika + DMAD).
const IDS = ["pih3_opt_v1_clean", "pih3_opt_v1_clean_1080p", "pih3_fast_4p1", "pih3_steppe_fast", "pih3_opt_v1_clean_2step", "pih3_fast_2step_1p1", "uf_best_2p2_dense10", "uf_best_photoreal_2p2_dense10", "uf_allrounder_2p2", "uf_fast_3p1", "pika_uf_refine", "anyflow2_uf_refine", "anyflow2_4p1", "anyflow2_steppe_fast", "anyflow2_single", "standard"];
assert.deepEqual(MASTER_PRESETS.map(p => p.id), IDS, "exact dropdown order");
assert(MASTER_PRESETS.every(p => p.group === "primary"), "all primary");
const REMOVED = ["standard_sol", "pika_single_4_720", "pika_single_720", "pih3_15_dwd_single_4_720_audiopost", "pih3_15_dwd_single_4_720_fast_audiopost",
    "pih3_15_dwd_single_4_720", "pih3_15_dwd_single_4_720_fast", "pih3_15_lora_single_4_720", "pih3_15_lora_single_2_720",
    "uf_70_30_full720", "uf_70_30_3p1", "uf_70_30_3p1_audiopost", "uf_stock_3p1", "uf_stock_2p1"];
for (const id of REMOVED) assert(!MASTER_PRESETS.some(p => p.id === id), `${id} was removed`);
assert.deepEqual(Object.fromEntries(MASTER_PRESETS.map(p => [p.id, p.label])), {
    uf_best_2p2_dense10: "UltraFrame · Best (2+2 Dense10) · ~88 s",
    uf_best_photoreal_2p2_dense10: "UltraFrame · Best Photoreal (2+2 Dense10) · ~88 s",
    uf_allrounder_2p2: "UltraFrame · All-Rounder (2+2) · ~74 s",
    uf_fast_3p1: "UltraFrame · Fast (3+1) · ~62 s",
    pika_uf_refine: "Pika + UltraFrame Refine (6+1) · ~68 s",
    anyflow2_uf_refine: "AnyFlow 2.0 + UltraFrame Refine (4+1)",
    anyflow2_4p1: "AnyFlow 2.0 · 4+1 Steppe 768p · ~80 s",
    anyflow2_steppe_fast: "AnyFlow 2.0 · Fast Steppe 768p (no Pass 2) · ~45 s",
    anyflow2_single: "AnyFlow 2.0 · Single-Pass (4-step)",
    pih3_opt_v1_clean: "pi-H3 4s · 720p Chainable (tela) · ~35 s",
    pih3_opt_v1_clean_1080p: "pi-H3 4s · 1080p Chainable (tela) · ~80 s",
    pih3_opt_v1_clean_2step: "pi-H3 2s · 720p Chainable (tela) · ~30 s",
    pih3_fast_4p1: "pi-H3 4s · Fast 480p 3+1 Chainable (hyb25 · cons5) · ~75 s",
    pih3_fast_2step_1p1: "pi-H3 2s · Fast 480p 1+1 Chainable (hyb25 · cons5) · ~67 s",
    pih3_steppe_fast: "pi-H3 4s · Fast Steppe 768p (no Pass 2) · ~45 s",
    standard: "Standard · Pika + DMAD · ~70 s",
}, "exact labels");
// every pi-H3 preset leads with its step count and the pi-H3 presets sit together at the top, 4s then 2s (founder 2026-12-09)
{
    const pi = MASTER_PRESETS.filter(p => p.label.startsWith("pi-H3"));
    assert.deepEqual(pi.map(p => p.label.slice(0, 8)), ["pi-H3 4s", "pi-H3 4s", "pi-H3 4s", "pi-H3 4s", "pi-H3 2s", "pi-H3 2s"]);
    assert.deepEqual(MASTER_PRESETS.slice(0, pi.length), pi, "pi-H3 presets grouped first");
    for (const p of pi) assert.equal(p.values.pih3_steps, Number(p.label[6]), `${p.id}: label step count = pih3_steps`);
}
for (const p of MASTER_PRESETS) {
    if (!p.id.startsWith("anyflow2_")) assert(/~\d+ s$/.test(p.label), `${p.id}: label ends with a ~N s estimate`);   // AnyFlow 2.0 timings not measured yet
    assert(p.hint && !p.hint.includes("\n"), `${p.id}: one-line hint`);
}

// dropdown entries: no separator without "other" presets; the helper still supports other + separator for a custom list
for (const matched of [MASTER_PRESETS[0], null]) {
    const ids = presetSelectEntries(matched).map(x => (x.separator ? "--sep--" : x.id));
    assert.deepEqual(ids, [...(matched ? [] : [CUSTOM_PRESET_ID]), ...IDS]);
}
assert.deepEqual(presetSelectEntries(null, [{ id: "a", group: "primary" }]).map(x => x.id), ["custom", "a"], "no separator without other presets");
assert.deepEqual(presetSelectEntries(null, [{ id: "a", group: "primary" }, { id: "b", group: "other" }]).map(x => (x.separator ? "--sep--" : x.id)),
    ["custom", "a", "--sep--", "b"], "separator between primary and other");

// every preset value is valid for the live node
for (const p of MASTER_PRESETS) {
    for (const [name, value] of Object.entries(p.values)) {
        const spec = inputs[name];
        assert(spec, `${p.id}: unknown widget ${name}`);
        if (spec.options) assert(spec.options.includes(value), `${p.id}: ${name}=${JSON.stringify(value)} not an option`);
        else if (spec.type === "BOOLEAN") assert.equal(typeof value, "boolean", `${p.id}: ${name}`);
        else if (spec.type === "STRING") assert.equal(typeof value, "string", `${p.id}: ${name}`);
        else {
            assert.equal(typeof value, "number", `${p.id}: ${name}`);
            if (spec.min !== undefined) assert(value >= spec.min, `${p.id}: ${name} below min`);
            if (spec.max !== undefined) assert(value <= spec.max, `${p.id}: ${name} above max`);
        }
    }
}
for (const [name, value] of Object.entries(UF_EXIT_RESETS)) {   // the exit resets must be writable too
    const spec = inputs[name];
    assert(spec, `UF_EXIT_RESETS: unknown widget ${name}`);
    if (spec.options) assert(spec.options.includes(value), `UF_EXIT_RESETS: ${name}=${JSON.stringify(value)} not an option`);
}

// each preset matches only itself; any single change -> no longer that preset; missing widgets -> Custom
for (const p of MASTER_PRESETS) {
    assert.deepEqual(MASTER_PRESETS.filter(q => matchPreset((n) => p.values[n], [q])).map(q => q.id).filter(id => id === p.id), [p.id]);
    assert.deepEqual(MASTER_PRESETS.filter(q => matchPreset((n) => p.values[n], [q])).map(q => q.id), [p.id], `${p.id} matches only itself`);
    assert.equal(matchPreset((n) => p.values[n])?.id, p.id, `${p.id} matches itself`);
    for (const name of Object.keys(p.values)) {
        const v = p.values[name];
        const changed = typeof v === "boolean" ? !v : typeof v === "number" ? v + 1 : v + "x";
        assert.notEqual(matchPreset((n) => (n === name ? changed : p.values[n]))?.id, p.id, `${p.id}: changing ${name} must not still match`);
    }
}
assert.equal(matchPreset(() => undefined), null, "missing widgets -> Custom");

// switching between any two presets lands on the target
for (const from of MASTER_PRESETS) {
    for (const to of MASTER_PRESETS) {
        const node = { ...from.values, pass2_pass: "kept", ...presetValuesToApply(from, to) };
        assert.equal(matchPreset((n) => node[n])?.id, to.id, `${from.id} -> ${to.id}`);
    }
}

// every preset renders with max-size VAE reference latents and CodecOPSD pruning (the node defaults)
for (const p of MASTER_PRESETS) {
    assert.equal(p.values.ref_image_size, "max", `${p.id}: ref_image_size`);
    assert.strictEqual(p.values.ref_codec_prune, true, `${p.id}: ref_codec_prune`);
}

// UltraFrame specifics
const UF = "UltraFrame DWD (Ref2VA)";
const REFINE = "pi-H3 refine (DWD, no VAE decode)";
const SOL_ATTN = { sparse_tau: 1.3, sparse_dense_blocks: "auto", sparse_start_percent: -1, sparse_sink: "auto" };
const UF_V2 = "UltraFrame · v3 clean chain + polish (recommended)";
const UF_V2_REAL = "UltraFrame · v3 clean chain + RealismSlider (photoreal)";
const byId = (id) => MASTER_PRESETS.find(p => p.id === id);
const ufsAll = MASTER_PRESETS.filter(p => p.values.pih3_version === UF);
assert.deepEqual(ufsAll.map(p => p.id), [...IDS.filter(id => id.startsWith("uf_")), "pika_uf_refine", "anyflow2_uf_refine"]);
const ufs = ufsAll.filter(p => !["pika_uf_refine", "anyflow2_uf_refine"].includes(p.id));          // the pure UltraFrame presets: pi-H3 pass 1 + pi-H3 refine
assert.deepEqual(ufs.map(p => p.id), IDS.filter(id => id.startsWith("uf_")));
for (const p of ufs) {
    const v = p.values;
    assert.deepEqual([v.accel_mode, v.diversity_lora, v.handover_pass1_steps, v.pass1_resolution, v.pass2_resolution, v.pass2_engine, v.upscaler_model, v.pih3_steps, v.pih3_refine_steps, v.sla_enabled, v.sparse_method, v.sparse_sink],
        ["pi-H3 (FL2VA adapter)", "none", 0, "608x352 (16:9)", "1280x720", REFINE, "h3_upscaler_lms_v0.1.safetensors", 4, 4, true, "sol-attn", "exact_kv_and_rows"], p.id);
    assert(!("shift_audio" in v), "shift_audio is derived from pih3_version, not a widget");
}
const DENSE10 = { sparse_tau: 0.7, sparse_start_percent: 0.25, sparse_dense_blocks: "0, 1, 2, 3, 44, 45, 46, 47, 48, 49" };
const STD_UF = { sparse_tau: 1, sparse_start_percent: 0, sparse_dense_blocks: "0, 1" };
for (const [id, tail, sparse, recipe] of [["uf_best_2p2_dense10", 2, DENSE10, UF_V2], ["uf_best_photoreal_2p2_dense10", 2, DENSE10, UF_V2_REAL], ["uf_allrounder_2p2", 2, STD_UF, UF_V2], ["uf_fast_3p1", 1, STD_UF, UF_V2]]) {
    const v = byId(id).values;
    assert.equal(v.pih3_refine_tail, tail, id);
    assert.equal(v.pih3_recipe, recipe, id);
    for (const [k, w] of Object.entries(sparse)) assert.equal(v[k], w, `${id}: ${k}`);
}
assert.deepEqual({ ...byId("uf_best_photoreal_2p2_dense10").values, pih3_recipe: UF_V2 }, byId("uf_best_2p2_dense10").values, "photoreal = best + the RealismSlider recipe");
assert.deepEqual({ ...byId("uf_fast_3p1").values, pih3_refine_tail: 2 }, byId("uf_allrounder_2p2").values, "fast = all-rounder with tail 1");

// Pika + UltraFrame Refine: Pika (Turbo LoRA, 6 steps) pass 1, 3D latent upscale, 1-step UltraFrame DWD refine pass 2
const hybrid = byId("pika_uf_refine");
assert.equal(hybrid.group, "primary");
assert.deepEqual(hybrid.values, {
    ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0,
    accel_mode: "Turbo LoRA", turbo_lora: "h3\\pika_h3_flex_ref2va_comfy_bf16.safetensors", turbo_lora_strength: 1, pdd_nfe: "6",
    turbo_sampler: "euler", turbo_scheduler: "simple", pass1_resolution: "608x352 (16:9)", pass2_resolution: "1280x720",
    upscaler_model: "h3_upscaler_lms_v0.1.safetensors", pass2_engine: REFINE, pih3_version: UF,
    pih3_refine_steps: 4, pih3_refine_tail: 1, pih3_recipe: UF_V2,
    sla_enabled: true, sparse_method: "sol-attn", sparse_tau: 1, sparse_start_percent: 0, sparse_dense_blocks: "0, 1", sparse_sink: "exact_kv_and_rows",
}, "hybrid values");
assert(!("pih3_steps" in hybrid.values), "pass 1 is the Turbo LoRA: pih3_steps does not apply");
assert(!("shift_audio" in hybrid.values));
assert(/^Pika H3 flex ref2va LoRA \(6 steps/.test(hybrid.hint) && !hybrid.hint.includes("\n"));
{
    // leaving it for Standard (a non-UltraFrame preset) applies the UltraFrame exit resets under Standard's own values
    const out = presetValuesToApply(hybrid, byId("standard"));
    assert.deepEqual(out, { ...UF_EXIT_RESETS, ...byId("standard").values });
    // between it and every pure UltraFrame preset, in both directions, each lands exactly on the target
    for (const u of ufs) {
        for (const [from, to] of [[hybrid, u], [u, hybrid]]) {
            const node = { ...from.values, ...presetValuesToApply(from, to) };
            assert.equal(matchPreset((n) => node[n])?.id, to.id, `${from.id} -> ${to.id}`);
        }
    }
    assert.deepEqual(presetValuesToApply(byId("uf_fast_3p1"), hybrid), hybrid.values, "UltraFrame -> hybrid sets its own values (no resets)");
}

// AnyFlow 2.0 + UltraFrame Refine: AnyFlow 2.0 (4 steps) pass 1 mirrors pika_uf_refine with the engine swapped
const ANYFLOW2 = "h3\\AnyFlow2-H3-Ref2VA-33B-4step.pt";
const af = byId("anyflow2_uf_refine");
assert.deepEqual(af.values, {
    ...hybrid.values, accel_mode: "AnyFlow 2.0", turbo_lora: ANYFLOW2, pdd_nfe: "4", pass2_audio: "pass 1",
}, "anyflow2_uf_refine = pika_uf_refine with AnyFlow 2.0 / 4 steps, keeping pass 1's audio");
assert.equal(af.values.pass2_audio, "pass 1");
assert(af.hint.includes("pass2_audio = pass 1"), "hint mentions the kept AnyFlow audio");
assert.deepEqual(PASS2_AUDIO_RESET, { pass2_audio: "pass 2 (refined)" });
assert.equal(inputs.pass2_audio.options.includes("pass 1") && inputs.pass2_audio.options.includes("pass 2 (refined)"), true);
for (const p of MASTER_PRESETS) if (p.id !== "anyflow2_uf_refine") assert(!("pass2_audio" in p.values), `${p.id}: does not set pass2_audio`);
for (const p of MASTER_PRESETS) {
    if (p.id === af.id) continue;
    assert.equal(presetValuesToApply(af, p).pass2_audio, "pass 2 (refined)", `af -> ${p.id} resets pass2_audio`);
    assert.equal(presetValuesToApply(p, af).pass2_audio, "pass 1", `${p.id} -> af sets pass 1`);
    // no stale "pass 1" after leaving: the node ends on "pass 2 (refined)"
    const node = { ...af.values, ...presetValuesToApply(af, p) };
    assert.equal(node.pass2_audio, "pass 2 (refined)");
    // and the other presets never reset it when they were not on af
    if (p.id !== "anyflow2_single") assert(!("pass2_audio" in presetValuesToApply(byId("standard"), p)) || p.id === af.id);
}
assert.equal(af.values.pass1_resolution, "608x352 (16:9)");
assert.equal(af.values.pass2_resolution, "1280x720");
assert.equal(af.values.pih3_refine_tail, 1);
assert(!("pih3_steps" in af.values) && !("shift_audio" in af.values));
for (const u of [...ufs, hybrid]) {
    for (const [from, to] of [[af, u], [u, af]]) {
        const node = { ...from.values, ...presetValuesToApply(from, to) };
        assert.equal(matchPreset((n) => node[n])?.id, to.id, `${from.id} -> ${to.id}`);
    }
}
assert.deepEqual(presetValuesToApply(af, byId("standard")), { ...PASS2_AUDIO_RESET, ...UF_EXIT_RESETS, ...byId("standard").values });

// AnyFlow 2.0 4+1 Refine: AnyFlow pass 1 at 352p, LMS upscale, 1-step native AnyFlow refine (same model, no pass-2 LoRA), video VAE decode
const af41 = byId("anyflow2_4p1");
assert.deepEqual(af41.values, {
    ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: "stock (adapter as shipped)",
    accel_mode: "AnyFlow 2.0", turbo_lora: ANYFLOW2, turbo_lora_strength: 1, pdd_nfe: "4", turbo_sampler: "euler", turbo_scheduler: "simple",
    pass1_resolution: "672x384 (16:9)", pass2_resolution: "1344x768 (16:9)", upscaler_model: "steppe_h3_video_259M_4step.safetensors",
    pass2_engine: "LoRA refine", pass2_lora: "none", pass2_denoise: 0.17, pass2_steps: 4,
    sla_enabled: true, sparse_method: "spark-attn", sla_sparsity: 0.95, sparse_tau: 1, sparse_start_percent: -1, sparse_dense_blocks: "auto", sparse_sink: "auto",
}, "anyflow2_4p1 values");
assert.equal(af41.values.upscaler_model, "steppe_h3_video_259M_4step.safetensors", "Steppe exact-2x upscaler");
assert.equal(af41.values.pass2_resolution, "1344x768 (16:9)");
assert.equal(af41.values.pass1_resolution, "672x384 (16:9)", "exact half of pass 2: 672x384 -> 1344x768, no latent resize");
assert(af41.values.pass2_denoise < 0.25 && af41.values.pass2_denoise > 0, "pass2_denoise is below the one-step grid point 0.25 (continuous sub-tail)");
assert(af41.hint.includes("[0.605 -> 0]") && af41.hint.includes("pass2_denoise 0.17") && af41.hint.includes("0.25") && af41.hint.includes("0.5 for 2-step 4+2") && af41.hint.includes("~80 s") && af41.hint.includes("672x384") && af41.hint.includes("1344x768") && af41.hint.includes("ComfyUI-Steppe v1.4.1+") && af41.hint.includes("steppe_h3_video_259M_4step.safetensors") && af41.hint.includes("h3_upscaler_lms_v0.1.safetensors") && !af41.hint.includes("\n"));
for (const p of MASTER_PRESETS) {
    if (p.id === af41.id) continue;
    // round trip in both directions lands exactly on the target
    for (const [from, to] of [[af41, p], [p, af41]]) {
        const node = { ...from.values, ...presetValuesToApply(from, to) };
        assert.equal(matchPreset((n) => node[n])?.id, to.id, `${from.id} -> ${to.id}`);
    }
}
{
    // anyflow2_uf_refine -> 4+1: pass2_audio goes back to pass 2 (refined), UltraFrame exit resets applied
    const out = presetValuesToApply(af, af41);
    assert.deepEqual(out, { ...PASS2_AUDIO_RESET, ...UF_EXIT_RESETS, ...af41.values });
    const node = { ...af.values, ...out };
    assert.equal(node.pass2_audio, "pass 2 (refined)");
    assert.equal(node.pass2_engine, "LoRA refine");
    assert.equal(node.pih3_version, "1.0 DWD");
    // 4+1 -> UltraFrame / Standard: UltraFrame sets its own values, sol-attn -> Standard puts the tuning widgets back
    assert.deepEqual(presetValuesToApply(af41, byId("uf_fast_3p1")), { ...SPARK_EXIT_RESETS, ...byId("uf_fast_3p1").values });
    const std = presetValuesToApply(af41, byId("standard"));
    assert.equal(std.sparse_tau, 1.3); assert.equal(std.sparse_dense_blocks, "auto"); assert.equal(std.sparse_start_percent, -1); assert.equal(std.sparse_sink, "auto");
    assert(!("pass2_audio" in presetValuesToApply(af41, af)) || presetValuesToApply(af41, af).pass2_audio === "pass 1");
}

// AnyFlow 2.0 single pass: 720p, no pass 2, Sol-Attn, decoded through the video VAE
const single = byId("anyflow2_single");
assert.deepEqual(single.values, {
    ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: "stock (adapter as shipped)",
    accel_mode: "AnyFlow 2.0", turbo_lora: ANYFLOW2, turbo_lora_strength: 1, pdd_nfe: "4", turbo_sampler: "euler", turbo_scheduler: "simple",
    pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine",
    sla_enabled: true, sparse_method: "spark-attn", sla_sparsity: 0.95, sparse_tau: 1, sparse_start_percent: -1, sparse_dense_blocks: "auto", sparse_sink: "auto",
}, "single values");
assert(single.values.pass2_resolution === inputs.pass2_resolution.options.find(o => o.startsWith("off")), "the node's exact off option");
// every other preset sets pass2_resolution, so leaving single-pass never leaves pass 2 off
for (const p of MASTER_PRESETS) if (!["anyflow2_single", "pih3_opt_v1_clean", "pih3_opt_v1_clean_1080p", "pih3_opt_v1_clean_2step"].includes(p.id)) assert(p.values.pass2_resolution && !p.values.pass2_resolution.startsWith("off"), `${p.id}: pass2_resolution on`);
for (const p of MASTER_PRESETS) {
    if (p.id === single.id) continue;
    // single -> other and other -> single land exactly on the target (incl. UltraFrame -> single resets the UltraFrame-only widgets)
    for (const [from, to] of [[single, p], [p, single]]) {
        const node = { ...from.values, ...presetValuesToApply(from, to) };
        assert.equal(matchPreset((n) => node[n])?.id, to.id, `${from.id} -> ${to.id}`);
    }
}
{
    const out = presetValuesToApply(byId("uf_fast_3p1"), single);
    assert.deepEqual(out, { ...UF_EXIT_RESETS, ...single.values }, "UltraFrame -> single applies the UltraFrame exit resets");
    assert.equal(out.pass2_engine, "LoRA refine");
    // single -> Standard (both non-UltraFrame): the sol-attn tuning widgets are put back too
    const std = presetValuesToApply(single, byId("standard"));
    assert.equal(std.sparse_tau, 1.3); assert.equal(std.sparse_dense_blocks, "auto"); assert.equal(std.sparse_start_percent, -1); assert.equal(std.sparse_sink, "auto");
}

// pi-H3 1.5 720p Chainable (id pih3_opt_v1_clean kept for saved workflows): single-pass 720p pi-H3 1.5 DWD 4-step on hyb25 with opt_v1_chain
const opt = byId("pih3_opt_v1_clean");
const RECIPE = "1.5 DWD 4-step clean audio + chainable (opt_v1_chain)";
assert.equal(opt.group, "primary");
assert.deepEqual(opt.values, {
    ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0,
    accel_mode: "pi-H3 (FL2VA adapter)", pih3_version: "1.5 DWD", pih3_steps: 4,
    pih3_recipe: RECIPE, chain_memory: "picture + context", pass1_steps: 0, render_backend: "tela", final_decode: "standard", audio_refine_steps: 0, pass1_resolution: "1280x720 (16:9)", pass2_resolution: "off (pass 1 only)", pass2_engine: "LoRA refine",
    sla_enabled: true, sparse_method: "spark-attn", sla_sparsity: 0.9, sparse_tau: 1, sparse_start_percent: 0.25, sparse_dense_blocks: "auto", sparse_sink: "auto", tela_spectral_trace: "balanced (1.4x)",
}, "opt_v1_chain values");
assert(opt.hint.includes("opt_v1_chain") && opt.hint.includes("hyb25") && opt.hint.includes("~105") && !opt.hint.includes("\n"));
{
    // the recipe name is a real key of pih3_recipes.py (and a live option of the node), spelled exactly
    const py = fs.readFileSync(new URL("../pih3_recipes.py", import.meta.url), "utf8");
    assert(py.includes(`"${RECIPE}":`), "recipe key exists in pih3_recipes.py");
    assert(inputs.pih3_recipe.options.includes(RECIPE), "recipe is a node option");
}
assert.notEqual(opt.values.pih3_version, UF, "not an UltraFrame preset (no UltraFrame exit resets / stabilizer)");
for (const p of MASTER_PRESETS) {
    if (p.id === opt.id) continue;
    // round trip in both directions lands exactly on the target, and matchPreset never confuses it with another preset
    for (const [from, to] of [[opt, p], [p, opt]]) {
        const node = { ...from.values, ...presetValuesToApply(from, to) };
        assert.equal(matchPreset((n) => node[n])?.id, to.id, `${from.id} -> ${to.id}`);
    }
    assert.notEqual(matchPreset((n) => p.values[n])?.id, opt.id, `${p.id} does not read as opt_v1_clean`);
}
assert.deepEqual(presetValuesToApply(opt, byId("standard")), { ...TELA_ONLY_EXIT_RESET, ...SPECTRAL_EXIT_RESET, ...SPARK_EXIT_RESETS, ...SOL_ATTN, ...byId("standard").values }, "-> Standard puts the tela exit reset,  the sol-attn tuning widgets and sla_sparsity back");
assert.deepEqual(presetValuesToApply(byId("uf_fast_3p1"), opt), { ...UF_EXIT_RESETS, ...opt.values }, "UltraFrame -> opt_v1_clean applies the UltraFrame exit resets");
assert.equal(presetValuesToApply(byId("anyflow2_uf_refine"), opt).pass2_audio, "pass 2 (refined)", "leaving AnyFlow + UltraFrame resets pass2_audio");

// pi-H3 1.5 Fast 4+1 (opt_v2_prompt): 4 steps at 352p, LMS upscale, 1-step DWD refine on the same model, no VAE decode
const fast = byId("pih3_fast_4p1");
const RECIPE2 = "1.5 DWD 4-step clean audio + chainable (opt_v1_chain)";
const CONS5 = "minimax_h3_bf16_CONSERVATIVE_v5.safetensors";
assert.equal(fast.group, "primary");
assert.deepEqual(fast.values, {
    ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0,
    accel_mode: "pi-H3 (FL2VA adapter)", pih3_version: "1.5 DWD",
    pih3_steps: 4, pass1_steps: 3, pih3_refine_steps: 4, pih3_refine_tail: 1, pih3_recipe: RECIPE2, chain_memory: "picture + context",
    pass1_resolution: "864x480 (16:9)", pass2_resolution: "1280x720", pass2_engine: REFINE, upscaler_model: CONS5,
    sla_enabled: true, sparse_method: "spark-attn", sla_sparsity: 0.95, sparse_tau: 1, sparse_start_percent: -1, sparse_dense_blocks: "auto", sparse_sink: "auto",
}, "pih3_fast_4p1 values");
assert(fast.hint.includes("[0.667 -> 0]") && fast.hint.includes("864x480") && fast.hint.includes("CONSERVATIVE_v5") && fast.hint.includes("kunoichi ~74 s") && fast.hint.includes("~83 s/clip") && !fast.hint.includes("\n"));
{
    const py = fs.readFileSync(new URL("../pih3_recipes.py", import.meta.url), "utf8");
    assert(py.includes(`"${RECIPE2}":`), "recipe key exists in pih3_recipes.py");
    assert(inputs.pih3_recipe.options.includes(RECIPE2), "recipe is a node option");
}
assert.notEqual(fast.values.pih3_version, UF, "not UltraFrame");
assert.equal(fast.values.pih3_recipe, opt.values.pih3_recipe, "both pi-H3 1.5 presets share opt_v1_chain and the hyb25 base");
// presets never set the base model: it is the diffusion model node
for (const p of MASTER_PRESETS) assert.ok(!("pih3_base_file" in p.values), `${p.id} must not set pih3_base_file`);
assert.notEqual(fast.values.pass2_engine, opt.values.pass2_engine, "they differ in the pass-2 engine, so matchPreset tells them apart");
for (const p of MASTER_PRESETS) {
    if (p.id === fast.id) continue;
    for (const [from, to] of [[fast, p], [p, fast]]) {
        const node = { ...from.values, ...presetValuesToApply(from, to) };
        assert.equal(matchPreset((n) => node[n])?.id, to.id, `${from.id} -> ${to.id}`);
    }
    assert.notEqual(matchPreset((n) => p.values[n])?.id, fast.id, `${p.id} does not read as pih3_fast_4p1`);
    // after leaving it the refine widgets are never stuck on its values: either the target sets them or they are back at the defaults
    const left = { ...fast.values, ...presetValuesToApply(fast, p) };
    if (p.values.pass2_engine !== REFINE) {
        assert.equal(left.pass2_engine, p.values.pass2_engine, `${p.id}: engine`);
        assert.equal(left.pih3_refine_steps, p.values.pih3_refine_steps ?? 2, `${p.id}: refine steps`);
        assert.equal(left.pih3_refine_tail, p.values.pih3_refine_tail ?? 1, `${p.id}: refine tail`);
    }
}
assert.deepEqual(REFINE_EXIT_RESETS, { pih3_refine_steps: 2, pih3_refine_tail: 1 });
assert(inputs.pass1_resolution.options.includes("864x480 (16:9)") && inputs.upscaler_model.options.includes(CONS5), "fixture lists the 480p size and CONSERVATIVE_v5");
assert.deepEqual(PASS1_STEPS_RESET, { pass1_steps: 0 });
for (const id of ["anyflow2_4p1", "anyflow2_uf_refine", "anyflow2_single", "pika_uf_refine", "uf_fast_3p1", "uf_best_2p2_dense10", "standard"]) {
    // leaving 3+1 for any preset that does not set pass1_steps puts it back to 0 (and the end state is exactly the target)
    const out = presetValuesToApply(fast, byId(id));
    assert.equal(out.pass1_steps, 0, `3+1 -> ${id}: pass1_steps reset`);
    const node = { ...fast.values, ...out };
    assert.equal(node.pass1_steps, 0);
    assert.equal(matchPreset((n) => node[n])?.id, id, `3+1 -> ${id}`);
}
assert.equal(presetValuesToApply(fast, opt).pass1_steps, 0, "3+1 -> 720p chainable: the target sets pass1_steps 0 itself");
assert.equal(presetValuesToApply(byId("standard"), fast).pass1_steps, 3, "-> 3+1 sets pass1_steps 3");
assert(!("pass1_steps" in presetValuesToApply(byId("standard"), byId("uf_fast_3p1"))), "no stray reset when the previous preset never set it");
assert.deepEqual(presetValuesToApply(fast, byId("standard")), { ...SPARK_EXIT_RESETS, ...PASS1_STEPS_RESET, ...REFINE_EXIT_RESETS, ...SOL_ATTN, ...byId("standard").values });
assert.deepEqual(presetValuesToApply(fast, opt), { ...REFINE_EXIT_RESETS, ...opt.values }, "refine -> single-pass pi-H3 puts the refine widgets back");
assert.deepEqual(presetValuesToApply(fast, byId("uf_fast_3p1")), { ...SPARK_EXIT_RESETS, ...PASS1_STEPS_RESET, ...byId("uf_fast_3p1").values }, "refine -> refine: pass1_steps and sla_sparsity go back");
assert.deepEqual(presetValuesToApply(byId("uf_fast_3p1"), fast), { ...UF_EXIT_RESETS, ...fast.values }, "UltraFrame -> fast applies the UltraFrame exit resets");

// Fast Steppe 768p (no Pass 2): pass 1 to sigma 0 at 672x384, exact-2x Steppe upscale to 1344x768, direct VAE decode (pass2_engine "upscale only")
const UPONLY = "upscale only (no Pass 2)";
const STEPPE = "steppe_h3_video_259M_4step.safetensors";
const afFast = byId("anyflow2_steppe_fast"), piFast = byId("pih3_steppe_fast");
assert(inputs.pass2_engine.options.includes(UPONLY), "fixture lists the upscale-only engine");
assert.deepEqual(afFast.values, {
    ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0, pih3_version: "1.0 DWD", pih3_recipe: "stock (adapter as shipped)",
    accel_mode: "AnyFlow 2.0", turbo_lora: ANYFLOW2, turbo_lora_strength: 1, pdd_nfe: "4", turbo_sampler: "euler", turbo_scheduler: "simple",
    pass1_resolution: "672x384 (16:9)", pass2_resolution: "1344x768 (16:9)", upscaler_model: STEPPE, pass2_engine: UPONLY,
    sla_enabled: false,
}, "anyflow2_steppe_fast values");
assert.deepEqual(piFast.values, {
    ref_image_size: "max", ref_codec_prune: true, diversity_lora: "none", handover_pass1_steps: 0,
    accel_mode: "pi-H3 (FL2VA adapter)", pih3_version: "1.5 DWD", pih3_steps: 4,
    pih3_recipe: "1.5 DWD 4-step clean audio + chainable (opt_v1_chain)", chain_memory: "picture + context", pass1_steps: 0,
    pass1_resolution: "672x384 (16:9)", pass2_resolution: "1344x768 (16:9)", upscaler_model: STEPPE, pass2_engine: UPONLY,
    sla_enabled: false,
}, "pih3_steppe_fast values");
for (const p of [afFast, piFast]) {
    assert.equal(p.group, "primary");
    assert(p.hint.includes("672x384") && p.hint.includes("1344x768") && p.hint.includes("~45 s") && p.hint.includes("no Pass-2") && !p.hint.includes("\n"));
    assert.equal(p.values.pass2_resolution.startsWith("off"), false, "upscale only needs pass 2 'on' (it sets the target size)");
}
assert.deepEqual(MASTER_PRESETS.filter(p => p.values.pass2_engine === UPONLY).map(p => p.id), ["pih3_steppe_fast", "anyflow2_steppe_fast"]);
for (const fastP of [afFast, piFast]) {
    for (const p of MASTER_PRESETS) {
        if (p.id === fastP.id) continue;
        for (const [from, to] of [[fastP, p], [p, fastP]]) {
            const node = { ...from.values, ...presetValuesToApply(from, to) };
            assert.equal(matchPreset((n) => node[n])?.id, to.id, `${from.id} -> ${to.id}`);
            // pass2_engine always ends on the target's own engine (never stuck on "upscale only")
            assert.equal(node.pass2_engine, to.values.pass2_engine, `${from.id} -> ${to.id}: pass2_engine`);
        }
        assert.notEqual(matchPreset((n) => p.values[n])?.id, fastP.id, `${p.id} does not read as ${fastP.id}`);
    }
    assert.equal(matchPreset((n) => fastP.values[n])?.id, fastP.id);
    // a single change makes it Custom, and the sibling engines are never confused with it
    assert.equal(matchPreset((n) => (n === "pass2_engine" ? "LoRA refine" : fastP.values[n]))?.id !== fastP.id, true);
}
assert.notEqual(afFast.values.accel_mode, piFast.values.accel_mode);
assert.equal(MASTER_PRESETS.every(p => p.id === "anyflow2_steppe_fast" || p.id === "pih3_steppe_fast" || p.values.pass2_engine !== UPONLY), true);

// Spark-Attn defaults: the 720p / 768p primary presets use ComfyUI-Spark-H3; the two low-res Fast No-Pass-2 presets run dense
const SPARK = { sla_enabled: true, sparse_method: "spark-attn", sla_sparsity: 0.95, sparse_tau: 1, sparse_start_percent: -1, sparse_dense_blocks: "auto", sparse_sink: "auto" };
// the opt_v1_clean family (720p / 1080p / 2-step) runs "Spark w1": 90 % sparse with a dense first step (sparse_start_percent 0.25) next to the opt_v1_chain fold
const W1_IDS = ["pih3_opt_v1_clean", "pih3_opt_v1_clean_1080p", "pih3_opt_v1_clean_2step"];
const SPARK_W1 = { ...SPARK, sla_sparsity: 0.9, sparse_start_percent: 0.25 };
const SPARK_IDS = ["pih3_opt_v1_clean", "pih3_opt_v1_clean_1080p", "pih3_opt_v1_clean_2step", "pih3_fast_4p1", "pih3_fast_2step_1p1", "anyflow2_4p1", "anyflow2_single"];
const DENSE_IDS = ["anyflow2_steppe_fast", "pih3_steppe_fast"];
for (const id of SPARK_IDS) {
    const v = byId(id).values;
    assert.deepEqual({ sla_enabled: v.sla_enabled, sparse_method: v.sparse_method, sla_sparsity: v.sla_sparsity, sparse_tau: v.sparse_tau, sparse_start_percent: v.sparse_start_percent,
        sparse_dense_blocks: v.sparse_dense_blocks, sparse_sink: v.sparse_sink }, W1_IDS.includes(id) ? SPARK_W1 : SPARK, `${id}: spark-attn`);
    assert(byId(id).hint.includes("Spark-Attn") && byId(id).hint.includes("ComfyUI-Spark-H3") && !/Sol-Attn|sol-attn/.test(byId(id).hint), `${id}: hint says Spark-Attn`);
}
for (const id of DENSE_IDS) {
    const v = byId(id).values;
    assert.equal(v.sla_enabled, false, `${id}: dense`);
    for (const k of ["sparse_method", "sparse_tau", "sparse_start_percent", "sparse_dense_blocks", "sparse_sink"]) assert(!(k in v), `${id}: no ${k}`);
    assert(byId(id).hint.includes("dense attention") && byId(id).hint.includes("672x384"), `${id}: hint notes dense 672x384`);
}
// untouched: UltraFrame presets, anyflow2_uf_refine and Standard keep their sparse settings
for (const id of ["uf_best_2p2_dense10", "uf_best_photoreal_2p2_dense10", "uf_allrounder_2p2", "uf_fast_3p1", "pika_uf_refine", "anyflow2_uf_refine"]) {
    assert.equal(byId(id).values.sparse_method, "sol-attn", `${id} stays sol-attn`);
}
assert.equal(byId("standard").values.sparse_method, "sla");
assert.equal("sla_enabled" in byId("standard").values, false);
assert.deepEqual(SLA_ON_RESET, { sla_enabled: true });
const std2 = byId("standard");
for (const id of DENSE_IDS) {
    // dense -> a preset that omits sla_enabled restores it; the end state IS the target
    const out = presetValuesToApply(byId(id), std2);
    assert.equal(out.sla_enabled, true, `${id} -> standard: sla_enabled back on`);
    const node = { ...byId(id).values, ...out };
    assert.equal(matchPreset((n) => node[n])?.id, "standard", `${id} -> standard`);
    for (const p of MASTER_PRESETS) {
        if (p.id === id) continue;
        const left = { ...byId(id).values, ...presetValuesToApply(byId(id), p) };
        assert.equal(left.sla_enabled, p.values.sla_enabled ?? true, `${id} -> ${p.id}: sla_enabled`);
        const back = { ...p.values, ...presetValuesToApply(p, byId(id)) };
        assert.equal(matchPreset((n) => back[n])?.id, id, `${p.id} -> ${id}`);
    }
}
for (const id of SPARK_IDS) {
    // spark-attn -> standard resets the tuning widgets exactly like sol-attn does; and standard -> spark sets them
    const out = presetValuesToApply(byId(id), std2);
    for (const [k, v] of Object.entries(SOL_ATTN)) assert.equal(out[k], v, `${id} -> standard: ${k}`);
    assert.equal(out.sparse_method, "sla");
    const node = { ...byId(id).values, ...out };
    assert.equal(matchPreset((n) => node[n])?.id, "standard");
    const there = { ...std2.values, ...presetValuesToApply(std2, byId(id)) };
    assert.equal(matchPreset((n) => there[n])?.id, id, `standard -> ${id}`);
    assert.equal(there.sparse_method, "spark-attn");
}
// spark <-> dense preset <-> sol-attn UltraFrame: every ordered pair lands exactly on the target (the generic loop above covers all pairs too)
for (const a of [...SPARK_IDS, ...DENSE_IDS]) for (const b of ["uf_fast_3p1", "anyflow2_uf_refine", "standard", ...SPARK_IDS, ...DENSE_IDS]) {
    if (a === b) continue;
    const node = { ...byId(a).values, ...presetValuesToApply(byId(a), byId(b)) };
    assert.equal(matchPreset((n) => node[n])?.id, b, `${a} -> ${b}`);
    assert.equal(node.sla_enabled, byId(b).values.sla_enabled ?? true, `${a} -> ${b}: sla_enabled`);
}
{
    // no collisions: each preset matches only itself
    const ids = MASTER_PRESETS.map(p => p.id);
    for (const p of MASTER_PRESETS) assert.deepEqual(ids.filter(id => matchPreset((n) => p.values[n], [byId(id)])), [p.id], `${p.id} matches only itself`);
}

// sla_sparsity: Spark presets run 95% sparse (topk_ratio 0.05); everything else keeps the node default 0.9
assert.deepEqual(SPARK_EXIT_RESETS, { sla_sparsity: 0.9 });
for (const p of MASTER_PRESETS) {
    if (SPARK_IDS.includes(p.id)) assert.equal(p.values.sla_sparsity, W1_IDS.includes(p.id) ? 0.9 : 0.95, `${p.id}: sla_sparsity`);
    else assert(!("sla_sparsity" in p.values), `${p.id}: does not set sla_sparsity`);
}
for (const id of SPARK_IDS) {
    for (const p of MASTER_PRESETS) {
        if (p.id === id) continue;
        const out = presetValuesToApply(byId(id), p);
        const node = { ...byId(id).values, ...out };
        if (SPARK_IDS.includes(p.id)) assert.equal(node.sla_sparsity, p.values.sla_sparsity, `${id} -> ${p.id}`);
        else assert.equal(node.sla_sparsity, 0.9, `${id} -> ${p.id}: sla_sparsity restored to 0.9`);   // standard, UltraFrame, dense presets...
        const back = { ...p.values, sla_sparsity: 0.9, ...presetValuesToApply(p, byId(id)) };
        assert.equal(back.sla_sparsity, byId(id).values.sla_sparsity, `${p.id} -> ${id}`);
        assert.equal(matchPreset((n) => back[n])?.id, id, `${p.id} -> ${id}`);
    }
}
{
    // Spark -> UltraFrame (sol-attn, which never sets sla_sparsity) -> Spark: clean both ways
    const spark = byId("pih3_opt_v1_clean"), uf = byId("uf_fast_3p1");
    let node = { ...spark.values };
    node = { ...node, ...presetValuesToApply(spark, uf) };
    assert.equal(node.sla_sparsity, 0.9);
    assert.equal(matchPreset((n) => node[n])?.id, "uf_fast_3p1");
    node = { ...node, ...presetValuesToApply(uf, spark) };
    assert.equal(node.sla_sparsity, spark.values.sla_sparsity);
    assert.equal(matchPreset((n) => node[n])?.id, "pih3_opt_v1_clean");
    // Spark -> Standard -> Spark
    const std = byId("standard");
    node = { ...spark.values, ...presetValuesToApply(spark, std) };
    assert.equal(node.sla_sparsity, 0.9);
    assert.equal(node.sparse_method, "sla");
    node = { ...node, ...presetValuesToApply(std, spark) };
    assert.equal(matchPreset((n) => node[n])?.id, "pih3_opt_v1_clean");
    // a preset that sets its own sla_sparsity is never reset on the way in from another Spark preset
    assert(!("sla_sparsity" in presetValuesToApply(byId("pih3_opt_v1_clean"), byId("anyflow2_single"))) || presetValuesToApply(byId("pih3_opt_v1_clean"), byId("anyflow2_single")).sla_sparsity === 0.95);
}

// Standard keeps its exact values
const standard = byId("standard");
assert.equal(standard.values.pass2_engine, "LoRA refine");
assert.equal(standard.values.sparse_method, "sla");
assert.equal(standard.values.accel_mode, "Turbo LoRA");
assert.equal(standard.values.pdd_nfe, "6");
assert.equal(standard.values.pass2_lora_mode, "replace engine LoRA");
assert.equal(standard.values.pass2_steps, 4);
assert.equal(standard.values.pass2_denoise, 0.25);
assert.equal(standard.values.pass1_resolution, "608x352 (16:9)");
assert.equal(standard.values.pass2_resolution, "1280x720");
assert.equal(standard.values.pih3_version, "1.0 DWD");
assert.equal(standard.values.pih3_recipe, "stock (adapter as shipped)");
assert.notEqual(matchPreset((n) => ({ ...standard.values, pass2_engine: REFINE })[n])?.id, "standard", "a refine workflow is not Standard");

// leaving UltraFrame applies UF_EXIT_RESETS under the target's own values
assert.deepEqual(UF_EXIT_RESETS, {
    sparse_tau: 1.3, sparse_dense_blocks: "auto", sparse_start_percent: -1, sparse_sink: "auto",
    pih3_refine_steps: 2, pih3_refine_tail: 1, pass2_engine: "LoRA refine",
});
assert.ok(!("pih3_base_file" in UF_EXIT_RESETS), "leaving UltraFrame never reloads the diffusion model node");
{
    const best = byId("uf_best_2p2_dense10");
    const out = presetValuesToApply(best, standard);
    assert.deepEqual(out, { ...UF_EXIT_RESETS, ...standard.values });
    for (const [k, v] of Object.entries(UF_EXIT_RESETS)) assert.equal(out[k], k in standard.values ? standard.values[k] : v, `reset ${k}`);
    for (const k of ["sparse_tau", "sparse_dense_blocks", "sparse_start_percent", "sparse_sink", "pih3_refine_steps", "pih3_refine_tail"]) assert.equal(out[k], UF_EXIT_RESETS[k], k);
    assert.equal(out.sparse_method, "sla");
    assert.equal(out.accel_mode, "Turbo LoRA");
    assert.equal(out.pass2_engine, "LoRA refine");
}
assert.deepEqual(presetValuesToApply(standard, byId("uf_fast_3p1")), byId("uf_fast_3p1").values, "entering UltraFrame sets its own values");
assert.deepEqual(presetValuesToApply(byId("uf_fast_3p1"), byId("uf_best_2p2_dense10")), byId("uf_best_2p2_dense10").values, "UltraFrame -> UltraFrame sets its own values");

// loading never writes: run the matcher over every example workflow's widgets_values
const dir = new URL("../example_workflows/", import.meta.url);
for (const file of fs.readdirSync(dir).filter(f => f.endsWith(".json"))) {
    const node = JSON.parse(fs.readFileSync(new URL(file, dir), "utf8")).nodes.find(n => n.type === "MiniMaxH3MasterExtender");
    const names = node.inputs.filter(i => i.widget).map(i => i.name);
    const before = JSON.stringify(node.widgets_values);
    const widgets = Object.freeze(Object.fromEntries(names.map((n, i) => [n, node.widgets_values[i]])));
    matchPreset((n) => widgets[n]);
    assert.equal(JSON.stringify(node.widgets_values), before, `${file}: values unchanged on load`);
}

// the panel only imports presets.js behind try/catch and reads through matchPreset on render
const js = fs.readFileSync(new URL("../web/master_extender.js", import.meta.url), "utf8");
assert(/try \{ presetsMod = await import\("\.\/presets\.js"\)/.test(js), "guarded dynamic import");
assert(!/from "\.\/presets\.js"/.test(js), "no static import of presets.js");

console.log("presets ok");

// 2-step twins: identical to their 4-step preset except the step fields (pih3_steps 2; the 1+1 also pass1_steps 1, pih3_refine_steps 2)
{
    const byId = (id) => MASTER_PRESETS.find((p) => p.id === id);
    const twins = { pih3_opt_v1_clean_2step: ["pih3_opt_v1_clean", { pih3_steps: 2, tela_spectral_trace: "off" }],
                    pih3_fast_2step_1p1: ["pih3_fast_4p1", { pih3_steps: 2, pass1_steps: 1, pih3_refine_steps: 2 }] };
    assert(!MASTER_PRESETS.some((p) => p.id === "pih3_steppe_fast_2step"), "no 2-step Fast Steppe: the 2-step DWD latent VAE-decodes distorted");
    for (const [id, [base, steps]] of Object.entries(twins)) {
        assert.deepEqual(byId(id).values, { ...byId(base).values, ...steps }, `${id} = ${base} + ${JSON.stringify(steps)}`);
        assert.equal(matchPreset((n) => byId(id).values[n])?.id, id, `${id} matches itself, not ${base}`);
        assert.equal(matchPreset((n) => byId(base).values[n])?.id, base, `${base} still matches itself`);
    }
}

// Strict tela presets: every widget can_use_tela reads is pinned, render_backend "tela" never falls back to ComfyUI silently.
{
    const byId = (id) => MASTER_PRESETS.find((p) => p.id === id);
    const TELA_IDS = ["pih3_opt_v1_clean", "pih3_opt_v1_clean_1080p", "pih3_opt_v1_clean_2step"];
    const dirty = { render_backend: "comfyui", final_decode: "tiled", audio_refine_steps: 4, pass2_resolution: "1280x720", pass1_steps: 3, diversity_lora: "some.safetensors" };
    // the node's can_use_tela blockers that live in widgets (time_gate_json / pih3_adapter_json are forceInput sockets, never preset values)
    const canUseTela = (n) => n.pass2_resolution.startsWith("off") && Number(n.pass1_steps) === 0 && n.final_decode === "standard"
        && n.diversity_lora === "none" && Number(n.audio_refine_steps) === 0 && n.accel_mode === "pi-H3 (FL2VA adapter)"
        && n.pih3_version === "1.5 DWD" && [2, 4].includes(Number(n.pih3_steps));
    for (const id of TELA_IDS) {
        const p = byId(id);
        for (const [k, v] of Object.entries({ render_backend: "tela", final_decode: "standard", audio_refine_steps: 0, diversity_lora: "none", pass1_steps: 0, pass2_resolution: "off (pass 1 only)", accel_mode: "pi-H3 (FL2VA adapter)", pih3_version: "1.5 DWD" })) assert.equal(p.values[k], v, `${id}.${k}`);
        assert(!("time_gate_json" in p.values) && !("pih3_adapter_json" in p.values), `${id}: socket-only inputs are not preset values`);
        assert(p.hint.includes("render_backend tela") && !p.hint.includes("auto (tela)") && /no silent ComfyUI fallback/.test(p.hint), `${id} hint says strict tela`);
        // old dirty workflow -> preset: tela-eligible and strict
        for (const prev of [null, byId("standard"), byId("pih3_fast_4p1")]) {
            const node = { ...dirty, ...presetValuesToApply(prev, p, (n) => dirty[n]) };
            assert(canUseTela(node), `${id} over a dirty workflow can use tela`);
            assert.equal(node.render_backend, "tela");
            assert.equal(matchPreset((n) => node[n])?.id, id);
        }
        // leaving: any preset that does not set render_backend gets the default back (from the matched preset, and from Custom)
        for (const to of MASTER_PRESETS) {
            if (TELA_IDS.includes(to.id)) continue;
            assert.equal(presetValuesToApply(p, to).render_backend, TELA_ONLY_EXIT_RESET.render_backend, `${id} -> ${to.id} resets render_backend`);
            const custom = { ...p.values, pih3_steps: 3 };        // tweaked: matches no preset, previous = null
            assert.equal(matchPreset((n) => custom[n]), null);
            assert.equal(presetValuesToApply(null, to, (n) => custom[n]).render_backend, "auto (tela)", `Custom(tela) -> ${to.id} resets render_backend`);
            const node = { ...p.values, ...presetValuesToApply(p, to) };
            assert.equal(matchPreset((n) => node[n])?.id, to.id);
        }
    }
    assert.deepEqual(TELA_ONLY_EXIT_RESET, { render_backend: "auto (tela)" });
    // tela -> tela twin keeps tela; non-tela -> non-tela and Custom(auto) get no render_backend write
    assert.equal(presetValuesToApply(byId("pih3_opt_v1_clean"), byId("pih3_opt_v1_clean_2step")).render_backend, "tela");
    assert(!("render_backend" in presetValuesToApply(byId("pih3_fast_4p1"), byId("standard"))));
    assert(!("render_backend" in presetValuesToApply(null, byId("standard"), () => "comfyui")), "a user's comfyui choice is not touched");
    console.log("tela presets ok");

    // native 1080p twin
    const hd = byId("pih3_opt_v1_clean_1080p");
    assert.deepEqual(hd.values, { ...byId("pih3_opt_v1_clean").values, pass1_resolution: "1920x1088 (16:9)" });
    assert.equal(hd.values.pass2_resolution, "off (pass 1 only)");
    assert.equal(hd.values.render_backend, "tela");
    assert.equal(hd.values.tela_spectral_trace, "balanced (1.4x)");
    assert.equal(hd.values.pih3_steps, 4);
    assert.equal(hd.values.sla_sparsity, 0.9);
    assert.equal(hd.values.sparse_start_percent, 0.25);
    assert.equal(hd.values.sparse_method, "spark-attn");
    assert.equal(matchPreset((n) => hd.values[n])?.id, "pih3_opt_v1_clean_1080p");
    assert.equal(matchPreset((n) => byId("pih3_opt_v1_clean").values[n])?.id, "pih3_opt_v1_clean");
}

// Spectral Tracing: the 4-step tela preset turns it on (balanced 1.4x), the 2-step twin pins it off, leaving resets it to off.
{
    const byId = (id) => MASTER_PRESETS.find((p) => p.id === id);
    assert.deepEqual(SPECTRAL_EXIT_RESET, { tela_spectral_trace: "off" });
    assert.equal(byId("pih3_opt_v1_clean").values.tela_spectral_trace, "balanced (1.4x)");
    assert.equal(byId("pih3_opt_v1_clean_2step").values.tela_spectral_trace, "off");
    assert(MASTER_PRESETS.filter((p) => !p.id.startsWith("pih3_opt_v1_clean")).every((p) => p.values.tela_spectral_trace === undefined), "no other preset sets it");
    for (const to of MASTER_PRESETS) {
        if (to.values.tela_spectral_trace !== undefined) continue;
        assert.equal(presetValuesToApply(byId("pih3_opt_v1_clean"), to).tela_spectral_trace, "off", `opt_v1_clean -> ${to.id} resets spectral`);
        assert.equal(presetValuesToApply(null, to, (n) => (n === "tela_spectral_trace" ? "fast (1.75x)" : undefined)).tela_spectral_trace, "off", `Custom(fast) -> ${to.id}`);
        assert(!("tela_spectral_trace" in presetValuesToApply(null, to, (n) => (n === "tela_spectral_trace" ? "off" : undefined))), "off needs no write");
    }
    assert(!("tela_spectral_trace" in presetValuesToApply(byId("pih3_fast_4p1"), byId("standard"))));
    assert.equal(presetValuesToApply(byId("pih3_opt_v1_clean"), byId("pih3_opt_v1_clean_2step")).tela_spectral_trace, "off");
    console.log("spectral presets ok");
}
