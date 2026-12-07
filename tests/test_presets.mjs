import assert from "node:assert/strict";
import fs from "node:fs";
import { MASTER_PRESETS, matchPreset, presetSelectEntries, presetValuesToApply, CUSTOM_PRESET_ID, UF_EXIT_RESETS } from "../web/presets.js";

const inputs = JSON.parse(fs.readFileSync(new URL("./fixtures/master_object_info_inputs.json", import.meta.url), "utf8"));

// The dropdown is exactly five presets, all primary: the four benchmarked UltraFrame configurations and Standard (Pika + DMAD).
const IDS = ["uf_best_2p2_dense10", "uf_best_photoreal_2p2_dense10", "uf_allrounder_2p2", "uf_fast_3p1", "standard"];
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
    standard: "Standard · Pika + DMAD · ~70 s",
}, "exact labels");
for (const p of MASTER_PRESETS) {
    assert(/~\d+ s$/.test(p.label), `${p.id}: label ends with a ~N s estimate`);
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
const UF_BASE = "minimax_h3_ref2va_pruned_int8_convrot.safetensors";
const REFINE = "pi-H3 refine (DWD, no VAE decode)";
const UF_V2 = "UltraFrame · 50/50 pi-H3 1.5 + v2 polish (recommended)";
const UF_V2_REAL = "UltraFrame · 50/50 pi-H3 1.5 + v2 polish + RealismSlider (photoreal)";
const byId = (id) => MASTER_PRESETS.find(p => p.id === id);
const ufs = MASTER_PRESETS.filter(p => p.values.pih3_version === UF);
assert.deepEqual(ufs.map(p => p.id), IDS.slice(0, 4));
for (const p of ufs) {
    const v = p.values;
    assert.deepEqual([v.pih3_base_file, v.accel_mode, v.diversity_lora, v.handover_pass1_steps, v.pass1_resolution, v.pass2_resolution, v.pass2_engine, v.upscaler_model, v.pih3_steps, v.pih3_refine_steps, v.sla_enabled, v.sparse_method, v.sparse_sink],
        [UF_BASE, "pi-H3 (FL2VA adapter)", "none", 0, "608x352 (16:9)", "1280x720", REFINE, "h3_upscaler_lms_v0.1.safetensors", 4, 4, true, "sol-attn", "exact_kv_and_rows"], p.id);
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
    pih3_base_file: "minimax_h3_fl2va_pruned_int8_convrot.safetensors", pih3_refine_steps: 2, pih3_refine_tail: 1, pass2_engine: "LoRA refine",
});
{
    const best = byId("uf_best_2p2_dense10");
    const out = presetValuesToApply(best, standard);
    assert.deepEqual(out, { ...UF_EXIT_RESETS, ...standard.values });
    for (const [k, v] of Object.entries(UF_EXIT_RESETS)) assert.equal(out[k], k in standard.values ? standard.values[k] : v, `reset ${k}`);
    for (const k of ["sparse_tau", "sparse_dense_blocks", "sparse_start_percent", "sparse_sink", "pih3_base_file", "pih3_refine_steps", "pih3_refine_tail"]) assert.equal(out[k], UF_EXIT_RESETS[k], k);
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
