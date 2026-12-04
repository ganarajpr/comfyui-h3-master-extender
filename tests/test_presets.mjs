import assert from "node:assert/strict";
import fs from "node:fs";
import { MASTER_PRESETS, matchPreset, presetSelectEntries, CUSTOM_PRESET_ID } from "../web/presets.js";
import { pih3RecipeValue, PIH3_RECIPE_DEFAULT } from "../web/widget_migration.js";

const inputs = JSON.parse(fs.readFileSync(new URL("./fixtures/master_object_info_inputs.json", import.meta.url), "utf8"));

assert.equal(new Set(MASTER_PRESETS.map(p => p.id)).size, MASTER_PRESETS.length, "unique ids");
const PRIMARY = ["pih3_15_dwd_single_4_720_audiopost", "pih3_15_dwd_single_4_720_fast_audiopost", "pih3_15_dwd_single_4_720", "pih3_15_dwd_single_4_720_fast", "pika_single_720", "standard_sol"];
const OTHER = ["standard", "pih3_15_lora_single_4_720", "pih3_15_lora_single_2_720", "pika_pih3_refine_4", "pika_pih3_refine_2", "pika720_pih3_refine_4_same", "pika2_pih3_2_handover_720", "pih3_single_4_720", "pih3_single_2_720", "pih3_full_4", "pih3_full_2"];
assert.deepEqual(MASTER_PRESETS.map(p => p.id), [...PRIMARY, ...OTHER], "exact dropdown order");
assert.deepEqual(MASTER_PRESETS.filter(p => p.group === "primary").map(p => p.id), PRIMARY);
assert.deepEqual(MASTER_PRESETS.filter(p => p.group === "other").map(p => p.id), OTHER);
assert(MASTER_PRESETS.every(p => p.group === "primary" || p.group === "other"), "every preset has a group");
const LABEL = Object.fromEntries(MASTER_PRESETS.map(p => [p.id, p.label]));
assert.equal(LABEL.pih3_15_dwd_single_4_720_audiopost, "pi-H3 1.5 DWD 4-step \u00b7 720p + Sol + Audio-Post 384p CFG4 (recommended)");
assert.equal(LABEL.pih3_15_dwd_single_4_720_fast_audiopost, "pi-H3 1.5 DWD 4-step \u00b7 720p + Sol fast (tau 1.6) + Audio-Post 320p 8-step CFG4 (fastest)");
assert.equal(LABEL.pih3_15_dwd_single_4_720, "pi-H3 1.5 DWD 4-step \u00b7 single pass 720p + Sol");
assert.equal(LABEL.pih3_15_dwd_single_4_720_fast, "pi-H3 1.5 DWD 4-step \u00b7 single pass 720p + Sol fast (tau 1.6)");
assert.equal(LABEL.pika_single_720, "Pika \u00b7 single pass 720p");
assert.equal(LABEL.standard_sol, "Standard \u00b7 Pika + DMAD + Sol");
assert.equal(LABEL.standard, "Standard \u00b7 Pika + DMAD");

// every preset still uniquely matches itself after the reorder (matchPreset returns the first hit, so order must not matter)
for (const p of MASTER_PRESETS) {
    const hits = MASTER_PRESETS.filter(q => matchPreset((n) => p.values[n], [q]));
    assert.deepEqual(hits.map(q => q.id), [p.id], `${p.id} matches only itself`);
    assert.equal(matchPreset((n) => p.values[n])?.id, p.id, `${p.id} matches itself`);
}

// dropdown entries: separator strictly between primary and other
for (const matched of [MASTER_PRESETS[0], null]) {
    const e = presetSelectEntries(matched);
    const ids = e.map(x => (x.separator ? "--sep--" : x.id));
    assert.deepEqual(ids, [...(matched ? [] : [CUSTOM_PRESET_ID]), ...PRIMARY, "--sep--", ...OTHER]);
    assert.equal(e.filter(x => x.separator).length, 1, "exactly one separator");
}
assert.deepEqual(presetSelectEntries(null, [{ id: "a", group: "primary" }]).map(x => x.id), ["custom", "a"], "no separator without other presets");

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

// exact match -> that preset; any single change -> Custom (null)
for (const p of MASTER_PRESETS) {
    const get = (n) => p.values[n];
    assert.equal(matchPreset(get)?.id, p.id, `${p.id} matches itself`);
    for (const name of Object.keys(p.values)) {
        const v = p.values[name];
        const changed = typeof v === "boolean" ? !v : typeof v === "number" ? v + 1 : v + "x";
        const m = matchPreset((n) => (n === name ? changed : p.values[n]));
        assert.notEqual(m?.id, p.id, `${p.id}: changing ${name} must not still match`);
    }
}
assert.equal(matchPreset(() => undefined), null, "missing widgets -> Custom");

// the three presets are told apart, also after "selecting" one onto a node that held another (every listed widget is written)
const byId = (id) => MASTER_PRESETS.find(p => p.id === id);
const [standard, refine2, refine4] = ["standard", "pika_pih3_refine_2", "pika_pih3_refine_4"].map(byId);
assert.equal(standard.values.pass2_engine, "LoRA refine");
const REFINE = "pi-H3 refine (DWD, no VAE decode)";
for (const p of [refine2, refine4]) {
    assert.equal(p.values.pass2_engine, REFINE);
    for (const k of ["accel_mode", "turbo_lora", "turbo_lora_strength", "pdd_nfe", "turbo_sampler", "turbo_scheduler", "pass1_resolution", "pass2_resolution"]) {
        assert.equal(p.values[k], standard.values[k], `${p.id}: ${k} is the Standard pass-1 value`);
    }
}
assert.deepEqual([refine2.values.pih3_refine_steps, refine2.values.pih3_refine_tail], [2, 1]);
assert.deepEqual([refine4.values.pih3_refine_steps, refine4.values.pih3_refine_tail], [4, 2]);
let node = {};
for (const from of MASTER_PRESETS) {
    for (const to of MASTER_PRESETS) {
        node = { ...from.values, pass2_pass: "kept" };
        Object.assign(node, to.values);
        assert.equal(matchPreset((n) => node[n])?.id, to.id, `${from.id} -> ${to.id}`);
    }
}
// a refine workflow is not Standard, and a Standard workflow from before pass2_engine existed (repaired to LoRA refine) still is
assert.notEqual(matchPreset((n) => ({ ...standard.values, pass2_engine: REFINE })[n])?.id, "standard");
assert.equal(matchPreset((n) => ({ ...standard.values, pass2_engine: "LoRA refine" })[n])?.id, "standard");
for (const hint of MASTER_PRESETS.slice(1).map(p => p.hint)) assert(hint && !hint.includes("\n"), "one-line hint");
assert(!/\d+(\.\d+)? ?s\b/.test(refine4.hint), "no timing claim for the 4-step");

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

// pih3_recipe: every preset sets it (so a preset switch never leaves an Audio-Post recipe sticky); only the Audio-Post ones pick one
const STOCK = "stock (adapter as shipped)";
const AUDIO_POST = "1.5 DWD 4-step \u00b7 Audio-Post 384p CFG4 + balanced look (recommended)";
const AUDIO_POST_FAST = "1.5 DWD 4-step \u00b7 Audio-Post 320p 8-step CFG4 + balanced look (fast)";
for (const p of MASTER_PRESETS) {
    const audio = p.id.endsWith("_audiopost");
    assert.equal(p.values.pih3_recipe, audio ? (p.id.includes("_fast_") ? AUDIO_POST_FAST : AUDIO_POST) : STOCK, `${p.id}: pih3_recipe`);
}
const ap = MASTER_PRESETS.find(p => p.id === "pih3_15_dwd_single_4_720_audiopost");
const apFast = MASTER_PRESETS.find(p => p.id === "pih3_15_dwd_single_4_720_fast_audiopost");
const single = MASTER_PRESETS.find(p => p.id === "pih3_15_dwd_single_4_720");
assert.deepEqual({ ...ap.values, pih3_recipe: STOCK }, single.values, "Audio-Post = the single-pass 720p preset + a recipe");
assert.equal(apFast.values.sparse_tau, 1.6);
assert.equal(apFast.values.pih3_recipe, AUDIO_POST_FAST);
assert.equal(matchPreset((n) => apFast.values[n])?.id, "pih3_15_dwd_single_4_720_fast_audiopost", "fast audio-post preset matches itself");
assert.equal(ap.values.pih3_recipe, AUDIO_POST);
assert.equal(matchPreset((n) => (n === "pih3_recipe" ? STOCK : ap.values[n]))?.id, "pih3_15_dwd_single_4_720", "dropping the recipe falls back to the plain preset");
assert.equal(pih3RecipeValue("", [AUDIO_POST]), PIH3_RECIPE_DEFAULT);
assert.equal(pih3RecipeValue(undefined, [AUDIO_POST]), STOCK);
assert.equal(pih3RecipeValue("gone", [AUDIO_POST]), STOCK);
assert.equal(pih3RecipeValue(AUDIO_POST, [STOCK, AUDIO_POST]), AUDIO_POST);
console.log("pih3_recipe presets ok");
