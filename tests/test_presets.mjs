import assert from "node:assert/strict";
import fs from "node:fs";
import { MASTER_PRESETS, matchPreset, presetSelectEntries, presetValuesToApply, CUSTOM_PRESET_ID, UF_EXIT_RESETS } from "../web/presets.js";
import { pih3RecipeValue, PIH3_RECIPE_DEFAULT } from "../web/widget_migration.js";

const inputs = JSON.parse(fs.readFileSync(new URL("./fixtures/master_object_info_inputs.json", import.meta.url), "utf8"));

assert.equal(new Set(MASTER_PRESETS.map(p => p.id)).size, MASTER_PRESETS.length, "unique ids");
const PRIMARY = ["pih3_15_dwd_single_4_720_audiopost", "standard_sol", "pika_single_4_720", "pih3_15_dwd_single_4_720_fast_audiopost", "pih3_15_dwd_single_4_720", "pih3_15_dwd_single_4_720_fast", "uf_70_30_full720", "uf_70_30_3p1", "uf_70_30_3p1_audiopost"];
const OTHER = ["standard", "pika_single_720", "pih3_15_lora_single_4_720", "pih3_15_lora_single_2_720", "uf_stock_3p1", "uf_stock_2p1"];
const DELETED = ["pih3_full_2", "pih3_full_4", "pih3_single_2_720", "pih3_single_4_720", "pika_pih3_refine_2", "pika_pih3_refine_4", "pika720_pih3_refine_4_same", "pika2_pih3_2_handover_720"];
for (const id of DELETED) assert(!MASTER_PRESETS.some(p => p.id === id), `${id} was removed`);
assert.deepEqual(MASTER_PRESETS.map(p => p.id), [...PRIMARY, ...OTHER], "exact dropdown order");
assert.deepEqual(MASTER_PRESETS.filter(p => p.group === "primary").map(p => p.id), PRIMARY);
assert.deepEqual(MASTER_PRESETS.filter(p => p.group === "other").map(p => p.id), OTHER);
assert(MASTER_PRESETS.every(p => p.group === "primary" || p.group === "other"), "every preset has a group");
const LABEL = Object.fromEntries(MASTER_PRESETS.map(p => [p.id, p.label]));
const EXPECTED_LABEL = {
    pih3_15_dwd_single_4_720_audiopost: "pi-H3 1.5 \u00b7 Best Audio (384p 12-step CFG4) \u00b7 ~110 s",
    standard_sol: "Standard \u00b7 Pika + DMAD + Sol \u00b7 ~84 s",
    pika_single_4_720: "Pika \u00b7 Single-Pass 720p (4-step, tau 1.6) \u00b7 ~95 s",
    pih3_15_dwd_single_4_720_fast_audiopost: "pi-H3 1.5 \u00b7 Fast Audio (320p 8-step CFG4) \u00b7 ~95 s",
    pih3_15_dwd_single_4_720: "pi-H3 1.5 \u00b7 Stock Audio (no audio-post) \u00b7 ~88 s",
    pih3_15_dwd_single_4_720_fast: "pi-H3 1.5 \u00b7 Stock Audio Fast (tau 1.6, no audio-post) \u00b7 ~81 s",
    standard: "Standard \u00b7 Pika + DMAD (SLA, no Sol) \u00b7 ~70 s",
    pika_single_720: "Pika \u00b7 Single-Pass 720p (6-step, no DMAD) \u00b7 ~155 s",
    pih3_15_lora_single_4_720: "pi-H3 1.5 LoRA (Kijai 4-step, VAE decode) \u00b7 ~95 s",
    pih3_15_lora_single_2_720: "pi-H3 1.5 LoRA (Kijai 2-step, VAE decode) \u00b7 ~62 s",
    uf_70_30_full720: "UltraFrame + 1.5 (70/30) \u00b7 Single-Pass 720p (4-step) \u00b7 ~100 s",
    uf_70_30_3p1: "UltraFrame + 1.5 (70/30) \u00b7 Fast 3+1 720p \u00b7 ~72 s",
    uf_70_30_3p1_audiopost: "UltraFrame + 1.5 (70/30) \u00b7 Fast 3+1 + Audio-Post \u00b7 ~85 s",
    uf_stock_3p1: "UltraFrame \u00b7 Pure 3+1 720p (Ref2VA) \u00b7 ~65 s",
    uf_stock_2p1: "UltraFrame \u00b7 Pure 2+1 720p (3-step, fastest) \u00b7 ~60 s",
};
assert.deepEqual(LABEL, EXPECTED_LABEL, "exact labels");
for (const p of MASTER_PRESETS) assert(/~\d+ s$/.test(p.label), `${p.id}: label ends with a ~N s estimate`);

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

const standard = MASTER_PRESETS.find(p => p.id === "standard");
assert.equal(standard.values.pass2_engine, "LoRA refine");
const REFINE = "pi-H3 refine (DWD, no VAE decode)";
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
for (const p of MASTER_PRESETS.filter(p => !p.id.startsWith("uf_"))) {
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

// UltraFrame presets (2026-12-07)
const UF = "UltraFrame DWD (Ref2VA)";
const UF_BASE = "minimax_h3_ref2va_pruned_int8_convrot.safetensors";
const UF_STOCK = "UltraFrame \u00b7 stock (Ref2VA, overlap stab)";
const UF_MERGE = "UltraFrame \u00b7 70/30 pi-H3 1.5 action merge (blocks 0-45)";
const UF_MERGE_AP = "UltraFrame \u00b7 70/30 pi-H3 1.5 action merge + Audio-Post 320p 8-step CFG4";
const byId = (id) => MASTER_PRESETS.find(p => p.id === id);
const ufs = MASTER_PRESETS.filter(p => p.id.startsWith("uf_"));
assert.equal(ufs.length, 5);
assert(MASTER_PRESETS.some(p => p.id === "pika_single_4_720"), "existing presets stay");
for (const p of ufs) {
    assert.equal(p.values.pih3_version, UF, `${p.id}: version`);
    assert.equal(p.values.pih3_base_file, UF_BASE, `${p.id}: Ref2VA base`);
    assert.equal(p.values.accel_mode, "pi-H3 (FL2VA adapter)");
    assert.equal(p.values.sparse_method, "sol-attn");
    assert.equal(p.values.sparse_tau, 1);
    assert.equal(p.values.sparse_dense_blocks, "0, 1");
    assert.equal(p.values.sparse_sink, "exact_kv_and_rows");
    assert.equal(p.values.diversity_lora, "none");
    assert(!("shift_audio" in p.values), "shift_audio is derived from pih3_version, not a widget");
}
const full = byId("uf_70_30_full720").values;
assert.deepEqual([full.pih3_steps, full.pass1_resolution, full.pass2_resolution, full.pass2_engine, full.pih3_recipe], [4, "1280x720 (16:9)", "off (pass 1 only)", "LoRA refine", UF_MERGE]);
for (const [id, steps, recipe] of [["uf_70_30_3p1", 4, UF_MERGE], ["uf_70_30_3p1_audiopost", 4, UF_MERGE_AP], ["uf_stock_3p1", 4, UF_STOCK], ["uf_stock_2p1", 3, UF_STOCK]]) {
    const v = byId(id).values;
    assert.deepEqual([v.pih3_steps, v.pih3_refine_steps, v.pih3_refine_tail, v.pass1_resolution, v.pass2_resolution, v.pass2_engine, v.upscaler_model, v.pih3_recipe],
        [steps, steps, 1, "608x352 (16:9)", "1280x720", REFINE, "h3_upscaler_lms_v0.1.safetensors", recipe], id);
}
assert.deepEqual({ ...byId("uf_70_30_3p1_audiopost").values, pih3_recipe: UF_MERGE }, byId("uf_70_30_3p1").values, "audiopost = 3+1 + a recipe");
// leaving UltraFrame resets the widgets the other presets do not set; entering / non-UltraFrame moves do not
for (const to of MASTER_PRESETS.filter(p => !p.id.startsWith("uf_"))) {
    for (const from of ufs) {
        const node = { ...from.values, ...presetValuesToApply(from, to) };
        assert.equal(matchPreset((n) => node[n])?.id, to.id, `${from.id} -> ${to.id}`);
        for (const [k, v] of Object.entries(UF_EXIT_RESETS)) if (!(k in to.values)) assert.equal(node[k], v, `${from.id} -> ${to.id}: ${k} reset`);
        assert.equal(node.pih3_version, to.values.pih3_version, "version resets (so the derived audio shift does too)");
    }
}
assert.deepEqual(presetValuesToApply(byId("standard"), byId("pika_single_4_720")), byId("pika_single_4_720").values, "no resets outside UltraFrame");
assert.deepEqual(presetValuesToApply(byId("standard"), byId("uf_stock_3p1")), byId("uf_stock_3p1").values);
assert.deepEqual(presetValuesToApply(byId("uf_stock_3p1"), byId("uf_stock_2p1")), byId("uf_stock_2p1").values, "UltraFrame -> UltraFrame sets its own values");
console.log("ultraframe presets ok");
