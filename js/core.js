// Shared state and helpers of the guide: parameters, colours, the 3D legend, links into the code.
import * as E from "./engine.js";
import { PointViewer } from "./viewer.js";
import { fmt } from "./charts.js";

export const REPO = "https://github.com/Deniston-Antony/Maize-plant-organ-level-trait-extraction-using-3D-point-cloud-data";
export const COMMIT = "f7cdf14";
export const ghLine = (line, end) => `${REPO}/blob/${COMMIT}/PlantStructure/plant_structure.py#L${line}${end ? "-L" + end : ""}`;

export const S = {
  code: null, results: null, shoots: null, P0: null, items: new Map(), params: new Map(),
  shootName: null, D: null, pipe: null, xyz32: null, viewer: null, chapter: null, solo: null, tab: {}, sel: {},
  cache: new Map(), // shoot name -> D
};

// ---------- small DOM helpers
export const $ = (sel, root = document) => root.querySelector(sel);
export function h(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "html") e.innerHTML = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style" && typeof v === "object") { for (const [sk, sv] of Object.entries(v)) { if (sk.startsWith("--")) e.style.setProperty(sk, sv); else e.style[sk] = sv; } }
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}
export const html = (s) => { const t = document.createElement("template"); t.innerHTML = s.trim(); return t.content; };
export const cm = (m, d = 1) => (Number.isFinite(m) ? fmt(m * 100, d) + " cm" : "n/a");
export const pct = (v, d = 1) => (Number.isFinite(v) ? fmt(v * 100, d) + " %" : "n/a");
export const f4 = (v) => (Number.isFinite(v) ? v.toFixed(4) : "n/a");

// ---------- colours
export const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
export function hexRgb(hex) {
  const m = hex.replace("#", "");
  return [parseInt(m.slice(0, 2), 16) / 255, parseInt(m.slice(2, 4), 16) / 255, parseInt(m.slice(4, 6), 16) / 255];
}
export const isDark = () => document.documentElement.dataset.theme === "dark";
export const slot = (i) => hexRgb(cssVar(`--s${i}`)); // categorical slot 1..8
export const dimRgb = () => hexRgb(cssVar("--dim"));
export const rgbCss = (c) => `rgb(${Math.round(c[0] * 255)}, ${Math.round(c[1] * 255)}, ${Math.round(c[2] * 255)})`;
const SEQ = ["100", "150", "200", "250", "300", "350", "400", "450", "500", "550", "600", "650", "700"];
export function seqRamp() { // low -> high; on the dark surface the ramp runs from dark to light
  const r = SEQ.map((k) => hexRgb(cssVar(`--seq-${k}`)));
  return isDark() ? r.reverse() : r;
}
export function seqColor(t, ramp) {
  t = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0));
  const x = t * (ramp.length - 1), i = Math.min(ramp.length - 2, Math.floor(x)), f = x - i;
  return [0, 1, 2].map((d) => ramp[i][d] + (ramp[i + 1][d] - ramp[i][d]) * f);
}
// The pipeline's own leaf colours (_make_leaf_palette): 1..50 = leaves, so they look like the Python viewer; every colour
// has a name in the legend and on hover. The stem is drawn in a dark neutral instead of the pipeline's green, because the
// palette gives leaf 2 almost the same green (hue 128 deg vs the stem's 127 deg).
export const CLASS_COLORS = (() => {
  const colors = { 0: [0.15, 0.72, 0.22] };
  const phi = 0.618033988749895;
  let hh = 0.12;
  for (let i = 1; i <= 50; i++) {
    hh = (hh + phi) % 1.0;
    const s = 0.55 + 0.40 * ((i % 3) / 2.0), v = 0.75 + 0.20 * ((i % 4) / 3.0);
    const c = v * s, x = c * (1 - Math.abs((hh * 6) % 2 - 1)), m = v - c;
    const hi = Math.floor(hh * 6) % 6;
    const [r, g, b] = [[c, x, 0], [x, c, 0], [0, c, x], [0, x, c], [x, 0, c], [c, 0, x]][hi];
    colors[i] = [r + m, g + m, b + m];
  }
  return colors;
})();
export const UNMATCHED = [0.55, 0.55, 0.55];
export const stemColor = () => (isDark() ? [0.86, 0.86, 0.86] : [0.17, 0.17, 0.17]);
export const classColor = (id) => (id === 0 ? stemColor() : id > 0 && id <= 50 ? CLASS_COLORS[id] : id >= 100 ? CLASS_COLORS[((id - 100) % 50) + 1] : UNMATCHED);
export const clusterColor = (i) => CLASS_COLORS[(i % 50) + 1]; // cluster_colors(n)[i]
export const gtName = (g) => (g === 0 ? "stem" : g > 0 ? `leaf_${g}` : "unlabelled");
export const leafName = (id) => (id >= 100 ? `pred_${id - 100}` : `leaf_${id}`);

// ---------- function links
export function fn(name, text) {
  const it = S.items.get(name);
  return h("a", { class: "fnlink", href: `#code/${name}`, title: it ? `${it.signature}\nline ${it.line}` : name }, text || name);
}
export const fnHtml = (name, text) => `<a class="fnlink" href="#code/${name}">${text || name}</a>`;

// ---------- parameters
const R = (min, max, step) => ({ min, max, step });
export const RANGES = {
  stem_path_cell: R(0.005, 0.03, 0.001), stem_path_slice: R(0.01, 0.05, 0.005), stem_path_min_frac: R(0, 1, 0.01),
  stem_path_move_cost: R(0, 0.5, 0.01), stem_path_extend_frac: R(0, 0.5, 0.01),
  stem_radial_max: R(0.005, 0.06, 0.001), stem_radial_cap_factor: R(1, 3, 0.05), stem_radial_floor_factor: R(0.2, 1.5, 0.05),
  adaptive_stem_radius_sigma: R(0, 3, 0.1), root_density_z_frac: R(0.1, 1, 0.05),
  stem_score_weight_radial: R(0, 1, 0.05), stem_score_weight_linearity: R(0, 1, 0.05), stem_score_weight_curvature: R(0, 1, 0.05),
  stem_score_weight_verticality: R(0, 1, 0.05), stem_score_threshold: R(0, 1, 0.01),
  stem_seed_linearity_min: R(0, 1, 0.01), stem_seed_curvature_max: R(0, 0.34, 0.01), stem_seed_radial_frac: R(0, 1.5, 0.05),
  region_grow_k: R(2, 40, 1), region_grow_normal_sim_min: R(0, 1, 0.01), region_grow_curvature_sim: R(0, 0.3, 0.005),
  region_grow_linearity_sim: R(0, 1, 0.01), region_grow_radial_sim: R(0, 0.05, 0.001), leaf_planarity_min: R(0, 1, 0.01),
  stem_curvature_max: R(0, 0.34, 0.005), min_leaf_component_size: R(0, 500, 5), leaf_component_graph_k: R(1, 40, 1),
  graph_max_edge: R(0.005, 0.2, 0.005),
  leaf_cluster_eps: R(0.005, 0.06, 0.001), leaf_cluster_min_points: R(2, 200, 1), leaf_max_clusters: R(1, 50, 1),
  dbscan_eps_nn_factor: R(0.5, 6, 0.1), dbscan_eps_voxel_factor: R(0.5, 8, 0.1),
  leaf_split_min_cluster_size: R(100, 10000, 100), leaf_split_min_angle_deg: R(5, 180, 1), leaf_split_max_k: R(2, 5, 1),
  leaf_split_min_radius_factor: R(0, 5, 0.1), leaf_split_min_base_sep: R(0, 0.2, 0.005), leaf_stem_attach_factor: R(0.5, 5, 0.1),
  leaf_merge_max_gap: R(0.005, 0.2, 0.005), leaf_merge_max_angle_deg: R(5, 90, 1), leaf_merge_max_offset: R(0.005, 0.2, 0.005),
  leaf_merge_end_length: R(0.02, 0.4, 0.01), leaf_merge_min_elongation: R(1, 10, 0.1), leaf_orphan_min_dist: R(0, 0.4, 0.01),
  leaf_orphan_max_frac: R(0, 1, 0.05), leaf_small_piece_points: R(0, 1000, 10), leaf_small_piece_dist: R(0, 0.2, 0.005),
  leaf_small_piece_gap: R(0, 0.1, 0.005), leaf_stem_zone: R(0, 0.1, 0.0025),
  laplacian_k: R(2, 40, 1), laplacian_iterations: R(0, 100, 1), laplacian_contract: R(0, 1, 0.01), laplacian_volume: R(0, 1, 0.01),
  stem_z_step: R(0.002, 0.05, 0.001), stem_smooth_window: R(1, 21, 1), leaf_graph_k: R(2, 40, 1), leaf_graph_max_edge: R(0.01, 0.2, 0.005),
  smooth_window: R(1, 31, 1), smooth_polyorder: R(0, 5, 1),
  leaf_width_slice: R(0.002, 0.05, 0.001), leaf_width_min_slice_points: R(1, 50, 1), leaf_width_percentile: R(0, 25, 0.5),
};
export const CHOICES = { stem_axis_method: ["path", "vertical"] };
export const LIVE = new Set(Object.values(E.STAGE_PARAMS).flat());
export const isChanged = (name) => S.pipe && JSON.stringify(S.pipe.P[name]) !== JSON.stringify(S.P0[name]);
export const changedParams = () => (S.pipe ? Object.keys(S.P0).filter(isChanged) : []);
const listeners = new Set();
export const onParams = (f) => listeners.add(f);
export function setParam(name, value) {
  S.pipe.set(name, value);
  for (const f of listeners) f(name);
}
export function resetAll() {
  for (const name of changedParams()) S.pipe.set(name, S.P0[name]);
  for (const f of listeners) f(null);
}
const decimals = (step) => (String(step).split(".")[1] || "").length;
const showVal = (name, v) => {
  if (typeof v === "boolean") return v ? "on" : "off";
  if (typeof v === "string") return v;
  if (Array.isArray(v)) return `(${v.join(", ")})`;
  const r = RANGES[name];
  return r ? v.toFixed(Math.max(decimals(r.step), 0)) : String(v);
};
// One parameter row: control, default, comment from the code, functions that read it.
export function paramRow(name, { live = LIVE.has(name) } = {}) {
  const p = S.params.get(name);
  if (!p) return h("div", { class: "param" }, `unknown parameter ${name}`);
  const row = h("div", { class: "param", "data-param": name });
  const ctl = h("div", { class: "pctl" });
  const cur = () => (S.pipe ? S.pipe.P[name] : S.P0[name]);
  const update = () => { row.classList.toggle("changed", live && isChanged(name)); };
  if (!live) {
    ctl.append(h("span", { class: "num" }, showVal(name, S.P0[name])), h("span", { class: "muted small" }, " fixed here (Step 1 runs in Python)"));
  } else if (typeof S.P0[name] === "boolean") {
    const sw = h("label", { class: "switch", title: name }, h("input", { type: "checkbox", "aria-label": name }), h("span"));
    const inp = sw.querySelector("input");
    inp.checked = cur();
    inp.addEventListener("change", () => { setParam(name, inp.checked); update(); });
    ctl.append(sw, h("span", { class: "muted small" }, inp.checked ? "on" : "off"));
    inp.addEventListener("change", () => { ctl.lastChild.textContent = inp.checked ? "on" : "off"; });
    row._sync = () => { inp.checked = cur(); ctl.lastChild.textContent = inp.checked ? "on" : "off"; update(); };
  } else if (CHOICES[name]) {
    const sel = h("select", { "aria-label": name }, ...CHOICES[name].map((c) => h("option", { value: c }, c)));
    sel.value = cur();
    sel.addEventListener("change", () => { setParam(name, sel.value); update(); });
    ctl.append(sel);
    row._sync = () => { sel.value = cur(); update(); };
  } else {
    const r = RANGES[name] || R(0, Math.max(1, S.P0[name] * 4), S.P0[name] >= 10 ? 1 : 0.001);
    const rng = h("input", { type: "range", min: r.min, max: r.max, step: r.step, "aria-label": name });
    const num = h("input", { type: "number", min: r.min, max: r.max, step: r.step, "aria-label": name + " value" });
    rng.value = cur(); num.value = showVal(name, cur());
    const isInt = Number.isInteger(S.P0[name]) && Number.isInteger(r.step);
    const commit = (v) => {
      v = Number(v);
      if (!Number.isFinite(v)) return;
      if (isInt) v = Math.round(v);
      setParam(name, v); rng.value = v; num.value = showVal(name, v); update();
    };
    rng.addEventListener("input", () => { num.value = showVal(name, Number(rng.value)); });
    rng.addEventListener("change", () => commit(rng.value));
    num.addEventListener("change", () => commit(num.value));
    ctl.append(rng, num);
    row._sync = () => { rng.value = cur(); num.value = showVal(name, cur()); update(); };
  }
  const reset = h("button", { class: "btn small reset", type: "button", title: "Back to the default" }, "reset");
  reset.addEventListener("click", () => { setParam(name, S.P0[name]); row._sync && row._sync(); });
  if (live) ctl.append(reset);
  const used = (p.used_by || []).slice(0, 6);
  const desc = h("div", { class: "pd" },
    h("span", {}, p.comment || ""), " ",
    h("span", { class: "def" }, `Default ${showVal(name, S.P0[name])}.`), " ",
    used.length ? h("span", {}, "Read by ", ...used.flatMap((u, i) => [i ? ", " : "", fn(u)]), ".") : null,
    " ", h("a", { href: ghLine(p.line), target: "_blank", rel: "noopener", class: "small" }, `line ${p.line}`));
  row.append(h("div", { class: "pn" }, name), ctl, desc);
  update();
  return row;
}
export function paramPanel(title, names, note) {
  const box = h("div", { class: "params" });
  const head = h("div", { class: "ph" }, h("span", { class: "t" }, title));
  const live = names.some((n) => LIVE.has(n));
  if (live) {
    const b = h("button", { class: "btn small", type: "button" }, "Reset these");
    b.addEventListener("click", () => { for (const n of names) if (isChanged(n)) S.pipe.set(n, S.P0[n]); for (const f of listeners) f(null); box.querySelectorAll(".param").forEach((r) => r._sync && r._sync()); });
    head.append(b);
  }
  box.append(head);
  if (note) box.append(h("div", { class: "param" }, h("div", { class: "pd" }, note)));
  for (const n of names) box.append(paramRow(n));
  box._sync = () => box.querySelectorAll(".param").forEach((r) => r._sync && r._sync());
  return box;
}

// ---------- 3D view helpers
export function viewer() { return S.viewer; }
export function makeViewer(host) { S.viewer = new PointViewer(host); return S.viewer; }
const legendEl = () => $("#legend3d");
function legendHead(title) { // title row with a button that folds the legend away
  const lg = legendEl();
  if (S.legendFolded === undefined) S.legendFolded = window.innerWidth < 700; // small screens: folded at first
  const b = h("button", { class: "lg-fold", type: "button", "aria-expanded": String(!S.legendFolded), title: "Fold the legend" }, S.legendFolded ? "show ▴" : "hide ▾");
  b.addEventListener("click", () => { S.legendFolded = !S.legendFolded; lg.classList.toggle("folded", S.legendFolded); b.textContent = S.legendFolded ? "show ▴" : "hide ▾"; b.setAttribute("aria-expanded", String(!S.legendFolded)); });
  lg.classList.toggle("folded", !!S.legendFolded);
  return h("div", { class: "lg-head" }, h("span", { class: "lg-title" }, title), b);
}
// Categorical colouring of the work cloud (or of `xyz` if given). items: [{key, name, color, n, size}]; keys: Int32Array per
// point. info(i) -> html. Clicking a legend entry shows that class alone (the others turn grey).
export function showCategories({ title, keys, items, info, xyz = S.xyz32, layer = "cloud", size = 1, dimOthers = null }) {
  const n = xyz.length / 3;
  const byKey = new Map(items.map((it) => [it.key, it]));
  const counts = new Map();
  for (let i = 0; i < n; i++) counts.set(keys[i], (counts.get(keys[i]) || 0) + 1);
  for (const it of items) if (it.n === undefined) it.n = counts.get(it.key) || 0;
  const draw = () => {
    const rgba = new Uint8Array(n * 4);
    const dim = dimRgb();
    const solo = S.solo;
    for (let i = 0; i < n; i++) {
      const it = byKey.get(keys[i]);
      let c = it ? it.color : dim, s = (it && it.size) || size;
      if (it && it.hidden) s = 0;
      if (solo !== null && byKey.has(solo) && keys[i] !== solo) { c = dim; s *= 0.7; }
      if (dimOthers && !it) s *= 0.7;
      rgba[4 * i] = c[0] * 255; rgba[4 * i + 1] = c[1] * 255; rgba[4 * i + 2] = c[2] * 255; rgba[4 * i + 3] = Math.min(255, s * 64);
    }
    S.viewer.setLayer(layer, { xyz, rgba, info: (i) => info(i, byKey.get(keys[i])) });
  };
  draw();
  const lg = legendEl();
  lg.replaceChildren(legendHead(title));
  lg.hidden = false;
  const shown = items.filter((it) => it.n > 0 || it.always);
  const maxItems = 60;
  const list = h("div", { class: "lg-list" });
  lg.classList.toggle("cols2", shown.length > 10);
  lg.append(list);
  for (const it of shown.slice(0, maxItems)) {
    const row = h("div", { class: "lg-item" + (S.solo === it.key ? " solo" : ""), role: "button", tabindex: "0", title: "Click to show only this class" },
      h("span", { class: "sw", style: { "--c": rgbCss(it.color) } }), h("span", {}, it.name), h("span", { class: "lg-n" }, fmt(it.n, 0)));
    const toggle = () => {
      S.solo = S.solo === it.key ? null : it.key;
      lg.querySelectorAll(".lg-item").forEach((r) => r.classList.remove("solo"));
      if (S.solo === it.key) row.classList.add("solo");
      draw();
    };
    row.addEventListener("click", toggle);
    row.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
    list.append(row);
  }
  if (shown.length > maxItems) lg.append(h("div", { class: "muted small" }, `+ ${shown.length - maxItems} more`));
  return draw;
}
// Continuous colouring (sequential ramp). values: per point; lo, hi: ramp ends.
export function showScalar({ title, values, lo, hi, info, xyz = S.xyz32, layer = "cloud", loLabel, hiLabel, mask = null }) {
  const n = xyz.length / 3, ramp = seqRamp(), dim = dimRgb();
  const rgba = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const c = mask && !mask[i] ? dim : seqColor((values[i] - lo) / (hi - lo || 1), ramp);
    rgba[4 * i] = c[0] * 255; rgba[4 * i + 1] = c[1] * 255; rgba[4 * i + 2] = c[2] * 255; rgba[4 * i + 3] = mask && !mask[i] ? 45 : 64;
  }
  S.viewer.setLayer(layer, { xyz, rgba, info });
  const lg = legendEl();
  const grad = `linear-gradient(90deg, ${ramp.map((c, i) => `${rgbCss(c)} ${(i / (ramp.length - 1) * 100).toFixed(0)}%`).join(", ")})`;
  lg.classList.remove("cols2");
  lg.replaceChildren(legendHead(title), h("div", { class: "ramp", style: { background: grad } }),
    h("div", { class: "ramp-labels" }, h("span", {}, loLabel ?? fmt(lo, 3)), h("span", {}, hiLabel ?? fmt(hi, 3))));
  lg.hidden = false;
}
// Lines (drawn as dense points) and markers on top of the cloud.
export function rgbaFill(n, color, size = 1) {
  const a = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) { a[4 * i] = color[0] * 255; a[4 * i + 1] = color[1] * 255; a[4 * i + 2] = color[2] * 255; a[4 * i + 3] = Math.min(255, size * 64); }
  return a;
}
export function clearOverlays() { S.viewer.clearLayers(["cloud"]); S.viewer.setLabels([]); }
export function pointInfo(i, extra = "") {
  const D = S.D;
  const z = D.xyz[3 * i + 2] - S.zmin;
  return `<b>work point ${i}</b><br>height ${cm(z)} · GT ${gtName(D.gt[i])}${extra ? "<br>" + extra : ""}`;
}
export { E, fmt };
