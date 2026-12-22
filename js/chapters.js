// The chapters of the guide that follow the pipeline: overview, input, steps 1-10.
import { S, h, html, fn, fnHtml, cm, pct, f4, slot, dimRgb, hexRgb, cssVar, classColor, clusterColor, gtName, leafName, rgbCss,
  paramPanel, showCategories, showScalar, rgbaFill, clearOverlays, pointInfo, E, fmt, isChanged, changedParams, CLASS_COLORS } from "./core.js";
import { polylinePoints } from "./viewer.js";
import * as C from "./charts.js";

const P = () => S.pipe.P;
const get = (stage) => S.pipe.get(stage);
const ink = () => hexRgb(cssVar("--ink"));
const ink2 = () => hexRgb(cssVar("--ink-2"));
const axisGrey = () => hexRgb(cssVar("--axis"));

// ---------- shared pieces
function shell(sec, { eyebrow, title, lead, body, tabs, chapter }) {
  sec.replaceChildren();
  if (eyebrow) sec.append(h("div", { class: "eyebrow" }, eyebrow));
  sec.append(h("h1", {}, title));
  if (lead) sec.append(h("p", { class: "lead", html: lead }));
  if (body) sec.append(html(body));
  let tabsEl = null;
  if (tabs) {
    tabsEl = h("div", { class: "tabs", role: "group", "aria-label": "What the 3D view shows" });
    const cur = S.tab[chapter.id] || tabs[0].id;
    S.tab[chapter.id] = cur;
    for (const t of tabs) {
      const b = h("button", { type: "button", "aria-pressed": String(t.id === cur), title: t.title || "" }, t.label);
      b.addEventListener("click", () => {
        S.tab[chapter.id] = t.id; S.solo = null;
        tabsEl.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        if (chapter.onTab) chapter.onTab(); else chapter.view();
      });
      tabsEl.append(b);
    }
    sec.append(h("div", { class: "muted small" }, "3D view:"), tabsEl);
  }
  const live = h("div", { class: "live" });
  sec.append(live);
  return live;
}
const tile = (t, v, d) => h("div", { class: "tile" }, h("div", { class: "t" }, t), h("div", { class: "v num" }, v), d ? h("div", { class: "d" }, d) : null);
const tiles = (...ts) => h("div", { class: "tiles" }, ...ts);
// fixed decimals for table columns
const fx = (v, d) => (Number.isFinite(v) ? Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "n/a");
function table(columns, rows, { onClick, selected, right = [] } = {}) {
  const t = h("table", { class: "data-table" });
  t.append(h("thead", {}, h("tr", {}, ...columns.map((c, i) => h("th", { class: right.includes(i) ? "r" : "" }, c)))));
  const tb = h("tbody");
  rows.forEach((r, k) => {
    const tr = h("tr", { class: (onClick ? "click" : "") + (selected === k ? " sel" : "") }, ...r.map((v, i) => h("td", { class: right.includes(i) ? "r" : "" }, v instanceof Node ? v : String(v))));
    if (onClick) tr.addEventListener("click", () => onClick(k));
    tb.append(tr);
  });
  t.append(tb);
  return h("div", { class: "tablewrap" }, t);
}
const sw = (c) => h("span", { class: "sw sq", style: { "--c": rgbCss(c), display: "inline-block", verticalAlign: "-1px", marginRight: "6px" } });
function setStageTitle(t) { const el = document.getElementById("stage-title"); if (el) el.textContent = t; }
function lines(name, paths, colors, size = 2, spacing = 0.0025, info = null, order = 2) {
  const pp = polylinePoints(paths, spacing);
  const n = pp.xyz.length / 3, rgba = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const c = Array.isArray(colors[0]) ? colors[pp.owner[i]] : colors;
    rgba[4 * i] = c[0] * 255; rgba[4 * i + 1] = c[1] * 255; rgba[4 * i + 2] = c[2] * 255; rgba[4 * i + 3] = Math.min(255, size * 64);
  }
  S.viewer.setLayer(name, { xyz: pp.xyz, rgba, pickable: !!info, info: info ? (i) => info(pp.owner[i]) : null, order });
}
function markers(name, pts, color, size = 4, info = null) {
  const xyz = Float32Array.from(pts.flat());
  const cols = Array.isArray(color[0]) ? color : pts.map(() => color);
  const rgba = new Uint8Array(pts.length * 4);
  pts.forEach((_, i) => { const c = cols[i]; rgba[4 * i] = c[0] * 255; rgba[4 * i + 1] = c[1] * 255; rgba[4 * i + 2] = c[2] * 255; rgba[4 * i + 3] = Math.min(255, size * 64); });
  S.viewer.setLayer(name, { xyz, rgba, pickable: !!info, info, order: 3 });
}
const zcm = (z) => (z - S.zmin) * 100;
const workKeys = (fnk) => { const k = new Int32Array(S.D.n); for (let i = 0; i < S.D.n; i++) k[i] = fnk(i); return k; };
const clusterKeys = (clusters) => { const k = new Int32Array(S.D.n).fill(-1); clusters.forEach((c, ci) => { for (const id of c) k[id] = ci; }); return k; };
// Labels of the work points remapped to GT ids (as _remap_pred_to_gt_ids): matched -> GT id, unmatched -> 100 + pred id.
export function remapped() {
  const lab = get("labels"), rows = get("iou").rows;
  const map = new Map([[0, 0]]);
  for (const r of rows) if (r.pred_id !== null && r.pred_id > 0) map.set(r.pred_id, r.gt_id > 0 ? r.gt_id : 100 + r.pred_id);
  return Int32Array.from(lab, (p) => (map.has(p) ? map.get(p) : 100 + p));
}
export const shootTitle = () => `${S.D.meta.name} · ${fmt(S.D.n, 0)} work points`;

// =====================================================================================================================
export const overview = {
  id: "overview", group: "Start", k: "", title: "Overview",
  render(sec) {
    const live = shell(sec, {
      eyebrow: "Interactive guide to PlantStructure/plant_structure.py",
      title: "From a point cloud to a measured maize plant",
      lead: `<code>plant_structure.py</code> takes the 3D point cloud of one maize shoot and, <b>without using any labels</b>,
        splits it into the stem and the single leaves (<b>Part A</b>). It checks that split against the hand-labelled ground
        truth with the IoU, and it builds a skeleton of the plant to measure its traits (<b>Part B</b>). This guide follows
        every step on real shoots from <code>GT_230705.bin</code>. From step 2 on, the steps run <b>live in your browser</b>:
        change a parameter and you see what it does.`,
      body: `
      <h2>The steps</h2>
      <p class="muted small">Click a box to open its chapter. Step numbers are the ones used in the code (the step 3 graph is stored but not used later).</p>
      <div id="flow-diagram"></div>
      <h2>How to use this guide</h2>
      <ol class="steplist">
        <li><b>Pick a shoot</b> at the top. Three shoots are included: <code>P06-main</code> (a large main shoot), <code>P06-t2</code> (a small tiller)
          and <code>P04-main</code> (a case with a leaf that is taken for stem).</li>
        <li><b>Go through the chapters</b> on the left. Each one says what the code does, links to the functions (click a
          <a class="fnlink" href="#code/segment_stem_and_leaf">function name</a> to read its code), and shows the result in the 3D view.</li>
        <li><b>Change parameters</b> in the panels. Everything from that step on is computed again, and the strip under the 3D view
          shows what changed further down. Changed values are marked yellow; <b>Reset all</b> at the top goes back to the defaults of the code.</li>
        <li><b>3D view</b>: drag to rotate, right-drag (or <span class="kbd">Shift</span>+drag) to pan, wheel to zoom, double-click to fit.
          Hover a point to read its values. Click an entry of the legend to show only that class.</li>
      </ol>
      <div class="callout"><b>What runs where</b>
        Step 1 (outlier removal, voxel grid, normals, PCA features) needs Open3D, so it was run in Python when the data of this
        guide was exported, and its results are loaded as they are. Steps 2 to 10 run in the browser: they are a line-by-line
        port of the Python functions, including scikit-learn's DBSCAN and KMeans (with the same random seed) and SciPy's
        Hungarian matching and Savitzky–Golay filter. At the default parameters the browser gives the same result as
        <code>plant_structure.py</code> for all three shoots: the same stem and leaf points, the same clusters at every step,
        the same IoU table and the same measurements. This was checked point by point.</div>
      <h2>This shoot right now</h2>`,
    });
    this.live = live;
    drawFlowDiagram(sec.querySelector("#flow-diagram"));
  },
  update() {
    const g = get("grow"), cl = get("clusters"), io = get("iou");
    const gtLeaves = S.D.meta.gt_leaves.length;
    const matched = io.rows.filter((r) => r.gt_id > 0 && r.pred_id !== null).length;
    this.live.replaceChildren(tiles(
      tile("Raw points", fmt(S.D.meta.counts.raw, 0)), tile("Work points (4 mm)", fmt(S.D.n, 0)),
      tile("Stem / leaf points", `${fmt(g.stem.reduce((a, b) => a + b, 0), 0)} / ${fmt(g.leaf.reduce((a, b) => a + b, 0), 0)}`),
      tile("Leaves found", fmt(cl.final.length, 0), `${gtLeaves} in the ground truth, ${matched} matched`),
      tile("Mean IoU", f4(io.mean), "stem and all GT leaves"),
      tile("Stem IoU", f4(io.binary.stem_iou)), tile("Leaf IoU", f4(io.binary.leaf_iou), "any leaf vs the rest")),
    h("p", { class: "muted small" }, changedParams().length ? `${changedParams().length} parameter(s) changed from the defaults.` :
      "All parameters at their defaults: these numbers are the ones plant_structure.py prints for this shoot."));
    this.view();
  },
  view() {
    setStageTitle("Prediction, in ground-truth colours");
    clearOverlays();
    const lab = remapped();
    const ids = [...new Set(lab)].sort((a, b) => a - b);
    showCategories({ title: "Predicted class (matched to GT ids)", keys: lab, items: ids.map((id) => ({ key: id, name: id === 0 ? "stem" : leafName(id), color: classColor(id) })),
      info: (i, it) => pointInfo(i, `prediction <b>${it ? it.name : "?"}</b>`) });
  },
};

function drawFlowDiagram(host) {
  const chip = (href, k, t, sub, cls = "") => `<a class="fchip ${cls}" href="#${href}"><span class="fk">${k}</span><span class="ft">${t}</span><span class="fs">${sub}</span></a>`;
  const ar = '<span class="farr" aria-hidden="true">→</span>';
  host.innerHTML = `
  <div class="lane"><div class="lane-t">Part A · classification and IoU <span class="muted">(classify_plant_for_iou, run_iou_evaluation)</span></div>
    <div class="lane-row">${[chip("input", "", "Input", "one shoot of GT_230705.bin", "ghost"), chip("step1", "1", "Clean", "SOR, ROR, 4 mm voxels, normals"),
      chip("step2a", "2", "Stem / leaf", "axis, score, region growing"), chip("step5a", "5", "Leaf clusters", "DBSCAN, split, merge"),
      chip("labels", "", "Labels", "work points → all points"), chip("labels", "", "IoU", "Hungarian matching")].join(ar)}</div></div>
  <div class="lane"><div class="lane-t">Part B · structure <span class="muted">(run_structure_from_xyz: steps 1, 2 and 5 again, then)</span></div>
    <div class="lane-row">${[chip("structure", "3", "k-NN graph", "stored, not used later", "ghost"), chip("structure", "4", "Stem centerline", "Laplacian contraction"),
      chip("structure", "6", "Junctions", "leaf point nearest the stem"), chip("structure", "7", "Midribs", "geodesic path to the tip"),
      chip("structure", "8–9", "Smoothing, tree", "Savitzky–Golay, networkx"), chip("measure", "10", "Measurements", "length, angle, width, area")].join(ar)}</div>
    <div class="lane-note">Leaf ids in Part B come from the IoU matching of Part A (_match_structure_leaves_to_classification). <a href="#results">Results of all 48 shoots</a></div></div>`;
}

// =====================================================================================================================
export const input = {
  id: "input", group: "Start", k: "", title: "The input data",
  render(sec) {
    this.live = shell(sec, {
      eyebrow: "Input", title: "One shoot from the labelled .bin",
      lead: `The input is <code>data/GT_230705.bin</code>, a file in CloudCompare's own binary format. ${fnHtml("CloudCompareBin")} reads it
        directly (memory-mapped), so CloudCompare does not have to be installed.`,
      body: `
      <p>The file holds a tree of folders <code>GT / Plant / &lt;plant&gt; / &lt;shoot&gt;</code> with one cloud per leaf and one for the stem.
      Every point carries four ids: <code>class_id</code> (1 = plant), <code>plant_id</code>, <code>shoot_id</code> and
      <code>leaf_id</code> (0 = stem, 1..n = leaves; −1 = invalid). ${fnHtml("read_shoots")} lists every shoot of the <code>Plant</code>
      folder (not <code>Residual</code> or <code>Soil</code>), sorted by plant and shoot id: there are 48. Each shoot is processed as its own plant.</p>
      <p>The <code>leaf_id</code> is the <b>ground truth</b> (GT). The pipeline never reads it: it is used only to score the result (IoU) and,
      in this guide, to colour the points. A few shoots have no labelled stem or no labelled leaves; they still run, and the missing IoU is
      shown as <i>n/a</i> and left out of the mean.</p>
      <div class="callout"><b>Colours</b>The 3D views of leaves use the pipeline's own palette (${fnHtml("_make_leaf_palette")}: each leaf a hue
      from a golden-ratio walk), so they look like the Python viewer. The stem is drawn dark grey here, not green: the palette gives leaf 2
      almost the same green as the stem (hue 128° against 127°), so the two could not be told apart. Every colour is named in the legend and
      on hover; click a legend row to show only that class.</div>`,
    });
  },
  update() {
    const m = S.D.meta;
    const items = Object.entries(m.gt_counts).map(([g, n]) => [Number(g), n]).sort((a, b) => a[0] - b[0]);
    const chartHost = h("div");
    this.live.replaceChildren(tiles(tile("Shoot", m.name), tile("plant_id / shoot_id", `${m.plant_id} / ${m.shoot_id}`),
      tile("Points", fmt(m.counts.raw, 0)), tile("GT leaves", fmt(m.gt_leaves.length, 0)), tile("GT stem", m.has_stem ? "labelled" : "none")), chartHost,
      h("p", { class: "muted small" }, "The 3D view shows up to 60 000 of the original points (all removed ones and a random sample of the kept ones)."));
    C.hbars(chartHost, { title: "Points per ground-truth class", subtitle: "full resolution", valueName: "points", valueFmt: (v) => fmt(v, 0),
      items: items.map(([g, n]) => ({ label: gtName(g), value: n, swatch: rgbCss(classColor(g)), color: rgbCss(slot(1)) })) });
    this.view();
  },
  view() {
    setStageTitle("Original points, ground-truth colours");
    clearOverlays();
    const keys = Int32Array.from(S.D.raw_gt);
    const ids = [...new Set(keys)].sort((a, b) => a - b);
    showCategories({ title: "Ground truth", keys, xyz: S.raw32, items: ids.map((g) => ({ key: g, name: gtName(g), color: classColor(g) })),
      info: (i, it) => `<b>original point</b><br>GT <b>${it ? it.name : "?"}</b><br>height ${cm(S.D.raw_xyz[3 * i + 2] - S.zmin)}` });
    S.viewer.fit(S.raw32);
  },
};

// =====================================================================================================================
export const step1 = {
  id: "step1", group: "Part A · classification", k: "1", title: "Clean and downsample",
  render(sec) {
    this.live = shell(sec, {
      chapter: this, eyebrow: "Step 1 · preprocess_point_cloud", title: "Remove outliers, thin the cloud, estimate normals",
      lead: `${fnHtml("preprocess_point_cloud")} prepares the cloud. The shoot is first moved so that its mean is at the origin.`,
      body: `
      <ol class="steplist">
        <li><b>Statistical outlier removal (SOR).</b> For every point, the mean distance to its <code>sor_neighbors</code> = 20 nearest
          neighbours. Points whose mean distance is more than <code>sor_std_ratio</code> = 2 standard deviations above the average are removed.</li>
        <li><b>Radius outlier removal (ROR).</b> A point with fewer than <code>ror_min_neighbors</code> = 8 others within
          <code>ror_radius</code> = 1.2 cm is removed. What is left is the <i>clean</i> cloud (used for the plant height later).</li>
        <li><b>Voxel grid.</b> The clean cloud is cut into 4 mm cubes (<code>voxel_size</code>) and every cube's points are replaced by their
          centroid. This <i>work</i> cloud is used from here on: one point per 4 mm, about 5 000 to 30 000 points per shoot.</li>
        <li><b>Normals.</b> A plane is fitted to each work point's neighbours within 3 × voxel = 1.2 cm (at most 40,
          ${fnHtml("_effective_normal_radius")}); its normal is the point's normal. Then neighbouring normals are made to point the same way
          (Open3D <code>orient_normals_consistent_tangent_plane</code>, k = 20).</li>
        <li><b>Shape features</b> (computed at the start of step 2 by ${fnHtml("_compute_multiscale_pca_features")}). For the 20, 40 and 80
          nearest neighbours, the eigenvalues λ1 ≥ λ2 ≥ λ3 of the neighbourhood give
          <i>linearity</i> (λ1 − λ2)/λ1 (line-like), <i>planarity</i> (λ2 − λ3)/λ1 (flat) and <i>curvature</i> λ3/(λ1 + λ2 + λ3) (3D, rough);
          the three scales are averaged.</li>
      </ol>`,
      tabs: [{ id: "removed", label: "Removed points" }, { id: "work", label: "Work cloud" }, { id: "nz", label: "Normal |n z|" },
        { id: "linearity", label: "Linearity" }, { id: "planarity", label: "Planarity" }, { id: "curvature", label: "Curvature" }],
    });
    sec.append(paramPanel("Step 1 parameters", ["sor_neighbors", "sor_std_ratio", "ror_radius", "ror_min_neighbors", "voxel_size",
      "normal_radius_factor", "use_adaptive_normal_radius", "normal_max_nn", "feature_scales"],
      "These run in Python (Open3D) and are fixed in this guide. In the program they can be set with --voxel_size, --sor_neighbors, --sor_std_ratio, --ror_radius and --ror_min_neighbors."));
  },
  onTab() { this.update(); },
  update() {
    const c = S.D.meta.counts;
    const counts = h("div"), hist = h("div");
    const flag = S.D.raw_flag;
    let shownRemoved = 0;
    for (let i = 0; i < flag.length; i++) if (flag[i] > 0) shownRemoved++;
    const shownKept = flag.length - shownRemoved, removed = c.removed_sor + c.removed_ror, kept = c.raw - removed;
    const over = removed > 0 && shownKept > 0 ? (shownRemoved / removed) / (shownKept / kept) : 1;
    const note = h("p", { class: "muted small" }, `The "Removed points" view shows ${fmt(shownRemoved, 0)} of the ${fmt(removed, 0)} removed points and ` +
      `${fmt(shownKept, 0)} of the ${fmt(kept, 0)} kept ones, so removed points look about ${fmt(over, 0)} times denser than they are. ` +
      `The legend counts the points shown; the chart below counts all of them.`);
    this.live.replaceChildren(note, counts, hist);
    C.hbars(counts, { title: "Points through step 1", valueName: "points", valueFmt: (v) => fmt(v, 0), labelWidth: 150,
      items: [{ label: "original", value: c.raw }, { label: "removed by SOR", value: c.removed_sor }, { label: "removed by ROR", value: c.removed_ror },
        { label: "clean", value: c.clean }, { label: "work (4 mm voxels)", value: c.work }].map((it) => ({ ...it, color: rgbCss(slot(1)) })) });
    const feat = ["linearity", "planarity", "curvature"].includes(S.tab.step1) ? S.tab.step1 : "planarity";
    const v = S.D[feat], gt = S.D.gt, hi = feat === "curvature" ? 0.34 : 1;
    const nb = 25, edges = Array.from({ length: nb + 1 }, (_, i) => (i * hi) / nb);
    const cs = new Array(nb).fill(0), cl = new Array(nb).fill(0);
    for (let i = 0; i < S.D.n; i++) {
      const b = Math.min(nb - 1, Math.floor((v[i] / hi) * nb));
      if (gt[i] === 0) cs[b]++; else if (gt[i] > 0) cl[b]++;
    }
    const thr = feat === "planarity" ? [{ x: 0.18, label: "leaf_planarity_min 0.18" }] : feat === "curvature" ? [{ x: 0.25, label: "stem_curvature_max 0.25" }] : feat === "linearity" ? [{ x: 0.6, label: "seed min 0.60" }] : [];
    C.histogramRows(hist, { title: `${feat[0].toUpperCase() + feat.slice(1)} of the work points, by ground truth`, subtitle: "Pick a feature in the 3D tabs above to see its histogram",
      edges, rows: [{ name: "GT stem", color: rgbCss(slot(1)), counts: cs }, { name: "GT leaf", color: rgbCss(slot(2)), counts: cl }],
      thresholds: thr, xFmt: (x) => fmt(x, 2), xLabel: feat });
    this.view();
  },
  view() {
    const t = S.tab.step1;
    clearOverlays();
    if (t === "removed") {
      setStageTitle("Original points: kept or removed");
      const keys = Int32Array.from(S.D.raw_flag);
      showCategories({ title: "Step 1 (points shown)", keys, xyz: S.raw32, items: [{ key: 0, name: "kept", color: axisGrey(), size: 0.8 },
        { key: 1, name: "removed by SOR", color: slot(1), size: 1.8 }, { key: 2, name: "removed by ROR", color: slot(2), size: 1.8 }],
        info: (i, it) => `<b>original point</b><br>${it ? it.name : ""}<br>GT ${gtName(S.D.raw_gt[i])}` });
      S.viewer.fit(S.raw32);
    } else if (t === "work") {
      setStageTitle("Work cloud (one point per 4 mm voxel)");
      const ids = [...new Set(S.D.gt)].sort((a, b) => a - b);
      showCategories({ title: "Ground truth", keys: Int32Array.from(S.D.gt), items: ids.map((g) => ({ key: g, name: gtName(g), color: classColor(g) })),
        info: (i) => pointInfo(i, `${S.D.raw_per_work[i]} original points in its voxel area`) });
    } else {
      const f = t === "nz" ? null : S.D[t];
      const values = f || Float64Array.from({ length: S.D.n }, (_, i) => Math.abs(S.D.normals[3 * i + 2]));
      const hi = t === "curvature" ? 0.2 : 1;
      setStageTitle(t === "nz" ? "|normal z|: 0 = upright surface, 1 = flat" : t);
      showScalar({ title: t === "nz" ? "|n z| of the normal" : t, values, lo: 0, hi,
        info: (i) => pointInfo(i, `linearity ${fmt(S.D.linearity[i], 3)} · planarity ${fmt(S.D.planarity[i], 3)}<br>curvature ${fmt(S.D.curvature[i], 3)} · |n z| ${fmt(Math.abs(S.D.normals[3 * i + 2]), 3)}`) });
    }
  },
};

// =====================================================================================================================
export const step2a = {
  id: "step2a", group: "Part A · classification", k: "2a", title: "Stem axis",
  render(sec) {
    this.live = shell(sec, {
      chapter: this, eyebrow: "Step 2 · segment_stem_and_leaf → _path_stem_axis", title: "Find the stem axis as the best path up the plant",
      lead: `Step 2 decides for every work point whether it is stem or leaf. It starts with the stem axis: ${fnHtml("_path_stem_axis")} looks for
        the best continuous, nearly upright chain of cells through the whole plant, by dynamic programming.`,
      body: `
      <ol class="steplist">
        <li><b>Weight.</b> Every point counts with 1 − |n<sub>z</sub>|: an upright surface (a stem) counts fully, a flat one (most leaf blades) not at all.</li>
        <li><b>Cells.</b> The weights are summed per 1 cm × 1 cm cell (<code>stem_path_cell</code>) and per 2 cm of height
          (<code>stem_path_slice</code>), and each cell adds its 8 neighbours, so a stem wider than one cell counts as a whole.</li>
        <li><b>Gain.</b> <i>ref</i> = the 99th percentile of the non-empty cells. A cell adds its score − 0.25 · ref
          (<code>stem_path_min_frac</code>): a cell fuller than a quarter of the fullest cells gains, an emptier one costs.</li>
        <li><b>Dynamic programming.</b> Going up one slice at a time, the best path into a cell comes from one of the 9 cells under it
          (straight up, or one cell sideways for 0.10 · ref, <code>stem_path_move_cost</code>). A path that has not gained anything is not
          continued; the cell starts a new one. The path with the highest total wins: it may start and end at any height, so it covers
          the stem and stops above it.</li>
        <li><b>Extension down</b> (${fnHtml("_extend_path_down")}). A thin lower stem has fewer points than the rest of the plant, so below the
          path's lowest cell a chain is searched with a lower bar, 0.10 · ref (<code>stem_path_extend_frac</code>), and kept if its total is positive.</li>
        <li><b>Axis points.</b> Each path cell becomes an axis point at the weighted mean (x, y) of the points within 2 cells in its slice;
          x and y are smoothed (Savitzky–Golay, window 5, order 1).</li>
      </ol>
      <p>The axis can lean or bend. It also gives the stem's height range: points more than one slice above its top or below its start get the
      distance 10 m to the axis, i.e. "no stem here". With <code>stem_axis_method = "vertical"</code> the older method is used instead: one vertical
      line through the densest 1 cm cell in the lowest 55 % of the plant (${fnHtml("_stem_xy_from_density")}).</p>
      <p class="muted small">Hover the score profile to read a slice, click it to show that slice in the map and in 3D.</p>`,
      tabs: [{ id: "axis", label: "Axis and slice" }, { id: "weight", label: "Weight 1 − |n z|" }, { id: "compare", label: "Path vs vertical axis" }],
    });
    sec.append(paramPanel("Stem axis parameters", E.STAGE_PARAMS.axis));
  },
  update() {
    const ax = get("axis");
    const prof = h("div"), heat = h("div"), slider = h("div", { class: "card" });
    this.live.replaceChildren(tiles(tile("Axis points", fmt(ax.axis.length, 0)),
      tile("Stem from", cm(ax.axis[0][2] - S.zmin), "above the lowest point"), tile("Stem to", cm(ax.axis[ax.axis.length - 1][2] - S.zmin)),
      tile("Extension", ax.vertical ? "–" : `${ax.extension} slices`), tile("ref (p99)", ax.vertical ? "–" : fmt(ax.ref, 2), "cell score")),
    ax.vertical ? h("p", { class: "callout" }, "The vertical method has no path; the axis is one vertical line.") : prof, ax.vertical ? null : slider, ax.vertical ? null : heat);
    if (ax.vertical) { this.view(); return; }
    const g = ax.grid;
    const path = ax.path;
    if (S.sel.slice === undefined || S.sel.slice >= g.NZ) S.sel.slice = path[Math.floor(path.length / 2)][0];
    const xs = path.map((p) => (g.lo[2] + (p[0] + 0.5) * g.dz - S.zmin) * 100);
    C.lineChart(prof, { title: "Cell score along the path", subtitle: "Each point is the path's cell in one 2 cm slice (cell + its 8 neighbours, weighted by 1 − |n z|)",
      x: xs, series: [{ name: "cell score", color: rgbCss(slot(1)), values: ax.profile }],
      refs: [{ y: ax.tau, label: `gain above ${fmt(P().stem_path_min_frac, 2)} · ref = ${fmt(ax.tau, 2)}` }, { y: ax.extendTau, label: `extension bar ${fmt(ax.extendTau, 2)}` }],
      marks: ax.extension ? [{ x: xs[ax.extension - 1], label: "extension ↓ | path ↑" }] : [],
      xLabel: "height (cm)", xFmt: (v) => fmt(v, 0), yFmt: (v) => fmt(v, 2), yLabel: "score",
      tipExtra: (i) => `<br>slice ${path[i][0]} · cell (${path[i][1]}, ${path[i][2]})${i < ax.extension ? "<br>part of the extension" : ""}`,
      onClick: (i) => { S.sel.slice = path[i][0]; this.update(); } });
    const inp = h("input", { type: "range", min: 0, max: g.NZ - 1, step: 1, value: S.sel.slice, style: { width: "100%" }, "aria-label": "slice" });
    const lab = h("div", { class: "small" });
    const setLab = () => { lab.textContent = `Slice ${S.sel.slice} of ${g.NZ}: ${fmt((g.lo[2] + S.sel.slice * g.dz - S.zmin) * 100, 0)}–${fmt((g.lo[2] + (S.sel.slice + 1) * g.dz - S.zmin) * 100, 0)} cm above the lowest point`; };
    setLab();
    inp.addEventListener("input", () => { S.sel.slice = Number(inp.value); setLab(); });
    inp.addEventListener("change", () => this.update());
    slider.append(lab, inp);
    const z = S.sel.slice, at = (i, j) => (z * g.NX + i) * g.NY + j;
    const pc = path.find((p) => p[0] === z);
    C.heatmap(heat, { title: "Cell scores in this slice (top view)", subtitle: pc ? "Framed: the path's cell in this slice" : "The path does not reach this slice",
      nx: g.NX, ny: g.NY, cell: g.cell, value: (i, j) => g.score[at(i, j)], valueName: "cell score",
      marks: pc ? [{ i: pc[1], j: pc[2], label: "path" }] : [], max: ax.ref * 1.2,
      tip: (i, j) => { const v = g.score[at(i, j)]; return `cell (${i}, ${j})<br>score <b>${fmt(v, 2)}</b><br>gain ${fmt(v - ax.tau, 2)}`; } });
    this.view();
  },
  view() {
    const ax = get("axis"), t = S.tab.step2a, D = S.D;
    clearOverlays();
    setStageTitle(t === "compare" ? "Path axis and vertical axis" : "Stem axis");
    const w = Float64Array.from({ length: D.n }, (_, i) => 1 - Math.abs(D.normals[3 * i + 2]));
    if (t === "weight") {
      showScalar({ title: "Weight 1 − |n z|", values: w, lo: 0, hi: 1, info: (i) => pointInfo(i, `weight ${fmt(w[i], 3)}`) });
    } else if (!ax.vertical && t === "axis") {
      const g = ax.grid, z0 = g.lo[2] + S.sel.slice * g.dz, z1 = z0 + g.dz;
      const mask = Uint8Array.from({ length: D.n }, (_, i) => (D.xyz[3 * i + 2] >= z0 && D.xyz[3 * i + 2] < z1 ? 1 : 0));
      showScalar({ title: "Weight, in the selected slice", values: w, lo: 0, hi: 1, mask, info: (i) => pointInfo(i, `weight ${fmt(w[i], 3)}`) });
    } else {
      showCategories({ title: "Work points", keys: new Int32Array(D.n), items: [{ key: 0, name: "work point", color: axisGrey(), size: 0.8 }], info: (i) => pointInfo(i) });
    }
    const axis = ax.axis, e = ax.extension;
    const info = () => `<b>stem axis</b><br>${axis.length} points, ${cm(axis[0][2] - S.zmin)} to ${cm(axis[axis.length - 1][2] - S.zmin)}`;
    if (e > 0) {
      lines("ext", [axis.slice(0, e + 1)], slot(2), 2.4, 0.002, () => "<b>extension down</b> (_extend_path_down)");
      lines("axis", [axis.slice(e)], slot(1), 2.4, 0.002, info);
    } else lines("axis", [axis], slot(1), 2.4, 0.002, info);
    markers("axispts", axis, ink(), 2.6, (i) => `<b>axis point ${i}</b><br>height ${cm(axis[i][2] - S.zmin)}<br>x ${fmt(axis[i][0] * 100, 1)} cm, y ${fmt(axis[i][1] * 100, 1)} cm`);
    const labels = [{ p: axis[axis.length - 1], text: "top of the path", className: "strong" }, { p: axis[0], text: e ? "bottom (extension)" : "start of the path" }];
    if (e) labels.push({ p: axis[e], text: "start of the path" });
    if (t === "compare") {
      const [bx, by] = D.meta.python.vertical_base_xy;
      let lo = Infinity, hi = -Infinity;
      for (let i = 2; i < D.xyz.length; i += 3) { lo = Math.min(lo, D.xyz[i]); hi = Math.max(hi, D.xyz[i]); }
      lines("vert", [[[bx, by, lo], [bx, by, hi]]], slot(3), 2.4, 0.002, () => "<b>vertical axis</b> (stem_axis_method = vertical)");
      labels.push({ p: [bx, by, hi], text: "vertical axis" });
    }
    S.viewer.setLabels(labels);
  },
};

// =====================================================================================================================
export const step2b = {
  id: "step2b", group: "Part A · classification", k: "2b", title: "Stem radius and score",
  render(sec) {
    this.live = shell(sec, {
      chapter: this, eyebrow: "Step 2 · _estimate_adaptive_stem_radius, _compute_stem_scores", title: "How stem-like is each point?",
      lead: `With the axis known, every point gets a stem score from its distance to the axis and the direction of its surface.`,
      body: `
      <ol class="steplist">
        <li><b>Distance to the axis</b> (<i>radial</i>): the horizontal distance to the axis at the point's own height (${fnHtml("_axis_at")}
          interpolates between the axis points).</li>
        <li><b>Stem radius R</b> (${fnHtml("_estimate_adaptive_stem_radius")}). In the lowest 55 % of the plant (<code>root_density_z_frac</code>), take the
          30 % of points closest to the axis; R = median + 1 · std of their distances (<code>adaptive_stem_radius_sigma</code>), clipped to
          [max(0.85 · 2 cm, 2 voxels), 1.5 · 2 cm] = [1.7 cm, 3 cm] (<code>stem_radial_max</code> with its floor and cap factors).</li>
        <li><b>Four cues</b>, each 0..1 (${fnHtml("_compute_stem_scores")}): radial score 1 − radial / R (0 at or beyond R); verticality score from
          |angle(normal, axis direction) − 90°| (${fnHtml("_compute_verticality_deg")}): a surface along the stem has its normal at 90° to the axis;
          linearity and low curvature (each rescaled to 0..1 by ${fnHtml("_normalize_01")}).</li>
        <li><b>Score</b> = weighted mean of the cues. Default weights 0.5 radial + 0.5 verticality; linearity and curvature weigh 0 because next to
          the stem they did not tell stem from leaf in the labelled data. Points with score ≥ <code>stem_score_threshold</code> = 0.5 are the
          initial stem.</li>
      </ol>
      <div class="formula">score = (w_r · (1 − radial/R) + w_l · lin + w_c · (1 − curv) + w_v · vert) / (w_r + w_l + w_c + w_v)</div>
      <p>With 0.5 / 0.5 and the threshold 0.5, a point is initial stem when its verticality score is at least its distance to the axis as a
      fraction of R: right at the axis any surface counts, at R only perfectly upright surfaces.</p>`,
      tabs: [{ id: "score", label: "Stem score" }, { id: "radial", label: "Distance to axis" }, { id: "vert", label: "Verticality score" }, { id: "initial", label: "Initial stem" }],
    });
    sec.append(paramPanel("Radius and score parameters", E.STAGE_PARAMS.score));
  },
  update() {
    const sc = get("score"), D = S.D, ri = sc.radiusInfo;
    const hist = h("div");
    let init = 0;
    for (let i = 0; i < D.n; i++) init += sc.initial[i];
    this.live.replaceChildren(tiles(tile("Stem radius R", cm(sc.R, 2), ri ? `estimate ${cm(ri.estimate, 2)}` : "fixed (not adaptive)"),
      tile("Floor / cap", ri ? `${cm(ri.floor, 2)} / ${cm(ri.cap, 2)}` : "–"), tile("Core points", ri ? fmt(ri.n_core, 0) : "–", ri ? `median ${cm(ri.core_median, 2)}, std ${cm(ri.core_std, 2)}` : ""),
      tile("Initial stem", fmt(init, 0), `score ≥ ${fmt(P().stem_score_threshold, 2)}`)), hist);
    const nb = 25, edges = Array.from({ length: nb + 1 }, (_, i) => i / nb);
    const cs = new Array(nb).fill(0), cl = new Array(nb).fill(0);
    for (let i = 0; i < D.n; i++) { const b = Math.min(nb - 1, Math.floor(sc.score[i] * nb)); if (D.gt[i] === 0) cs[b]++; else if (D.gt[i] > 0) cl[b]++; }
    C.histogramRows(hist, { title: "Stem score of the work points, by ground truth", subtitle: "A good score puts GT stem to the right of the threshold and GT leaf to the left",
      edges, rows: [{ name: "GT stem", color: rgbCss(slot(1)), counts: cs }, { name: "GT leaf", color: rgbCss(slot(2)), counts: cl }],
      thresholds: [{ x: P().stem_score_threshold, label: `threshold ${fmt(P().stem_score_threshold, 2)}` }], xFmt: (x) => fmt(x, 2), xLabel: "stem score" });
    this.view();
  },
  view() {
    const sc = get("score"), ax = get("axis"), t = S.tab.step2b, D = S.D;
    clearOverlays();
    const info = (i) => pointInfo(i, `score <b>${fmt(sc.score[i], 3)}</b> · distance ${sc.beyond[i] ? "none (beyond the path)" : cm(sc.radial[i], 2)}<br>radial score ${fmt(sc.radialScore[i], 3)} · verticality score ${fmt(sc.vertScore[i], 3)}<br>angle to axis ${fmt(sc.vdeg[i], 1)}°`);
    if (t === "score") { setStageTitle("Stem score"); showScalar({ title: "Stem score", values: sc.score, lo: 0, hi: 1, info }); }
    else if (t === "radial") {
      setStageTitle("Distance to the axis (grey: beyond the path)");
      const mask = Uint8Array.from(sc.beyond, (b) => 1 - b);
      showScalar({ title: "Distance to axis", values: Float64Array.from(sc.radial, (r) => Math.min(r, 3 * sc.R)), lo: 0, hi: 3 * sc.R, mask, info, loLabel: "0", hiLabel: `≥ ${cm(3 * sc.R, 1)} (3 R)` });
    } else if (t === "vert") { setStageTitle("Verticality score"); showScalar({ title: "Verticality score", values: sc.vertScore, lo: 0, hi: 1, info }); }
    else {
      setStageTitle("Initial stem: score ≥ threshold");
      showCategories({ title: "Initial stem", keys: Int32Array.from(sc.initial), items: [{ key: 1, name: "score ≥ threshold", color: slot(1) }, { key: 0, name: "below", color: axisGrey(), size: 0.8 }], info });
    }
    lines("axis", [ax.axis], ink(), 1.6, 0.003);
    const rings = [];
    const a = ax.axis;
    for (let q = 0; q < a.length; q += 2) {
      const ring = [];
      for (let s = 0; s <= 48; s++) { const th = (s / 48) * 2 * Math.PI; ring.push([a[q][0] + sc.R * Math.cos(th), a[q][1] + sc.R * Math.sin(th), a[q][2]]); }
      rings.push(ring);
    }
    lines("rings", rings, ink2(), 1.1, 0.003, () => `<b>stem radius R</b> = ${cm(sc.R, 2)}`);
  },
};

// =====================================================================================================================
export const step2c = {
  id: "step2c", group: "Part A · classification", k: "2c", title: "Region growing and clean-up",
  render(sec) {
    this.live = shell(sec, {
      chapter: this, eyebrow: "Step 2 · _region_grow_stem, _refine_stem_mask, _remove_small_leaf_components", title: "Grow the stem, then clean up",
      lead: `The initial stem misses parts of the stem and holds some leaf. Region growing adds similar neighbours; the clean-up removes what cannot be stem.`,
      body: `
      <ol class="steplist">
        <li><b>Seeds</b>: initial stem points that are clearly line-like (linearity ≥ 0.60, <code>stem_seed_linearity_min</code>), smooth (curvature ≤ 0.12)
          and in the core of the stem (distance ≤ 0.55 R). If there are none, initial stem points within 0.7 R.</li>
        <li><b>Region growing</b> (${fnHtml("_region_grow_stem")}): from the seeds, each point checks its 16 nearest neighbours (<code>region_grow_k</code>).
          A neighbour joins if its normal is similar (dot product ≥ 0.75), its curvature, linearity and distance to the axis differ by at most
          0.08, 0.15 and 1.2 cm, and it can be stem at all (not farther than R; not flat and rough: planarity ≥ 0.18 with curvature > 0.7 × 0.25).
          Every point that joins is checked in turn.</li>
        <li><b>Refinement</b> (${fnHtml("_refine_stem_mask")}): stem points farther than R from the axis, or leaf-like (planarity ≥ 0.18 and curvature ≥ 0.75 × 0.25),
          are taken out again.</li>
        <li><b>Leaf</b> = not stem and (planarity ≥ 0.18 or distance > 0.8 R or curvature > 0.25). Points that are neither: farther than 0.5 R → leaf, else stem.</li>
        <li><b>Small leaf blobs</b> (${fnHtml("_remove_small_leaf_components")}): connected parts of the leaf points' k-NN graph (13 neighbours, edges ≤ 7 cm,
          <code>graph_max_edge</code>) with fewer than 50 points are dropped. They are neither stem nor leaf; later they copy the label of the nearest labelled point.</li>
      </ol>
      <p class="muted small">Stem and leaf are blue and orange in these views. (The Open3D view of the program uses green and red.)</p>`,
      tabs: [{ id: "grow", label: "Region growing" }, { id: "clean", label: "Clean-up" }, { id: "final", label: "Stem / leaf" }, { id: "gt", label: "Against GT" }],
    });
    sec.append(paramPanel("Region growing and clean-up parameters", E.STAGE_PARAMS.grow));
  },
  update() {
    const g = get("grow"), sc = get("score"), D = S.D;
    let seeds = 0, grown = 0, out = 0, ua = 0, ub = 0, small = 0, stem = 0, leaf = 0;
    for (let i = 0; i < D.n; i++) {
      seeds += g.seed[i]; grown += g.grown[i]; out += g.refinedOut[i]; small += g.smallOut[i]; stem += g.stem[i]; leaf += g.leaf[i];
      if (g.unassigned[i] === 2) ua++; else if (g.unassigned[i] === 1) ub++;
    }
    // confusion against the GT majority label of each work point
    const M = { ss: 0, sl: 0, sn: 0, ls: 0, ll: 0, ln: 0 };
    for (let i = 0; i < D.n; i++) {
      const gt = D.gt[i]; if (gt < 0) continue;
      const k = (gt === 0 ? "s" : "l") + (g.stem[i] ? "s" : g.leaf[i] ? "l" : "n");
      M[k]++;
    }
    this.live.replaceChildren(tiles(tile("Seeds", fmt(seeds, 0), g.seedRelaxed ? "relaxed (no strict seeds)" : "strict"), tile("Added by growing", fmt(grown, 0)),
      tile("Removed by refinement", fmt(out, 0)), tile("Unassigned → stem / leaf", `${fmt(ua, 0)} / ${fmt(ub, 0)}`), tile("Dropped leaf blobs", fmt(small, 0), "points"),
      tile("Stem / leaf", `${fmt(stem, 0)} / ${fmt(leaf, 0)}`)),
    h("h3", {}, "Work points against the ground truth"),
    table(["", "→ stem", "→ leaf", "→ dropped"], [["GT stem", fmt(M.ss, 0), fmt(M.sl, 0), fmt(M.sn, 0)], ["GT leaf", fmt(M.ls, 0), fmt(M.ll, 0), fmt(M.ln, 0)]], { right: [1, 2, 3] }),
    h("p", { class: "muted small" }, "Counted on the work points, each with the ground-truth label most of its original points have. The IoU chapter counts the original points."));
    this.view();
  },
  view() {
    const g = get("grow"), sc = get("score"), t = S.tab.step2c, D = S.D;
    clearOverlays();
    const what = (i) => (g.seed[i] ? "seed" : g.grown[i] ? "added by region growing" : sc.initial[i] && g.stem[i] ? "initial stem" : g.refinedOut[i] ? "removed by refinement" : g.unassigned[i] === 2 ? "unassigned → stem" : g.unassigned[i] === 1 ? "unassigned → leaf" : g.smallOut[i] ? "dropped leaf blob" : g.leaf[i] ? "leaf" : g.stem[i] ? "stem" : "–");
    const info = (i) => pointInfo(i, `<b>${what(i)}</b> · final ${g.stem[i] ? "stem" : g.leaf[i] ? "leaf" : "neither"}<br>score ${fmt(sc.score[i], 3)} · distance ${sc.beyond[i] ? "beyond" : cm(sc.radial[i], 2)}<br>lin ${fmt(D.linearity[i], 2)} · plan ${fmt(D.planarity[i], 2)} · curv ${fmt(D.curvature[i], 3)}`);
    const grey = axisGrey();
    if (t === "grow") {
      setStageTitle("Seeds and region growing");
      const keys = workKeys((i) => (g.seed[i] ? 1 : g.grown[i] ? 2 : sc.initial[i] ? 3 : 0));
      showCategories({ title: "Region growing", keys, info, items: [{ key: 1, name: "seed", color: slot(1), size: 1.3 }, { key: 2, name: "added by growing", color: slot(2), size: 1.3 }, { key: 3, name: "initial stem (not a seed)", color: slot(3) }, { key: 0, name: "other", color: grey, size: 0.7 }] });
    } else if (t === "clean") {
      setStageTitle("What the clean-up changed");
      const keys = workKeys((i) => (g.refinedOut[i] ? 1 : g.unassigned[i] === 2 ? 2 : g.unassigned[i] === 1 ? 3 : g.smallOut[i] ? 4 : 0));
      showCategories({ title: "Clean-up", keys, info, items: [{ key: 1, name: "removed by refinement", color: slot(1), size: 1.3 }, { key: 2, name: "unassigned → stem", color: slot(2), size: 1.3 }, { key: 3, name: "unassigned → leaf", color: slot(3), size: 1.3 }, { key: 4, name: "dropped leaf blob", color: hexRgb(cssVar("--ink")), size: 1.3 }, { key: 0, name: "other", color: grey, size: 0.7 }] });
    } else if (t === "final") {
      setStageTitle("Result of step 2");
      const keys = workKeys((i) => (g.stem[i] ? 1 : g.leaf[i] ? 2 : 3));
      showCategories({ title: "Step 2 result", keys, info, items: [{ key: 1, name: "stem", color: slot(1) }, { key: 2, name: "leaf", color: slot(2) }, { key: 3, name: "neither (dropped)", color: hexRgb(cssVar("--ink")), size: 1.3 }] });
    } else {
      setStageTitle("Step 2 against the ground truth");
      const keys = workKeys((i) => { const gt = D.gt[i]; if (gt === 0) return g.stem[i] ? 1 : 2; if (gt > 0 && g.stem[i]) return 3; return 0; });
      showCategories({ title: "Against GT", keys, info, items: [{ key: 1, name: "GT stem → stem", color: slot(1) }, { key: 2, name: "GT stem → leaf or dropped", color: slot(2), size: 1.3 }, { key: 3, name: "GT leaf → stem", color: slot(3), size: 1.3 }, { key: 0, name: "GT leaf → leaf (or unlabelled)", color: grey, size: 0.7 }] });
    }
    lines("axis", [get("axis").axis], ink2(), 1.2, 0.004);
  },
};

// =====================================================================================================================
function clusterItems(clusters, prefix = "cluster") {
  return clusters.map((c, i) => ({ key: i, name: `${prefix} ${i + 1}`, color: clusterColor(i), n: c.length }));
}
export const step5a = {
  id: "step5a", group: "Part A · classification", k: "5a", title: "Leaf clusters: DBSCAN",
  render(sec) {
    this.live = shell(sec, {
      chapter: this, eyebrow: "Step 5 · detect_leaf_clusters → _adaptive_dbscan_params, DBSCAN", title: "Group the leaf points into leaves",
      lead: `Step 5 works on the leaf points only. A first grouping comes from DBSCAN, a density clustering: points that lie close together form a cluster.`,
      body: `
      <ol class="steplist">
        <li><b>eps from the point spacing</b> (${fnHtml("_adaptive_dbscan_params")}): with d = the median distance from a leaf point to its nearest other leaf
          point, eps = max(2.5 · d, 4 × voxel = 1.6 cm, 0.5 × <code>leaf_cluster_eps</code> = 1.4 cm).</li>
        <li><b>min_samples</b> = 40 % of the median number of points within eps among each point's 20 nearest (itself included), clipped to
          [25, n/4] and at least 5.</li>
        <li><b>DBSCAN</b> (scikit-learn): a <i>core</i> point has at least min_samples points within eps. Core points that are within eps of each other form one
          cluster, together with the non-core points next to them. The rest is noise.</li>
        <li>Clusters with fewer than 25 points (<code>leaf_cluster_min_points</code>) are dropped; the others are sorted by size, largest first.</li>
      </ol>
      <p>Two leaves that touch become one cluster here, and one leaf with a gap in the scan becomes two. The next two chapters fix both.</p>`,
    });
    sec.append(paramPanel("DBSCAN parameters", ["use_adaptive_dbscan", "dbscan_eps_nn_factor", "dbscan_eps_voxel_factor", "leaf_cluster_eps", "leaf_cluster_min_points"]));
  },
  update() {
    const cl = get("clusters");
    const bars = h("div");
    this.live.replaceChildren(tiles(tile("Leaf points", fmt(cl.leafIds.length, 0)), tile("Median NN distance", Number.isFinite(cl.avgNN) ? cm(cl.avgNN, 2) : "–"),
      tile("eps", cm(cl.eps, 2)), tile("min_samples", fmt(cl.minSamples, 0), Number.isFinite(cl.density) ? `median count ${fmt(cl.density, 0)}` : "fixed"),
      tile("Clusters ≥ 25 points", fmt(cl.dbscan.length, 0)), tile("Noise / small", fmt(cl.noise + (cl.droppedSmall || 0), 0), "points")), bars);
    C.hbars(bars, { title: "DBSCAN clusters by size", valueName: "points", valueFmt: (v) => fmt(v, 0),
      items: cl.dbscan.map((c, i) => ({ label: `cluster ${i + 1}`, value: c.length, swatch: rgbCss(clusterColor(i)), color: rgbCss(slot(1)) })),
      ref: { x: P().leaf_split_min_cluster_size, label: `split size ${fmt(P().leaf_split_min_cluster_size, 0)}` } });
    this.view();
  },
  view() {
    const cl = get("clusters");
    clearOverlays();
    setStageTitle("DBSCAN clusters (leaf points)");
    const keys = clusterKeys(cl.dbscan);
    const leaf = get("grow").leaf;
    for (let i = 0; i < S.D.n; i++) if (keys[i] < 0) keys[i] = leaf[i] ? -2 : -3;
    showCategories({ title: "DBSCAN", keys, items: [...clusterItems(cl.dbscan), { key: -2, name: "noise or small cluster", color: hexRgb(cssVar("--ink")), size: 1.2 }, { key: -3, name: "not leaf", color: axisGrey(), size: 0.6 }],
      info: (i, it) => pointInfo(i, `<b>${it ? it.name : ""}</b>${keys[i] >= 0 ? ` (${fmt(cl.dbscan[keys[i]].length, 0)} points)` : ""}`) });
  },
};

// =====================================================================================================================
export const step5b = {
  id: "step5b", group: "Part A · classification", k: "5b", title: "Split touching leaves",
  render(sec) {
    this.live = shell(sec, {
      chapter: this, eyebrow: "Step 5 · _split_nearby_leaf_clusters → _split_cluster_by_stem_angle", title: "Split a cluster that holds several leaves",
      lead: `Leaves leave the stem in different directions. A large cluster that spans a wide angle around the stem is cut by direction, but only if every part has its own base at the stem.`,
      body: `
      <ol class="steplist">
        <li>Only clusters with ≥ 3000 points (<code>leaf_split_min_cluster_size</code>) are tried.</li>
        <li>Points closer than 2 × zone to the axis (zone = <code>leaf_stem_zone</code> = 3.5 cm, so 7 cm) are left out of the angles: near the axis a few cm
          sideways is a large angle.</li>
        <li>If the outer points cover less than 30° around the stem (${fnHtml("_angular_span_deg")}, <code>leaf_split_min_angle_deg</code>), the cluster stays whole.</li>
        <li><b>KMeans</b> (scikit-learn, random_state 42, n_init 10) on (cos θ, sin θ) of the outer points, first k = 3, then k = 2
          (<code>leaf_split_max_k</code>). The inner points join the part of their nearest outer point.</li>
        <li>A k is accepted only if every part has ≥ 25 points, the part directions are ≥ 0.6 × 30° = 18° apart, every part has its own base
          (${fnHtml("_leaf_base")}: ≥ 10 points within 2 × zone of the axis) and the bases are ≥ 4 cm apart (<code>leaf_split_min_base_sep</code>).
          One leaf cut in two has one base; two leaves stuck together have two.</li>
        <li>The parts of a split cluster are tried once more (three stuck leaves can come apart in two passes). Parts under 25 points are dropped.</li>
      </ol>
      <p class="muted small">Click a row of the table to see that cluster from above.</p>`,
      tabs: [{ id: "after", label: "After the split" }, { id: "one", label: "Selected cluster" }],
    });
    sec.append(paramPanel("Split parameters", ["split_nearby_leaves", "leaf_split_min_cluster_size", "leaf_split_min_angle_deg", "leaf_split_max_k",
      "leaf_split_min_radius_factor", "leaf_split_min_base_sep", "leaf_stem_attach_factor", "leaf_stem_zone"]));
  },
  candidates() {
    const cl = get("clusters");
    const out = [];
    for (const e of cl.split.log || []) {
      out.push({ input: e.input, info: e.info, second: e.second, outputs: e.outputs, size: cl.dbscan[e.input].length });
    }
    return out;
  },
  update() {
    const cl = get("clusters");
    const cands = this.candidates();
    const big = cands.filter((c) => !c.info.small);
    if (S.sel.split === undefined || !big.some((c) => c.input === S.sel.split)) S.sel.split = big.length ? big[0].input : null;
    const reason = (c) => {
      const tries = (c.info.tries || []).map((t) => `k=${t.k}: ${t.reason || "accepted"}`).join("; ");
      const sec2 = c.second && c.second.length ? ` · 2nd pass: ${c.second.map((s) => s.split ? `split into ${s.split}` : "kept").join(", ")}` : "";
      return `${c.info.reason}${tries ? ` (${tries})` : ""}${sec2}`;
    };
    const rows = big.map((c) => [`cluster ${c.input + 1}`, fmt(c.size, 0), c.info.outer !== undefined ? fmt(c.info.outer, 0) : "–", c.info.span !== undefined ? fmt(c.info.span, 0) + "°" : "–", fmt(c.outputs, 0), reason(c)]);
    const scat = h("div");
    this.live.replaceChildren(tiles(tile("Clusters before", fmt(cl.dbscan.length, 0)), tile("Tried (≥ split size)", fmt(big.length, 0)),
      tile("Clusters after", fmt(cl.afterSplit.length, 0))),
    big.length ? table(["DBSCAN cluster", "points", "outer points", "span", "parts", "decision"], rows, { right: [1, 2, 3, 4], selected: big.findIndex((c) => c.input === S.sel.split),
      onClick: (k) => { S.sel.split = big[k].input; S.tab.step5b = "one"; document.dispatchEvent(new CustomEvent("rerender")); } }) : h("p", { class: "callout" }, "No cluster is large enough to be tried."),
    scat);
    const c = big.find((x) => x.input === S.sel.split);
    if (c && c.info.off) {
      const zone = P().leaf_stem_zone > 0 ? P().leaf_stem_zone : get("grow").R;
      const accepted = (c.info.tries || []).find((t) => !t.reason);
      const tr = accepted || (c.info.tries || [])[0];
      const n = c.info.cluster.length, groups = [];
      const parts = tr ? tr.k : 1;
      for (let p = 0; p < parts; p++) groups.push({ name: tr ? `part ${p + 1} (k = ${tr.k}${accepted ? "" : ", rejected"})` : "cluster", color: rgbCss(slot(p + 1)), x: [], y: [], r: 2 });
      const inner = { name: "inner points (left out of the angles)", color: rgbCss(axisGrey()), x: [], y: [], r: 1.6 };
      const step = Math.max(1, Math.floor(n / 2500));
      for (let a = 0; a < n; a += step) {
        const x = c.info.off[2 * a], y = c.info.off[2 * a + 1];
        if (!c.info.isOuter[a]) { inner.x.push(x); inner.y.push(y); continue; }
        const gi = tr ? tr.labels[a] : 0;
        groups[gi].x.push(x); groups[gi].y.push(y);
      }
      C.scatter(scat, { title: `Cluster ${c.input + 1} from above, around the stem axis`, subtitle: tr ? `${tr.reason ? "Rejected: " + tr.reason : "Accepted split"} · ${fmt(c.info.span, 0)}° covered by the outer points` : c.info.reason,
        groups: [...groups, inner], circles: [{ r: P().leaf_split_min_radius_factor * zone, label: `${fmt(P().leaf_split_min_radius_factor, 1)} × zone` }],
        xLabel: "x from axis (cm)", yLabel: "y from axis (cm)", tip: (g, i) => `${[...groups, inner][g].name}` });
    }
    this.view();
  },
  view() {
    const cl = get("clusters"), t = S.tab.step5b;
    clearOverlays();
    if (t === "one" && S.sel.split !== null && S.sel.split !== undefined) {
      const c = this.candidates().find((x) => x.input === S.sel.split);
      setStageTitle(`DBSCAN cluster ${S.sel.split + 1} and its parts`);
      const keys = new Int32Array(S.D.n).fill(-1);
      const accepted = (c.info.tries || []).find((x) => !x.reason);
      const tr = accepted || (c.info.tries || [])[0];
      c.info.cluster.forEach((id, a) => { keys[id] = tr ? tr.labels[a] : 0; });
      const items = [];
      for (let p = 0; p < (tr ? tr.k : 1); p++) items.push({ key: p, name: `part ${p + 1}${accepted ? "" : " (rejected k=" + tr.k + ")"}`, color: slot(p + 1) });
      items.push({ key: -1, name: "other points", color: axisGrey(), size: 0.6 });
      showCategories({ title: "Split of one cluster", keys, items, info: (i, it) => pointInfo(i, it ? it.name : "") });
    } else {
      setStageTitle("Clusters after the split");
      const keys = clusterKeys(cl.afterSplit);
      const parent = cl.split.parent || [];
      const items = clusterItems(cl.afterSplit).map((it, i) => ({ ...it, name: `${it.name}${parent.filter((p) => p === parent[i]).length > 1 ? ` (from DBSCAN ${parent[i] + 1})` : ""}` }));
      items.push({ key: -1, name: "not in a cluster", color: axisGrey(), size: 0.6 });
      showCategories({ title: "After split", keys, items, info: (i, it) => pointInfo(i, it ? it.name : "") });
    }
    lines("axis", [get("axis").axis], ink2(), 1.2, 0.004);
  },
};

// =====================================================================================================================
export const step5c = {
  id: "step5c", group: "Part A · classification", k: "5c", title: "Merge the pieces of a leaf",
  render(sec) {
    this.live = shell(sec, {
      chapter: this, eyebrow: "Step 5 · _merge_leaf_pieces, _absorb_small_stem_pieces", title: "Join pieces that belong to one leaf",
      lead: `Gaps in the scan, or the split, can leave one leaf in pieces. ${fnHtml("_merge_leaf_pieces")} joins pieces that continue each other,
        and small far pieces into the nearest leaf.`,
      body: `
      <ul>
        <li><b>Never</b> join two pieces that both touch the stem with bases ≥ 4 cm apart: they are two leaves (${fnHtml("_merge_score")}).</li>
        <li>The pieces' closest points must be within 7 cm (<code>leaf_merge_max_gap</code>, ${fnHtml("_closest_points")}).</li>
        <li><b>Direction rule.</b> The direction of each piece next to the facing point is the main axis (PCA) of its points within 15 cm
          (<code>leaf_merge_end_length</code>, ${fnHtml("_piece_direction_near")}), used only if those points are long and narrow (variance ratio ≥ 2).
          If both directions are known, the pieces are joined only if they differ by ≤ 90° and the facing ends are at most 4.5 cm sideways from
          their common direction (<code>leaf_merge_max_offset</code>): end to end, not side by side. Score = gap/7 cm + angle/90° + offset/4.5 cm.</li>
        <li><b>Far-from-stem rule</b>, when a direction is not known: a piece without a base, whose nearest point is ≥ 10 cm from the axis and that has
          less than half the points of the largest piece, joins a piece that touches the stem. Score = 3 + gap/7 cm, so direction matches go first.</li>
        <li>Greedy: the pair with the lowest score is joined first; the joined piece is scored again against all others, so a chain of pieces can grow into one leaf.</li>
        <li><b>Small pieces at the stem</b> (${fnHtml("_absorb_small_stem_pieces")}): clusters under 100 points whose nearest point is within 5 cm of the axis and that touch a
          bigger cluster (≤ 2 cm) are bits of stem or leaf base: their points join the nearest cluster within 7 cm.</li>
        <li>Finally the clusters are sorted by size and at most 50 are kept (<code>leaf_max_clusters</code>).</li>
      </ul>`,
      tabs: [{ id: "before", label: "Before merging" }, { id: "after", label: "After merging" }, { id: "final", label: "Final clusters" }],
    });
    sec.append(paramPanel("Merge parameters", ["merge_leaf_pieces", "leaf_merge_max_gap", "leaf_merge_max_angle_deg", "leaf_merge_max_offset", "leaf_merge_end_length",
      "leaf_merge_min_elongation", "leaf_orphan_min_dist", "leaf_orphan_max_frac", "leaf_small_piece_points", "leaf_small_piece_dist", "leaf_small_piece_gap", "leaf_max_clusters"]));
  },
  update() {
    const cl = get("clusters"), mg = cl.merge;
    const rows = mg.merges.map((m, k) => [String(k + 1), `${fmt(m.sa, 0)} + ${fmt(m.sb, 0)}`, m.rule, cm(m.gap, 1), Number.isFinite(m.angle) ? fmt(m.angle, 0) + "°" : "–", Number.isFinite(m.offset) ? cm(m.offset, 1) : "–", fmt(m.score, 3)]);
    const ab = cl.absorb;
    this.live.replaceChildren(tiles(tile("Pieces", fmt(cl.afterSplit.length, 0)), tile("Merges", fmt(mg.merges.length, 0)), tile("After merging", fmt(cl.afterMerge.length, 0)),
      tile("Absorbed small pieces", fmt(ab.absorbed.length, 0), ab.leftOut ? `${ab.leftOut} points left out` : ""), tile("Final clusters", fmt(cl.final.length, 0))),
    mg.merges.length ? table(["#", "points", "rule", "gap", "angle", "offset", "score"], rows, { right: [1, 3, 4, 5, 6] }) : h("p", { class: "muted" }, "No pieces were merged."),
    ab.absorbed.length ? h("p", { class: "small" }, `Absorbed: ${ab.absorbed.map((a) => `a piece of ${a.size} points`).join(", ")}.`) : null);
    this.view();
  },
  view() {
    const cl = get("clusters"), t = S.tab.step5c, mg = cl.merge;
    clearOverlays();
    const list = t === "before" ? cl.afterSplit : t === "after" ? cl.afterMerge : cl.final;
    setStageTitle(t === "before" ? "Pieces before merging" : t === "after" ? "After merging (lines: joins)" : "Final leaf clusters");
    const keys = clusterKeys(list);
    const items = [...clusterItems(list, t === "before" ? "piece" : "cluster"), { key: -1, name: "not in a cluster", color: axisGrey(), size: 0.6 }];
    showCategories({ title: t === "final" ? "Final clusters" : t === "after" ? "After merging" : "Pieces", keys, items,
      info: (i, it) => pointInfo(i, it ? `${it.name} (${fmt(it.n, 0)} points)` : "") });
    if (t !== "before" && mg.merges.length) {
      const X = S.D.xyz, P3 = (id) => [X[3 * id], X[3 * id + 1], X[3 * id + 2]];
      const segs = mg.merges.map((m) => [P3(m.pa), P3(m.pb)]);
      lines("joins", segs, ink(), 2.6, 0.0015, (k) => `<b>join ${k + 1}</b> · ${mg.merges[k].rule}<br>gap ${cm(mg.merges[k].gap, 1)}, score ${fmt(mg.merges[k].score, 3)}`);
      S.viewer.setLabels(segs.map((s, k) => ({ p: s[0], text: `join ${k + 1}` })));
    }
  },
};

// =====================================================================================================================
export const labels = {
  id: "labels", group: "Part A · classification", k: "IoU", title: "Labels and IoU",
  render(sec) {
    this.live = shell(sec, {
      chapter: this, eyebrow: "classify_plant_for_iou → propagate_labels → compute_matched_mapping", title: "Label every point and score against the ground truth",
      lead: `The clusters become labels: 0 = stem, 1..n = the leaf clusters in size order. The labels are copied to every original point and compared with the GT.`,
      body: `
      <ol class="steplist">
        <li><b>Work labels</b> (${fnHtml("classify_plant_for_iou")}): stem points get 0. Every leaf point within match_eps = max(2.8 cm, 2.5 voxels) of a cluster
          takes that cluster's id, trying the clusters from largest to smallest; the first wins. Other leaf points take the nearest cluster. Points still
          without a label (the dropped blobs) copy the label of the nearest labelled point.</li>
        <li><b>All points</b> (${fnHtml("propagate_labels")}): every original point takes the label of its nearest work point.</li>
        <li><b>IoU</b> (${fnHtml("compute_matched_mapping")}): the stem is predicted 0 against GT 0. For the leaves, the IoU of every predicted leaf with every
          GT leaf is computed and the Hungarian method (<code>linear_sum_assignment</code>) picks the pairing with the highest total IoU; a pair below
          <code>min_match_iou</code> = 0.05 counts as unmatched. An unmatched GT leaf scores 0; unmatched predictions are listed but not averaged.</li>
        <li><b>Mean IoU</b> = mean over the stem and all GT leaves. <b>Binary stem IoU</b> = stem against everything else; <b>binary leaf IoU</b> = any leaf against everything else.</li>
      </ol>
      <div class="callout warn"><b>The first cluster wins</b>A leaf point takes the largest cluster within 2.8 cm, even if it belongs to a smaller cluster. So points of a small
      cluster that lie within 2.8 cm of a larger one are labelled as the larger one. The "Relabelled points" view shows where this happens.</div>`,
      tabs: [{ id: "pred", label: "Prediction" }, { id: "gt", label: "Ground truth" }, { id: "err", label: "Errors" }, { id: "quirk", label: "Relabelled points" }],
    });
  },
  update() {
    const io = get("iou");
    const rows = io.rows;
    const bars = h("div");
    const gtRows = rows.filter((r) => r.gt_id >= 0);
    const matched = rows.filter((r) => r.gt_id > 0 && r.pred_id !== null).length;
    const py = S.D.meta.python;
    const same = !changedParams().length;
    this.live.replaceChildren(tiles(tile("Mean IoU", f4(io.mean)), tile("Stem IoU", f4(io.binary.stem_iou)), tile("Leaf IoU", f4(io.binary.leaf_iou)),
      tile("Matched leaves", `${matched} / ${S.D.meta.gt_leaves.length}`), tile("Unmatched predictions", fmt(rows.filter((r) => r.gt_id < 0).length, 0))),
    same ? h("p", { class: "callout" }, `At the default parameters plant_structure.py prints mean IoU ${f4(py.mean_iou)}, stem ${f4(py.binary.stem_iou)} and leaf ${f4(py.binary.leaf_iou)} for this shoot: the same as here.`)
      : h("p", { class: "callout" }, `With your parameters. At the defaults: mean IoU ${f4(py.mean_iou)} (now ${f4(io.mean)}, ${io.mean >= py.mean_iou ? "+" : ""}${fmt(io.mean - py.mean_iou, 4)}).`),
    bars, h("h3", {}, "IoU table"),
    table(["GT", "Pred", "name", "IoU", "GT points", "pred points"], rows.map((r) => [r.gt_id < 0 ? "–" : String(r.gt_id), r.pred_id === null ? "–" : String(r.pred_id),
      r.name, Number.isNaN(r.iou) ? "n/a" : r.iou.toFixed(4), fmt(r.gt_count, 0), fmt(r.pred_count, 0)]), { right: [0, 1, 3, 4, 5] }));
    C.hbars(bars, { title: "IoU per ground-truth class", subtitle: "Dashed: mean IoU", valueName: "IoU", valueFmt: (v) => (Number.isFinite(v) ? v.toFixed(3) : "n/a"), max: 1,
      items: gtRows.map((r) => ({ label: r.gt_id === 0 ? "stem" : `leaf_${r.gt_id}`, value: Number.isNaN(r.iou) ? 0 : r.iou, swatch: rgbCss(classColor(r.gt_id)), color: rgbCss(slot(1)),
        note: r.pred_id === null ? "no match" : `predicted ${r.pred_id}` })), ref: Number.isFinite(io.mean) ? { x: io.mean, label: `mean ${io.mean.toFixed(3)}` } : null });
    this.view();
  },
  view() {
    const t = S.tab.labels, D = S.D;
    clearOverlays();
    const lab = get("labels"), rm = remapped();
    const nameOf = (id) => (id === 0 ? "stem" : leafName(id));
    const info = (i) => pointInfo(i, `prediction <b>${nameOf(rm[i])}</b> (cluster label ${lab[i]})`);
    if (t === "gt") {
      setStageTitle("Ground truth (majority label of each work point)");
      const ids = [...new Set(D.gt)].sort((a, b) => a - b);
      showCategories({ title: "Ground truth", keys: Int32Array.from(D.gt), items: ids.map((g) => ({ key: g, name: gtName(g), color: classColor(g) })), info });
    } else if (t === "pred") {
      setStageTitle("Prediction, matched to GT ids");
      const ids = [...new Set(rm)].sort((a, b) => a - b);
      showCategories({ title: "Prediction", keys: rm, items: ids.map((id) => ({ key: id, name: nameOf(id), color: classColor(id) })), info });
    } else if (t === "err") {
      setStageTitle("Where the prediction differs from the GT");
      const keys = workKeys((i) => { const g = D.gt[i], p = rm[i]; if (g < 0) return -1; if (g === p) return 0; if (g === 0) return 1; if (p === 0) return 2; return 3; });
      showCategories({ title: "Errors", keys, info, items: [{ key: 1, name: "GT stem → leaf", color: slot(1), size: 1.3 }, { key: 2, name: "GT leaf → stem", color: slot(2), size: 1.3 },
        { key: 3, name: "GT leaf → another leaf", color: slot(3), size: 1.3 }, { key: 0, name: "correct", color: axisGrey(), size: 0.7 }, { key: -1, name: "unlabelled in GT", color: dimRgb(), size: 0.6 }] });
    } else {
      setStageTitle("Leaf points labelled with another cluster than their own");
      const own = clusterKeys(get("clusters").final);
      let moved = 0;
      const keys = workKeys((i) => { if (own[i] < 0) return 0; if (lab[i] !== own[i] + 1) { moved++; return 1; } return 0; });
      showCategories({ title: `First cluster wins: ${moved} points`, keys, info: (i) => pointInfo(i, `own cluster ${own[i] + 1}, label ${lab[i]}`),
        items: [{ key: 1, name: "took a larger cluster's id", color: slot(1), size: 1.5 }, { key: 0, name: "other", color: axisGrey(), size: 0.7 }] });
    }
  },
};

// =====================================================================================================================
export const structure = {
  id: "structure", group: "Part B · structure", k: "3–9", title: "Skeleton",
  render(sec) {
    this.live = shell(sec, {
      chapter: this, eyebrow: "run_structure_from_xyz · steps 3, 4, 6, 7, 8, 9", title: "Build the plant skeleton",
      lead: `Part B (${fnHtml("run_structure_from_xyz")}) runs steps 1, 2 and 5 again (same result) and builds a skeleton: a centerline for the stem and a midrib for every leaf.`,
      body: `
      <ol class="steplist">
        <li><b>k-NN graph</b> (step 3, ${fnHtml("build_plant_graph")}): every work point linked to its 12 nearest neighbours, edges ≤ 7 cm. It is stored in the result
          and shown with <code>--show_o3d_steps</code>; the later steps do not use it (so it is not computed here).</li>
        <li><b>Stem centerline</b> (step 4, ${fnHtml("extract_stem_centerline")}). ${fnHtml("laplacian_contract")} moves every stem point 35 times
          (<code>laplacian_iterations</code>) 55 % of the way to the mean of its 16 nearest neighbours, then 12 % back toward where it started
          (<code>laplacian_volume</code>): the stem shrinks onto its centre line. The contracted points are cut into 8 mm slices (<code>stem_z_step</code>);
          each slice with ≥ 2 points gives one centerline point (its mean). x and y are smoothed (Savitzky–Golay, window 5, order 1) and z is made to rise strictly.</li>
        <li><b>Junctions</b> (step 6, ${fnHtml("find_leaf_junctions")}): for every leaf cluster, its point nearest to the centerline, and the index of that centerline point.</li>
        <li><b>Midribs</b> (step 7, ${fnHtml("extract_leaf_midrib_path")}): a k-NN graph of the leaf (19 neighbours, edges ≤ 7.5 cm); parts that it leaves
          apart are linked through their shortest gaps (${fnHtml("_bridge_graph_gaps")}). From the junction, Dijkstra finds the farthest reachable point:
          the <b>tip</b>. The shortest path junction → tip is the midrib.</li>
        <li><b>Smoothing</b> (step 8, ${fnHtml("smooth_path")}): Savitzky–Golay, window 7, order 2, on x, y and z of the centerline and of every midrib.</li>
        <li><b>Skeleton graph</b> (step 9, ${fnHtml("build_plant_skeleton_graph")}): a networkx tree, stem nodes chained bottom to top, each midrib attached to the
          stem node nearest its junction. Written as <code>plant_skeleton_graph.gexf</code>.</li>
        <li><b>Leaf ids</b> (${fnHtml("_match_structure_leaves_to_classification")}): each leaf gets the id of the GT leaf its cluster was matched to in the IoU, or
          100 + its cluster number if it has no match (shown as <code>pred_k</code>).</li>
      </ol>`,
      tabs: [{ id: "skel", label: "Skeleton" }, { id: "contract", label: "Contraction" }, { id: "smooth", label: "Before / after smoothing" }],
    });
    sec.append(paramPanel("Structure parameters", ["laplacian_k", "laplacian_iterations", "laplacian_contract", "laplacian_volume", "stem_z_step", "stem_smooth_window",
      "leaf_graph_k", "leaf_graph_max_edge", "smooth_window", "smooth_polyorder"]));
  },
  update() {
    const st = get("structure");
    if (st.error) { this.live.replaceChildren(h("p", { class: "callout warn" }, st.error)); clearOverlays(); return; }
    const ps = S.D.meta.python.structure;
    this.live.replaceChildren(tiles(tile("Stem points", fmt(st.contracted.length / 3, 0)), tile("Centerline points", fmt(st.centerline.length, 0)),
      tile("Stem length", cm(st.stemLength)), tile("Leaves with a midrib", fmt(st.leaves.length, 0)), tile("Total skeleton", cm(st.totalLength))),
    table(["leaf", "junction height", "angle", "midrib points", "parts bridged"], st.leaves.map((l) => [h("span", {}, sw(classColor(l.id)), leafName(l.id)), cm(l.height), fmt(l.angle, 1) + "°", fmt(l.path.length, 0), l.parts > 1 ? `${l.parts} → 1` : "–"]), { right: [1, 2, 3] }),
    !changedParams().length ? h("p", { class: "muted small" }, `Python at the defaults: stem length ${cm(ps.stem_length_m)}, ${ps.n_leaves} leaves.`) : null);
    this.view();
  },
  view() {
    const st = get("structure"), t = S.tab.structure;
    clearOverlays();
    if (st.error) return;
    const D = S.D, X = D.xyz, cls = get("clusters").final;
    if (t === "contract") {
      setStageTitle("Stem points (grey) and after contraction (blue)");
      const g = get("grow");
      const keys = workKeys((i) => (g.stem[i] ? 1 : 0));
      showCategories({ title: "Stem points", keys, items: [{ key: 1, name: "stem point", color: axisGrey() }, { key: 0, name: "other", color: dimRgb(), size: 0.5 }], info: (i) => pointInfo(i) });
      const c32 = Float32Array.from(st.contracted);
      S.viewer.setLayer("contracted", { xyz: c32, rgba: rgbaFill(c32.length / 3, slot(1), 1.2), pickable: false, order: 1 });
      lines("center", [st.centerline], ink(), 2.2, 0.002, () => "<b>stem centerline</b> (before smoothing)");
      return;
    }
    setStageTitle(t === "smooth" ? "Raw (orange) and smoothed (blue) skeleton" : "Skeleton: centerline, midribs, junctions, tips");
    const leafOf = new Int32Array(D.n).fill(-1);
    for (const lf of st.leaves) for (const id of cls[lf.cluster]) leafOf[id] = lf.id;
    const ids = st.leaves.map((l) => l.id);
    showCategories({ title: "Leaves", keys: leafOf, items: [...ids.map((id) => ({ key: id, name: leafName(id), color: classColor(id), size: 0.7 })), { key: -1, name: "stem and other", color: axisGrey(), size: 0.5 }],
      info: (i) => pointInfo(i, leafOf[i] >= 0 ? `leaf ${leafName(leafOf[i])}` : "") });
    if (t === "smooth") {
      lines("raw", [st.centerline, ...st.leaves.map((l) => l.path)], slot(2), 1.8, 0.002, () => "raw path");
      lines("smooth", [st.stem, ...st.leaves.map((l) => l.smooth)], slot(1), 1.8, 0.002, () => "smoothed path");
    } else {
      lines("stemline", [st.stem], ink(), 2.6, 0.002, () => `<b>stem centerline</b> (smoothed)<br>length ${cm(st.stemLength)}`);
      lines("midribs", st.leaves.map((l) => l.smooth), st.leaves.map((l) => classColor(l.id)), 2.4, 0.002, (k) => `<b>${leafName(st.leaves[k].id)}</b> midrib<br>length ${cm(st.leaves[k].length)}`);
      markers("junctions", st.leaves.map((l) => l.junction), ink(), 4.5, (k) => `<b>junction</b> of ${leafName(st.leaves[k].id)}<br>height ${cm(st.leaves[k].height)}, angle ${fmt(st.leaves[k].angle, 1)}°`);
      markers("tips", st.leaves.map((l) => l.tip), st.leaves.map((l) => classColor(l.id)), 4.5, (k) => `<b>tip</b> of ${leafName(st.leaves[k].id)}`);
      S.viewer.setLabels(st.leaves.map((l) => ({ p: l.tip, text: leafName(l.id) })));
    }
  },
};

// =====================================================================================================================
export const measure = {
  id: "measure", group: "Part B · structure", k: "10", title: "Measurements",
  render(sec) {
    this.live = shell(sec, {
      chapter: this, eyebrow: "Step 10 · compute_measurements, leaf_width_and_area", title: "Measure the plant and every leaf",
      lead: `${fnHtml("compute_measurements")} turns the skeleton into traits. They are written to <code>measurements.csv</code> and <code>leaf_measurements.csv</code>.`,
      body: `
      <ul>
        <li><b>Plant height</b> = highest − lowest point of the clean cloud. <b>Stem length</b> = length of the smoothed centerline.</li>
        <li><b>Leaf length</b> = length of the midrib path before smoothing (the geodesic length, ${fnHtml("_path_length")}).</li>
        <li><b>Insertion height</b> = junction height − plant bottom.</li>
        <li><b>Stem–leaf angle</b> (${fnHtml("_stem_leaf_angle_deg")}) between the stem direction at the junction (central difference on the smoothed centerline) and the
          direction from the first to the 4th point of the smoothed midrib: 0° = up along the stem, 90° = horizontal, more than 90° = pointing down.</li>
        <li><b>Width and area</b> (${fnHtml("leaf_width_and_area")}): the smoothed midrib is resampled every 2 mm; every leaf point goes to its nearest midrib point
          (its position along the midrib) and keeps its offset across the midrib. In every 1 cm slice (<code>leaf_width_slice</code>) with ≥ 5 points, the main
          direction of these offsets (PCA) is the across-leaf direction, and the width is the spread from the 2nd to the 98th percentile along it.
          Max width = widest slice; area = Σ width × slice length; mean width = area / length of the slices with a width.
          A curled leaf is measured as a straight chord, so its width and area come out too small.</li>
      </ul>
      <p class="muted small">Click a leaf in the table to see its slices in 3D.</p>`,
    });
    sec.append(paramPanel("Width parameters", ["leaf_width_slice", "leaf_width_min_slice_points", "leaf_width_percentile"]));
  },
  update() {
    const st = get("structure");
    if (st.error) { this.live.replaceChildren(h("p", { class: "callout warn" }, st.error)); clearOverlays(); return; }
    if (!st.leaves.some((l) => l.id === S.sel.leaf)) S.sel.leaf = st.leaves.length ? [...st.leaves].sort((a, b) => b.area - a.area)[0].id : null;
    const lf = st.leaves.find((l) => l.id === S.sel.leaf);
    const prof = h("div"), area = h("div");
    const k = st.leaves.findIndex((l) => l.id === S.sel.leaf);
    this.live.replaceChildren(tiles(tile("Plant height", cm(st.plantHeight)), tile("Stem length", cm(st.stemLength)), tile("Leaves", fmt(st.leaves.length, 0)),
      tile("Total leaf area", fmt(st.totalArea * 1e4, 1) + " cm²")),
    table(["leaf", "length (cm)", "insertion height (cm)", "angle (°)", "max width (cm)", "mean width (cm)", "area (cm²)"],
      st.leaves.map((l) => [h("span", {}, sw(classColor(l.id)), leafName(l.id)), fx(l.length * 100, 1), fx(l.height * 100, 1), fx(l.angle, 1),
        fx(l.width * 100, 2), fx(l.meanWidth * 100, 2), fx(l.area * 1e4, 2)]),
      { right: [1, 2, 3, 4, 5, 6], selected: k, onClick: (i) => { S.sel.leaf = st.leaves[i].id; this.update(); } }), prof, area);
    if (lf && lf.slices.length) {
      const step = P().leaf_width_slice;
      const all = Array.from({ length: Math.max(...lf.slices.map((s) => s.k)) + 1 }, (_, i) => i);
      const wmap = new Map(lf.slices.map((s) => [s.k, s.width]));
      C.lineChart(prof, { title: `Width along the midrib of ${leafName(lf.id)}`, subtitle: `Slices of ${cm(step, 1)}; a gap = fewer than ${P().leaf_width_min_slice_points} points`,
        x: all.map((i) => (i + 0.5) * step * 100), series: [{ name: "width", color: rgbCss(slot(1)), values: all.map((i) => (wmap.has(i) ? wmap.get(i) * 100 : NaN)) }],
        refs: [{ y: lf.width * 100, label: `max ${cm(lf.width, 1)}` }], xLabel: "distance along the midrib (cm)", xFmt: (v) => fmt(v, 0), yFmt: (v) => (Number.isFinite(v) ? fmt(v, 1) + " cm" : "n/a"), yLabel: "width (cm)", height: 200 });
    }
    C.hbars(area, { title: "Leaf area", valueName: "area", valueFmt: (v) => fmt(v * 1e4, 1) + " cm²", items: st.leaves.map((l) => ({ label: leafName(l.id), value: l.area, swatch: rgbCss(classColor(l.id)), color: rgbCss(slot(1)) })),
      onClick: (it, i) => { S.sel.leaf = st.leaves[i].id; this.update(); } });
    this.view();
  },
  view() {
    const st = get("structure");
    clearOverlays();
    if (st.error) return;
    const lf = st.leaves.find((l) => l.id === S.sel.leaf);
    if (!lf) return;
    setStageTitle(`${leafName(lf.id)}: midrib and width slices`);
    const cl = get("clusters").final[lf.cluster];
    const keys = new Int32Array(S.D.n).fill(0);
    for (const id of cl) keys[id] = 1;
    showCategories({ title: leafName(lf.id), keys, items: [{ key: 1, name: `${leafName(lf.id)} points`, color: classColor(lf.id) }, { key: 0, name: "other", color: axisGrey(), size: 0.5 }], info: (i) => pointInfo(i) });
    lines("midrib", [lf.smooth], ink(), 2.4, 0.002, () => `<b>midrib</b> (smoothed), length ${cm(lf.length)}`);
    lines("slices", lf.slices.map((s) => [s.a, s.b]), slot(2), 1.6, 0.0015, (k) => `<b>slice ${lf.slices[k].k + 1}</b><br>width ${cm(lf.slices[k].width, 2)}`);
    markers("j", [lf.junction], ink(), 5, () => `<b>junction</b><br>insertion height ${cm(lf.height)}<br>angle ${fmt(lf.angle, 1)}°`);
    S.viewer.setLabels([{ p: lf.junction, text: "junction", className: "strong" }, { p: lf.tip, text: "tip" }]);
  },
};

export const PIPELINE_CHAPTERS = [overview, input, step1, step2a, step2b, step2c, step5a, step5b, step5c, labels, structure, measure];
