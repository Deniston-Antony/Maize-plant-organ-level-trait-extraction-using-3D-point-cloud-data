import * as E from "../js/engine.js";

const log = (o) => fetch("/log", { method: "POST", body: JSON.stringify(o) });
const out = document.getElementById("out");

// partition agreement: for each JS cluster, the Python cluster holding most of its points; count points that disagree
function comparePartition(n, jsClusters, pyLabels) {
  const js = new Int32Array(n).fill(-1);
  jsClusters.forEach((c, i) => { for (const id of c) js[id] = i; });
  const nPy = Math.max(-1, ...pyLabels) + 1;
  const counts = new Map();
  for (let i = 0; i < n; i++) if (js[i] >= 0 || pyLabels[i] >= 0) { const k = js[i] + "," + pyLabels[i]; counts.set(k, (counts.get(k) || 0) + 1); }
  const best = new Map();
  for (const [k, c] of counts) { const [a, b] = k.split(",").map(Number); if (a < 0) continue; if (!best.has(a) || best.get(a)[1] < c) best.set(a, [b, c]); }
  let wrong = 0, sameOrder = true;
  for (let i = 0; i < n; i++) {
    if (js[i] < 0 && pyLabels[i] < 0) continue;
    const m = js[i] >= 0 ? best.get(js[i])[0] : -1;
    if (m !== pyLabels[i]) wrong++;
    if (js[i] !== pyLabels[i]) sameOrder = false;
  }
  return { js: jsClusters.length, py: nPy, wrongPoints: wrong, sameOrder };
}
const maxAbs = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const diffCount = (a, b) => { let c = 0; for (let i = 0; i < a.length; i++) if ((a[i] ? 1 : 0) !== (b[i] ? 1 : 0)) c++; return c; };

async function main() {
  const rs = [];
  {
    // numpy.random.RandomState(42).random_sample(3)
    const want = [0.3745401188473625, 0.9507143064099162, 0.7319939418114051];
    const got = E._testRandom(42, 3);
    rs.push({ test: "RandomState(42)", ok: got.every((v, i) => v === want[i]), got });
    await log(rs[rs.length - 1]);
  }
  const code = await (await fetch("../data/code.json")).json();
  const P0 = E.defaultParams(code);
  for (const name of ["P06-t2", "P06-main", "P04-main"]) {
    const buf = await (await fetch(`../data/${name}.bin`)).arrayBuffer();
    const D = E.parseBundle(buf);
    const py = D.meta.python;
    const pipe = new E.Pipeline(D, P0);
    const r = { shoot: name, n: D.n };
    const ax = pipe.get("axis");
    r.axis = { js: ax.axis.length, py: py.stem_axis.length, maxDiff: ax.axis.length === py.stem_axis.length ? Math.max(...ax.axis.map((p, i) => Math.max(...p.map((v, d) => Math.abs(v - py.stem_axis[i][d]))))) : null };
    const sc = pipe.get("score");
    r.radius = { js: sc.R, py: py.stem_radius };
    r.scoreMaxDiff = maxAbs(sc.score, D.py_score);
    const g = pipe.get("grow");
    r.stem = { js: g.stem.reduce((s, v) => s + v, 0), py: py.stem_points, differ: diffCount(g.stem, D.py_stem) };
    r.leaf = { js: g.leaf.reduce((s, v) => s + v, 0), py: py.leaf_points, differ: diffCount(g.leaf, D.py_leaf) };
    const cl = pipe.get("clusters");
    r.dbscanParams = { js: [cl.eps, cl.minSamples], py: [py.dbscan_eps, py.dbscan_min_samples] };
    r.dbscan = comparePartition(D.n, cl.dbscan, D.py_dbscan);
    r.split = comparePartition(D.n, cl.afterSplit, D.py_split);
    r.merge = comparePartition(D.n, cl.afterMerge, D.py_merge);
    r.final = comparePartition(D.n, cl.final, D.py_final);
    const lab = pipe.get("labels");
    r.predDiffer = lab.reduce((s, v, i) => s + (v !== D.py_pred[i] ? 1 : 0), 0);
    const io = pipe.get("iou");
    r.iou = { js: io.mean, py: py.mean_iou, stem: [io.binary.stem_iou, py.binary.stem_iou], leaf: [io.binary.leaf_iou, py.binary.leaf_iou],
              rowsJs: io.rows.map((x) => [x.gt_id, x.pred_id, +x.iou.toFixed(6)]), rowsPy: py.rows.map((x) => [x.gt_id, x.pred_id, x.iou === null ? null : +x.iou.toFixed(6)]) };
    const st = pipe.get("structure");
    const ps = py.structure;
    r.structure = st.error ? { error: st.error } : {
      nLeaves: [st.leaves.length, ps.n_leaves], stemLen: [st.stemLength, ps.stem_length_m], height: [st.plantHeight, ps.plant_height_m],
      centerline: [st.centerline.length, ps.stem_centerline.length],
      centerlineMaxDiff: st.centerline.length === ps.stem_centerline.length ? Math.max(...st.centerline.map((p, i) => Math.max(...p.map((v, d) => Math.abs(v - ps.stem_centerline[i][d]))))) : null,
      ids: [st.leaves.map((l) => l.id), ps.leaf_ids],
      lengths: [st.leaves.map((l) => +l.length.toFixed(5)), ps.leaf_lengths_m.map((v) => +v.toFixed(5))],
      angles: [st.leaves.map((l) => +l.angle.toFixed(2)), ps.leaf_angles_deg.map((v) => +v.toFixed(2))],
      widths: [st.leaves.map((l) => +l.width.toFixed(5)), ps.leaf_widths_m.map((v) => +v.toFixed(5))],
      areas: [st.leaves.map((l) => +l.area.toFixed(6)), ps.leaf_areas_m2.map((v) => +v.toFixed(6))],
      heights: [st.leaves.map((l) => +l.height.toFixed(5)), ps.insertion_heights_m.map((v) => +v.toFixed(5))],
    };
    r.ms = Object.fromEntries(Object.entries(pipe.timing).map(([k, v]) => [k, Math.round(v)]));
    rs.push(r);
    await log(r);
  }
  out.textContent = JSON.stringify(rs, null, 1);
  await log({ done: true });
}
main();
