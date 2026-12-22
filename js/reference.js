// Reference chapters: running the program, all parameters, the code, results for all shoots, history.
import { S, h, html, fn, fnHtml, ghLine, REPO, COMMIT, slot, rgbCss, LIVE, isChanged, changedParams, fmt, f4, E } from "./core.js";
import * as C from "./charts.js";

const num = (v) => (v === "" || v === null || v === undefined || v === "n/a" ? NaN : Number(v));
const shell = (sec, eyebrow, title, lead) => {
  sec.replaceChildren(h("div", { class: "eyebrow" }, eyebrow), h("h1", {}, title));
  if (lead) sec.append(h("p", { class: "lead", html: lead }));
};
function sortableTable(columns, rows, { onRow, initial = null } = {}) {
  // columns: [{name, key, num, fmt}]
  let sortKey = initial ? initial.key : null, dir = initial ? initial.dir : 1;
  const wrap = h("div", { class: "tablewrap" });
  const draw = () => {
    const t = h("table", { class: "data-table" });
    const tr = h("tr");
    for (const c of columns) {
      const th = h("th", { class: "sort" + (c.num ? " r" : ""), title: "Sort" }, c.name);
      th.addEventListener("click", () => { if (sortKey === c.key) dir = -dir; else { sortKey = c.key; dir = c.num ? -1 : 1; } draw(); });
      tr.append(th);
    }
    t.append(h("thead", {}, tr));
    const sorted = rows.slice();
    if (sortKey) sorted.sort((a, b) => {
      const x = a[sortKey], y = b[sortKey];
      if (typeof x === "number" || typeof y === "number") {
        const xn = Number.isFinite(x) ? x : -Infinity, yn = Number.isFinite(y) ? y : -Infinity;
        return (xn - yn) * dir;
      }
      return String(x).localeCompare(String(y), undefined, { numeric: true }) * dir;
    });
    const tb = h("tbody");
    for (const r of sorted) {
      const row = h("tr", { class: onRow ? "click" : "" }, ...columns.map((c) => h("td", { class: c.num ? "r" : "" }, c.fmt ? c.fmt(r[c.key], r) : String(r[c.key]))));
      if (onRow) row.addEventListener("click", () => onRow(r));
      tb.append(row);
    }
    t.append(tb);
    wrap.replaceChildren(t);
  };
  draw();
  return wrap;
}

// =====================================================================================================================
const CLI_FROM_PARAM = { // guide parameter -> CLI flag of plant_structure.py
  voxel_size: "--voxel_size", sor_neighbors: "--sor_neighbors", sor_std_ratio: "--sor_std_ratio", ror_radius: "--ror_radius",
  ror_min_neighbors: "--ror_min_neighbors", graph_k: "--graph_k", leaf_cluster_eps: "--leaf_cluster_eps", leaf_cluster_min_points: "--leaf_cluster_min_points",
  dbscan_eps_nn_factor: "--dbscan_eps_nn_factor", dbscan_eps_voxel_factor: "--dbscan_eps_voxel_factor", leaf_graph_k: "--leaf_graph_k",
  leaf_graph_max_edge: "--leaf_graph_max_edge", leaf_planarity_min: "--leaf_planarity_min", leaf_split_min_cluster_size: "--leaf_split_min_cluster_size",
  leaf_split_min_angle_deg: "--leaf_split_min_angle_deg", laplacian_iterations: "--laplacian_iterations", feature_k: "--feature_k",
  stem_score_threshold: "--stem_score_threshold", min_leaf_component_size: "--min_leaf_component_size",
};
const CLI_SWITCH = { use_region_growing: "--no_region_growing", use_adaptive_dbscan: "--no_adaptive_dbscan", split_nearby_leaves: "--no_split_nearby_leaves", merge_leaf_pieces: "--no_merge_leaf_pieces" };

export const running = {
  id: "running", group: "Reference", k: "", title: "Running the program", wide: true,
  render(sec) {
    shell(sec, "Reference · main, ShootPicker, run_all_shoots", "Running plant_structure.py",
      `Everything is in one file, <code>PlantStructure/plant_structure.py</code>. Install the libraries once:`);
    sec.append(h("div", { class: "cmd" }, "pip install open3d numpy scipy scikit-learn networkx pyvista laspy"));
    sec.append(html(`
    <p>The input is <code>data/GT_230705.bin</code>: ${fnHtml("_find_project_root")} looks for the nearest folder above the script that holds <code>data/</code>.
    Another file can be given with <code>--bin</code>.</p>
    <h2>The window</h2>
    <p>Without options, ${fnHtml("main")} opens the ${fnHtml("ShootPicker")} window:</p>
    <div class="card" style="max-width:760px">
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px"><span class="muted small">Plant</span><span class="btn small">1 ▾</span>
        <span class="muted small">Shoot</span><span class="btn small">0 (main) ▾</span><span class="btn small">Run</span><span class="btn small">Run all</span><span class="btn small">Stop</span></div>
      <div style="display:grid;grid-template-columns:1fr 1.6fr;gap:8px;min-height:170px">
        <div class="card" style="margin:0"><b class="small">Table of all shoots</b><p class="small muted">After <i>Run all</i> (or from an earlier all_shoots.csv): one row per shoot with its IoUs. Select a row to show that shoot's saved 3D view on the right.</p></div>
        <div style="display:grid;grid-template-rows:1.4fr 1fr;gap:8px">
          <div class="card" style="margin:0"><b class="small">3D view</b><p class="small muted">GT | classification | structure, side by side (PyVista). On Windows it is drawn inside this window by a viewer process (<code>--viewer</code>) from the saved <code>view.pkl</code>.</p></div>
          <div class="card" style="margin:0"><b class="small">Printed output</b><p class="small muted">What the run prints: step by step counts, the IoU table, the measurements.</p></div>
        </div>
      </div>
    </div>
    <p><b>Run</b> runs the chosen shoot (Part A + Part B) in a separate process, so the window stays responsive. <b>Run all</b> does the same as <code>--all</code>.
    Shoots without a labelled stem or without leaves are normal: their missing IoU shows as <i>n/a</i>.</p>
    <h2>Modes</h2>`));
    const modes = [["(no options)", "the window described above"], ["--plant 1 --shoot 0", "that shoot directly: Part A + Part B + the combined viewer"],
      ["--all", "every shoot, one after the other, without 3D views; prints one table and writes all_shoots.csv"],
      ["--classification_only", "Part A only (classification + IoU)"], ["--skeleton_only", "Part B only, no IoU. With --input a .las/.ply/.pcd file is used instead of a shoot"],
      ["--single_plant", "older .bin without ids: the whole file is one plant with one cloud per class (needs CloudCompare to export ASC)"],
      ["--no_viewer", "no PyVista windows"], ["--show_o3d_steps", "an Open3D window after each structure step"], ["--viewer", "internal: the viewer process of the window"]];
    sec.append(h("div", { class: "tablewrap" }, h("table", { class: "data-table" }, h("thead", {}, h("tr", {}, h("th", {}, "options"), h("th", {}, "what runs"))),
      h("tbody", {}, ...modes.map(([a, b]) => h("tr", {}, h("td", {}, h("code", {}, a)), h("td", {}, b)))))));
    sec.append(h("p", { class: "muted small", html: `Note: the examples in the module docstring still use an older file name (<code>copy_of_New_optimized_plant_structure.py</code>); the file is <code>plant_structure.py</code>.` }));

    // ---- command builder
    sec.append(h("h2", {}, "Command builder"));
    const box = h("div", { class: "card" });
    const mode = h("select", {}, ...["one shoot", "all shoots", "window"].map((m) => h("option", { value: m }, m)));
    const plant = h("input", { type: "number", min: 0, value: S.D ? S.D.meta.plant_id : 1, style: { width: "70px" } });
    const shoot = h("input", { type: "number", min: 0, value: S.D ? S.D.meta.shoot_id : 0, style: { width: "70px" } });
    const part = h("select", {}, ...["Part A + Part B", "Part A only (--classification_only)", "Part B only (--skeleton_only)"].map((m) => h("option", { value: m }, m)));
    const noViewer = h("input", { type: "checkbox" });
    const useParams = h("input", { type: "checkbox", checked: true });
    const out = h("div", { class: "cmd" });
    const missing = h("div", { class: "small muted" });
    const copy = h("button", { class: "btn small", type: "button" }, "Copy");
    const build = () => {
      const a = ["python", "PlantStructure/plant_structure.py"];
      if (mode.value === "one shoot") a.push("--plant", plant.value, "--shoot", shoot.value);
      if (mode.value === "all shoots") a.push("--all");
      if (mode.value !== "window") {
        if (part.value.includes("classification_only")) a.push("--classification_only");
        if (part.value.includes("skeleton_only")) a.push("--skeleton_only");
        if (noViewer.checked && mode.value === "one shoot") a.push("--no_viewer");
      }
      const notCli = [];
      if (useParams.checked && S.pipe) for (const name of changedParams()) {
        const v = S.pipe.P[name];
        if (CLI_FROM_PARAM[name]) a.push(CLI_FROM_PARAM[name], String(v));
        else if (CLI_SWITCH[name] && v === false) a.push(CLI_SWITCH[name]);
        else if (name === "stem_axis_method") a.push("--stem_axis", v);
        else notCli.push(name);
      }
      out.textContent = a.join(" ");
      missing.replaceChildren();
      if (notCli.length) missing.append("These changed parameters have no command-line option; set them in ", fn("PipelineConfig"), ` instead: ${notCli.map((n) => `${n} = ${JSON.stringify(S.pipe.P[n])}`).join(", ")}.`);
      else if (useParams.checked && S.pipe && !changedParams().length) missing.textContent = "No parameters are changed in this guide; the command uses the defaults.";
    };
    for (const e of [mode, plant, shoot, part, noViewer, useParams]) e.addEventListener("change", build);
    for (const e of [plant, shoot]) e.addEventListener("input", build);
    copy.addEventListener("click", () => { navigator.clipboard && navigator.clipboard.writeText(out.textContent); copy.textContent = "Copied"; setTimeout(() => { copy.textContent = "Copy"; }, 1200); });
    box.append(h("div", { class: "flagrow" }, h("label", {}, "Run ", mode), h("label", {}, "plant_id ", plant), h("label", {}, "shoot_id ", shoot), h("label", {}, part),
      h("label", {}, noViewer, "no 3D viewer"), h("label", {}, useParams, "add the parameters I changed in this guide")), h("div", { style: { display: "flex", gap: "8px", alignItems: "flex-start", marginTop: "10px" } }, out, copy), missing);
    sec.append(box);
    build();
    this.build = build;

    // ---- all CLI options
    sec.append(h("h3", {}, "All command-line options"), h("p", { class: "small muted", html: `From ${fnHtml("parse_args")}.` }));
    sec.append(h("div", { class: "tablewrap" }, h("table", { class: "data-table" }, h("thead", {}, h("tr", {}, h("th", {}, "option"), h("th", {}, "type"), h("th", {}, "default"), h("th", {}, "meaning"))),
      h("tbody", {}, ...S.code.cli.map((c) => h("tr", {}, h("td", {}, h("code", {}, c.flag + (c.choices.length ? ` {${c.choices.join(",")}}` : ""))), h("td", {}, c.type), h("td", {}, c.default), h("td", {}, c.comment || "same name as the config parameter")))))));

    // ---- outputs
    sec.append(html(`<h2>Output files</h2>
    <p>Per shoot in <code>&lt;bin folder&gt;/iou_evaluation/&lt;bin name&gt;/&lt;shoot&gt;/</code> (or <code>&lt;output_dir&gt;/&lt;shoot&gt;/</code>), written by
    ${fnHtml("write_iou_report")}, ${fnHtml("save_outputs")} and ${fnHtml("save_view")}:</p>`));
    const files = [["iou_python_vs_bin.csv", "IoU per class (GT id, predicted id, IoU, point counts, leaf area) and the binary and mean IoU"],
      ["skeleton_output/measurements.csv", "plant-level traits: height, stem length, number of leaves, total skeleton length"],
      ["skeleton_output/leaf_measurements.csv", "one row per leaf: id, length, insertion height, angle, width, mean width, area"],
      ["skeleton_output/stem_points.ply, leaf_points.ply", "the stem and leaf points of step 2"], ["skeleton_output/stem_skeleton.ply", "the smoothed stem centerline"],
      ["skeleton_output/plant_skeleton_graph.gexf", "the skeleton tree (Gephi / networkx)"], ["skeleton_output/skeleton_graph_edges.csv", "its edges: node a, node b, type, length"],
      ["view.pkl", "the data of the 3D view, used by the window"], ["all_shoots.csv", "after --all / Run all: one row per shoot, next to the shoot folders"]];
    sec.append(h("div", { class: "tablewrap" }, h("table", { class: "data-table" }, h("thead", {}, h("tr", {}, h("th", {}, "file"), h("th", {}, "content"))),
      h("tbody", {}, ...files.map(([a, b]) => h("tr", {}, h("td", {}, h("code", {}, a)), h("td", {}, b)))))));
    sec.append(html(`<h2>Keys in the PyVista structure viewer</h2>
    <p>${fnHtml("pyvista_viewer")}: <span class="kbd">1</span> cloud · <span class="kbd">2</span> stem points · <span class="kbd">3</span> leaf points ·
    <span class="kbd">4</span> stem skeleton · <span class="kbd">5</span> leaf skeletons · <span class="kbd">6</span> junctions · <span class="kbd">7</span> tips ·
    <span class="kbd">8</span> leaf labels.</p>
    <h2>The order of a full run</h2>
    <p>${fnHtml("run_classification_and_structure")}: ${fnHtml("run_iou_evaluation")} (Part A: ${fnHtml("classify_plant_for_iou")}, ${fnHtml("propagate_labels")},
    ${fnHtml("compute_matched_mapping")}, ${fnHtml("write_iou_report")}) → ${fnHtml("run_structure_from_xyz")} (Part B) →
    ${fnHtml("_match_structure_leaves_to_classification")} (leaf ids) → ${fnHtml("save_outputs")} → the combined viewer. ${fnHtml("run_all_shoots")} repeats this for every
    shoot without viewers; a failing shoot gets its reason in the table and the next one runs.</p>`));
  },
  update() { if (this.build) this.build(); },
};

// =====================================================================================================================
export const params = {
  id: "params", group: "Reference", k: "", title: "All parameters", wide: true,
  render(sec) {
    shell(sec, "Reference · PipelineConfig", "Every parameter of the pipeline",
      `All ${S.code.params.length - 1} fields of ${fnHtml("PipelineConfig")}, with the comment they have in the code and the functions that read them. Parameters marked <b>live</b> can be changed in this guide.`);
    const q = h("input", { class: "search", type: "search", placeholder: "Search a name, a comment or a function…", "aria-label": "Search parameters" });
    const onlyChanged = h("input", { type: "checkbox" });
    const host = h("div");
    sec.append(h("div", { class: "flagrow", style: { margin: "10px 0" } }, q, h("label", {}, onlyChanged, "changed only")), host);
    const chapterOf = {};
    for (const [stage, names] of Object.entries({ axis: "step2a", score: "step2b", grow: "step2c", clusters: "step5a", structure: "structure" })) {
      for (const n of E.STAGE_PARAMS[stage] || []) chapterOf[n] = names;
    }
    const draw = () => {
      const s = q.value.trim().toLowerCase();
      const rows = S.code.params.filter((p) => p.name !== "output_dir").filter((p) => !onlyChanged.checked || isChanged(p.name))
        .filter((p) => !s || [p.name, p.comment, p.group, ...(p.used_by || [])].join(" ").toLowerCase().includes(s));
      let group = null;
      const tb = h("tbody");
      for (const p of rows) {
        if (p.group !== group) { group = p.group; tb.append(h("tr", {}, h("td", { colspan: 5, style: { background: "var(--surface-2)", fontSize: "0.82rem", color: "var(--ink-2)" } }, group || ""))); }
        const cur = S.pipe ? S.pipe.P[p.name] : undefined;
        tb.append(h("tr", { class: isChanged(p.name) ? "sel" : "" },
          h("td", {}, h("code", {}, p.name), h("div", { class: "small muted" }, p.type)),
          h("td", { class: "r" }, p.default, LIVE.has(p.name) && isChanged(p.name) ? h("div", { class: "small" }, `now ${JSON.stringify(cur)}`) : null),
          h("td", {}, LIVE.has(p.name) ? h("a", { href: `#${chapterOf[p.name] || "overview"}` }, "live") : h("span", { class: "muted small" }, p.name.startsWith("sor") || p.name.startsWith("ror") || p.name.includes("normal") || p.name.startsWith("voxel") || p.name.startsWith("feature") ? "step 1" : "–")),
          h("td", {}, p.comment),
          h("td", {}, ...(p.used_by || []).flatMap((u, i) => [i ? ", " : "", fn(u)]), " ", h("a", { href: ghLine(p.line), target: "_blank", rel: "noopener", class: "small" }, `L${p.line}`))));
      }
      host.replaceChildren(h("div", { class: "tablewrap", style: { maxHeight: "none" } }, h("table", { class: "data-table" },
        h("thead", {}, h("tr", {}, h("th", {}, "name"), h("th", { class: "r" }, "default"), h("th", {}, "guide"), h("th", {}, "comment in the code"), h("th", {}, "read by"))), tb)),
      h("p", { class: "muted small" }, `${rows.length} parameters shown.`));
    };
    q.addEventListener("input", draw);
    onlyChanged.addEventListener("change", draw);
    draw();
    this.draw = draw;
  },
  update() { if (this.draw) this.draw(); },
};

// =====================================================================================================================
const KW = new Set("def class return if elif else for while in not and or import from as with try except finally raise lambda None True False yield pass break continue global nonlocal assert is del async await".split(" "));
function highlight(lines) {
  // a small Python tokenizer: comments, strings (also triple-quoted over several lines), keywords, cfg.<field>
  const esc = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const codeSeg = (t) => esc(t).replace(/\b([A-Za-z_][A-Za-z_0-9]*)\b/g, (m) => (KW.has(m) ? `<span class="k">${m}</span>` : m))
    .replace(/cfg\.([a-z_0-9]+)/g, (m, f) => `<span class="cfg" title="parameter ${f}">${m}</span>`);
  let triple = null;
  return lines.map((line) => {
    let out = "", i = 0;
    while (i < line.length) {
      if (triple) {
        const e = line.indexOf(triple, i);
        if (e < 0) { out += `<span class="s">${esc(line.slice(i))}</span>`; i = line.length; break; }
        out += `<span class="s">${esc(line.slice(i, e + 3))}</span>`; i = e + 3; triple = null; continue;
      }
      let j = i, seg = "";
      while (j < line.length) {
        const ch = line[j];
        if (ch === "#" || ch === '"' || ch === "'") break;
        seg += ch; j++;
      }
      out += codeSeg(seg); i = j;
      if (i >= line.length) break;
      const ch = line[i];
      if (ch === "#") { out += `<span class="c">${esc(line.slice(i))}</span>`; break; }
      const t3 = line.slice(i, i + 3);
      if (t3 === '"""' || t3 === "'''") {
        const e = line.indexOf(t3, i + 3);
        if (e < 0) { out += `<span class="s">${esc(line.slice(i))}</span>`; triple = t3; i = line.length; break; }
        out += `<span class="s">${esc(line.slice(i, e + 3))}</span>`; i = e + 3; continue;
      }
      let k = i + 1;
      while (k < line.length && line[k] !== ch) { if (line[k] === "\\") k++; k++; }
      out += `<span class="s">${esc(line.slice(i, k + 1))}</span>`; i = k + 1;
    }
    return out;
  });
}
export const code = {
  id: "code", group: "Reference", k: "", title: "The code", wide: true,
  render(sec, arg) {
    shell(sec, "Reference · plant_structure.py", "Read the code",
      `${S.code.n_lines} lines, ${S.code.items.length} functions and classes. Pick a function on the left: its lines are marked in the source, with what it reads and calls.
      The source is commit <code>${COMMIT}</code>, the version this guide was checked against.`);
    const q = h("input", { class: "search", type: "search", placeholder: "Filter functions…", "aria-label": "Filter functions" });
    const list = h("div", { class: "codelist" }), head = h("div", { class: "codehead" }), src = h("pre", { class: "src" });
    sec.append(h("div", { style: { margin: "8px 0" } }, q), h("div", { class: "codeview" }, list, h("div", { class: "codepane" }, head, src)));
    if (!S.srcHtml) S.srcHtml = highlight(S.source.split("\n"));
    src.innerHTML = S.srcHtml.map((l, i) => `<span class="ln" data-n="${i + 1}" id="L${i + 1}">${l || " "}</span>`).join("");
    const calledBy = new Map();
    for (const it of S.code.items) for (const c of it.calls || []) { if (!calledBy.has(c)) calledBy.set(c, []); calledBy.get(c).push(it.name); }
    const drawList = () => {
      const s = q.value.trim().toLowerCase();
      list.replaceChildren();
      let sec0 = null;
      for (const it of S.code.items) {
        if (s && !(it.name.toLowerCase().includes(s) || (it.comment || "").toLowerCase().includes(s))) continue;
        if (it.section !== sec0) { sec0 = it.section; list.append(h("div", { class: "sec" }, sec0)); }
        list.append(h("a", { href: `#code/${it.name}`, class: S.sel.code === it.name ? "active" : "", "data-name": it.name }, it.name));
      }
    };
    q.addEventListener("input", drawList);
    const select = (name, line) => {
      src.querySelectorAll(".ln.hl").forEach((e) => e.classList.remove("hl"));
      const it = S.code.items.find((x) => x.name === name);
      if (it) {
        S.sel.code = name;
        for (let l = it.line; l <= it.end; l++) { const e = src.querySelector(`#L${l}`); if (e) e.classList.add("hl"); }
        const by = calledBy.get(name) || [];
        head.replaceChildren(h("div", { class: "sig" }, it.signature),
          h("div", { class: "small", style: { marginTop: "4px" } }, it.comment || it.doc || ""),
          h("div", { class: "small muted", style: { marginTop: "4px" } }, `${it.section} · lines ${it.line}–${it.end} · `, h("a", { href: ghLine(it.line, it.end), target: "_blank", rel: "noopener" }, "on GitHub")),
          it.cfg.length ? h("div", { class: "small", style: { marginTop: "4px" } }, "Reads ", ...it.cfg.flatMap((c, i) => [i ? ", " : "", h("a", { href: `#params/${c}` }, c)])) : null,
          it.calls.length ? h("div", { class: "small", style: { marginTop: "2px" } }, "Calls ", ...it.calls.flatMap((c, i) => [i ? ", " : "", fn(c)])) : null,
          by.length ? h("div", { class: "small", style: { marginTop: "2px" } }, "Called by ", ...by.flatMap((c, i) => [i ? ", " : "", fn(c)])) : null);
        const target = src.querySelector(`#L${Math.max(1, it.line - 3)}`);
        if (target) src.scrollTop = target.offsetTop - src.offsetTop;
      } else if (line) {
        const e = src.querySelector(`#L${line}`);
        if (e) { e.classList.add("hl"); src.scrollTop = e.offsetTop - src.offsetTop - 60; }
        head.replaceChildren(h("div", { class: "small" }, `Line ${line}`));
      } else head.replaceChildren(h("div", { class: "small muted", html: S.code.docstring ? "Module docstring: what the file does, its parts, outputs and modes. Pick a function on the left." : "" }));
      drawList();
    };
    this.select = select;
    const [name, line] = parseArg(arg);
    select(name || S.sel.code || "segment_stem_and_leaf", line);
  },
  route(arg) { const [name, line] = parseArg(arg); if (this.select) this.select(name, line); },
  update() {},
};
function parseArg(arg) {
  if (!arg) return [null, null];
  const m = /^L(\d+)$/.exec(arg);
  return m ? [null, Number(m[1])] : [decodeURIComponent(arg), null];
}

// =====================================================================================================================
export const results = {
  id: "results", group: "Reference", k: "", title: "Results: all 48 shoots", wide: true,
  render(sec) {
    shell(sec, "Reference · run_all_shoots", "How well it works on all 48 shoots",
      `Results of two full runs of <code>plant_structure.py --all</code> on every shoot of <code>GT_230705.bin</code>: the current code (<code>f7cdf14</code>, path stem axis)
       and the version before the stem-axis change (<code>bdd75b3</code>). Rows come from <code>all_shoots.csv</code>.`);
    const R = S.results.map((r) => ({ ...r, stem: num(r.stem), leaf: num(r.leaf), mean: num(r.mean), old_stem: num(r.old_stem), old_leaf: num(r.old_leaf), old_mean: num(r.old_mean),
      height_cm: num(r.height_cm), stem_cm: num(r.stem_cm), area_cm2: num(r.area_cm2), dmean: num(r.mean) - num(r.old_mean), dfound: r.found - r.gt_leaves }));
    const mean = (k) => { const v = R.map((r) => r[k]).filter(Number.isFinite); return v.reduce((a, b) => a + b, 0) / v.length; };
    const better = R.filter((r) => r.dmean > 1e-9).length, worse = R.filter((r) => r.dmean < -1e-9).length;
    const absFound = (k) => R.reduce((s, r) => s + Math.abs(r[k] - r.gt_leaves), 0);
    sec.append(h("div", { class: "tiles" },
      ...[["Mean IoU", mean("mean"), mean("old_mean")], ["Stem IoU", mean("stem"), mean("old_stem")], ["Leaf IoU", mean("leaf"), mean("old_leaf")]].map(([t, a, b]) =>
        h("div", { class: "tile" }, h("div", { class: "t" }, t + " (mean of shoots)"), h("div", { class: "v num" }, f4(a)), h("div", { class: "d" }, `before: ${f4(b)} (${a >= b ? "+" : ""}${fmt(a - b, 4)})`))),
      h("div", { class: "tile" }, h("div", { class: "t" }, "Σ |leaves found − GT|"), h("div", { class: "v num" }, fmt(absFound("found"), 0)), h("div", { class: "d" }, `before: ${fmt(absFound("old_found"), 0)}`)),
      h("div", { class: "tile" }, h("div", { class: "t" }, "Shoots better / worse"), h("div", { class: "v num" }, `${better} / ${worse}`), h("div", { class: "d" }, "mean IoU against before"))));
    const ch = h("div");
    sec.append(ch);
    const sorted = R.slice().sort((a, b) => (Number.isFinite(b.mean) ? b.mean : -1) - (Number.isFinite(a.mean) ? a.mean : -1));
    C.dumbbell(ch, { title: "Mean IoU per shoot", subtitle: "Grey: before the stem-axis change (bdd75b3) · blue: now (f7cdf14). Sorted by the current value.",
      rows: sorted.map((r) => ({ label: r.shoot, a: r.old_mean, b: r.mean, note: `GT leaves ${r.gt_leaves}, found ${r.found} (before ${r.old_found})` })), aName: "before (bdd75b3)", bName: "now (f7cdf14)", max: 1, valueFmt: (v) => (Number.isFinite(v) ? v.toFixed(3) : "n/a") });
    const signed = (v, d = 4) => (Number.isFinite(v) ? h("span", { class: v > 1e-9 ? "delta-up" : v < -1e-9 ? "delta-down" : "" }, `${v > 0 ? "+" : ""}${v.toFixed(d)}`) : "n/a");
    const f = (v) => (Number.isFinite(v) ? v.toFixed(4) : "n/a");
    sec.append(h("h2", {}, "All shoots"), h("p", { class: "small muted" }, "Click a column to sort. n/a = the shoot has no labelled stem or leaves for that IoU."),
      sortableTable([{ name: "shoot", key: "shoot" }, { name: "points", key: "points", num: true, fmt: (v) => fmt(v, 0) }, { name: "GT leaves", key: "gt_leaves", num: true },
        { name: "found", key: "found", num: true }, { name: "stem IoU", key: "stem", num: true, fmt: f }, { name: "leaf IoU", key: "leaf", num: true, fmt: f },
        { name: "mean IoU", key: "mean", num: true, fmt: f }, { name: "before", key: "old_mean", num: true, fmt: f }, { name: "change", key: "dmean", num: true, fmt: (v) => signed(v) },
        { name: "height", key: "height_cm", num: true, fmt: (v) => (Number.isFinite(v) ? fmt(v, 1) + " cm" : "–") }, { name: "leaf area", key: "area_cm2", num: true, fmt: (v) => (Number.isFinite(v) ? fmt(v, 0) + " cm²" : "–") }],
      R, { initial: { key: "mean", dir: -1 } }));
  },
  update() {},
};

// =====================================================================================================================
export const history = {
  id: "history", group: "Reference", k: "", title: "Changes and known limits", wide: true,
  render(sec) {
    shell(sec, "Reference", "What changed, and what does not work yet", null);
    sec.append(html(`
    <h2>Changes (December 2026)</h2>
    <div class="card"><b>Step 2: stem axis as a path</b> · commit <code>f7cdf14</code>, also on <code>main</code>
      <p>Before, the stem axis was one vertical line through the densest cell of the lower plant. Now ${fnHtml("_path_stem_axis")} finds the best upright path through the
      whole plant by dynamic programming, with an extension down for a thin lower stem (${fnHtml("_extend_path_down")}); distances are measured to the path at each point's
      height, the stem radius is 2 cm nominal (it was 3.45 cm) and the stem score uses only distance and verticality (0.5 / 0.5, threshold 0.5).</p>
      <p>All 48 shoots: mean IoU <b>0.5700 → 0.6679</b>, stem IoU 0.2024 → 0.3891, leaf IoU 0.8100 → 0.8476; 35 shoots better, 12 worse;
      Σ |found − GT| 152 → 159.</p></div>
    <div class="card"><b>Step 5: split check and merge of leaf pieces</b> · commit <code>bdd75b3</code>
      <p>A split is kept only if every part has its own base at the stem and the bases are at least 4 cm apart (one leaf cut in two has one base), with a second pass on the parts.
      New ${fnHtml("_merge_leaf_pieces")}: pieces that continue each other end to end are joined (direction rule), small pieces far from the stem join the nearest leaf
      (far-from-stem rule), and small pieces at the stem are absorbed (${fnHtml("_absorb_small_stem_pieces")}).</p>
      <p>All 48 shoots: mean IoU 0.5502 → 0.5700; Σ |found − GT| 252 → 152.</p></div>
    <p>The full history is in the repository: <a href="${REPO}" target="_blank" rel="noopener">${REPO.replace("https://", "")}</a> (branch <code>Dec2026_plant_structure</code>, merged into <code>main</code>).</p>
    <h2>Known limits</h2>
    <ul>
      <li><b>The path climbs onto upright top leaves.</b> At the top of the plant, young leaves stand nearly upright and look like stem to the path search. This is the largest
        loss of the path axis (for example P13-main −0.124, P01-L-t1 −0.121, P02-L-main −0.117, P012-t1 −0.090, P08-main −0.087 in mean IoU). Shape and lean cues tried so far did not separate them.</li>
      <li><b>A leaf taken for stem</b> (P04-main, leaf 8): the path axis follows the stem for its lowest 36 cm and then runs up leaf 8, an upright top leaf
        (the limit above). 63 % of leaf 8's work points are labelled stem and most of the real upper stem goes to a leaf cluster, so leaf 8 has IoU 0 and the stem 0.05.
        Open P04-main in the <a href="#step2a">Stem axis</a> chapter, or in <a href="#labels">Labels and IoU</a> with "Errors".</li>
      <li><b>Viewer colours</b>: ${fnHtml("_make_leaf_palette")} gives leaf 2 almost the stem's green (hue 128° against 127°), so in the Python viewer the two look alike.
        This guide draws the stem dark grey instead.</li>
      <li><b>Leaves on the same side that touch</b> stay one cluster: the split needs two bases ≥ 4 cm apart and directions ≥ 18° apart.</li>
      <li><b>Bits next to the stem and tillers</b> can become extra small leaves (unmatched predictions).</li>
      <li><b>First cluster wins</b> in ${fnHtml("classify_plant_for_iou")}: a leaf point within 2.8 cm of a larger cluster takes its id (see <a href="#labels">Labels and IoU</a>).</li>
      <li><b>Curled leaves</b> are measured as a straight chord across each slice, so their width and area are too small.</li>
      <li>The 21° version in <code>Test/</code> is a separate script and does not have the step 2 and step 5 changes.</li>
    </ul>
    <h2>About this guide</h2>
    <p>The data of the three shoots was exported from a Python run of <code>plant_structure.py</code> (<code>f7cdf14</code>): the work cloud after step 1 with its normals and shape
    features, the ground-truth label counts of every work point (so the IoU on all original points can be computed exactly in the browser), and every intermediate result as a
    reference. The browser code is a port of steps 2 to 10 and was checked against that reference for all three shoots: identical stem/leaf labels, identical clusters after
    DBSCAN, split, merge and absorb, identical labels and IoU tables, and the same measurements up to rounding (at most 0.01°, 0.01 mm and
    0.01 cm² apart, because the exported points are stored as 32-bit floats). Step 1 itself is not ported: its result is part of the export.</p>`));
  },
  update() {},
};

export const REFERENCE_CHAPTERS = [running, params, code, results, history];
