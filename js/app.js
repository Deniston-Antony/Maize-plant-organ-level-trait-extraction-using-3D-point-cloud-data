// Start-up, navigation and the recompute loop of the guide.
import { S, h, $, E, fmt, f4, makeViewer, onParams, resetAll, changedParams, hexRgb, cssVar } from "./core.js";
import { PIPELINE_CHAPTERS, shootTitle } from "./chapters.js";
import { REFERENCE_CHAPTERS } from "./reference.js";

const CHAPTERS = [...PIPELINE_CHAPTERS, ...REFERENCE_CHAPTERS];
const byId = new Map(CHAPTERS.map((c) => [c.id, c]));
const status = $("#status");
const setBusy = (on, text) => { status.classList.toggle("busy", on); status.textContent = text || (on ? "computing…" : ""); };

async function loadJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); }

async function loadShoot(name) {
  setBusy(true, `loading ${name}…`);
  let D = S.cache.get(name);
  if (!D) {
    const r = await fetch(`data/${name}.bin`);
    if (!r.ok) throw new Error(`data/${name}.bin: ${r.status}`);
    D = E.parseBundle(await r.arrayBuffer());
    S.cache.set(name, D);
  }
  const keep = S.pipe ? { ...S.pipe.P } : S.P0;
  S.D = D;
  S.shootName = name;
  S.pipe = new E.Pipeline(D, keep);
  S.xyz32 = Float32Array.from(D.xyz);
  S.raw32 = Float32Array.from(D.raw_xyz);
  S.zmin = D.meta.python.structure.clean_z_min;
  S.sel = {};
  S.solo = null;
  S.viewer.clearLayers();
  S.viewer.fit(S.xyz32);
  $("#shoot").value = name;
  localStorage.setItem("ps-guide-shoot", name);
}

function nav() {
  const el = $("#nav");
  el.replaceChildren();
  let group = null;
  for (const c of CHAPTERS) {
    if (c.group !== group) { group = c.group; el.append(h("div", { class: "group" }, group)); }
    el.append(h("a", { href: `#${c.id}`, "data-id": c.id }, h("span", { class: "k" }, c.k || ""), h("span", {}, c.title)));
  }
}

let current = null;
function route() {
  const raw = decodeURIComponent(location.hash.slice(1)) || "overview";
  const [id, ...rest] = raw.split("/");
  const arg = rest.join("/") || null;
  const ch = byId.get(id) || byId.get("overview");
  if (id === "params" && arg) { setTimeout(() => { const q = document.querySelector(".search"); if (q) { q.value = arg; q.dispatchEvent(new Event("input")); } }, 0); }
  if (current === ch && ch.route) { ch.route(arg); return; }
  current = ch;
  S.chapter = ch;
  S.solo = null;
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.id === ch.id));
  $(".layout").classList.toggle("wide", !!ch.wide);
  const sec = $("#chapter");
  ch.render(sec, arg);
  $("#content").scrollTop = 0;
  document.title = `${ch.title} · plant_structure.py guide`;
  refresh(true);
}

let pending = null;
function refresh(immediate = false) {
  clearTimeout(pending);
  setBusy(true);
  pending = setTimeout(() => {
    const t0 = performance.now();
    try {
      if (!current.wide) S.viewer.draw();
      current.update();
      strip();
      const ms = performance.now() - t0;
      setBusy(false, changedParams().length ? `${changedParams().length} changed · ${fmt(ms, 0)} ms` : `defaults · ${fmt(ms, 0)} ms`);
    } catch (e) {
      console.error(e);
      setBusy(false, "error: " + e.message);
    }
  }, immediate ? 0 : 40);
}

// The strip under the 3D view: the counts of every stage, live.
function strip() {
  const el = $("#flow");
  if (!el || !S.pipe) return;
  const g = S.pipe.get("grow"), cl = S.pipe.get("clusters"), io = S.pipe.get("iou");
  let stem = 0, leaf = 0;
  for (let i = 0; i < S.D.n; i++) { stem += g.stem[i]; leaf += g.leaf[i]; }
  const py = S.D.meta.python;
  const f = (label, v, ref, href) => h("a", { class: "f" + (ref !== undefined && String(ref) !== String(v) ? " changed" : ""), href, title: ref !== undefined && String(ref) !== String(v) ? `default: ${ref}` : "", style: { textDecoration: "none", color: "inherit" } }, label + " ", h("b", {}, v));
  const arrow = () => h("span", { class: "arrow" }, "→");
  el.replaceChildren(
    f("work", fmt(S.D.n, 0), undefined, "#step1"), arrow(),
    f("stem", fmt(stem, 0), fmt(py.stem_points, 0), "#step2c"), f("leaf", fmt(leaf, 0), fmt(py.leaf_points, 0), "#step2c"), arrow(),
    f("DBSCAN", cl.dbscan.length, py.n_dbscan, "#step5a"), arrow(), f("split", cl.afterSplit.length, py.n_split, "#step5b"), arrow(),
    f("merge", cl.afterMerge.length, py.n_merge, "#step5c"), arrow(), f("final", cl.final.length, py.n_final, "#step5c"), arrow(),
    f("mean IoU", f4(io.mean), f4(py.mean_iou), "#labels"));
  $("#stage-shoot").textContent = shootTitle();
}

function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  localStorage.setItem("ps-guide-theme", t);
  $("#theme").textContent = t === "dark" ? "Light mode" : "Dark mode";
  $("#theme").setAttribute("aria-pressed", String(t === "dark"));
  if (S.viewer) S.viewer.setBackground(hexRgb(cssVar("--surface")));
}

if (location.search.includes("log")) { // test runs: report errors to the local test server
  const post = (o) => fetch("/log", { method: "POST", body: JSON.stringify(o) });
  window.addEventListener("error", (e) => post({ error: String(e.message), at: `${e.filename}:${e.lineno}` }));
  window.addEventListener("unhandledrejection", (e) => post({ error: String((e.reason && e.reason.stack) || e.reason) }));
  const ce = console.error.bind(console);
  console.error = (...a) => { post({ error: a.map((x) => String((x && x.stack) || x)).join(" ") }); ce(...a); };
}

async function main() {
  const theme = localStorage.getItem("ps-guide-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  applyTheme(theme);
  setBusy(true, "loading…");
  const [code, results, shoots, source] = await Promise.all([loadJSON("data/code.json"), loadJSON("data/results.json"), loadJSON("data/shoots.json"),
    fetch("data/plant_structure.py.txt").then((r) => r.text())]);
  Object.assign(S, { code, results, shoots, source });
  for (const it of code.items) S.items.set(it.name, it);
  for (const p of code.params) S.params.set(p.name, p);
  S.P0 = E.defaultParams(code);
  makeViewer($("#viewer"));
  S.viewer.setBackground(hexRgb(cssVar("--surface")));
  const sel = $("#shoot");
  for (const s of shoots) sel.append(h("option", { value: s.name }, `${s.name} (${s.gt_leaves} GT leaves)`));
  sel.addEventListener("change", async () => { await loadShoot(sel.value); current.render($("#chapter")); refresh(true); });
  $("#reset").addEventListener("click", () => { resetAll(); current.render($("#chapter")); refresh(true); });
  $("#theme").addEventListener("click", () => { applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"); current.render($("#chapter")); refresh(true); });
  $("#psize").addEventListener("input", (e) => S.viewer.setPointSize(Number(e.target.value)));
  for (const b of document.querySelectorAll("[data-view]")) b.addEventListener("click", () => (b.dataset.view === "fit" ? S.viewer.fit(S.xyz32) : S.viewer.view(b.dataset.view)));
  onParams(() => refresh());
  document.addEventListener("rerender", () => { current.render($("#chapter")); refresh(true); });
  nav();
  const want = localStorage.getItem("ps-guide-shoot");
  await loadShoot(shoots.some((s) => s.name === want) ? want : shoots[0].name);
  window.addEventListener("hashchange", route);
  route();
  document.body.dataset.ready = "1";
}
main().catch((e) => { console.error(e); setBusy(false, "could not load: " + e.message); });
