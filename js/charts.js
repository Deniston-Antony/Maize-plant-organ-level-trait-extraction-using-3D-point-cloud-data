// Small SVG charts: histogram rows, line chart, heatmap, scatter, horizontal bars, dumbbell.
// Every chart has a title, a legend when it shows two or more series, a hover tooltip and a table view.
// Colours come from CSS variables, so light and dark mode each use their own steps.

const NS = "http://www.w3.org/2000/svg";
export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const theme = () => ({
  ink: css("--ink"), ink2: css("--ink-2"), grid: css("--grid"), axis: css("--axis"), surface: css("--surface"),
  s: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => css(`--s${i}`)),
  seq: ["100", "150", "200", "250", "300", "350", "400", "450", "500", "550", "600", "650", "700"].map((k) => css(`--seq-${k}`)),
});
const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
  if (parent) parent.append(e);
  return e;
};
const h = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
export const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: 0 }));

let tipEl = null;
function tip() {
  if (!tipEl) { tipEl = h("div", "chart-tip"); tipEl.hidden = true; document.body.append(tipEl); }
  return tipEl;
}
export function showTip(html, x, y) {
  const t = tip();
  t.innerHTML = html;
  t.hidden = false;
  const w = t.offsetWidth, hh = t.offsetHeight;
  const left = x + 16 + w > window.innerWidth - 8 ? x - w - 16 : x + 16;
  t.style.left = `${Math.max(4, left)}px`;
  t.style.top = `${Math.min(Math.max(4, y - hh - 10), window.innerHeight - hh - 4)}px`;
}
export function hideTip() { tip().hidden = true; }

function niceTicks(lo, hi, n = 5) {
  if (!(hi > lo)) { hi = lo + 1; }
  const span = hi - lo, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || 10 * mag;
  const t0 = Math.ceil(lo / step - 1e-9) * step, out = [];
  for (let t = t0; t <= hi + step * 1e-6; t += step) out.push(+t.toFixed(10));
  return out;
}
// Ticks whose ends cover [lo, hi]: for a value axis that is scaled to its first and last tick.
function coverTicks(lo, hi, n = 5) {
  const t = niceTicks(lo, hi, n);
  const step = t.length > 1 ? t[1] - t[0] : Math.max(1e-9, Math.abs(hi - lo)) / n;
  if (!t.length) t.push(lo);
  while (t[0] > lo + step * 1e-6) t.unshift(+(t[0] - step).toFixed(10));
  while (t[t.length - 1] < hi - step * 1e-6) t.push(+(t[t.length - 1] + step).toFixed(10));
  return t;
}

// A figure: header, legend, chart area and a table view (toggled).
function figure(host, { title, subtitle, legend, table }) {
  host.replaceChildren();
  host.classList.add("chart");
  const head = h("div", "chart-head");
  const titles = h("div", "chart-titles");
  titles.append(h("div", "chart-title", title));
  if (subtitle) titles.append(h("div", "chart-sub", subtitle));
  head.append(titles);
  const btn = h("button", "chart-table-btn", "Table");
  btn.type = "button";
  btn.setAttribute("aria-pressed", "false");
  head.append(btn);
  host.append(head);
  if (legend && legend.length >= 2) {
    const lg = h("div", "chart-legend");
    for (const it of legend) {
      const item = h("span", "legend-item");
      const sw = h("span", "legend-swatch" + (it.shape ? " " + it.shape : ""));
      sw.style.setProperty("--c", it.color);
      item.append(sw, document.createTextNode(it.name));
      lg.append(item);
    }
    host.append(lg);
  }
  const area = h("div", "chart-area");
  host.append(area);
  const tbl = h("div", "chart-tablewrap");
  tbl.hidden = true;
  if (table) {
    const t = h("table", "data-table");
    const tr = h("tr");
    for (const c of table.columns) tr.append(h("th", null, c));
    const thead = h("thead"); thead.append(tr); t.append(thead);
    const tb = h("tbody");
    for (const r of table.rows) { const row = h("tr"); for (const v of r) row.append(h("td", null, typeof v === "number" ? fmt(v, 4) : v)); tb.append(row); }
    t.append(tb);
    tbl.append(t);
  }
  host.append(tbl);
  btn.addEventListener("click", () => {
    const on = tbl.hidden;
    tbl.hidden = !on; area.hidden = on;
    btn.setAttribute("aria-pressed", String(on));
    btn.textContent = on ? "Chart" : "Table";
  });
  return area;
}
function svgIn(area, width, height) {
  const svg = el("svg", { width, height, viewBox: `0 0 ${width} ${height}`, class: "chart-svg", role: "img" });
  area.append(svg);
  return svg;
}
function axisLeft(svg, T, x0, x1, ys, ticks, fmtT, label) {
  for (const t of ticks) {
    const y = ys(t);
    el("line", { x1: x0, x2: x1, y1: y, y2: y, stroke: T.grid, "stroke-width": 1 }, svg);
    el("text", { x: x0 - 6, y: y + 3.5, "text-anchor": "end", class: "tick", fill: T.ink2 }, svg).textContent = fmtT(t);
  }
  if (label) el("text", { x: 4, y: Math.max(11, ys(ticks[ticks.length - 1]) - 16), class: "axis-label", fill: T.ink2 }, svg).textContent = label;
}
function axisBottom(svg, T, y, xs, ticks, fmtT, label, width) {
  for (const t of ticks) {
    const x = xs(t);
    el("line", { x1: x, x2: x, y1: y, y2: y + 4, stroke: T.axis }, svg);
    el("text", { x, y: y + 16, "text-anchor": "middle", class: "tick", fill: T.ink2 }, svg).textContent = fmtT(t);
  }
  if (label) el("text", { x: width - 4, y: y + 32, "text-anchor": "end", class: "axis-label", fill: T.ink2 }, svg).textContent = label;
}
function refLine(svg, T, { x1, x2, y1, y2, label, anchor = "end", dy = -5 }) {
  el("line", { x1, x2, y1, y2, stroke: T.ink2, "stroke-width": 1.5, "stroke-dasharray": "5 4" }, svg);
  if (label) el("text", { x: anchor === "end" ? x2 : x1, y: Math.min(y1, y2) + dy, "text-anchor": anchor, class: "ref-label", fill: T.ink2 }, svg).textContent = label;
}
function observe(host, fn) {
  if (host._ro) host._ro.disconnect();
  let w = host.clientWidth;
  host._ro = new ResizeObserver(() => { if (Math.abs(host.clientWidth - w) > 8) { w = host.clientWidth; fn(); } });
  host._ro.observe(host);
}
const barPath = (x, y, w, hgt, r, up = true) => { // bar with a rounded data end
  r = Math.min(r, w / 2, hgt);
  if (hgt <= 0) return "";
  if (up) return `M${x},${y + hgt}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + hgt}Z`;
  return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + hgt - r}Q${x + w},${y + hgt} ${x + w - r},${y + hgt}H${x}Z`;
};

// Histogram as small multiples: one row per series, same x scale. opts: {title, subtitle, edges, rows:[{name, color, counts}],
// thresholds:[{x, label}], xLabel, xFmt}
export function histogramRows(host, opts) {
  const render = () => {
    const T = theme();
    const area = figure(host, { title: opts.title, subtitle: opts.subtitle, legend: opts.rows.map((r) => ({ name: r.name, color: r.color })),
      table: { columns: ["from", "to", ...opts.rows.map((r) => r.name)], rows: opts.edges.slice(0, -1).map((e, i) => [opts.xFmt(e), opts.xFmt(opts.edges[i + 1]), ...opts.rows.map((r) => r.counts[i])]) } });
    const W = Math.max(260, area.clientWidth || host.clientWidth || 480), rowH = 92, padL = 46, padR = 12, top = (opts.thresholds || []).length ? 24 : 8;
    const H = top + opts.rows.length * (rowH + 14) + 30;
    const svg = svgIn(area, W, H);
    const lo = opts.edges[0], hi = opts.edges[opts.edges.length - 1];
    const xs = (v) => padL + (v - lo) / (hi - lo) * (W - padL - padR);
    const nb = opts.edges.length - 1, bw = Math.min(24, (W - padL - padR) / nb - 2);
    opts.rows.forEach((r, ri) => {
      const y0 = top + ri * (rowH + 14), base = y0 + rowH;
      const mx = Math.max(1, ...r.counts);
      const ticks = coverTicks(0, mx, 2);
      const ys = (v) => base - v / ticks[ticks.length - 1] * (rowH - 14);
      axisLeft(svg, T, padL, W - padR, ys, ticks, (t) => fmt(t, 0));
      el("text", { x: padL + 2, y: y0 + 9, class: "row-label", fill: T.ink }, svg).textContent = r.name;
      r.counts.forEach((c, i) => {
        const x = xs(opts.edges[i]) + ((W - padL - padR) / nb - bw) / 2;
        const y = ys(c);
        const p = el("path", { d: barPath(x, y, bw, base - y, 4), fill: r.color }, svg);
        const hit = el("rect", { x: xs(opts.edges[i]), y: y0, width: (W - padL - padR) / nb, height: rowH, fill: "transparent" }, svg);
        hit.addEventListener("mousemove", (e) => showTip(`<b>${r.name}</b><br>${opts.xFmt(opts.edges[i])} – ${opts.xFmt(opts.edges[i + 1])}<br>${fmt(c, 0)} points`, e.clientX, e.clientY));
        hit.addEventListener("mouseleave", hideTip);
        p.style.pointerEvents = "none";
      });
      el("line", { x1: padL, x2: W - padR, y1: base, y2: base, stroke: T.axis }, svg);
      for (const t of opts.thresholds || []) refLine(svg, T, { x1: xs(t.x), x2: xs(t.x), y1: ri === 0 ? top - 4 : y0, y2: base, label: ri === 0 ? t.label : null, anchor: xs(t.x) > W - 160 ? "end" : "start", dy: -6 });
    });
    axisBottom(svg, T, top + opts.rows.length * (rowH + 14) - 14, xs, niceTicks(lo, hi, 6), opts.xFmt, opts.xLabel, W);
  };
  render();
  observe(host, render);
}

// Line chart. opts: {title, subtitle, x:[...], series:[{name, color, values, dash}], refs:[{y, label}], xLabel, yLabel, xFmt, yFmt, marks:[{x, label}]}
export function lineChart(host, opts) {
  const render = () => {
    const T = theme();
    const area = figure(host, { title: opts.title, subtitle: opts.subtitle, legend: opts.series.map((s) => ({ name: s.name, color: s.color, shape: "line" })),
      table: { columns: [opts.xLabel || "x", ...opts.series.map((s) => s.name)], rows: opts.x.map((x, i) => [opts.xFmt(x), ...opts.series.map((s) => s.values[i])]) } });
    const W = Math.max(260, area.clientWidth || 480), H = opts.height || 220, padL = 52, padR = 14, top = opts.yLabel ? 30 : 18, bottom = 40;
    const svg = svgIn(area, W, H);
    const xlo = Math.min(...opts.x), xhi = Math.max(...opts.x);
    const allY = opts.series.flatMap((s) => s.values).concat((opts.refs || []).map((r) => r.y)).filter(Number.isFinite);
    const ylo = Math.min(0, ...allY), yhi = Math.max(...allY) * 1.08;
    const yt = coverTicks(ylo, yhi, 4);
    const xs = (v) => padL + (v - xlo) / (xhi - xlo || 1) * (W - padL - padR);
    const ys = (v) => H - bottom - (v - yt[0]) / (yt[yt.length - 1] - yt[0]) * (H - bottom - top);
    axisLeft(svg, T, padL, W - padR, ys, yt, opts.yFmt, opts.yLabel);
    el("line", { x1: padL, x2: W - padR, y1: ys(yt[0]), y2: ys(yt[0]), stroke: T.axis }, svg);
    axisBottom(svg, T, ys(yt[0]), xs, niceTicks(xlo, xhi, 6), opts.xFmt, opts.xLabel, W);
    for (const r of opts.refs || []) refLine(svg, T, { x1: padL, x2: W - padR, y1: ys(r.y), y2: ys(r.y), label: r.label });
    for (const s of opts.series) {
      let d = "";
      s.values.forEach((v, i) => { if (Number.isFinite(v)) d += (d ? "L" : "M") + xs(opts.x[i]).toFixed(1) + "," + ys(v).toFixed(1); });
      el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-dasharray": s.dash || null, "stroke-linejoin": "round" }, svg);
    }
    for (const m of opts.marks || []) {
      const x = xs(m.x);
      el("line", { x1: x, x2: x, y1: top, y2: ys(yt[0]), stroke: T.ink2, "stroke-width": 1, "stroke-dasharray": "2 3" }, svg);
      el("text", { x: x + 4, y: top + 8, class: "ref-label", fill: T.ink2 }, svg).textContent = m.label;
    }
    const cross = el("line", { y1: top, y2: ys(yt[0]), stroke: T.axis, "stroke-width": 1, visibility: "hidden" }, svg);
    const dots = opts.series.map((s) => el("circle", { r: 4, fill: s.color, stroke: T.surface, "stroke-width": 2, visibility: "hidden" }, svg));
    const hit = el("rect", { x: padL, y: top, width: W - padL - padR, height: H - bottom - top, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect();
      const mx = e.clientX - r.left;
      let bi = 0, bd = Infinity;
      opts.x.forEach((x, i) => { const d = Math.abs(xs(x) - mx); if (d < bd) { bd = d; bi = i; } });
      const x = xs(opts.x[bi]);
      cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.setAttribute("visibility", "visible");
      opts.series.forEach((s, k) => {
        const v = s.values[bi];
        if (Number.isFinite(v)) { dots[k].setAttribute("cx", x); dots[k].setAttribute("cy", ys(v)); dots[k].setAttribute("visibility", "visible"); } else dots[k].setAttribute("visibility", "hidden");
      });
      const rows = opts.series.map((s) => `<span class="tip-sw" style="--c:${s.color}"></span>${s.name}: <b>${opts.yFmt(s.values[bi])}</b>`).join("<br>");
      showTip(`${opts.xLabel || "x"} ${opts.xFmt(opts.x[bi])}<br>${rows}${opts.tipExtra ? opts.tipExtra(bi) : ""}`, e.clientX, e.clientY);
    });
    hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); });
    if (opts.onClick) hit.addEventListener("click", (e) => {
      const r = svg.getBoundingClientRect(), mx = e.clientX - r.left;
      let bi = 0, bd = Infinity;
      opts.x.forEach((x, i) => { const d = Math.abs(xs(x) - mx); if (d < bd) { bd = d; bi = i; } });
      opts.onClick(bi);
    });
  };
  render();
  observe(host, render);
}

// Heatmap of a 2D grid (top view). opts: {title, subtitle, nx, ny, value(i, j), cell (m), origin [x, y], marks:[{i, j, label}],
// tip(i, j) -> html, max}
export function heatmap(host, opts) {
  const render = () => {
    const T = theme();
    const rows = [];
    for (let i = 0; i < opts.nx; i++) for (let j = 0; j < opts.ny; j++) { const v = opts.value(i, j); if (v > 0) rows.push([i, j, v]); }
    const area = figure(host, { title: opts.title, subtitle: opts.subtitle, table: { columns: ["cell x", "cell y", opts.valueName || "value"], rows } });
    const W0 = Math.max(220, Math.min(area.clientWidth || 360, 420));
    const cs = Math.max(3, Math.floor((W0 - 60) / Math.max(opts.nx, opts.ny)));
    const W = opts.nx * cs + 60, H = opts.ny * cs + 44;
    const svg = svgIn(area, W, H);
    const max = opts.max || Math.max(1e-9, ...rows.map((r) => r[2]));
    const ramp = T.seq;
    const col = (v) => ramp[Math.min(ramp.length - 1, Math.floor(v / max * (ramp.length - 1) + 0.5))];
    const x0 = 44, y0 = 8;
    for (let i = 0; i < opts.nx; i++) for (let j = 0; j < opts.ny; j++) {
      const v = opts.value(i, j);
      const x = x0 + i * cs, y = y0 + (opts.ny - 1 - j) * cs;
      const r = el("rect", { x: x + 0.5, y: y + 0.5, width: cs - 1, height: cs - 1, fill: v > 0 ? col(v) : T.surface, stroke: v > 0 ? "none" : T.grid, "stroke-width": v > 0 ? 0 : 0.5 }, svg);
      r.addEventListener("mousemove", (e) => showTip(opts.tip(i, j), e.clientX, e.clientY));
      r.addEventListener("mouseleave", hideTip);
    }
    for (const m of opts.marks || []) {
      const x = x0 + m.i * cs, y = y0 + (opts.ny - 1 - m.j) * cs;
      el("rect", { x: x - 1, y: y - 1, width: cs + 2, height: cs + 2, fill: "none", stroke: T.ink, "stroke-width": 2, "pointer-events": "none" }, svg);
      if (m.label) el("text", { x: x + cs + 4, y: y + cs / 2 + 4, class: "ref-label", fill: T.ink }, svg).textContent = m.label;
    }
    el("text", { x: x0, y: H - 18, class: "axis-label", fill: T.ink2 }, svg).textContent = `x → (${fmt(opts.cell * 100, 1)} cm cells)`;
    el("text", { x: 4, y: y0 + 10, class: "axis-label", fill: T.ink2 }, svg).textContent = "y ↑";
    // colour key
    const kx = x0, ky = H - 10, kw = Math.min(160, opts.nx * cs);
    ramp.forEach((c, k) => el("rect", { x: kx + k * kw / ramp.length, y: ky, width: kw / ramp.length + 0.5, height: 6, fill: c }, svg));
    el("text", { x: kx + kw + 6, y: ky + 6, class: "tick", fill: T.ink2 }, svg).textContent = `0 … ${fmt(max, 1)}`;
  };
  render();
  observe(host, render);
}

// Scatter with equal axes. opts: {title, subtitle, groups:[{name, color, x:[], y:[], r}], circles:[{r, label}], tip(g, i), xLabel, yLabel}
export function scatter(host, opts) {
  const render = () => {
    const T = theme();
    const rows = [];
    opts.groups.forEach((g) => g.x.forEach((x, i) => { if (i % Math.max(1, Math.floor(g.x.length / 400)) === 0) rows.push([g.name, x, g.y[i]]); }));
    const area = figure(host, { title: opts.title, subtitle: opts.subtitle, legend: opts.groups.map((g) => ({ name: g.name, color: g.color, shape: "dot" })),
      table: { columns: ["group", opts.xLabel, opts.yLabel], rows } });
    const W = Math.max(240, Math.min(area.clientWidth || 380, 460)), H = W;
    const svg = svgIn(area, W, H);
    let ext = 0.01;
    for (const g of opts.groups) for (let i = 0; i < g.x.length; i++) ext = Math.max(ext, Math.abs(g.x[i]), Math.abs(g.y[i]));
    for (const c of opts.circles || []) ext = Math.max(ext, c.r);
    ext *= 1.08;
    const pad = 36, sc = (W - 2 * pad) / (2 * ext);
    const xs = (v) => W / 2 + v * sc, ys = (v) => H / 2 - v * sc;
    const ticks = niceTicks(-ext, ext, 4);
    for (const t of ticks) {
      el("line", { x1: xs(t), x2: xs(t), y1: pad, y2: H - pad, stroke: T.grid }, svg);
      el("line", { x1: pad, x2: W - pad, y1: ys(t), y2: ys(t), stroke: T.grid }, svg);
      el("text", { x: xs(t), y: H - pad + 14, "text-anchor": "middle", class: "tick", fill: T.ink2 }, svg).textContent = fmt(t * 100, 0);
      el("text", { x: pad - 5, y: ys(t) + 3.5, "text-anchor": "end", class: "tick", fill: T.ink2 }, svg).textContent = fmt(t * 100, 0);
    }
    el("text", { x: W - pad, y: H - 6, "text-anchor": "end", class: "axis-label", fill: T.ink2 }, svg).textContent = opts.xLabel;
    el("text", { x: 4, y: pad - 10, class: "axis-label", fill: T.ink2 }, svg).textContent = opts.yLabel;
    for (const c of opts.circles || []) {
      el("circle", { cx: xs(0), cy: ys(0), r: c.r * sc, fill: "none", stroke: T.ink2, "stroke-width": 1.5, "stroke-dasharray": "5 4" }, svg);
      if (c.label) el("text", { x: xs(0) + c.r * sc * 0.72 + 4, y: ys(0) - c.r * sc * 0.72 - 4, class: "ref-label", fill: T.ink2 }, svg).textContent = c.label;
    }
    el("circle", { cx: xs(0), cy: ys(0), r: 3.5, fill: T.ink }, svg);
    const all = [];
    opts.groups.forEach((g, gi) => {
      const r = g.r || 2.2;
      for (let i = 0; i < g.x.length; i++) {
        el("circle", { cx: xs(g.x[i]).toFixed(1), cy: ys(g.y[i]).toFixed(1), r, fill: g.color, "fill-opacity": 0.85 }, svg);
        all.push([xs(g.x[i]), ys(g.y[i]), gi, i]);
      }
    });
    const hit = el("rect", { x: 0, y: 0, width: W, height: H, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      let best = null, bd = 144;
      for (const p of all) { const d = (p[0] - mx) ** 2 + (p[1] - my) ** 2; if (d < bd) { bd = d; best = p; } }
      if (best && opts.tip) showTip(opts.tip(best[2], best[3]), e.clientX, e.clientY); else hideTip();
    });
    hit.addEventListener("mouseleave", hideTip);
  };
  render();
  observe(host, render);
}

// Horizontal bars. opts: {title, subtitle, items:[{label, value, color, swatch, note}], max, valueFmt, valueName, ref:{x, label}}
export function hbars(host, opts) {
  const render = () => {
    const T = theme();
    const area = figure(host, { title: opts.title, subtitle: opts.subtitle,
      table: { columns: ["", opts.valueName || "value", ...(opts.items.some((i) => i.note) ? ["note"] : [])], rows: opts.items.map((i) => [i.label, i.value, ...(i.note ? [i.note] : [])]) } });
    const W = Math.max(260, area.clientWidth || 480), bh = 16, gap = 6, padL = opts.labelWidth || 118, padR = 56, top = opts.ref ? 20 : 6;
    const H = top + opts.items.length * (bh + gap) + 26;
    const svg = svgIn(area, W, H);
    const max = opts.max || Math.max(1e-9, ...opts.items.map((i) => i.value || 0));
    const xs = (v) => padL + v / max * (W - padL - padR);
    const ticks = niceTicks(0, max, 4);
    for (const t of ticks) {
      el("line", { x1: xs(t), x2: xs(t), y1: top, y2: H - 22, stroke: T.grid }, svg);
      el("text", { x: xs(t), y: H - 8, "text-anchor": "middle", class: "tick", fill: T.ink2 }, svg).textContent = opts.valueFmt(t);
    }
    opts.items.forEach((it, k) => {
      const y = top + k * (bh + gap);
      if (it.swatch) {
        const s = el("rect", { x: 4, y: y + 3, width: 10, height: 10, rx: 2, fill: it.swatch }, svg);
        s.setAttribute("stroke", T.axis);
      }
      el("text", { x: it.swatch ? 20 : 4, y: y + bh - 4, class: "row-label", fill: T.ink }, svg).textContent = it.label;
      const v = it.value || 0;
      el("path", { d: barPath(padL, y, Math.max(0, xs(v) - padL), bh, 4, false), fill: it.color || T.s[0] }, svg);
      el("text", { x: xs(v) + 5, y: y + bh - 4, class: "tick", fill: T.ink }, svg).textContent = opts.valueFmt(it.value);
      const hit = el("rect", { x: 0, y: y - gap / 2, width: W, height: bh + gap, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", (e) => showTip(`<b>${it.label}</b><br>${opts.valueName || "value"}: ${opts.valueFmt(it.value)}${it.note ? "<br>" + it.note : ""}`, e.clientX, e.clientY));
      hit.addEventListener("mouseleave", hideTip);
      if (opts.onClick) { hit.style.cursor = "pointer"; hit.addEventListener("click", () => opts.onClick(it, k)); }
    });
    el("line", { x1: padL, x2: padL, y1: top - 2, y2: H - 22, stroke: T.axis }, svg);
    if (opts.ref) refLine(svg, T, { x1: xs(opts.ref.x), x2: xs(opts.ref.x), y1: top, y2: H - 22, label: opts.ref.label, anchor: "start", dy: -6 });
  };
  render();
  observe(host, render);
}

// Dumbbell: before/after per row. opts: {title, subtitle, rows:[{label, a, b}], aName, bName, max, valueFmt, onClick}
export function dumbbell(host, opts) {
  const render = () => {
    const T = theme();
    const ca = T.ink2, cb = T.s[0];
    const area = figure(host, { title: opts.title, subtitle: opts.subtitle,
      legend: [{ name: opts.aName, color: ca, shape: "dot" }, { name: opts.bName, color: cb, shape: "dot" }],
      table: { columns: ["shoot", opts.aName, opts.bName, "change"], rows: opts.rows.map((r) => [r.label, r.a, r.b, Number.isFinite(r.a) && Number.isFinite(r.b) ? r.b - r.a : "n/a"]) } });
    const W = Math.max(280, area.clientWidth || 520), rh = 15, padL = 84, padR = 16, top = 6;
    const H = top + opts.rows.length * rh + 28;
    const svg = svgIn(area, W, H);
    const xs = (v) => padL + v / opts.max * (W - padL - padR);
    for (const t of niceTicks(0, opts.max, 5)) {
      el("line", { x1: xs(t), x2: xs(t), y1: top, y2: H - 22, stroke: T.grid }, svg);
      el("text", { x: xs(t), y: H - 8, "text-anchor": "middle", class: "tick", fill: T.ink2 }, svg).textContent = opts.valueFmt(t);
    }
    opts.rows.forEach((r, k) => {
      const y = top + k * rh + rh / 2;
      el("text", { x: padL - 8, y: y + 3.5, "text-anchor": "end", class: "tick", fill: T.ink }, svg).textContent = r.label;
      if (Number.isFinite(r.a) && Number.isFinite(r.b)) el("line", { x1: xs(r.a), x2: xs(r.b), y1: y, y2: y, stroke: T.axis, "stroke-width": 2 }, svg);
      if (Number.isFinite(r.a)) el("circle", { cx: xs(r.a), cy: y, r: 4, fill: ca, stroke: T.surface, "stroke-width": 2 }, svg);
      if (Number.isFinite(r.b)) el("circle", { cx: xs(r.b), cy: y, r: 4.5, fill: cb, stroke: T.surface, "stroke-width": 2 }, svg);
      const hit = el("rect", { x: 0, y: y - rh / 2, width: W, height: rh, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", (e) => showTip(`<b>${r.label}</b><br>${opts.aName}: ${opts.valueFmt(r.a)}<br>${opts.bName}: ${opts.valueFmt(r.b)}${r.note ? "<br>" + r.note : ""}`, e.clientX, e.clientY));
      hit.addEventListener("mouseleave", hideTip);
      if (opts.onClick) { hit.style.cursor = "pointer"; hit.addEventListener("click", () => opts.onClick(r)); }
    });
  };
  render();
  observe(host, render);
}
