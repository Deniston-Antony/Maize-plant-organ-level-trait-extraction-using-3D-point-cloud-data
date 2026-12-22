// WebGL point-cloud viewer: layers of round points, orbit / zoom / pan, hover picking and HTML labels.
// Drag = rotate, right-drag or Shift+drag = pan, wheel = zoom, double-click = fit the plant again.

const VS = `
attribute vec3 a_pos;
attribute vec4 a_col;
uniform mat4 u_mvp;
uniform float u_size;
varying vec3 v_col;
void main() {
  float s = a_col.a * 4.0;
  gl_Position = s > 0.0 ? u_mvp * vec4(a_pos, 1.0) : vec4(2.0, 2.0, 2.0, 1.0);
  gl_PointSize = max(u_size * s, 1.0);
  v_col = a_col.rgb;
}`;
const FS = `
precision mediump float;
varying vec3 v_col;
void main() {
  vec2 d = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(d, d);
  if (r2 > 1.0) discard;
  gl_FragColor = vec4(v_col * (1.0 - 0.28 * r2), 1.0);
}`;

function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}
function lookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = Math.hypot(xx, xy, xz) || 1; xx /= l; xy /= l; xz /= l;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return [xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]), -(yx * eye[0] + yy * eye[1] + yz * eye[2]), -(zx * eye[0] + zy * eye[1] + zz * eye[2]), 1];
}
function mul(a, b) { // column-major 4x4
  const o = new Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}

export class PointViewer {
  constructor(host) {
    this.host = host;
    host.classList.add("viewer");
    this.canvas = document.createElement("canvas");
    this.canvas.setAttribute("aria-label", "3D view of the point cloud. Drag to rotate, wheel to zoom, right-drag to pan.");
    this.canvas.setAttribute("role", "img");
    this.labelsEl = document.createElement("div");
    this.labelsEl.className = "viewer-labels";
    this.tip = document.createElement("div");
    this.tip.className = "viewer-tip";
    this.tip.hidden = true;
    host.append(this.canvas, this.labelsEl, this.tip);
    this.layers = new Map();
    this.labels = [];
    this.size = 2.6;
    this.bg = [1, 1, 1];
    this.cam = { yaw: -0.6, pitch: 0.18, dist: 1.6, target: [0, 0, 0], fit: 1 };
    this.hoverFn = null;
    const gl = this.canvas.getContext("webgl", { antialias: true, preserveDrawingBuffer: true });
    this.gl = gl;
    if (!gl) {
      host.insertAdjacentHTML("beforeend", '<p class="viewer-nogl">This browser cannot show WebGL. The tables and charts still work.</p>');
      return;
    }
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    this.prog = prog;
    this.loc = { pos: gl.getAttribLocation(prog, "a_pos"), col: gl.getAttribLocation(prog, "a_col"),
                 mvp: gl.getUniformLocation(prog, "u_mvp"), size: gl.getUniformLocation(prog, "u_size") };
    gl.enable(gl.DEPTH_TEST);
    this._bindInput();
    new ResizeObserver(() => this.draw()).observe(host);
  }
  setBackground(rgb) { this.bg = rgb; this.draw(); }
  setPointSize(s) { this.size = s; this.draw(); }
  // xyz: Float32Array (n*3). rgba: Uint8Array (n*4): colour and size (alpha 64 = normal size, 0 = hidden).
  // info(index) -> HTML for the hover tip (or null). pickable: hover can find these points.
  setLayer(name, { xyz, rgba, info = null, pickable = true, order = 0 }) {
    const gl = this.gl;
    let L = this.layers.get(name);
    if (!L) { L = { name }; this.layers.set(name, L); }
    Object.assign(L, { xyz, rgba, info, pickable, order, n: xyz.length / 3 });
    if (gl) {
      if (!L.pb) { L.pb = gl.createBuffer(); L.cb = gl.createBuffer(); }
      gl.bindBuffer(gl.ARRAY_BUFFER, L.pb); gl.bufferData(gl.ARRAY_BUFFER, xyz, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, L.cb); gl.bufferData(gl.ARRAY_BUFFER, rgba, gl.STATIC_DRAW);
    }
    this.draw();
  }
  updateColors(name, rgba) {
    const L = this.layers.get(name);
    if (!L) return;
    L.rgba = rgba;
    if (this.gl) { this.gl.bindBuffer(this.gl.ARRAY_BUFFER, L.cb); this.gl.bufferData(this.gl.ARRAY_BUFFER, rgba, this.gl.STATIC_DRAW); }
    this.draw();
  }
  removeLayer(name) {
    const L = this.layers.get(name);
    if (!L) return;
    if (this.gl && L.pb) { this.gl.deleteBuffer(L.pb); this.gl.deleteBuffer(L.cb); }
    this.layers.delete(name);
    this.draw();
  }
  clearLayers(keep = []) { for (const k of [...this.layers.keys()]) if (!keep.includes(k)) this.removeLayer(k); }
  // labels: [{p: [x, y, z], text, className}]
  setLabels(labels) { this.labels = labels || []; this.draw(); }
  // Fit the camera to points (Float32Array n*3); keeps the direction of view.
  fit(xyz) {
    let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < xyz.length; i += 3) for (let d = 0; d < 3; d++) { lo[d] = Math.min(lo[d], xyz[i + d]); hi[d] = Math.max(hi[d], xyz[i + d]); }
    this.cam.target = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    const r = Math.max(Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2, 0.05);
    this.cam.fit = r;
    this.cam.dist = r / Math.sin(0.61 / 2) * 0.92;
    this.home = { ...this.cam, target: this.cam.target.slice() };
    this.draw();
  }
  view(name) { // preset directions
    const p = { front: [-Math.PI / 2, 0.05], side: [0, 0.05], top: [-Math.PI / 2, 1.55], iso: [-0.6, 0.35] }[name];
    if (p) { this.cam.yaw = p[0]; this.cam.pitch = p[1]; if (this.home) { this.cam.target = this.home.target.slice(); this.cam.dist = this.home.dist; } this.draw(); }
  }
  _eye() {
    const c = this.cam, cp = Math.cos(c.pitch);
    return [c.target[0] + c.dist * cp * Math.cos(c.yaw), c.target[1] + c.dist * cp * Math.sin(c.yaw), c.target[2] + c.dist * Math.sin(c.pitch)];
  }
  _mvp() {
    const w = this.canvas.width, h = this.canvas.height;
    const P = perspective(0.61, w / Math.max(h, 1), this.cam.dist * 0.02, this.cam.dist * 4 + 2);
    const up = Math.abs(this.cam.pitch) > 1.5 ? [Math.cos(this.cam.yaw + Math.PI), Math.sin(this.cam.yaw + Math.PI), 0] : [0, 0, 1];
    return mul(P, lookAt(this._eye(), this.cam.target, up));
  }
  draw() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => { this._raf = 0; this._draw(); });
  }
  _draw() {
    const gl = this.gl, host = this.host;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(host.clientWidth * dpr)), h = Math.max(1, Math.round(host.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    this.dpr = dpr;
    const mvp = this._mvp();
    this.mvpNow = mvp;
    if (gl) {
      gl.viewport(0, 0, w, h);
      gl.clearColor(this.bg[0], this.bg[1], this.bg[2], 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(this.prog);
      gl.uniformMatrix4fv(this.loc.mvp, false, new Float32Array(mvp));
      gl.uniform1f(this.loc.size, this.size * dpr * Math.min(1.6, Math.max(0.6, this.cam.fit / this.cam.dist * 2.2)));
      const layers = [...this.layers.values()].sort((a, b) => a.order - b.order);
      for (const L of layers) {
        if (!L.n) continue;
        gl.bindBuffer(gl.ARRAY_BUFFER, L.pb);
        gl.enableVertexAttribArray(this.loc.pos);
        gl.vertexAttribPointer(this.loc.pos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, L.cb);
        gl.enableVertexAttribArray(this.loc.col);
        gl.vertexAttribPointer(this.loc.col, 4, gl.UNSIGNED_BYTE, true, 0, 0);
        gl.drawArrays(gl.POINTS, 0, L.n);
      }
    }
    // labels
    const cw = host.clientWidth, ch = host.clientHeight;
    const frag = document.createDocumentFragment();
    for (const lb of this.labels) {
      const s = this._project(mvp, lb.p, cw, ch);
      if (!s || s[0] < -40 || s[0] > cw + 40 || s[1] < -20 || s[1] > ch + 20) continue;
      const el = document.createElement("span");
      el.className = "viewer-label " + (lb.className || "");
      el.textContent = lb.text;
      el.style.transform = `translate(${s[0].toFixed(1)}px, ${s[1].toFixed(1)}px)`;
      frag.append(el);
    }
    this.labelsEl.replaceChildren(frag);
  }
  _project(m, p, cw, ch) {
    const x = p[0], y = p[1], z = p[2];
    const cx = m[0] * x + m[4] * y + m[8] * z + m[12], cy = m[1] * x + m[5] * y + m[9] * z + m[13];
    const cwv = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (cwv <= 0) return null;
    return [(cx / cwv * 0.5 + 0.5) * cw, (1 - (cy / cwv * 0.5 + 0.5)) * ch, (m[2] * x + m[6] * y + m[10] * z + m[14]) / cwv];
  }
  pick(px, py, radius = 7) {
    const m = this.mvpNow;
    if (!m) return null;
    const cw = this.host.clientWidth, ch = this.host.clientHeight;
    let best = null;
    for (const L of this.layers.values()) {
      if (!L.pickable || !L.info) continue;
      const { xyz, rgba } = L;
      for (let i = 0; i < L.n; i++) {
        if (!rgba[4 * i + 3]) continue;
        const x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
        const cwv = m[3] * x + m[7] * y + m[11] * z + m[15];
        if (cwv <= 0) continue;
        const sx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / cwv * 0.5 + 0.5) * cw;
        const dx = sx - px;
        if (dx > radius || dx < -radius) continue;
        const sy = (1 - ((m[1] * x + m[5] * y + m[9] * z + m[13]) / cwv * 0.5 + 0.5)) * ch;
        const dy = sy - py;
        if (dx * dx + dy * dy > radius * radius) continue;
        const depth = (m[2] * x + m[6] * y + m[10] * z + m[14]) / cwv;
        const score = depth + (L.order || 0) * -10;
        if (!best || score < best.score) best = { layer: L, index: i, score, sx, sy };
      }
    }
    return best;
  }
  _bindInput() {
    const c = this.canvas;
    let drag = null;
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("pointerdown", (e) => {
      c.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey, moved: false };
      this.tip.hidden = true;
    });
    c.addEventListener("pointermove", (e) => {
      if (drag) {
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
        drag.x = e.clientX; drag.y = e.clientY;
        if (drag.pan) {
          const s = this.cam.dist * 0.0012;
          const eye = this._eye(), t = this.cam.target;
          const f = [t[0] - eye[0], t[1] - eye[1], t[2] - eye[2]];
          const fl = Math.hypot(...f); f[0] /= fl; f[1] /= fl; f[2] /= fl;
          let r = [f[1], -f[0], 0]; // f x (0, 0, 1)
          const rl = Math.hypot(...r) || 1; r = r.map((v) => v / rl);
          const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
          for (let d = 0; d < 3; d++) t[d] += -r[d] * dx * s + u[d] * dy * s;
        } else {
          this.cam.yaw -= dx * 0.008;
          this.cam.pitch = Math.max(-1.55, Math.min(1.55, this.cam.pitch + dy * 0.008));
        }
        this.draw();
        return;
      }
      this._hoverAt(e);
    });
    const end = () => { drag = null; };
    c.addEventListener("pointerup", end);
    c.addEventListener("pointercancel", end);
    c.addEventListener("pointerleave", () => { if (!drag) this.tip.hidden = true; });
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.cam.dist = Math.max(this.cam.fit * 0.15, Math.min(this.cam.fit * 12, this.cam.dist * Math.exp(e.deltaY * 0.0012)));
      this.draw();
    }, { passive: false });
    c.addEventListener("dblclick", () => { if (this.home) { this.cam = { ...this.home, target: this.home.target.slice() }; this.draw(); } });
  }
  _hoverAt(e) {
    if (this._hoverRaf) return;
    const r = this.canvas.getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    this._hoverRaf = requestAnimationFrame(() => {
      this._hoverRaf = 0;
      const hit = this.pick(px, py);
      const html = hit ? hit.layer.info(hit.index) : null;
      if (!html) { this.tip.hidden = true; return; }
      this.tip.innerHTML = html;
      this.tip.hidden = false;
      const tw = this.tip.offsetWidth, th = this.tip.offsetHeight;
      const x = px + 14 + tw > r.width ? px - tw - 14 : px + 14;
      const y = Math.min(Math.max(4, py - th / 2), r.height - th - 4);
      this.tip.style.transform = `translate(${x}px, ${y}px)`;
    });
  }
}

// Points along polylines, so lines can be drawn with the point shader (spacing in metres).
export function polylinePoints(paths, spacing = 0.002) {
  const out = [];
  const owner = [];
  paths.forEach((path, pi) => {
    for (let i = 0; i + 1 < path.length; i++) {
      const a = path[i], b = path[i + 1];
      const l = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      const n = Math.max(1, Math.ceil(l / spacing));
      for (let s = 0; s < n; s++) {
        const t = s / n;
        out.push(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t);
        owner.push(pi);
      }
    }
    if (path.length) { const e = path[path.length - 1]; out.push(e[0], e[1], e[2]); owner.push(pi); }
  });
  return { xyz: Float32Array.from(out), owner: Int32Array.from(owner) };
}
