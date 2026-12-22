// The plant_structure.py pipeline from step 2 on, ported to JavaScript so that every parameter can be changed in the
// browser. Each function names the Python function it follows. Step 1 (cleaning, voxels, normals, PCA features) is
// taken from the Python run, because it needs Open3D. All numbers are float64, like NumPy.

// ------------------------------------------------------------------ numeric helpers
export function percentile(values, q) { // numpy.percentile, method 'linear'
  const a = Float64Array.from(values).sort();
  const n = a.length;
  if (!n) return NaN;
  const pos = (n - 1) * q / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
  return a[lo] + (a[hi] - a[lo]) * (pos - lo);
}
export const median = (v) => percentile(v, 50);
function meanStd(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i];
  const m = s / v.length;
  let q = 0;
  for (let i = 0; i < v.length; i++) q += (v[i] - m) * (v[i] - m);
  return [m, Math.sqrt(q / v.length)];
}
function normalize01(v, invert) { // _normalize_01
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < v.length; i++) { if (v[i] < lo) lo = v[i]; if (v[i] > hi) hi = v[i]; }
  const out = new Float64Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = hi - lo < 1e-12 ? 1 : (v[i] - lo) / (hi - lo);
  if (invert) for (let i = 0; i < v.length; i++) out[i] = 1 - out[i];
  return out;
}
function interp(x, xp, fp) { // numpy.interp (constant beyond the ends)
  const n = xp.length;
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xp[mid] <= x) lo = mid; else hi = mid; }
  const t = (x - xp[lo]) / (xp[hi] - xp[lo]);
  return fp[lo] + t * (fp[hi] - fp[lo]);
}
// Least-squares polynomial of degree p through y[start .. start+wl-1] (at t = 0 .. wl-1), evaluated at t = at.
function polyFitEval(y, start, wl, p, at) {
  const c = (wl - 1) / 2, m = p + 1;
  const A = Array.from({ length: m }, () => new Float64Array(m + 1));
  for (let t = 0; t < wl; t++) {
    const u = t - c, yv = y[start + t];
    const pw = [1];
    for (let e = 1; e <= 2 * p; e++) pw.push(pw[e - 1] * u);
    for (let r = 0; r < m; r++) {
      for (let s = 0; s < m; s++) A[r][s] += pw[r + s];
      A[r][m] += pw[r] * yv;
    }
  }
  for (let col = 0; col < m; col++) { // Gauss-Jordan with partial pivoting
    let piv = col;
    for (let r = col + 1; r < m; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    [A[col], A[piv]] = [A[piv], A[col]];
    const d = A[col][col];
    for (let s = col; s <= m; s++) A[col][s] /= d;
    for (let r = 0; r < m; r++) {
      if (r === col) continue;
      const f = A[r][col];
      for (let s = col; s <= m; s++) A[r][s] -= f * A[col][s];
    }
  }
  const u = at - c;
  let v = 0, pw = 1;
  for (let e = 0; e < m; e++) { v += A[e][m] * pw; pw *= u; }
  return v;
}
export function savgol(y, wl, p) { // scipy.signal.savgol_filter(y, wl, p), mode 'interp'
  const n = y.length, h = (wl - 1) >> 1, out = new Float64Array(n);
  for (let i = h; i < n - h; i++) out[i] = polyFitEval(y, i - h, wl, p, h);
  for (let i = 0; i < Math.min(h, n); i++) out[i] = polyFitEval(y, 0, wl, p, i);
  for (let i = Math.max(n - h, h); i < n; i++) out[i] = polyFitEval(y, n - wl, wl, p, i - (n - wl));
  return out;
}
// Eigen-decomposition of a symmetric 3x3 matrix (Jacobi). Returns eigenvalues (descending) and unit eigenvectors.
export function eigSym3(m) {
  const a = [[m[0], m[1], m[2]], [m[1], m[4], m[5]], [m[2], m[5], m[8]]];
  const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 50; sweep++) {
    const off = a[0][1] ** 2 + a[0][2] ** 2 + a[1][2] ** 2;
    if (off < 1e-30) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (Math.abs(a[p][q]) < 1e-300) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 3; k++) { // A = J^T A J
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < 3; k++) {
        const vkp = v[k][p], vkq = v[k][q];
        v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq;
      }
    }
  }
  const order = [0, 1, 2].sort((i, j) => a[j][j] - a[i][i]);
  return { values: order.map((i) => a[i][i]), vectors: order.map((i) => [v[0][i], v[1][i], v[2][i]]) };
}
// numpy.random.RandomState(seed): Mersenne Twister MT19937 and its random_sample() (53-bit doubles).
// scikit-learn's KMeans(random_state=42) draws its k-means++ seeds from it, so the same seed gives the same start.
class RandomState {
  constructor(seed) {
    this.mt = new Uint32Array(624);
    this.mt[0] = seed >>> 0;
    for (let i = 1; i < 624; i++) {
      const prev = this.mt[i - 1] ^ (this.mt[i - 1] >>> 30);
      this.mt[i] = (Math.imul(1812433253, prev) + i) >>> 0;
    }
    this.pos = 624;
  }
  next32() {
    const mt = this.mt;
    if (this.pos >= 624) {
      for (let i = 0; i < 624; i++) {
        const y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7fffffff);
        mt[i] = mt[(i + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      this.pos = 0;
    }
    let y = mt[this.pos++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }
  random() { const a = this.next32() >>> 5, b = this.next32() >>> 6; return (a * 67108864 + b) / 9007199254740992; }
}

// ------------------------------------------------------------------ spatial grid
// Uniform grid over a subset of points: radius, nearest and k-nearest queries.
export class Grid {
  constructor(xyz, ids, cell) {
    this.xyz = xyz;
    this.ids = ids;
    const n = ids.length;
    let mnx = Infinity, mny = Infinity, mnz = Infinity, mxx = -Infinity, mxy = -Infinity, mxz = -Infinity;
    for (let a = 0; a < n; a++) {
      const i = ids[a] * 3, x = xyz[i], y = xyz[i + 1], z = xyz[i + 2];
      if (x < mnx) mnx = x; if (x > mxx) mxx = x;
      if (y < mny) mny = y; if (y > mxy) mxy = y;
      if (z < mnz) mnz = z; if (z > mxz) mxz = z;
    }
    if (!n) { mnx = mny = mnz = 0; mxx = mxy = mxz = 0; }
    let c = cell;
    const dims = () => [Math.floor((mxx - mnx) / c) + 1, Math.floor((mxy - mny) / c) + 1, Math.floor((mxz - mnz) / c) + 1];
    let [nx, ny, nz] = dims();
    while (nx * ny * nz > 4e6) { c *= 1.5; [nx, ny, nz] = dims(); }
    Object.assign(this, { cell: c, mnx, mny, mnz, nx, ny, nz });
    const start = new Int32Array(nx * ny * nz + 1);
    const cellOf = new Int32Array(n);
    for (let a = 0; a < n; a++) {
      const i = ids[a] * 3;
      const k = ((Math.floor((xyz[i] - mnx) / c) * ny) + Math.floor((xyz[i + 1] - mny) / c)) * nz + Math.floor((xyz[i + 2] - mnz) / c);
      cellOf[a] = k;
      start[k + 1]++;
    }
    for (let k = 0; k < nx * ny * nz; k++) start[k + 1] += start[k];
    const fill = start.slice(0, nx * ny * nz);
    const items = new Int32Array(n);
    for (let a = 0; a < n; a++) items[fill[cellOf[a]]++] = ids[a];
    this.start = start;
    this.items = items;
  }
  _cellCoord(x, y, z) {
    return [Math.floor((x - this.mnx) / this.cell), Math.floor((y - this.mny) / this.cell), Math.floor((z - this.mnz) / this.cell)];
  }
  // Calls fn(id, d2) for every point within r (distance <= r).
  forEachWithin(x, y, z, r, fn) {
    const { cell, nx, ny, nz, start, items, xyz } = this;
    const r2 = r * r;
    const x0 = Math.max(0, Math.floor((x - r - this.mnx) / cell)), x1 = Math.min(nx - 1, Math.floor((x + r - this.mnx) / cell));
    const y0 = Math.max(0, Math.floor((y - r - this.mny) / cell)), y1 = Math.min(ny - 1, Math.floor((y + r - this.mny) / cell));
    const z0 = Math.max(0, Math.floor((z - r - this.mnz) / cell)), z1 = Math.min(nz - 1, Math.floor((z + r - this.mnz) / cell));
    for (let ix = x0; ix <= x1; ix++) for (let iy = y0; iy <= y1; iy++) {
      const base = (ix * ny + iy) * nz;
      for (let iz = z0; iz <= z1; iz++) {
        const k = base + iz;
        for (let s = start[k], e = start[k + 1]; s < e; s++) {
          const id = items[s], j = id * 3;
          const dx = xyz[j] - x, dy = xyz[j + 1] - y, dz = xyz[j + 2] - z;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 <= r2) fn(id, d2);
        }
      }
    }
  }
  anyWithin(x, y, z, r) {
    const { cell, nx, ny, nz, start, items, xyz } = this;
    const r2 = r * r;
    const x0 = Math.max(0, Math.floor((x - r - this.mnx) / cell)), x1 = Math.min(nx - 1, Math.floor((x + r - this.mnx) / cell));
    const y0 = Math.max(0, Math.floor((y - r - this.mny) / cell)), y1 = Math.min(ny - 1, Math.floor((y + r - this.mny) / cell));
    const z0 = Math.max(0, Math.floor((z - r - this.mnz) / cell)), z1 = Math.min(nz - 1, Math.floor((z + r - this.mnz) / cell));
    for (let ix = x0; ix <= x1; ix++) for (let iy = y0; iy <= y1; iy++) {
      const base = (ix * ny + iy) * nz;
      for (let iz = z0; iz <= z1; iz++) {
        const k = base + iz;
        for (let s = start[k], e = start[k + 1]; s < e; s++) {
          const j = items[s] * 3;
          const dx = xyz[j] - x, dy = xyz[j + 1] - y, dz = xyz[j + 2] - z;
          if (dx * dx + dy * dy + dz * dz <= r2) return true;
        }
      }
    }
    return false;
  }
  // k nearest points (sorted, nearest first). exclude: a point id to skip (or -1). Returns count found.
  knn(x, y, z, k, outIds, outD2, exclude = -1) {
    const { cell, nx, ny, nz, start, items, xyz } = this;
    let cnt = 0;
    const [cx, cy, cz] = this._cellCoord(x, y, z);
    const rMax = Math.max(cx, nx - 1 - cx, cy, ny - 1 - cy, cz, nz - 1 - cz, 0) + 1;
    for (let r = 0; r <= rMax; r++) {
      const xa = cx - r, xb = cx + r, ya = cy - r, yb = cy + r, za = cz - r, zb = cz + r;
      for (let ix = Math.max(0, xa); ix <= Math.min(nx - 1, xb); ix++) {
        const onX = ix === xa || ix === xb;
        for (let iy = Math.max(0, ya); iy <= Math.min(ny - 1, yb); iy++) {
          const onY = onX || iy === ya || iy === yb;
          const base = (ix * ny + iy) * nz;
          for (let iz = Math.max(0, za); iz <= Math.min(nz - 1, zb); iz++) {
            if (!onY && iz !== za && iz !== zb) continue; // only the shell of ring r
            const kc = base + iz;
            for (let s = start[kc], e = start[kc + 1]; s < e; s++) {
              const id = items[s];
              if (id === exclude) continue;
              const j = id * 3;
              const dx = xyz[j] - x, dy = xyz[j + 1] - y, dz = xyz[j + 2] - z;
              const d2 = dx * dx + dy * dy + dz * dz;
              if (cnt < k) {
                let p = cnt++;
                while (p > 0 && (outD2[p - 1] > d2 || (outD2[p - 1] === d2 && outIds[p - 1] > id))) { outD2[p] = outD2[p - 1]; outIds[p] = outIds[p - 1]; p--; }
                outD2[p] = d2; outIds[p] = id;
              } else if (d2 < outD2[k - 1] || (d2 === outD2[k - 1] && id < outIds[k - 1])) {
                let p = k - 1;
                while (p > 0 && (outD2[p - 1] > d2 || (outD2[p - 1] === d2 && outIds[p - 1] > id))) { outD2[p] = outD2[p - 1]; outIds[p] = outIds[p - 1]; p--; }
                outD2[p] = d2; outIds[p] = id;
              }
            }
          }
        }
      }
      const bound = r * cell;
      if (cnt >= k && outD2[k - 1] <= bound * bound) break;
    }
    return cnt;
  }
  nearest(x, y, z, maxR = Infinity) { // [id, distance] or [-1, Infinity]
    const ids = new Int32Array(1), d2 = new Float64Array(1);
    if (maxR !== Infinity) {
      let best = -1, bd = maxR * maxR;
      let found = false;
      this.forEachWithin(x, y, z, maxR, (id, dd) => { if (!found || dd < bd || (dd === bd && id < best)) { best = id; bd = dd; found = true; } });
      return found ? [best, Math.sqrt(bd)] : [-1, Infinity];
    }
    const c = this.knn(x, y, z, 1, ids, d2);
    return c ? [ids[0], Math.sqrt(d2[0])] : [-1, Infinity];
  }
}
// k nearest neighbours of every point in ids (within the same set). includeSelf: the point itself is neighbour 0.
function allKnn(xyz, ids, k, includeSelf, cell = 0.01) {
  const grid = new Grid(xyz, ids, cell);
  const n = ids.length, kk = Math.min(k, includeSelf ? n : n - 1);
  const out = new Int32Array(n * kk), outD = new Float64Array(n * kk);
  const tmpI = new Int32Array(kk), tmpD = new Float64Array(kk);
  for (let a = 0; a < n; a++) {
    const id = ids[a], j = id * 3;
    let c;
    if (includeSelf) {
      c = grid.knn(xyz[j], xyz[j + 1], xyz[j + 2], kk, tmpI, tmpD);
    } else {
      c = grid.knn(xyz[j], xyz[j + 1], xyz[j + 2], kk, tmpI, tmpD, id);
    }
    for (let s = 0; s < kk; s++) { out[a * kk + s] = s < c ? tmpI[s] : -1; outD[a * kk + s] = s < c ? Math.sqrt(tmpD[s]) : Infinity; }
  }
  return { k: kk, ids: out, dist: outD };
}
const range = (n) => { const a = new Int32Array(n); for (let i = 0; i < n; i++) a[i] = i; return a; };

// ------------------------------------------------------------------ step 2: stem axis
// _path_stem_axis + _extend_path_down
export function pathStemAxis(xyz, normals, P) {
  const n = xyz.length / 3;
  const weight = new Float64Array(n);
  for (let i = 0; i < n; i++) weight[i] = 1 - Math.abs(normals[i * 3 + 2]);
  const cell = P.stem_path_cell, dz = P.stem_path_slice;
  let lx = Infinity, ly = Infinity, lz = Infinity;
  for (let i = 0; i < n; i++) { lx = Math.min(lx, xyz[3 * i]); ly = Math.min(ly, xyz[3 * i + 1]); lz = Math.min(lz, xyz[3 * i + 2]); }
  const I = new Int32Array(n), J = new Int32Array(n), K = new Int32Array(n);
  let NX = 0, NY = 0, NZ = 0;
  for (let i = 0; i < n; i++) {
    I[i] = Math.floor((xyz[3 * i] - lx) / cell); J[i] = Math.floor((xyz[3 * i + 1] - ly) / cell); K[i] = Math.floor((xyz[3 * i + 2] - lz) / dz);
    NX = Math.max(NX, I[i] + 1); NY = Math.max(NY, J[i] + 1); NZ = Math.max(NZ, K[i] + 1);
  }
  const at = (z, i, j) => (z * NX + i) * NY + j;
  const raw = new Float64Array(NZ * NX * NY);
  for (let p = 0; p < n; p++) raw[at(K[p], I[p], J[p])] += weight[p];
  const score = new Float64Array(raw.length); // each cell plus its 8 neighbours
  for (let z = 0; z < NZ; z++) for (let i = 0; i < NX; i++) for (let j = 0; j < NY; j++) {
    let s = 0;
    for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) {
      const a = i + di, b = j + dj;
      if (a >= 0 && a < NX && b >= 0 && b < NY) s += raw[at(z, a, b)];
    }
    score[at(z, i, j)] = s;
  }
  const positive = [];
  for (let c = 0; c < score.length; c++) if (score[c] > 0) positive.push(score[c]);
  const ref = positive.length ? percentile(positive, 99) : 1;
  const moveCost = P.stem_path_move_cost * ref;
  const moves = [];
  for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) moves.push([di, dj]);
  const best = new Float64Array(score.length), came = new Int8Array(score.length).fill(-1);
  const tau = P.stem_path_min_frac * ref;
  for (let i = 0; i < NX; i++) for (let j = 0; j < NY; j++) best[at(0, i, j)] = score[at(0, i, j)] - tau;
  for (let z = 1; z < NZ; z++) for (let i = 0; i < NX; i++) for (let j = 0; j < NY; j++) {
    let bv = -Infinity, bm = 0;
    for (let m = 0; m < 9; m++) {
      const a = i - moves[m][0], b = j - moves[m][1];
      if (a < 0 || a >= NX || b < 0 || b >= NY) continue;
      const v = best[at(z - 1, a, b)] - (moves[m][0] || moves[m][1] ? moveCost : 0);
      if (v > bv) { bv = v; bm = m; }
    }
    const ext = bv > 0;
    best[at(z, i, j)] = score[at(z, i, j)] - tau + (ext ? bv : 0);
    came[at(z, i, j)] = ext ? bm : -1;
  }
  let top = 0;
  for (let c = 1; c < best.length; c++) if (best[c] > best[top]) top = c;
  let z = Math.floor(top / (NX * NY)), i = Math.floor((top % (NX * NY)) / NY), j = top % NY;
  let path = [[z, i, j]];
  while (came[at(z, i, j)] >= 0 && z > 0) {
    const [di, dj] = moves[came[at(z, i, j)]];
    z -= 1; i -= di; j -= dj;
    path.push([z, i, j]);
  }
  path.reverse();
  let extension = 0;
  if (P.stem_path_extend_frac > 0 && path[0][0] > 0) {
    const ext = extendPathDown(path[0], score, P.stem_path_extend_frac * ref, moves, moveCost, NX, NY);
    extension = ext.length;
    path = ext.concat(path);
  }
  // node positions: weighted mean (x, y) of the points within 2 cells of the cell centre in its slice
  const bySlice = Array.from({ length: NZ }, () => []);
  for (let p = 0; p < n; p++) bySlice[K[p]].push(p);
  let axis = path.map(([zz, ii, jj]) => {
    const c = [lx + (ii + 0.5) * cell, ly + (jj + 0.5) * cell, lz + (zz + 0.5) * dz];
    let sw = 0, sx = 0, sy = 0, cnt = 0;
    for (let s = Math.max(0, zz - 1); s <= Math.min(NZ - 1, zz + 1); s++) for (const p of bySlice[s]) {
      if (Math.abs(xyz[3 * p + 2] - c[2]) > dz / 2) continue;
      const ddx = xyz[3 * p] - c[0], ddy = xyz[3 * p + 1] - c[1];
      if (Math.sqrt(ddx * ddx + ddy * ddy) > 2 * cell) continue;
      cnt++; sw += weight[p]; sx += weight[p] * xyz[3 * p]; sy += weight[p] * xyz[3 * p + 1];
    }
    if (cnt >= 3 && sw > 0) { c[0] = sx / sw; c[1] = sy / sw; }
    return c;
  });
  if (axis.length === 1) axis = [[axis[0][0], axis[0][1], axis[0][2] - dz / 2], [axis[0][0], axis[0][1], axis[0][2] + dz / 2]];
  const w = Math.min(5, axis.length % 2 ? axis.length : axis.length - 1);
  if (w >= 3) for (const d of [0, 1]) {
    const s = savgol(axis.map((a) => a[d]), w, 1);
    axis.forEach((a, q) => { a[d] = s[q]; });
  }
  const profile = path.map(([zz, ii, jj]) => score[at(zz, ii, jj)]);
  return { axis, path, extension, ref, tau, moveCost, extendTau: P.stem_path_extend_frac * ref, profile,
           grid: { score, NX, NY, NZ, lo: [lx, ly, lz], cell, dz } };
}
function extendPathDown(bottom, score, tauLow, moves, moveCost, NX, NY) {
  const [zb, ib, jb] = bottom;
  const at = (z, i, j) => (z * NX + i) * NY + j;
  const down = new Float64Array((zb + 1) * NX * NY).fill(-Infinity);
  down[at(zb, ib, jb)] = 0;
  const came = new Int8Array(zb * NX * NY);
  for (let z = zb - 1; z >= 0; z--) for (let i = 0; i < NX; i++) for (let j = 0; j < NY; j++) {
    let bv = -Infinity, bm = 0;
    for (let m = 0; m < 9; m++) {
      const a = i - moves[m][0], b = j - moves[m][1];
      if (a < 0 || a >= NX || b < 0 || b >= NY) continue;
      const v = down[at(z + 1, a, b)] - (moves[m][0] || moves[m][1] ? moveCost : 0);
      if (v > bv) { bv = v; bm = m; }
    }
    came[at(z, i, j)] = bm;
    down[at(z, i, j)] = score[at(z, i, j)] - tauLow + bv;
  }
  let top = 0;
  for (let c = 1; c < zb * NX * NY; c++) if (down[c] > down[top]) top = c;
  if (!(down[top] > 0)) return [];
  let z = Math.floor(top / (NX * NY)), i = Math.floor((top % (NX * NY)) / NY), j = top % NY;
  const ext = [[z, i, j]];
  while (z < zb - 1) {
    const [di, dj] = moves[came[at(z, i, j)]];
    z += 1; i -= di; j -= dj;
    ext.push([z, i, j]);
  }
  return ext;
}
// _axis_at: axis (x, y) and unit direction at every height z
export function axisAt(axis, zs) {
  const m = axis.length, zp = axis.map((a) => a[2]);
  const tan = axis.map((_, q) => {
    if (m < 2) return [0, 0, 1];
    const a = q === 0 ? axis[0] : axis[q - 1], b = q === m - 1 ? axis[m - 1] : axis[q + 1];
    const f = q === 0 || q === m - 1 ? 1 : 0.5;
    const t = [(b[0] - a[0]) * f, (b[1] - a[1]) * f, (b[2] - a[2]) * f];
    const l = Math.max(Math.hypot(t[0], t[1], t[2]), 1e-12);
    return [t[0] / l, t[1] / l, t[2] / l];
  });
  const cols = [0, 1, 2].map((d) => axis.map((a) => a[d]));
  const tcols = [0, 1, 2].map((d) => tan.map((t) => t[d]));
  const n = zs.length, xy = new Float64Array(n * 2), dir = new Float64Array(n * 3);
  for (let p = 0; p < n; p++) {
    const z = zs[p];
    xy[2 * p] = interp(z, zp, cols[0]); xy[2 * p + 1] = interp(z, zp, cols[1]);
    const d = [interp(z, zp, tcols[0]), interp(z, zp, tcols[1]), interp(z, zp, tcols[2])];
    const l = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-12);
    dir[3 * p] = d[0] / l; dir[3 * p + 1] = d[1] / l; dir[3 * p + 2] = d[2] / l;
  }
  return { xy, dir };
}
function offsetsFromAxis(xyz, ids, axis) { // _offset_from_axis for the points ids: Float64Array (n*2)
  const zs = new Float64Array(ids.length);
  for (let a = 0; a < ids.length; a++) zs[a] = xyz[ids[a] * 3 + 2];
  const { xy } = axisAt(axis, zs);
  const out = new Float64Array(ids.length * 2);
  for (let a = 0; a < ids.length; a++) { out[2 * a] = xyz[ids[a] * 3] - xy[2 * a]; out[2 * a + 1] = xyz[ids[a] * 3 + 1] - xy[2 * a + 1]; }
  return out;
}

// ------------------------------------------------------------------ step 2: stem score and masks
// segment_stem_and_leaf (with _estimate_adaptive_stem_radius, _compute_stem_scores, _region_grow_stem,
// _refine_stem_mask and _remove_small_leaf_components)
export function stemScore(D, axisRes, P) {
  const { xyz, normals, linearity, curvature } = D;
  const n = xyz.length / 3;
  const axis = axisRes.axis;
  const zs = new Float64Array(n);
  let z0 = Infinity, z1 = -Infinity;
  for (let i = 0; i < n; i++) { zs[i] = xyz[3 * i + 2]; z0 = Math.min(z0, zs[i]); z1 = Math.max(z1, zs[i]); }
  const { xy, dir } = axisAt(axis, zs);
  const radial = new Float64Array(n), beyond = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    radial[i] = Math.hypot(xyz[3 * i] - xy[2 * i], xyz[3 * i + 1] - xy[2 * i + 1]);
    if (P.stem_axis_method === "path" && (zs[i] > axis[axis.length - 1][2] + P.stem_path_slice || zs[i] < axis[0][2] - P.stem_path_slice)) {
      radial[i] = 10; beyond[i] = 1;
    }
  }
  // adaptive radius
  let R = P.stem_radial_max, radiusInfo = null;
  if (P.use_adaptive_stem_radius) {
    let base = [];
    for (let i = 0; i < n; i++) if (zs[i] <= z0 + P.root_density_z_frac * (z1 - z0)) base.push(radial[i]);
    if (base.length < 10) base = Array.from(radial);
    const t30 = percentile(base, 30);
    let core = base.filter((r) => r <= t30);
    if (core.length < 5) core = base;
    const [, sd] = meanStd(core);
    const est = median(core) + P.adaptive_stem_radius_sigma * sd;
    const floor = Math.max(P.stem_radial_max * P.stem_radial_floor_factor, P.voxel_size * 2);
    const cap = P.stem_radial_max * P.stem_radial_cap_factor;
    R = Math.min(Math.max(est, floor), cap);
    radiusInfo = { estimate: est, floor, cap, core_median: median(core), core_std: sd, n_core: core.length };
  }
  const vdeg = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const c = Math.min(1, Math.max(0, Math.abs(normals[3 * i] * dir[3 * i] + normals[3 * i + 1] * dir[3 * i + 1] + normals[3 * i + 2] * dir[3 * i + 2])));
    vdeg[i] = Math.acos(c) * 180 / Math.PI;
  }
  const radialScore = new Float64Array(n);
  for (let i = 0; i < n; i++) radialScore[i] = Math.min(1, Math.max(0, 1 - radial[i] / Math.max(R, 1e-9)));
  const linScore = normalize01(linearity, false);
  const curvScore = normalize01(curvature, true);
  const vd = new Float64Array(n);
  for (let i = 0; i < n; i++) vd[i] = Math.abs(vdeg[i] - 90);
  const vertScore = normalize01(vd, true);
  let wr = P.stem_score_weight_radial, wl = P.stem_score_weight_linearity, wc = P.stem_score_weight_curvature, wv = P.stem_score_weight_verticality;
  let ws = wr + wl + wc + wv;
  if (ws < 1e-12) { wr = 0.5; wl = 0; wc = 0; wv = 0.5; ws = 1; }
  const score = new Float64Array(n), initial = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    score[i] = (wr * radialScore[i] + wl * linScore[i] + wc * curvScore[i] + wv * vertScore[i]) / ws;
    initial[i] = score[i] >= P.stem_score_threshold ? 1 : 0;
  }
  return { radial, beyond, R, radiusInfo, vdeg, radialScore, linScore, curvScore, vertScore, score, initial };
}

export function growAndClean(D, sc, P) {
  const { xyz, normals, linearity, curvature, planarity } = D;
  const n = xyz.length / 3;
  const { radial, R, initial } = sc;
  const stem = Uint8Array.from(initial);
  const seed = new Uint8Array(n), grown = new Uint8Array(n);
  let seedRelaxed = false;
  if (P.use_region_growing) {
    let any = false;
    for (let i = 0; i < n; i++) {
      seed[i] = initial[i] && linearity[i] >= P.stem_seed_linearity_min && curvature[i] <= P.stem_seed_curvature_max && radial[i] <= R * P.stem_seed_radial_frac ? 1 : 0;
      if (seed[i]) any = true;
    }
    if (!any) {
      seedRelaxed = true;
      for (let i = 0; i < n; i++) { seed[i] = initial[i] && radial[i] <= R * 0.7 ? 1 : 0; if (seed[i]) any = true; }
    }
    if (any) {
      const nnk = allKnn(xyz, range(n), Math.min(P.region_grow_k + 1, n), true);
      const never = new Uint8Array(n);
      for (let i = 0; i < n; i++) never[i] = radial[i] > R || (planarity[i] >= P.leaf_planarity_min && curvature[i] > P.stem_curvature_max * 0.7) ? 1 : 0;
      const visited = new Uint8Array(n), queue = [];
      for (let i = 0; i < n; i++) if (seed[i]) { queue.push(i); visited[i] = 1; stem[i] = 1; }
      while (queue.length) {
        const i = queue.pop();
        const ri = radial[i], ci = curvature[i], li = linearity[i];
        for (let s = 0; s < nnk.k; s++) {
          const j = nnk.ids[i * nnk.k + s];
          if (j < 0 || visited[j] || never[j]) continue;
          const sim = normals[3 * i] * normals[3 * j] + normals[3 * i + 1] * normals[3 * j + 1] + normals[3 * i + 2] * normals[3 * j + 2];
          if (sim < P.region_grow_normal_sim_min) continue;
          if (Math.abs(curvature[j] - ci) > P.region_grow_curvature_sim) continue;
          if (Math.abs(linearity[j] - li) > P.region_grow_linearity_sim) continue;
          if (Math.abs(radial[j] - ri) > P.region_grow_radial_sim) continue;
          visited[j] = 1;
          if (!stem[j]) grown[j] = 1;
          stem[j] = 1;
          queue.push(j);
        }
      }
    }
  }
  const refinedOut = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (!stem[i]) continue;
    const leafLike = planarity[i] >= P.leaf_planarity_min && curvature[i] >= P.stem_curvature_max * 0.75;
    if (radial[i] > R || leafLike) { stem[i] = 0; refinedOut[i] = 1; }
  }
  const leaf = new Uint8Array(n), unassigned = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    leaf[i] = !stem[i] && (planarity[i] >= P.leaf_planarity_min || radial[i] > R * 0.8 || curvature[i] > P.stem_curvature_max) ? 1 : 0;
  }
  for (let i = 0; i < n; i++) {
    if (stem[i] || leaf[i]) continue;
    unassigned[i] = radial[i] > R * 0.5 ? 1 : 2; // 1 -> leaf, 2 -> stem
    if (unassigned[i] === 1) leaf[i] = 1; else stem[i] = 1;
  }
  // _remove_small_leaf_components
  const leafIds = [];
  for (let i = 0; i < n; i++) if (leaf[i]) leafIds.push(i);
  const smallOut = new Uint8Array(n);
  let nComponents = 0;
  if (leafIds.length >= P.min_leaf_component_size) {
    const ids = Int32Array.from(leafIds);
    const g = allKnn(xyz, ids, Math.min(P.leaf_component_graph_k + 1, ids.length), false);
    const pos = new Int32Array(n).fill(-1);
    ids.forEach((id, a) => { pos[id] = a; });
    const parent = range(ids.length);
    const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    for (let a = 0; a < ids.length; a++) for (let s = 0; s < g.k; s++) {
      const b = g.ids[a * g.k + s];
      if (b < 0 || g.dist[a * g.k + s] > P.graph_max_edge) continue;
      const ra = find(a), rb = find(pos[b]);
      if (ra !== rb) parent[ra] = rb;
    }
    const size = new Int32Array(ids.length);
    for (let a = 0; a < ids.length; a++) size[find(a)]++;
    for (let a = 0; a < ids.length; a++) if (find(a) === a) nComponents++;
    for (let a = 0; a < ids.length; a++) if (size[find(a)] < P.min_leaf_component_size) { leaf[ids[a]] = 0; smallOut[ids[a]] = 1; }
  }
  return { stem, leaf, seed, grown, refinedOut, unassigned, smallOut, seedRelaxed, nComponents };
}

// ------------------------------------------------------------------ step 5: leaf clusters
// _adaptive_dbscan_params
export function dbscanParams(xyz, leafIds, P) {
  if (!P.use_adaptive_dbscan || leafIds.length < 5) return { eps: P.leaf_cluster_eps, minSamples: P.leaf_cluster_min_points, avgNN: NaN };
  const k = Math.min(20, leafIds.length);
  const g = allKnn(xyz, leafIds, k, true);
  const first = new Float64Array(leafIds.length);
  for (let a = 0; a < leafIds.length; a++) first[a] = g.k > 1 ? g.dist[a * g.k + 1] : P.voxel_size;
  const avgNN = median(first);
  const eps = Math.max(P.dbscan_eps_nn_factor * avgNN, P.dbscan_eps_voxel_factor * P.voxel_size, P.leaf_cluster_eps * 0.5);
  const counts = new Float64Array(leafIds.length);
  for (let a = 0; a < leafIds.length; a++) { let c = 0; for (let s = 0; s < g.k; s++) if (g.dist[a * g.k + s] <= eps) c++; counts[a] = c; }
  const dens = median(counts);
  const hi = Math.max(Math.floor(leafIds.length / 4), P.leaf_cluster_min_points);
  let ms = Math.trunc(Math.min(Math.max(dens * 0.4, P.leaf_cluster_min_points), hi));
  ms = Math.max(ms, 5);
  return { eps, minSamples: ms, avgNN, density: dens };
}
// sklearn DBSCAN (same expansion order, so the same labels)
export function dbscan(xyz, ids, eps, minSamples) {
  const n = ids.length, grid = new Grid(xyz, ids, eps);
  const pos = new Int32Array(xyz.length / 3).fill(-1);
  ids.forEach((id, a) => { pos[id] = a; });
  const core = new Uint8Array(n);
  for (let a = 0; a < n; a++) {
    const j = ids[a] * 3;
    let c = 0;
    grid.forEachWithin(xyz[j], xyz[j + 1], xyz[j + 2], eps, () => { c++; });
    core[a] = c >= minSamples ? 1 : 0;
  }
  const labels = new Int32Array(n).fill(-1);
  let label = 0;
  for (let a = 0; a < n; a++) {
    if (labels[a] !== -1 || !core[a]) continue;
    const stack = [];
    let i = a;
    for (;;) {
      if (labels[i] === -1) {
        labels[i] = label;
        if (core[i]) {
          const j = ids[i] * 3;
          grid.forEachWithin(xyz[j], xyz[j + 1], xyz[j + 2], eps, (id) => { const v = pos[id]; if (labels[v] === -1) stack.push(v); });
        }
      }
      if (!stack.length) break;
      i = stack.pop();
    }
    label++;
  }
  return { labels, nLabels: label, core };
}
function clusterBase(xyz, cl, axis, attach) { // _leaf_base: [x, y, z] or null
  const off = offsetsFromAxis(xyz, cl, axis);
  let c = 0, sx = 0, sy = 0, sz = 0;
  for (let a = 0; a < cl.length; a++) {
    if (Math.hypot(off[2 * a], off[2 * a + 1]) <= attach) { c++; sx += xyz[cl[a] * 3]; sy += xyz[cl[a] * 3 + 1]; sz += xyz[cl[a] * 3 + 2]; }
  }
  return c >= 10 ? [sx / c, sy / c, sz / c] : null;
}
function angularSpanDeg(angles) {
  if (angles.length < 2) return 0;
  const s = Float64Array.from(angles).sort();
  let g = 0;
  for (let a = 1; a < s.length; a++) g = Math.max(g, s[a] - s[a - 1]);
  g = Math.max(g, s[0] + 2 * Math.PI - s[s.length - 1]);
  return (2 * Math.PI - g) * 180 / Math.PI;
}
function minPairSepDeg(angles) {
  if (angles.length < 2) return 360;
  const s = Float64Array.from(angles).sort();
  let g = Infinity;
  for (let a = 1; a < s.length; a++) g = Math.min(g, s[a] - s[a - 1]);
  g = Math.min(g, s[0] + 2 * Math.PI - s[s.length - 1]);
  return g * 180 / Math.PI;
}
function sameClustering(a, b, k) { // sklearn _is_same_clustering: equal up to a renaming of the labels
  const map = new Int32Array(k).fill(-1);
  for (let i = 0; i < a.length; i++) {
    if (map[a[i]] === -1) map[a[i]] = b[i];
    else if (map[a[i]] !== b[i]) return false;
  }
  return true;
}
// sklearn KMeans(n_clusters=k, random_state=42, n_init=10): greedy k-means++ seeds from the same random numbers,
// then Lloyd; the run with the lowest inertia wins (a later run only if its clustering differs).
export function kmeans(Xin, n, k, nInit = 10, seed = 42) {
  const rng = new RandomState(seed);
  let mean0 = 0, mean1 = 0;
  for (let a = 0; a < n; a++) { mean0 += Xin[2 * a]; mean1 += Xin[2 * a + 1]; }
  mean0 /= n; mean1 /= n;
  const X = new Float64Array(n * 2); // centred, as sklearn does
  for (let a = 0; a < n; a++) { X[2 * a] = Xin[2 * a] - mean0; X[2 * a + 1] = Xin[2 * a + 1] - mean1; }
  let sq = 0;
  for (let a = 0; a < n; a++) sq += X[2 * a] ** 2 + X[2 * a + 1] ** 2;
  const tol = 1e-4 * (sq / n) / 2;
  const d2 = (a, cx, cy) => (X[2 * a] - cx) ** 2 + (X[2 * a + 1] - cy) ** 2;
  // the cumulative distribution of choice(n, p = 1/n), computed the way numpy does
  const cdf = new Float64Array(n);
  let acc = 0;
  for (let a = 0; a < n; a++) { acc += 1 / n; cdf[a] = acc; }
  for (let a = 0; a < n; a++) cdf[a] /= acc;
  let best = null;
  for (let run = 0; run < nInit; run++) {
    const centers = new Float64Array(k * 2);
    const u0 = rng.random();
    let lo0 = 0, hi0 = n; // searchsorted(cdf, u0, side='right')
    while (lo0 < hi0) { const mid = (lo0 + hi0) >> 1; if (cdf[mid] <= u0) lo0 = mid + 1; else hi0 = mid; }
    const c0 = Math.min(lo0, n - 1);
    centers[0] = X[2 * c0]; centers[1] = X[2 * c0 + 1];
    let closest = new Float64Array(n);
    for (let a = 0; a < n; a++) closest[a] = d2(a, centers[0], centers[1]);
    let pot = closest.reduce((s, v) => s + v, 0);
    const trials = 2 + Math.floor(Math.log(k));
    for (let c = 1; c < k; c++) {
      const cum = new Float64Array(n);
      let s = 0;
      for (let a = 0; a < n; a++) { s += closest[a]; cum[a] = s; }
      let bestPot = Infinity, bestId = 0, bestDist = null;
      const rs = [];
      for (let t = 0; t < trials; t++) rs.push(rng.random() * pot);
      for (let t = 0; t < trials; t++) {
        const r = rs[t];
        let lo = 0, hi = n - 1;
        while (lo < hi) { const mid = (lo + hi) >> 1; if (cum[mid] < r) lo = mid + 1; else hi = mid; }
        const cand = lo;
        const dist = new Float64Array(n);
        let p = 0;
        for (let a = 0; a < n; a++) { dist[a] = Math.min(closest[a], d2(a, X[2 * cand], X[2 * cand + 1])); p += dist[a]; }
        if (p < bestPot) { bestPot = p; bestId = cand; bestDist = dist; }
      }
      pot = bestPot; closest = bestDist;
      centers[2 * c] = X[2 * bestId]; centers[2 * c + 1] = X[2 * bestId + 1];
    }
    const labels = new Int32Array(n);
    for (let it = 0; it < 300; it++) {
      let changed = 0;
      for (let a = 0; a < n; a++) {
        let bl = 0, bd = Infinity;
        for (let c = 0; c < k; c++) { const d = d2(a, centers[2 * c], centers[2 * c + 1]); if (d < bd) { bd = d; bl = c; } }
        if (labels[a] !== bl || it === 0) changed++;
        labels[a] = bl;
      }
      const sum = new Float64Array(k * 2), cnt = new Float64Array(k);
      for (let a = 0; a < n; a++) { sum[2 * labels[a]] += X[2 * a]; sum[2 * labels[a] + 1] += X[2 * a + 1]; cnt[labels[a]]++; }
      let shift = 0;
      for (let c = 0; c < k; c++) {
        if (!cnt[c]) continue;
        const nx = sum[2 * c] / cnt[c], ny = sum[2 * c + 1] / cnt[c];
        shift += (nx - centers[2 * c]) ** 2 + (ny - centers[2 * c + 1]) ** 2;
        centers[2 * c] = nx; centers[2 * c + 1] = ny;
      }
      if ((it > 0 && changed === 0) || shift <= tol) break;
    }
    let inertia = 0;
    for (let a = 0; a < n; a++) {
      let bl = 0, bd = Infinity;
      for (let c = 0; c < k; c++) { const d = d2(a, centers[2 * c], centers[2 * c + 1]); if (d < bd) { bd = d; bl = c; } }
      labels[a] = bl; inertia += bd;
    }
    if (!best || (inertia < best.inertia && !sameClustering(labels, best.labels, k))) {
      best = { labels: Int32Array.from(labels), centers: Float64Array.from(centers), inertia };
    }
  }
  for (let c = 0; c < k; c++) { best.centers[2 * c] += mean0; best.centers[2 * c + 1] += mean1; }
  return best;
}
// _split_cluster_by_stem_angle. Returns { parts, info }.
function splitByAngle(xyz, cl, axis, R, P) {
  const minPts = P.leaf_cluster_min_points;
  const info = { size: cl.length };
  info.cluster = cl;
  if (cl.length < Math.max(P.leaf_split_min_cluster_size, minPts * 2)) { info.reason = "smaller than the split size"; info.small = true; return { parts: [cl], info }; }
  const off = offsetsFromAxis(xyz, cl, axis);
  const outer = [], inner = [];
  for (let a = 0; a < cl.length; a++) (Math.hypot(off[2 * a], off[2 * a + 1]) >= P.leaf_split_min_radius_factor * R ? outer : inner).push(a);
  if (outer.length < minPts * 2) { info.reason = "too few points away from the stem"; return { parts: [cl], info }; }
  const angles = outer.map((a) => Math.atan2(off[2 * a + 1], off[2 * a]));
  info.span = angularSpanDeg(angles);
  info.outer = outer.length;
  info.off = off;
  info.isOuter = new Uint8Array(cl.length);
  for (const a of outer) info.isOuter[a] = 1;
  if (info.span < P.leaf_split_min_angle_deg) { info.reason = `spans only ${info.span.toFixed(0)}° around the stem`; return { parts: [cl], info }; }
  const feat = new Float64Array(outer.length * 2);
  angles.forEach((t, a) => { feat[2 * a] = Math.cos(t); feat[2 * a + 1] = Math.sin(t); });
  let nearestOuter = new Int32Array(inner.length);
  if (inner.length) {
    const oIds = Int32Array.from(outer.map((a) => cl[a]));
    const g = new Grid(xyz, oIds, 0.02);
    const posOf = new Map();
    outer.forEach((a, q) => posOf.set(cl[a], q));
    inner.forEach((a, q) => { const j = cl[a] * 3; nearestOuter[q] = posOf.get(g.nearest(xyz[j], xyz[j + 1], xyz[j + 2])[0]); });
  }
  const attach = P.leaf_stem_attach_factor * R;
  const maxK = Math.min(P.leaf_split_max_k, Math.floor(outer.length / minPts));
  info.tries = [];
  for (let k = maxK; k >= 2; k--) {
    const km = kmeans(feat, outer.length, k);
    const labels = new Int32Array(cl.length);
    outer.forEach((a, q) => { labels[a] = km.labels[q]; });
    inner.forEach((a, q) => { labels[a] = km.labels[nearestOuter[q]]; });
    const parts = Array.from({ length: k }, (_, c) => Int32Array.from(cl.filter((_, a) => labels[a] === c)));
    const tryInfo = { k, labels, centers: Array.from({ length: k }, (_, c) => Math.atan2(km.centers[2 * c + 1], km.centers[2 * c])) };
    info.tries.push(tryInfo);
    if (!parts.every((p) => p.length >= minPts)) { tryInfo.reason = "a part is too small"; continue; }
    const sep = minPairSepDeg(tryInfo.centers);
    tryInfo.sep = sep;
    if (sep < P.leaf_split_min_angle_deg * 0.6) { tryInfo.reason = `part directions only ${sep.toFixed(0)}° apart`; continue; }
    const bases = parts.map((p) => clusterBase(xyz, p, axis, attach));
    tryInfo.bases = bases;
    if (bases.some((b) => b === null)) { tryInfo.reason = "a part has no base at the stem"; continue; }
    let bsep = Infinity;
    for (let a = 0; a < bases.length; a++) for (let b = a + 1; b < bases.length; b++) bsep = Math.min(bsep, Math.hypot(bases[a][0] - bases[b][0], bases[a][1] - bases[b][1], bases[a][2] - bases[b][2]));
    tryInfo.baseSep = bsep;
    if (bsep < P.leaf_split_min_base_sep) { tryInfo.reason = `bases only ${(bsep * 100).toFixed(1)} cm apart`; continue; }
    info.reason = `split into ${k}`;
    info.split = k;
    return { parts, info };
  }
  if (!info.reason) info.reason = "no k passed the checks";
  return { parts: [cl], info };
}
// _split_nearby_leaf_clusters
export function splitClusters(xyz, clusters, axis, R, P) {
  const out = [], log = [];
  if (!P.split_nearby_leaves) return { clusters: clusters.slice(), log, parent: clusters.map((_, i) => i) };
  const parent = [];
  clusters.forEach((block, bi) => {
    const first = splitByAngle(xyz, block, axis, R, P);
    let parts = first.parts;
    const entry = { input: bi, info: first.info, second: [] };
    if (parts.length > 1) {
      parts = parts.flatMap((part) => { const r = splitByAngle(xyz, part, axis, R, P); entry.second.push(r.info); return r.parts; });
    }
    entry.outputs = parts.length;
    log.push(entry);
    parts.forEach((p) => { out.push(p); parent.push(bi); });
  });
  const keep = out.map((c, i) => [c, parent[i]]).filter(([c]) => c.length >= P.leaf_cluster_min_points);
  return { clusters: keep.map((t) => t[0]), parent: keep.map((t) => t[1]), log };
}
// _merge_leaf_pieces with _merge_score, _closest_points and _piece_direction_near
function makePiece(xyz, ids, axis, attach) {
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const id of ids) for (let d = 0; d < 3; d++) { const v = xyz[id * 3 + d]; if (v < lo[d]) lo[d] = v; if (v > hi[d]) hi[d] = v; }
  const off = offsetsFromAxis(xyz, ids, axis);
  let sd = Infinity;
  for (let a = 0; a < ids.length; a++) sd = Math.min(sd, Math.hypot(off[2 * a], off[2 * a + 1]));
  return { ids, lo, hi, base: clusterBase(xyz, ids, axis, attach), stemDist: sd, grid: null };
}
function pieceGrid(xyz, p) { if (!p.grid) p.grid = new Grid(xyz, p.ids, 0.035); return p.grid; }
function closestPoints(xyz, a, b, maxDist) {
  let gap2 = 0;
  for (let d = 0; d < 3; d++) { const g = Math.max(0, a.lo[d] - b.hi[d], b.lo[d] - a.hi[d]); gap2 += g * g; }
  if (Math.sqrt(gap2) > maxDist) return null;
  const [small, big] = a.ids.length <= b.ids.length ? [a, b] : [b, a];
  const g = pieceGrid(xyz, big);
  let bestD = Infinity, bs = -1, bb = -1;
  for (const id of small.ids) {
    const j = id * 3;
    let nd = Infinity, nid = -1;
    g.forEachWithin(xyz[j], xyz[j + 1], xyz[j + 2], maxDist, (q, d2) => { if (d2 < nd || (d2 === nd && q < nid)) { nd = d2; nid = q; } });
    if (nid >= 0 && Math.sqrt(nd) < maxDist && Math.sqrt(nd) < bestD) { bestD = Math.sqrt(nd); bs = id; bb = nid; }
  }
  if (bs < 0) return null;
  return small === a ? { gap: bestD, pa: bs, pb: bb } : { gap: bestD, pa: bb, pb: bs };
}
function pieceDirectionNear(xyz, piece, atId, radius, minElong) {
  const ax = xyz[atId * 3], ay = xyz[atId * 3 + 1], az = xyz[atId * 3 + 2];
  const patch = [];
  pieceGrid(xyz, piece).forEachWithin(ax, ay, az, radius, (id) => patch.push(id));
  if (patch.length < 10) return null;
  let cx = 0, cy = 0, cz = 0;
  for (const id of patch) { cx += xyz[id * 3]; cy += xyz[id * 3 + 1]; cz += xyz[id * 3 + 2]; }
  cx /= patch.length; cy /= patch.length; cz /= patch.length;
  const m = new Float64Array(9);
  for (const id of patch) {
    const x = xyz[id * 3] - cx, y = xyz[id * 3 + 1] - cy, z = xyz[id * 3 + 2] - cz;
    m[0] += x * x; m[1] += x * y; m[2] += x * z; m[4] += y * y; m[5] += y * z; m[8] += z * z;
  }
  m[3] = m[1]; m[6] = m[2]; m[7] = m[5];
  const e = eigSym3(m);
  if (e.values[0] < minElong * e.values[1]) return null;
  return { dir: e.vectors[0], centre: [cx, cy, cz] };
}
function mergeScore(xyz, a, b, largest, P) {
  if (a.base && b.base && Math.hypot(a.base[0] - b.base[0], a.base[1] - b.base[1], a.base[2] - b.base[2]) >= P.leaf_split_min_base_sep) return null;
  const cp = closestPoints(xyz, a, b, P.leaf_merge_max_gap);
  if (!cp) return null;
  const ea = pieceDirectionNear(xyz, a, cp.pa, P.leaf_merge_end_length, P.leaf_merge_min_elongation);
  const eb = pieceDirectionNear(xyz, b, cp.pb, P.leaf_merge_end_length, P.leaf_merge_min_elongation);
  if (ea && eb) {
    let db = eb.dir;
    let dot = ea.dir[0] * db[0] + ea.dir[1] * db[1] + ea.dir[2] * db[2];
    if (dot < 0) { db = db.map((v) => -v); dot = -dot; }
    const angle = Math.acos(Math.min(1, dot)) * 180 / Math.PI;
    const s = [ea.dir[0] + db[0], ea.dir[1] + db[1], ea.dir[2] + db[2]];
    const sl = Math.hypot(s[0], s[1], s[2]);
    const common = s.map((v) => v / sl);
    const bt = [eb.centre[0] - ea.centre[0], eb.centre[1] - ea.centre[1], eb.centre[2] - ea.centre[2]];
    const along = bt[0] * common[0] + bt[1] * common[1] + bt[2] * common[2];
    const offset = Math.hypot(bt[0] - along * common[0], bt[1] - along * common[1], bt[2] - along * common[2]);
    if (angle <= P.leaf_merge_max_angle_deg && offset <= P.leaf_merge_max_offset) {
      return { score: cp.gap / P.leaf_merge_max_gap + angle / P.leaf_merge_max_angle_deg + offset / P.leaf_merge_max_offset,
               rule: "direction", gap: cp.gap, angle, offset, pa: cp.pa, pb: cp.pb };
    }
    return null;
  }
  for (const [piece, other] of [[a, b], [b, a]]) {
    const far = !piece.base && piece.stemDist >= P.leaf_orphan_min_dist;
    const small = piece.ids.length < P.leaf_orphan_max_frac * largest;
    if (far && small && other.base) return { score: 3 + cp.gap / P.leaf_merge_max_gap, rule: "far from the stem", gap: cp.gap, pa: cp.pa, pb: cp.pb };
  }
  return null;
}
export function mergePieces(xyz, clusters, axis, R, P) {
  const merges = [];
  if (!P.merge_leaf_pieces || clusters.length < 2) return { clusters: clusters.slice(), merges };
  const attach = P.leaf_stem_attach_factor * R;
  const pieces = new Map();
  clusters.forEach((c, i) => pieces.set(i, makePiece(xyz, c, axis, attach)));
  const largest = Math.max(...clusters.map((c) => c.length));
  const scores = new Map();
  const ids = [...pieces.keys()];
  for (let q = 0; q < ids.length; q++) for (let r = q + 1; r < ids.length; r++) {
    const s = mergeScore(xyz, pieces.get(ids[q]), pieces.get(ids[r]), largest, P);
    if (s) scores.set(ids[q] + "," + ids[r], Object.assign(s, { i: ids[q], j: ids[r] }));
  }
  let next = clusters.length;
  const members = new Map(); // piece id -> original cluster indices
  clusters.forEach((_, i) => members.set(i, [i]));
  while (scores.size) {
    let bestKey = null, best = null;
    for (const [key, s] of scores) {
      if (!best || s.score < best.score || (s.score === best.score && (s.i < best.i || (s.i === best.i && s.j < best.j)))) { best = s; bestKey = key; }
    }
    const { i, j } = best;
    const a = pieces.get(i), b = pieces.get(j);
    const ids2 = new Int32Array(a.ids.length + b.ids.length);
    ids2.set(a.ids, 0); ids2.set(b.ids, a.ids.length);
    const merged = makePiece(xyz, ids2, axis, attach);
    merges.push({ a: i, b: j, sa: a.ids.length, sb: b.ids.length, into: next, score: best.score, rule: best.rule, gap: best.gap, angle: best.angle, offset: best.offset,
                  pa: best.pa, pb: best.pb, members: members.get(i).concat(members.get(j)) });
    members.set(next, members.get(i).concat(members.get(j)));
    pieces.delete(i); pieces.delete(j);
    for (const key of [...scores.keys()]) { const s = scores.get(key); if (s.i === i || s.j === i || s.i === j || s.j === j) scores.delete(key); }
    for (const [k, piece] of pieces) {
      const s = mergeScore(xyz, piece, merged, largest, P);
      if (s) scores.set(k + "," + next, Object.assign(s, { i: k, j: next }));
    }
    pieces.set(next, merged);
    next++;
  }
  return { clusters: [...pieces.values()].map((p) => p.ids), members: [...pieces.keys()].map((k) => members.get(k)), merges };
}
// _absorb_small_stem_pieces
export function absorbSmall(xyz, clusters, axis, P) {
  const info = { absorbed: [], leftOut: 0, kept: [] };
  if (P.leaf_small_piece_points <= 0 || clusters.length < 2) return { clusters: clusters.slice(), info };
  const small = clusters.map((c) => {
    if (c.length >= P.leaf_small_piece_points) return false;
    const off = offsetsFromAxis(xyz, c, axis);
    let md = Infinity;
    for (let a = 0; a < c.length; a++) md = Math.min(md, Math.hypot(off[2 * a], off[2 * a + 1]));
    return md <= P.leaf_small_piece_dist;
  });
  if (small.every(Boolean) || !small.some(Boolean)) return { clusters: clusters.slice(), info };
  const touch = P.leaf_small_piece_gap > 0 ? P.leaf_small_piece_gap : P.leaf_merge_max_gap;
  const bigIds = [];
  clusters.forEach((c, i) => { if (!small[i]) for (const id of c) bigIds.push(id); });
  const bigGrid = new Grid(xyz, Int32Array.from(bigIds), 0.02);
  const absorb = clusters.map((c, i) => {
    if (!small[i]) return false;
    for (const id of c) if (bigGrid.anyWithin(xyz[id * 3], xyz[id * 3 + 1], xyz[id * 3 + 2], touch)) return true;
    info.kept.push(i);
    return false;
  });
  if (!absorb.some(Boolean)) return { clusters: clusters.slice(), info };
  const keep = clusters.filter((_, i) => !absorb[i]);
  const ownerOf = new Map();
  const allKeep = [];
  keep.forEach((c, i) => { for (const id of c) { ownerOf.set(id, i); allKeep.push(id); } });
  const g = new Grid(xyz, Int32Array.from(allKeep), 0.035);
  const extra = keep.map(() => []);
  clusters.forEach((c, i) => {
    if (!absorb[i]) return;
    info.absorbed.push({ index: i, size: c.length });
    for (const id of c) {
      const [nid, d] = g.nearest(xyz[id * 3], xyz[id * 3 + 1], xyz[id * 3 + 2]);
      if (d <= P.leaf_merge_max_gap) extra[ownerOf.get(nid)].push(id); else info.leftOut++;
    }
  });
  return { clusters: keep.map((c, i) => { const o = new Int32Array(c.length + extra[i].length); o.set(c, 0); o.set(extra[i], c.length); return o; }), info };
}
// detect_leaf_clusters: DBSCAN -> split -> merge -> small pieces -> sort
export function leafClusters(D, axis, seg, P) {
  const { xyz } = D;
  const n = xyz.length / 3;
  const leafIds = [];
  for (let i = 0; i < n; i++) if (seg.leaf[i]) leafIds.push(i);
  const L = Int32Array.from(leafIds);
  const res = { leafIds: L };
  if (L.length < P.leaf_cluster_min_points) return Object.assign(res, { eps: 0, minSamples: 0, dbscan: [], afterSplit: [], afterMerge: [], final: [], noise: 0 });
  const prm = dbscanParams(xyz, L, P);
  const db = dbscan(xyz, L, prm.eps, prm.minSamples);
  const groups = Array.from({ length: db.nLabels }, () => []);
  let noise = 0;
  for (let a = 0; a < L.length; a++) { if (db.labels[a] >= 0) groups[db.labels[a]].push(L[a]); else noise++; }
  let clusters = groups.filter((g) => g.length >= P.leaf_cluster_min_points).map((g) => Int32Array.from(g));
  const droppedSmall = groups.filter((g) => g.length < P.leaf_cluster_min_points).reduce((s, g) => s + g.length, 0);
  clusters = stableSortBySize(clusters);
  const R = P.leaf_stem_zone > 0 ? P.leaf_stem_zone : seg.R;
  const sp = splitClusters(xyz, clusters, axis, R, P);
  const mg = mergePieces(xyz, sp.clusters, axis, R, P);
  const ab = absorbSmall(xyz, mg.clusters, axis, P);
  const final = stableSortBySize(ab.clusters).slice(0, P.leaf_max_clusters);
  return Object.assign(res, { eps: prm.eps, minSamples: prm.minSamples, avgNN: prm.avgNN, density: prm.density, noise, droppedSmall,
    dbscanLabels: db.labels, dbscan: clusters, split: sp, afterSplit: sp.clusters, merge: mg, afterMerge: mg.clusters, absorb: ab.info, final, R });
}
function stableSortBySize(list) {
  return list.map((c, i) => [c, i]).sort((a, b) => b[0].length - a[0].length || a[1] - b[1]).map((t) => t[0]);
}

// ------------------------------------------------------------------ labels and IoU
// classify_plant_for_iou: 0 = stem, 1..n = leaf cluster
export function labelWork(D, seg, clusters, P) {
  const { xyz } = D;
  const n = xyz.length / 3;
  const pred = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) if (seg.stem[i]) pred[i] = 0;
  const leafIds = [];
  for (let i = 0; i < n; i++) if (seg.leaf[i]) leafIds.push(i);
  if (leafIds.length && clusters.length) {
    const matchEps = Math.max(P.leaf_cluster_eps, P.voxel_size * 2.5);
    const assigned = new Uint8Array(n);
    clusters.forEach((c, cid) => {
      const g = new Grid(xyz, c, matchEps);
      for (const i of leafIds) {
        if (assigned[i]) continue;
        if (g.anyWithin(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], matchEps)) { pred[i] = cid + 1; assigned[i] = 1; }
      }
    });
    const rest = leafIds.filter((i) => !assigned[i]);
    if (rest.length) {
      const all = [], owner = new Map();
      clusters.forEach((c, cid) => { for (const id of c) { all.push(id); owner.set(id, cid); } });
      const g = new Grid(xyz, Int32Array.from(all), 0.02);
      for (const i of rest) pred[i] = owner.get(g.nearest(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2])[0]) + 1;
    }
  }
  const known = [];
  for (let i = 0; i < n; i++) if (pred[i] >= 0) known.push(i);
  if (known.length < n) {
    if (known.length) {
      const g = new Grid(xyz, Int32Array.from(known), 0.02);
      const fill = [];
      for (let i = 0; i < n; i++) if (pred[i] < 0) fill.push([i, pred[g.nearest(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2])[0]]]);
      for (const [i, l] of fill) pred[i] = l;
    } else pred.fill(0);
  }
  return pred;
}
// scipy linear_sum_assignment (minimises cost) for a rows x cols matrix; returns [row, col] pairs
export function hungarian(cost, rows, cols) {
  const transpose = rows > cols;
  const n = transpose ? cols : rows, m = transpose ? rows : cols;
  const C = (i, j) => (transpose ? cost[j][i] : cost[i][j]);
  const u = new Float64Array(n + 1), v = new Float64Array(m + 1), p = new Int32Array(m + 1), way = new Int32Array(m + 1);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(m + 1).fill(Infinity), used = new Uint8Array(m + 1);
    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= m; j++) {
        if (used[j]) continue;
        const cur = C(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= m; j++) { if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta; }
      j0 = j1;
    } while (p[j0] !== 0);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const pairs = [];
  for (let j = 1; j <= m; j++) if (p[j]) pairs.push(transpose ? [j - 1, p[j] - 1] : [p[j] - 1, j - 1]);
  return pairs.sort((a, b) => a[0] - b[0]);
}
// compute_matched_mapping on the full-resolution points, from the GT label counts of every work point
export function iou(D, pred, minMatch = 0.05) {
  const { hist_w: hw, hist_g: hg, hist_c: hc } = D;
  const seen = new Set();
  for (let e = 0; e < hw.length; e++) seen.add(pred[hw[e]]); // labels that reach at least one full-resolution point
  const predIds = [...seen].filter((p) => p > 0).sort((a, b) => a - b);
  const gtIds = [...new Set(hg)].filter((g) => g > 0).sort((a, b) => a - b);
  const pIndex = new Map(predIds.map((p, i) => [p, i])), gIndex = new Map(gtIds.map((g, i) => [g, i]));
  const inter = predIds.map(() => new Float64Array(gtIds.length));
  const pCount = new Float64Array(predIds.length), gCount = new Float64Array(gtIds.length);
  let sI = 0, sP = 0, sG = 0, lI = 0, lP = 0, lG = 0;
  for (let e = 0; e < hw.length; e++) {
    const p = pred[hw[e]], g = hg[e], c = hc[e];
    if (p === 0) sP += c;
    if (g === 0) sG += c;
    if (p === 0 && g === 0) sI += c;
    if (p > 0) lP += c;
    if (g > 0) lG += c;
    if (p > 0 && g > 0) lI += c;
    const pi = pIndex.get(p), gi = gIndex.get(g);
    if (pi !== undefined) pCount[pi] += c;
    if (gi !== undefined) gCount[gi] += c;
    if (pi !== undefined && gi !== undefined) inter[pi][gi] += c;
  }
  const rows = [];
  const stemIou = sG ? sI / (sP + sG - sI) : NaN;
  rows.push({ gt_id: 0, pred_id: 0, name: "stem", iou: stemIou, intersection: sI, union: sP + sG - sI, gt_count: sG, pred_count: sP });
  const pairIou = (pi, gi) => { const u = pCount[pi] + gCount[gi] - inter[pi][gi]; return u ? inter[pi][gi] / u : 0; };
  const matchedG = new Set(), matchedP = new Set();
  if (predIds.length && gtIds.length) {
    const cost = predIds.map((_, pi) => gtIds.map((_, gi) => -pairIou(pi, gi)));
    for (const [pi, gi] of hungarian(cost, predIds.length, gtIds.length)) {
      const v = pairIou(pi, gi);
      if (v < minMatch) continue;
      rows.push({ gt_id: gtIds[gi], pred_id: predIds[pi], name: `leaf_${gtIds[gi]}`, iou: v, intersection: inter[pi][gi],
                  union: pCount[pi] + gCount[gi] - inter[pi][gi], gt_count: gCount[gi], pred_count: pCount[pi] });
      matchedG.add(gtIds[gi]); matchedP.add(predIds[pi]);
    }
  }
  gtIds.forEach((g, gi) => { if (!matchedG.has(g)) rows.push({ gt_id: g, pred_id: null, name: `leaf_${g}`, iou: 0, intersection: 0, union: gCount[gi], gt_count: gCount[gi], pred_count: 0 }); });
  predIds.forEach((p, pi) => { if (!matchedP.has(p)) rows.push({ gt_id: -1, pred_id: p, name: `pred_leaf_${p}_unmatched`, iou: 0, intersection: 0, union: pCount[pi], gt_count: 0, pred_count: pCount[pi] }); });
  rows.sort((a, b) => (a.gt_id === 0 ? 0 : a.gt_id > 0 ? 1 : 2) - (b.gt_id === 0 ? 0 : b.gt_id > 0 ? 1 : 2)
    || (a.gt_id >= 0 ? a.gt_id : 999) - (b.gt_id >= 0 ? b.gt_id : 999) || (a.pred_id ?? 999) - (b.pred_id ?? 999));
  const scored = rows.filter((r) => r.gt_id >= 0 && !Number.isNaN(r.iou)).map((r) => r.iou);
  const mean = scored.length ? scored.reduce((s, v) => s + v, 0) / scored.length : NaN;
  const binary = { stem_iou: stemIou, leaf_iou: lG ? lI / (lP + lG - lI) : NaN };
  return { rows, binary, mean };
}

// ------------------------------------------------------------------ Part B: structure
// laplacian_contract
export function laplacianContract(xyz, ids, P) {
  const n = ids.length;
  let pts = new Float64Array(n * 3);
  ids.forEach((id, a) => { pts[3 * a] = xyz[3 * id]; pts[3 * a + 1] = xyz[3 * id + 1]; pts[3 * a + 2] = xyz[3 * id + 2]; });
  const orig = Float64Array.from(pts);
  if (n < 4) return pts;
  const k = Math.min(P.laplacian_k + 1, n);
  const local = range(n);
  for (let it = 0; it < P.laplacian_iterations; it++) {
    let mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    for (let a = 0; a < n; a++) for (let d = 0; d < 3; d++) { mn[d] = Math.min(mn[d], pts[3 * a + d]); mx[d] = Math.max(mx[d], pts[3 * a + d]); }
    const vol = Math.max((mx[0] - mn[0]) * (mx[1] - mn[1]) * (mx[2] - mn[2]), 1e-9);
    const cell = Math.max(Math.cbrt(vol / n * k), 1e-4);
    const nn = allKnn(pts, local, k, true, cell);
    const next = new Float64Array(n * 3);
    for (let a = 0; a < n; a++) {
      let sx = 0, sy = 0, sz = 0, c = 0;
      for (let s = 1; s < nn.k; s++) { const b = nn.ids[a * nn.k + s]; if (b < 0) continue; sx += pts[3 * b]; sy += pts[3 * b + 1]; sz += pts[3 * b + 2]; c++; }
      const lap = [sx / c - pts[3 * a], sy / c - pts[3 * a + 1], sz / c - pts[3 * a + 2]];
      for (let d = 0; d < 3; d++) {
        const moved = pts[3 * a + d] + P.laplacian_contract * lap[d];
        next[3 * a + d] = (1 - P.laplacian_volume) * moved + P.laplacian_volume * orig[3 * a + d];
      }
    }
    pts = next;
  }
  return pts;
}
// extract_stem_centerline
export function stemCenterline(contracted, P) {
  const n = contracted.length / 3;
  let z0 = Infinity, z1 = -Infinity;
  for (let a = 0; a < n; a++) { z0 = Math.min(z0, contracted[3 * a + 2]); z1 = Math.max(z1, contracted[3 * a + 2]); }
  const step = P.stem_z_step;
  const nEdges = Math.ceil((z1 + step - z0) / step);
  const edges = Array.from({ length: nEdges }, (_, i) => z0 + i * step);
  const centers = [];
  for (let i = 0; i < edges.length - 1; i++) {
    let c = 0, sx = 0, sy = 0, sz = 0;
    for (let a = 0; a < n; a++) {
      const z = contracted[3 * a + 2];
      if (z >= edges[i] && z < edges[i + 1]) { c++; sx += contracted[3 * a]; sy += contracted[3 * a + 1]; sz += z; }
    }
    if (c >= 2) centers.push([sx / c, sy / c, sz / c]);
  }
  let points;
  if (centers.length < 2) {
    const order = range(n).sort((a, b) => contracted[3 * a + 2] - contracted[3 * b + 2]);
    const stp = Math.max(1, Math.floor(n / 40));
    points = [];
    for (let q = 0; q < order.length; q += stp) points.push([contracted[3 * order[q]], contracted[3 * order[q] + 1], contracted[3 * order[q] + 2]]);
  } else {
    points = centers;
    const w = Math.min(P.stem_smooth_window, points.length);
    if (w >= 3 && w % 2 === 1) for (const d of [0, 1]) {
      const s = savgol(points.map((p) => p[d]), w, 1);
      points.forEach((p, q) => { p[d] = s[q]; });
    }
  }
  for (let i = 1; i < points.length; i++) if (points[i][2] < points[i - 1][2]) points[i][2] = points[i - 1][2] + 1e-6;
  return points;
}
function nearestIn(list, p) { // index of the nearest of a small list of [x, y, z]
  let bi = 0, bd = Infinity;
  list.forEach((q, i) => { const d = (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2; if (d < bd) { bd = d; bi = i; } });
  return bi;
}
// find_leaf_junctions
export function junctions(xyz, centerline, clusters) {
  return clusters.map((c) => {
    let bd = Infinity, bid = -1;
    for (const id of c) {
      const p = [xyz[3 * id], xyz[3 * id + 1], xyz[3 * id + 2]];
      const q = centerline[nearestIn(centerline, p)];
      const d = (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2;
      if (d < bd) { bd = d; bid = id; }
    }
    const pt = [xyz[3 * bid], xyz[3 * bid + 1], xyz[3 * bid + 2]];
    return { point: pt, id: bid, stemIndex: nearestIn(centerline, pt) };
  });
}
class MinHeap {
  constructor() { this.k = []; this.v = []; }
  push(key, val) {
    const k = this.k, v = this.v;
    let i = k.length;
    k.push(key); v.push(val);
    while (i > 0) { const p = (i - 1) >> 1; if (k[p] <= key) break; k[i] = k[p]; v[i] = v[p]; i = p; }
    k[i] = key; v[i] = val;
  }
  pop() {
    const k = this.k, v = this.v, topK = k[0], topV = v[0], lk = k.pop(), lv = v.pop();
    if (k.length) {
      let i = 0;
      for (;;) {
        let c = 2 * i + 1;
        if (c >= k.length) break;
        if (c + 1 < k.length && k[c + 1] < k[c]) c++;
        if (k[c] >= lk) break;
        k[i] = k[c]; v[i] = v[c]; i = c;
      }
      k[i] = lk; v[i] = lv;
    }
    return [topK, topV];
  }
  get size() { return this.k.length; }
}
// extract_leaf_midrib_path with _leaf_knn_graph and _bridge_graph_gaps
export function leafMidrib(xyz, cluster, junctionId, P) {
  const n = cluster.length;
  if (n < 5) return null;
  const g = allKnn(xyz, cluster, Math.min(P.leaf_graph_k + 1, n), false);
  const pos = new Map();
  cluster.forEach((id, a) => pos.set(id, a));
  const adj = Array.from({ length: n }, () => new Map());
  for (let a = 0; a < n; a++) for (let s = 0; s < g.k; s++) {
    const b = g.ids[a * g.k + s];
    if (b < 0) continue;
    const d = g.dist[a * g.k + s];
    if (d > P.leaf_graph_max_edge) continue;
    const bi = pos.get(b);
    adj[a].set(bi, d); adj[bi].set(a, d);
  }
  // _bridge_graph_gaps: connect the parts (Kruskal over the shortest links between parts)
  const comp = new Int32Array(n).fill(-1);
  let nc = 0;
  for (let a = 0; a < n; a++) {
    if (comp[a] >= 0) continue;
    const st = [a]; comp[a] = nc;
    while (st.length) { const x = st.pop(); for (const y of adj[x].keys()) if (comp[y] < 0) { comp[y] = nc; st.push(y); } }
    nc++;
  }
  let bridges = 0;
  if (nc > 1) {
    const members = Array.from({ length: nc }, () => []);
    for (let a = 0; a < n; a++) members[comp[a]].push(a);
    const box = members.map((mm) => {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (const a of mm) for (let d = 0; d < 3; d++) { const v = xyz[cluster[a] * 3 + d]; lo[d] = Math.min(lo[d], v); hi[d] = Math.max(hi[d], v); }
      return [lo, hi];
    });
    const grids = members.map((mm) => new Grid(xyz, Int32Array.from(mm.map((a) => cluster[a])), 0.03));
    const links = [];
    for (let a = 0; a < nc; a++) for (let b = a + 1; b < nc; b++) {
      let gap2 = 0;
      for (let d = 0; d < 3; d++) { const gg = Math.max(0, box[a][0][d] - box[b][1][d], box[b][0][d] - box[a][1][d]); gap2 += gg * gg; }
      if (Math.sqrt(gap2) > P.leaf_graph_max_edge) continue;
      let bd = Infinity, bi = -1, bj = -1;
      for (const x of members[a]) {
        const j = cluster[x] * 3;
        let nd = Infinity, nid = -1;
        grids[b].forEachWithin(xyz[j], xyz[j + 1], xyz[j + 2], P.leaf_graph_max_edge, (q, d2) => { if (d2 < nd) { nd = d2; nid = q; } });
        if (nid >= 0 && Math.sqrt(nd) < bd && Math.sqrt(nd) < P.leaf_graph_max_edge) { bd = Math.sqrt(nd); bi = x; bj = pos.get(nid); }
      }
      if (bi >= 0) links.push([bd, a, b, bi, bj]);
    }
    links.sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2] || p[3] - q[3] || p[4] - q[4]);
    const root = range(nc);
    const find = (x) => { while (root[x] !== x) x = root[x]; return x; };
    for (const [len, a, b, i, j] of links) {
      const ra = find(a), rb = find(b);
      if (ra === rb) continue;
      root[ra] = rb;
      const d = adj[i].has(j) ? adj[i].get(j) + len : len;
      adj[i].set(j, d); adj[j].set(i, d);
      bridges++;
    }
  }
  // Dijkstra from the junction point
  const start = pos.get(junctionId);
  const dist = new Float64Array(n).fill(Infinity), pred = new Int32Array(n).fill(-1);
  dist[start] = 0;
  const heap = new MinHeap();
  heap.push(0, start);
  while (heap.size) {
    const [d, x] = heap.pop();
    if (d > dist[x]) continue;
    for (const [y, w] of adj[x]) {
      const nd = d + w;
      if (nd < dist[y]) { dist[y] = nd; pred[y] = x; heap.push(nd, y); }
    }
  }
  let tip = -1, td = -1;
  for (let a = 0; a < n; a++) if (Number.isFinite(dist[a]) && dist[a] > td) { td = dist[a]; tip = a; }
  if (tip < 0) return null;
  const rev = [tip];
  while (rev[rev.length - 1] !== start) { const p = pred[rev[rev.length - 1]]; if (p < 0) return null; rev.push(p); }
  return { path: rev.reverse().map((a) => [xyz[cluster[a] * 3], xyz[cluster[a] * 3 + 1], xyz[cluster[a] * 3 + 2]]), parts: nc, bridges, geodesic: td };
}
// smooth_path
export function smoothPath(path, window, polyorder) {
  if (path.length < window) return path.map((p) => p.slice());
  let w = window % 2 === 0 ? window + 1 : window;
  w = Math.min(w, path.length % 2 === 1 ? path.length : path.length - 1);
  if (w < polyorder + 2) return path.map((p) => p.slice());
  const cols = [0, 1, 2].map((d) => savgol(path.map((p) => p[d]), w, polyorder));
  return path.map((_, i) => [cols[0][i], cols[1][i], cols[2][i]]);
}
const plen = (p) => { let s = 0; for (let i = 1; i < p.length; i++) s += Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1], p[i][2] - p[i - 1][2]); return s; };
function stemTangent(stem, idx) {
  if (stem.length < 2) return [0, 0, 1];
  idx = Math.min(Math.max(idx, 0), stem.length - 1);
  const a = idx === 0 ? stem[0] : stem[idx - 1], b = idx === stem.length - 1 ? stem[stem.length - 1] : stem[idx + 1];
  const t = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], l = Math.hypot(...t);
  return l < 1e-9 ? [0, 0, 1] : t.map((v) => v / l);
}
function leafAngle(stem, idx, path, junction) { // _stem_leaf_angle_deg
  const sd = stemTangent(stem, idx);
  if (path.length < 2) return 0;
  const end = Math.min(4, path.length);
  let d = [path[end - 1][0] - path[0][0], path[end - 1][1] - path[0][1], path[end - 1][2] - path[0][2]];
  let l = Math.hypot(...d);
  if (l < 1e-9) { d = [path[path.length - 1][0] - junction[0], path[path.length - 1][1] - junction[1], path[path.length - 1][2] - junction[2]]; l = Math.hypot(...d); }
  if (l < 1e-9) return 0;
  const c = Math.max(-1, Math.min(1, (sd[0] * d[0] + sd[1] * d[1] + sd[2] * d[2]) / l));
  return Math.acos(c) * 180 / Math.PI;
}
// leaf_width_and_area. Returns { max, mean, area, slices: [{s, width, a, b}] } (a, b = slice edge points for the view)
export function leafWidthArea(xyz, cluster, midrib, P) {
  if (cluster.length < P.leaf_width_min_slice_points || midrib.length < 2) return { max: 0, mean: 0, area: 0, slices: [] };
  const step = P.leaf_width_slice;
  const seg = [0];
  for (let i = 1; i < midrib.length; i++) seg.push(seg[i - 1] + Math.hypot(midrib[i][0] - midrib[i - 1][0], midrib[i][1] - midrib[i - 1][1], midrib[i][2] - midrib[i - 1][2]));
  const L = seg[seg.length - 1];
  if (L < 1e-9) return { max: 0, mean: 0, area: 0, slices: [] };
  const nr = Math.max(2, Math.ceil(L / (step / 5)) + 1);
  const sNew = Array.from({ length: nr }, (_, i) => (L * i) / (nr - 1));
  const rib = sNew.map((s) => [0, 1, 2].map((d) => interp(s, seg, midrib.map((p) => p[d]))));
  const tan = rib.map((_, i) => {
    const a = i === 0 ? rib[0] : rib[i - 1], b = i === rib.length - 1 ? rib[rib.length - 1] : rib[i + 1];
    const f = i === 0 || i === rib.length - 1 ? 1 : 0.5;
    const t = [(b[0] - a[0]) * f, (b[1] - a[1]) * f, (b[2] - a[2]) * f], l = Math.max(Math.hypot(...t), 1e-12);
    return t.map((v) => v / l);
  });
  const ribXyz = new Float64Array(rib.length * 3);
  rib.forEach((p, i) => { ribXyz[3 * i] = p[0]; ribXyz[3 * i + 1] = p[1]; ribXyz[3 * i + 2] = p[2]; });
  const rg = new Grid(ribXyz, range(rib.length), 0.01);
  const ns = Math.max(1, Math.ceil(L / step));
  const buckets = Array.from({ length: ns }, () => []);
  for (const id of cluster) {
    const p = [xyz[3 * id], xyz[3 * id + 1], xyz[3 * id + 2]];
    const near = rg.nearest(p[0], p[1], p[2])[0];
    const rel = [p[0] - rib[near][0], p[1] - rib[near][1], p[2] - rib[near][2]], t = tan[near];
    const along = rel[0] * t[0] + rel[1] * t[1] + rel[2] * t[2];
    const side = [rel[0] - along * t[0], rel[1] - along * t[1], rel[2] - along * t[2]];
    const sid = Math.min(Math.floor(sNew[near] / step), ns - 1);
    buckets[sid].push({ side, base: rib[near] });
  }
  const widths = new Float64Array(ns), slices = [];
  const lo = P.leaf_width_percentile, hi = 100 - P.leaf_width_percentile;
  buckets.forEach((b, k) => {
    if (b.length < P.leaf_width_min_slice_points) return;
    let mx = 0, my = 0, mz = 0;
    for (const e of b) { mx += e.side[0]; my += e.side[1]; mz += e.side[2]; }
    mx /= b.length; my /= b.length; mz /= b.length;
    const m = new Float64Array(9);
    for (const e of b) { const x = e.side[0] - mx, y = e.side[1] - my, z = e.side[2] - mz; m[0] += x * x; m[1] += x * y; m[2] += x * z; m[4] += y * y; m[5] += y * z; m[8] += z * z; }
    m[3] = m[1]; m[6] = m[2]; m[7] = m[5];
    const v = eigSym3(m).vectors[0];
    const proj = b.map((e) => e.side[0] * v[0] + e.side[1] * v[1] + e.side[2] * v[2]);
    const p2 = percentile(proj, lo), p98 = percentile(proj, hi);
    widths[k] = p98 - p2;
    const mid = rib[Math.min(rib.length - 1, Math.round(((k + 0.5) * step) / (step / 5)))];
    slices.push({ k, width: widths[k], a: [mid[0] + v[0] * p2, mid[1] + v[1] * p2, mid[2] + v[2] * p2], b: [mid[0] + v[0] * p98, mid[1] + v[1] * p98, mid[2] + v[2] * p98] });
  });
  const lens = new Float64Array(ns).fill(step);
  lens[ns - 1] = L - step * (ns - 1);
  let area = 0, sw = 0, sl = 0, mxw = 0;
  for (let k = 0; k < ns; k++) { area += widths[k] * lens[k]; if (widths[k] > 0) { sw += widths[k] * lens[k]; sl += lens[k]; } mxw = Math.max(mxw, widths[k]); }
  return { max: mxw, mean: sl ? sw / sl : 0, area, slices };
}
// run_structure_from_xyz steps 4 and 6-10 (+ _match_structure_leaves_to_classification)
export function structure(D, seg, clusters, iouRes, P) {
  const { xyz } = D;
  const n = xyz.length / 3;
  const stemIds = [];
  for (let i = 0; i < n; i++) if (seg.stem[i]) stemIds.push(i);
  if (stemIds.length < 10) return { error: "Too few stem points for centerline extraction." };
  const contracted = laplacianContract(xyz, Int32Array.from(stemIds), P);
  const center = stemCenterline(contracted, P);
  const junc = junctions(xyz, center, clusters);
  const leaves = [];
  clusters.forEach((c, i) => {
    if (i >= junc.length) return;
    const mr = leafMidrib(xyz, c, junc[i].id, P);
    if (!mr || mr.path.length < 2) return;
    leaves.push({ cluster: i, junction: junc[i].point, stemIndex: junc[i].stemIndex, path: mr.path, parts: mr.parts, bridges: mr.bridges });
  });
  const smStem = smoothPath(center, P.smooth_window, P.smooth_polyorder);
  const zb = D.meta.python.structure.clean_z_min, zt = D.meta.python.structure.clean_z_max;
  const predToGt = new Map();
  for (const r of iouRes.rows) if (r.pred_id !== null && r.gt_id > 0) predToGt.set(r.pred_id, r.gt_id);
  for (const lf of leaves) {
    lf.smooth = smoothPath(lf.path, P.smooth_window, P.smooth_polyorder);
    lf.length = plen(lf.path);
    lf.height = lf.junction[2] - zb;
    lf.angle = leafAngle(smStem, lf.stemIndex, lf.smooth, lf.junction);
    const wa = leafWidthArea(xyz, clusters[lf.cluster], lf.smooth, P);
    Object.assign(lf, { width: wa.max, meanWidth: wa.mean, area: wa.area, slices: wa.slices });
    lf.id = predToGt.has(lf.cluster + 1) ? predToGt.get(lf.cluster + 1) : 100 + lf.cluster + 1;
    lf.tip = lf.path[lf.path.length - 1];
  }
  leaves.sort((a, b) => a.id - b.id);
  const stemLength = plen(smStem);
  return { contracted, centerline: center, stem: smStem, leaves, stemLength, plantHeight: zt - zb,
           totalLength: stemLength + leaves.reduce((s, l) => s + l.length, 0), totalArea: leaves.reduce((s, l) => s + l.area, 0) };
}

// ------------------------------------------------------------------ the whole pipeline, stage by stage
export const STAGES = ["axis", "score", "grow", "clusters", "labels", "iou", "structure"];
// Parameters of each stage (a change re-runs that stage and all after it).
export const STAGE_PARAMS = {
  axis: ["stem_axis_method", "stem_path_cell", "stem_path_slice", "stem_path_min_frac", "stem_path_move_cost", "stem_path_extend_frac"],
  score: ["stem_radial_max", "stem_radial_cap_factor", "stem_radial_floor_factor", "use_adaptive_stem_radius", "adaptive_stem_radius_sigma",
          "root_density_z_frac", "stem_score_weight_radial", "stem_score_weight_linearity", "stem_score_weight_curvature",
          "stem_score_weight_verticality", "stem_score_threshold"],
  grow: ["use_region_growing", "stem_seed_linearity_min", "stem_seed_curvature_max", "stem_seed_radial_frac", "region_grow_k",
         "region_grow_normal_sim_min", "region_grow_curvature_sim", "region_grow_linearity_sim", "region_grow_radial_sim",
         "leaf_planarity_min", "stem_curvature_max", "min_leaf_component_size", "leaf_component_graph_k", "graph_max_edge"],
  clusters: ["leaf_cluster_eps", "leaf_cluster_min_points", "leaf_max_clusters", "use_adaptive_dbscan", "dbscan_eps_nn_factor",
             "dbscan_eps_voxel_factor", "split_nearby_leaves", "leaf_split_min_cluster_size", "leaf_split_min_angle_deg", "leaf_split_max_k",
             "leaf_split_min_radius_factor", "leaf_split_min_base_sep", "leaf_stem_attach_factor", "merge_leaf_pieces", "leaf_merge_max_gap",
             "leaf_merge_max_angle_deg", "leaf_merge_max_offset", "leaf_merge_end_length", "leaf_merge_min_elongation", "leaf_orphan_min_dist",
             "leaf_orphan_max_frac", "leaf_small_piece_points", "leaf_small_piece_dist", "leaf_small_piece_gap", "leaf_stem_zone"],
  labels: [],
  iou: [],
  structure: ["laplacian_k", "laplacian_iterations", "laplacian_contract", "laplacian_volume", "stem_z_step", "stem_smooth_window",
              "leaf_graph_k", "leaf_graph_max_edge", "smooth_window", "smooth_polyorder", "leaf_width_slice", "leaf_width_min_slice_points",
              "leaf_width_percentile"],
};
export class Pipeline {
  constructor(D, params) { this.D = D; this.P = Object.assign({}, params); this.cache = {}; this.timing = {}; }
  set(name, value) {
    if (this.P[name] === value) return;
    this.P[name] = value;
    const stage = STAGES.find((s) => STAGE_PARAMS[s].includes(name));
    const from = stage ? STAGES.indexOf(stage) : 0;
    for (const s of STAGES.slice(from)) delete this.cache[s];
  }
  get(stage) {
    if (this.cache[stage]) return this.cache[stage];
    const t0 = performance.now();
    const D = this.D, P = this.P;
    let r;
    if (stage === "axis") {
      if (P.stem_axis_method === "path") r = pathStemAxis(D.xyz, D.normals, P);
      else {
        const [bx, by] = D.meta.python.vertical_base_xy;
        let z0 = Infinity, z1 = -Infinity;
        for (let i = 2; i < D.xyz.length; i += 3) { z0 = Math.min(z0, D.xyz[i]); z1 = Math.max(z1, D.xyz[i]); }
        r = { axis: [[bx, by, z0], [bx, by, z1]], path: [], extension: 0, profile: [], vertical: true };
      }
    } else if (stage === "score") r = stemScore(D, this.get("axis"), P);
    else if (stage === "grow") r = Object.assign({ R: this.get("score").R }, growAndClean(D, this.get("score"), P));
    else if (stage === "clusters") r = leafClusters(D, this.get("axis").axis, this.get("grow"), P);
    else if (stage === "labels") r = labelWork(D, this.get("grow"), this.get("clusters").final, P);
    else if (stage === "iou") r = iou(D, this.get("labels"));
    else if (stage === "structure") r = structure(D, this.get("grow"), this.get("clusters").final, this.get("iou"), P);
    this.timing[stage] = performance.now() - t0;
    this.cache[stage] = r;
    return r;
  }
}

// ------------------------------------------------------------------ data
// <shoot>.bin from site_export.py: uint32 header length, JSON header, then little-endian typed arrays (8-byte aligned).
export function parseBundle(buf) {
  const len = new DataView(buf).getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, len)));
  const base = 4 + len;
  const T = { f32: Float32Array, u8: Uint8Array, i8: Int8Array, i16: Int16Array, u16: Uint16Array, i32: Int32Array, u32: Uint32Array };
  const D = { meta };
  for (const a of meta.arrays) {
    const view = new T[a.type](buf, base + a.offset, a.length);
    // positions and features are used in float64, like NumPy
    D[a.name] = a.type === "f32" ? Float64Array.from(view) : view;
  }
  D.n = D.xyz.length / 3;
  return D;
}
// Python default (source text from code.json) -> JS value
export function parseDefault(src) {
  const s = String(src).trim();
  if (s === "True") return true;
  if (s === "False") return false;
  if (/^".*"$/.test(s) || /^'.*'$/.test(s)) return s.slice(1, -1);
  if (/^\(.*\)$/.test(s)) return s.slice(1, -1).split(",").map((v) => v.trim()).filter(Boolean).map(Number);
  const v = Number(s);
  return Number.isFinite(v) ? v : s;
}
export function defaultParams(code) {
  const P = {};
  for (const p of code.params) if (p.name !== "output_dir") P[p.name] = parseDefault(p.default);
  return P;
}
export function _testRandom(seed, n) { const r = new RandomState(seed); return Array.from({ length: n }, () => r.random()); }
