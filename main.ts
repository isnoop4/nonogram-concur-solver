// Nonogram solver: exact line propagation, belief propagation over the line automata to guess a grid,
// then repair: where the nearest valid rows and the nearest valid columns disagree, a window is freed and
// re-solved exactly; a difference-map iteration moves the guess when no window works.
// Deterministic: no clock, no randomness; effort is bounded by a work counter.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const WORK_MAX = +(process.env.WMAX ?? 8e8); // total budget in automaton cell-states over the whole set
// per level: [damping, difference-map beta, 1 = start from the beliefs without decimation, share of the remaining
// budget one puzzle may use (0 = no difference-map iterations, only the first repair)]
const LEVELS: number[][] = JSON.parse(process.env.LEVELS ?? '[[0.3,0.8,0,0],[0.3,0.8,0,1]]');
const NODES = +(process.env.NODES ?? 80), NEAR = +(process.env.NEAR ?? 20), GAP = +(process.env.GAP ?? 10);
const F = new Float64Array(72 * 160), B = new Float64Array(72 * 160), back = new Uint8Array(72 * 160);
let work = 0, log = '';

// one attempt at a puzzle with the settings of `level`; returns [grid text, solved]
function solve(text: string, level: number, cap: number): [string, boolean] {
  const L = text.trim().split('\n');
  const [W, H] = L[0].split(' ').map(Number), N = W * H, K = H + W;
  const [damp, beta, skip] = LEVELS[level];
  // line k: its cell indices and its automaton pattern p (state s consumed a cell of kind p[s]; p[0] is a virtual gap)
  const cellsOf: Int32Array[] = [], patOf: Uint8Array[] = [];
  for (let k = 0; k < K; k++) {
    cellsOf.push(Int32Array.from({ length: k < H ? W : H }, (_, j) => k < H ? k * W + j : j * W + k - H));
    const p = [0];
    for (const a of L[k + 1].split(' ')) { for (let i = 0; i < +a; i++) p.push(1); if (+a) p.push(0); }
    patOf.push(Uint8Array.from(p));
  }
  const all = () => Array.from({ length: K }, (_, k) => k);

  // Forward-backward over line k with cell weights inp (probability of filled).
  // soft (ch undefined): damped extrinsic marginals go to out. hard: cells of out (= the grid) that can take
  // only one value are set and pushed to ch. Returns false when no arrangement has weight.
  function fb(k: number, inp: Float64Array, out: Float64Array, ch?: number[]): boolean {
    const cells = cellsOf[k], p = patOf[k], n = cells.length, S = p.length, slack = n - S + 2;
    if (slack < 0) return false;
    // after c cells only states max(0, c - slack) .. min(c, S - 1) can lie on a complete path
    F.fill(0, 0, (n + 1) * S); F[0] = 1;
    for (let c = 0; c < n; c++) {
      const w1 = inp[cells[c]], w0 = 1 - w1, o = c * S, q = o + S;
      const lo = c > slack ? c - slack : 0, hi = c < S - 1 ? c : S - 1;
      let z = 0;
      for (let s = lo; s <= hi; s++) {
        const f = F[o + s]; if (!f) continue;
        if (!p[s]) F[q + s] += f * w0;
        if (s + 1 < S) F[q + s + 1] += f * (p[s + 1] ? w1 : w0);
      }
      const hi2 = hi + 1 < S ? hi + 1 : S - 1;
      for (let s = lo; s <= hi2; s++) z += F[q + s];
      if (!z) return false;
      for (let s = lo; s <= hi2; s++) F[q + s] /= z;
      work += hi2 - lo + 1;
    }
    const e = n * S;
    if (!(F[e + S - 1] + (S > 1 ? F[e + S - 2] : 0))) return false;
    B.fill(0, e, e + S); B[e + S - 1] = 1; if (S > 1) B[e + S - 2] = 1;
    for (let c = n - 1; c >= 0; c--) {
      const i = cells[c], w1 = inp[i], w0 = 1 - w1, o = c * S, q = o + S;
      const lo = c > slack ? c - slack : 0, hi = c < S - 1 ? c : S - 1;
      let e1 = 0, e0 = 0, z = 0;
      for (let s = lo; s <= hi; s++) {
        let b = 0; const f = F[o + s];
        if (!p[s]) { const t = B[q + s]; b += t * w0; e0 += f * t; }
        if (s + 1 < S) { const t = B[q + s + 1]; if (p[s + 1]) { b += t * w1; e1 += f * t; } else { b += t * w0; e0 += f * t; } }
        B[o + s] = b; z += b;
      }
      for (let s = lo; s <= hi; s++) B[o + s] /= z;
      if (lo > 0) B[o + lo - 1] = 0;
      if (ch) { if (w1 === 0.5 && (!e1 || !e0)) { out[i] = e1 ? 1 : 0; ch.push(i); } }
      else out[i] = damp * out[i] + (1 - damp) * Math.min(1 - 1e-12, Math.max(1e-12, e1 / (e1 + e0)));
      work += hi - lo + 1;
    }
    return true;
  }

  // exact line propagation to a fixed point from the lines in q. With `broken`, an impossible line is marked
  // and skipped from then on instead of stopping.
  let broken: Uint8Array | null = null;
  function prop(G: Float64Array, q: number[]): boolean {
    const inq = new Uint8Array(K); for (const k of q) inq[k] = 1;
    while (q.length) {
      const k = q.pop()!; inq[k] = 0;
      if (broken && broken[k]) continue;
      const ch: number[] = [];
      if (!fb(k, G, G, ch)) { if (!broken) return false; broken[k] = 1; continue; }
      for (const i of ch) { const j = k < H ? H + i % W : (i / W) | 0; if (!inq[j]) { inq[j] = 1; q.push(j); } }
    }
    return true;
  }

  // nearest valid arrangement of line k to the values in src (squared distance), written to dst
  function proj(k: number, src: Float64Array, dst: Float64Array) {
    const cells = cellsOf[k], p = patOf[k], n = cells.length, S = p.length, slack = n - S + 2;
    F.fill(1e18, 0, (n + 1) * S); F[0] = 0;
    for (let c = 0; c < n; c++) {
      const v = src[cells[c]], c1 = (1 - v) * (1 - v), c0 = v * v, o = c * S, q = o + S;
      const lo = c > slack ? c - slack : 0, hi = c < S - 1 ? c : S - 1;
      for (let s = lo; s <= hi; s++) {
        const f = F[o + s]; if (f > 1e17) continue;
        if (!p[s] && f + c0 < F[q + s]) { F[q + s] = f + c0; back[q + s] = 0; }
        if (s + 1 < S) { const t = f + (p[s + 1] ? c1 : c0); if (t < F[q + s + 1]) { F[q + s + 1] = t; back[q + s + 1] = 1; } }
      }
      work += hi - lo + 2;
    }
    let s = S - 1; if (S > 1 && F[n * S + S - 2] < F[n * S + S - 1]) s--;
    for (let c = n - 1; c >= 0; c--) if (back[(c + 1) * S + s]) dst[cells[c]] = p[s--]; else dst[cells[c]] = 0;
  }

  // depth-first search with propagation: branches in the line with fewest open cells, value of ref first
  let nodes = 0, ref: Float64Array;
  function dfs(G: Float64Array, q: number[]): Float64Array | null {
    if (!prop(G, q) || ++nodes > NODES) return null;
    let best = -1, bn = 1e9;
    for (let k = 0; k < K; k++) {
      let n = 0, f = -1;
      for (const i of cellsOf[k]) if (G[i] === 0.5) { n++; if (f < 0) f = i; }
      if (n && n < bn) { bn = n; best = f; }
    }
    work += N;
    if (best < 0) return G;
    for (const u of [ref[best], 1 - ref[best]]) {
      const G2 = G.slice(); G2[best] = u;
      const r = dfs(G2, [(best / W) | 0, H + best % W]);
      if (r || nodes > NODES) return r;
    }
    return null;
  }

  const G = new Float64Array(N).fill(0.5), M = [G.slice(), G.slice()], tmp = new Float64Array(N), P = new Float64Array(N);
  const lg = (x: number) => Math.log(x / (1 - x));
  const out = (g: Float64Array, ok: boolean): [string, boolean] => {
    let s = '';
    for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) s += g[y * W + x] === 1 ? '#' : '.'; s += '\n'; }
    return [s, ok];
  };
  if (!prop(G, all())) return out(G, false);

  // belief propagation with decimation: saturated cells are committed (else the most confident 1%), then propagated
  broken = new Uint8Array(K);
  const sweep = () => {
    for (let k = 0; k < K; k++) {
      const src = M[k < H ? 1 : 0], dst = M[k < H ? 0 : 1];
      for (const i of cellsOf[k]) tmp[i] = G[i] !== 0.5 ? G[i] : src[i];
      if (!fb(k, tmp, dst)) for (const i of cellsOf[k]) dst[i] = 0.5;
    }
  };
  for (let s = 0; s < 20; s++) sweep();
  while (work < cap) {
    const q: number[] = [], open: number[] = [];
    for (let i = 0; i < N; i++) if (G[i] === 0.5) {
      P[i] = lg(M[0][i]) + lg(M[1][i]);
      if (skip) G[i] = 1 / (1 + Math.exp(-P[i]));
      else if (Math.abs(P[i]) > 50) { G[i] = P[i] > 0 ? 1 : 0; q.push((i / W) | 0, H + i % W); } else open.push(i);
    }
    if (!q.length) {
      open.sort((x, y) => Math.abs(P[y]) - Math.abs(P[x]) || x - y);
      for (const i of open.slice(0, Math.max(1, (open.length * 0.01) | 0))) { G[i] = P[i] > 0 ? 1 : 0; q.push((i / W) | 0, H + i % W); }
    }
    prop(G, [...new Set(q)]);
    if (!G.includes(0.5)) break;
    sweep();
  }
  broken = null;

  // difference map between "every row valid / every column valid" (replicas xr, xc) and "replicas agree";
  // when the two projections differ in few cells, windows around those cells are freed and solved exactly
  const xr = G.slice(), xc = G.slice(), pr = new Float64Array(N), pc = new Float64Array(N);
  let next = 0;
  for (let it = 0; work < cap; it++) {
    for (let i = 0; i < N; i++) { const a = (xr[i] + xc[i]) / 2; P[i] = a; M[0][i] = 2 * a - xr[i]; M[1][i] = 2 * a - xc[i]; }
    for (let k = 0; k < H; k++) proj(k, M[0], pr);
    for (let k = H; k < K; k++) proj(k, M[1], pc);
    const D: number[] = [];
    for (let i = 0; i < N; i++) { if (pr[i] !== pc[i]) D.push(i); xr[i] += beta * (pr[i] - P[i]); xc[i] += beta * (pc[i] - P[i]); }
    if (!D.length) { log += ' dm@' + it; return out(pr, true); }
    if (D.length <= NEAR && it >= next) {
      next = it + GAP;
      for (const d of [5, 7, 9, 11, 14]) {
        const G2 = pr.slice();
        for (const i of D) {
          const y0 = (i / W) | 0, x0 = i % W;
          for (let y = Math.max(0, y0 - d); y <= Math.min(H - 1, y0 + d); y++) G2.fill(0.5, y * W + Math.max(0, x0 - d), y * W + Math.min(W - 1, x0 + d) + 1);
        }
        nodes = 0; ref = pr;
        const r = dfs(G2, all());
        if (r) { log += ' win@' + it + ':' + d; return out(r, true); }
        if (nodes > NODES) break;
      }
    }
    if (!LEVELS[level][3]) break;
  }
  return out(pr, false);
}

// Cheapest settings on every puzzle first, then the costlier ones on what is still unsolved, so one hard
// puzzle cannot starve the rest of the budget. Every puzzle always gets a well-formed file.
let todo = readdirSync(IN).sort();
for (let level = 0; level < LEVELS.length && todo.length && work < WORK_MAX; level++) {
  const left: string[] = [];
  let done = 0;
  for (const id of todo) {
    const w0 = work; log = '';
    const cap = level ? work + (WORK_MAX - work) * LEVELS[level][3] / (todo.length - left.length - done) : WORK_MAX;
    const [grid, ok] = solve(readFileSync(`${IN}/${id}/puzzle.txt`, 'utf8'), level, cap);
    done += +ok;
    if (process.env.LOG) console.error(id, 'L' + level, ok ? 'ok' : 'x', ((work - w0) / 1e6).toFixed(0) + 'M', log);
    if (!level || ok) { mkdirSync(`${OUT}/${id}`, { recursive: true }); writeFileSync(`${OUT}/${id}/solution.txt`, grid); }
    if (!ok) left.push(id);
  }
  todo = left;
}
if (process.env.LOG) console.error('work', (work / 1e6).toFixed(0) + 'M', 'unsolved', todo.length);
