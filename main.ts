// Nonogram solver: exact line propagation + belief propagation over line automata + guided search.
// Deterministic: no clock, no randomness; effort is bounded by a work counter.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const WORK_MAX = 1e9; // total budget in automaton cell-states over the whole set
const F = new Float64Array(72 * 160), B = new Float64Array(72 * 160);
let work = 0;

// one attempt at a puzzle with strategy `level`; returns [grid text, solved]
function solve(text: string, level: number): [string, boolean] {
  const L = text.trim().split('\n');
  const [W, H] = L[0].split(' ').map(Number), N = W * H, K = H + W;
  // line k: its cell indices and its automaton pattern p (state s consumed a cell of kind p[s]; p[0] is a virtual gap)
  const cellsOf: Int32Array[] = [], patOf: Uint8Array[] = [];
  for (let k = 0; k < K; k++) {
    cellsOf.push(Int32Array.from({ length: k < H ? W : H }, (_, j) => k < H ? k * W + j : j * W + k - H));
    const p = [0];
    for (const a of L[k + 1].split(' ')) { for (let i = 0; i < +a; i++) p.push(1); if (+a) p.push(0); }
    patOf.push(Uint8Array.from(p));
  }
  const rowOf = (i: number) => (i / W) | 0, colOf = (i: number) => H + i % W;
  let damp = 0.3, failLine = -1;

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
      else out[i] = damp * out[i] + (1 - damp) * e1 / (e1 + e0);
      work += hi - lo + 1;
    }
    return true;
  }

  // exact line propagation to a fixed point, starting from the lines in q
  function prop(G: Float64Array, q: number[]): boolean {
    const inq = new Uint8Array(K); for (const k of q) inq[k] = 1;
    while (q.length) {
      const k = q.pop()!; inq[k] = 0;
      const ch: number[] = [];
      if (!fb(k, G, G, ch)) { failLine = k; return false; }
      for (const i of ch) { const j = k < H ? colOf(i) : rowOf(i); if (!inq[j]) { inq[j] = 1; q.push(j); } }
    }
    return true;
  }
  const allLines = () => Array.from({ length: K }, (_, k) => k);
  const linesOf = (cells: number[]) => [...new Set(cells.flatMap((i) => [rowOf(i), colOf(i)]))];

  // belief propagation: M[0] row->cell, M[1] column->cell messages; rho < 1 tempers incoming messages
  const M = [new Float64Array(N), new Float64Array(N)], tmp = new Float64Array(N), P = new Float64Array(N);
  let rho = 1;
  function bp(G: Float64Array, sweeps: number) {
    for (; sweeps--;) for (let k = 0; k < K; k++) {
      const src = M[k < H ? 1 : 0];
      for (const i of cellsOf[k]) {
        if (G[i] !== 0.5) tmp[i] = G[i];
        else if (rho === 1) tmp[i] = src[i];
        else { const u = Math.pow(src[i], rho), v = Math.pow(1 - src[i], rho); tmp[i] = u / (u + v); }
      }
      fb(k, tmp, M[k < H ? 0 : 1]);
    }
  }
  // beliefs P of the unknown cells; commits those beyond conf (and allowed); returns [committed cells, cells still open]
  function commit(G: Float64Array, conf: number, allowed: (i: number) => boolean, dec?: Int8Array): [number[], number[]] {
    const done: number[] = [], open: number[] = [];
    for (let i = 0; i < N; i++) if (G[i] === 0.5) {
      const a = M[0][i] * M[1][i], b = (1 - M[0][i]) * (1 - M[1][i]);
      P[i] = a + b ? a / (a + b) : 0.5;
      if (Math.abs(P[i] - 0.5) > conf && allowed(i)) { G[i] = P[i] > 0.5 ? 1 : 0; if (dec) dec[i] = G[i]; done.push(i); } else open.push(i);
    } else P[i] = G[i];
    return [done, open];
  }

  // depth-first search with propagation only; branches on the open cell with most decided neighbours, belief value first
  let nodes = 0, nodeMax = 0;
  function dfs(G: Float64Array, q: number[]): Float64Array | null {
    nodes++;
    if (!prop(G, q) || nodes > nodeMax || over()) return null;
    let best = -1, bs = -1;
    for (let i = 0; i < N; i++) if (G[i] === 0.5) {
      const x = i % W; let sc = Math.abs(P[i] - 0.5);
      if (x && G[i - 1] !== 0.5) sc++; if (x < W - 1 && G[i + 1] !== 0.5) sc++; if (i >= W && G[i - W] !== 0.5) sc++; if (i < N - W && G[i + W] !== 0.5) sc++;
      if (sc > bs) { bs = sc; best = i; }
    }
    if (best < 0) return G;
    const v = P[best] >= 0.5 ? 1 : 0;
    for (const u of [v, 1 - v]) {
      const G2 = G.slice(); G2[best] = u;
      const r = dfs(G2, [rowOf(best), colOf(best)]);
      if (r) return r;
      if (nodes > nodeMax) return null;
    }
    return null;
  }

  const G0 = new Float64Array(N).fill(0.5);
  let last = G0; // best effort grid if nothing works
  const over = () => work > WORK_MAX;

  // Strategy 1: BP, commit every saturated cell, propagate, repeat; finish with the search.
  function progressive(rho0: number, sweeps: number, conf: number): Float64Array | null {
    const G = G0.slice(); M[0].fill(0.5); M[1].fill(0.5); rho = rho0;
    bp(G, sweeps);
    for (;;) {
      const [done, open] = commit(G, conf, () => true);
      if (!prop(G, linesOf(done)) || over()) return null;
      last = G;
      if (!done.length) {
        if (rho > 0.999 || !open.length) { nodeMax = nodes + 2000; return dfs(G, []); }
        rho = Math.min(1, rho + 0.1);
      }
      bp(G, 10);
    }
  }

  // Strategy 2: the same loop, but when a line turns out impossible the lines around it are excluded from
  // BP commits (width doubling per repeat), the grid is rebuilt from the remaining commits, and the excluded
  // band is filled in last, once everything around it is fixed.
  function repair(rho0: number, sweeps: number, conf: number, maxTries: number): Float64Array | null {
    let G = G0.slice(), phase = 0, tries = 0; M[0].fill(0.5); M[1].fill(0.5); rho = rho0;
    const ex = new Uint8Array(K), wd = new Uint8Array(K), dec = new Int8Array(N).fill(-1);
    const inX = (i: number) => ex[rowOf(i)] || ex[colOf(i)];
    const exclude = () => {
      const f = failLine, lo = f < H ? 0 : H, hi = f < H ? H : K, w = wd[f] = wd[f] ? Math.min(64, wd[f] * 2) : 1;
      for (let d = -w; d <= w; d++) if (f + d >= lo && f + d < hi) ex[f + d] = 1;
    };
    const rebuild = () => {
      G = G0.slice(); const q: number[] = [];
      for (let i = 0; i < N; i++) if (dec[i] >= 0) { if (inX(i)) dec[i] = -1; else { G[i] = dec[i]; q.push(i); } }
      return prop(G, linesOf(q));
    };
    bp(G, sweeps);
    for (;;) {
      const [done, open] = commit(G, conf, (i) => phase > 0 || !inX(i), dec);
      failLine = -1;
      let bad = !prop(G, linesOf(done));
      if (!bad && !done.length) {
        if (!open.length) return G;
        if (rho <= 0.999) rho = Math.min(1, rho + 0.1);
        else if (!phase) { phase = 1; rho = rho0; for (const i of open) M[0][i] = M[1][i] = 0.5; }
        else { // nothing saturated any more: commit the most confident 5% of the open cells
          open.sort((x, y) => Math.abs(P[y] - 0.5) - Math.abs(P[x] - 0.5) || x - y);
          const top = open.slice(0, Math.max(1, (open.length * 0.05) | 0));
          for (const i of top) dec[i] = G[i] = P[i] > 0.5 ? 1 : 0;
          failLine = -1; bad = !prop(G, linesOf(top));
        }
      }
      if (over()) return null;
      if (bad) {
        if (++tries > maxTries || failLine < 0) return null;
        exclude();
        if (!rebuild()) { exclude(); if (!rebuild()) { G = G0.slice(); dec.fill(-1); } }
        for (let i = 0; i < N; i++) if (G[i] === 0.5) M[0][i] = M[1][i] = 0.5;
        phase = 0; rho = rho0;
      } else last = G;
      bp(G, 10);
    }
  }

  let r: Float64Array | null = null;
  if (prop(G0, allLines())) {
    if (level === 0) r = progressive(1, 20, 0.4999);
    else if (level === 1) r = repair(0.8, 40, 0.499, 6);
    else { damp = 0.5; r = repair(0.9, 40, 0.49, 6); }
  }
  const ok = !!r;
  r ??= last;
  let s = '';
  for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) s += r[y * W + x] === 1 ? '#' : '.'; s += '\n'; }
  return [s, ok];
}

// Cheapest strategy on every puzzle first, then the costlier ones on what is still unsolved, so one hard
// puzzle cannot starve the rest of the budget. Every puzzle always gets a well-formed file.
let todo = readdirSync(IN).sort();
for (let level = 0; level < 3 && work < WORK_MAX; level++) {
  const left: string[] = [];
  for (const id of todo) {
    const [grid, ok] = solve(readFileSync(`${IN}/${id}/puzzle.txt`, 'utf8'), level);
    if (!level || ok) { mkdirSync(`${OUT}/${id}`, { recursive: true }); writeFileSync(`${OUT}/${id}/solution.txt`, grid); }
    if (!ok) left.push(id);
  }
  todo = left;
}
