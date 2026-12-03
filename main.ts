// Nonogram solver: divide-and-concur with two replicas per cell (one owned by its row, one by its column).
// Each round projects every row and every column onto its nearest valid line (exact, small DP over the
// slack of the clue), then moves both replicas by a relaxed-reflect-reflect step with a slowly weakening
// pull back to the projection. A puzzle is solved when the row picture and the column picture agree.
// Integer arithmetic only, no clock, no randomness: the start values come from a fixed formula, a puzzle
// restarts from a shifted start after 3000 rounds, then 6000, 12000, ... (each try twice as long, with the
// pull weakening at half the speed), and one shared work counter bounds the whole set.
const fs = require('fs');
const IN = '/input', OUT = '/output';   // the grader's fixed mount points
const ONE = 4096;      // fixed-point 1.0
let work = 2.5e8;       // cells x rounds allowed for the whole set

let puzzles = fs.readdirSync(IN).map((id) => {
  // clues[0] = [width, height]; clues[1..height] = rows; then the columns
  const clues = (fs.readFileSync(`${IN}/${id}/puzzle.txt`) + '').split('\n').map((s) => s.split(' ').map(Number));
  const [[w, h]] = clues, n = w * h;
  const X = new Int32Array(2 * n);   // replicas: [0,n) row copy, [n,2n) column copy, both row-major
  const Y = new Int32Array(2 * n);   // projections of the replicas
  const dp = new Int32Array(1e4);    // dp[0..len] = prefix sums of one line; dp[199 + block*slack + shift] = best score, running max over shift
  let round = 0;       // rounds since the last restart
  let period = 3000;   // length of the current try

  // one round; returns 0 when rows and columns agree. With `force` it always writes the current row picture.
  return (force) => {
    const x = X, y = Y, p = dp, z = dp;
    let a, at, step, len, slack, g, o, i, s, j, best, t, leak, diff, r, c, l, b, v;
    if (round == period) round = 0, period *= 2;
    if (!round) for (a = n; a--;) x[a] = x[a + n] = (a + period) * 7919 % ONE;
    for (l = 0; l < w + h;) {
      at = l < h ? l * w : n + l - h; step = l < h ? 1 : w; len = l < h ? w : h;
      b = clues[++l];
      for (i = 0; i < len; i++) p[i + 1] = p[i] + x[at + i * step], y[at + i * step] = 0;
      slack = len + 2; for (v of b) slack -= v + 1;
      g = 199; o = 0;                      // z[199-slack .. 199) is never written, so it reads as zeros
      for (v of b) {                       // block of length v, leftmost start o, shifted right by s
        best = -1e9;
        for (s = 0; s < slack; s++) {
          t = z[g - slack + s] + p[o + v + s] - p[o + s];
          z[g + s] = best ^= (best ^ t) & best - t >> 31;   // best = max(best, t) without a branch
        }
        g += slack; o += v + 1;
      }
      for (s = slack - 1, j = b.length; j--;) {              // walk back, paint the chosen blocks
        g -= slack; o -= b[j] + 1;
        for (; s && z[g + s] == z[g + s - 1];) s--;
        for (i = o + s; i < o + s + b[j];) y[at + step * i++] = ONE;
      }
    }
    leak = 32 + 150 * round++ / period;
    for (diff = a = 0; a < n; a++) {
      r = y[a]; c = y[a + n]; s = x[a] + x[a + n] >> 1; diff |= r ^ c;
      x[a] += (13 * (c - s) >> 4) - ((x[a] - r) / leak | 0);
      x[a + n] += (13 * (r - s) >> 4) - ((x[a + n] - c) / leak | 0);
    }
    work -= n;
    if (!diff | force) {
      for (s = '', a = 0; a < n;) s += '.#'[Y[a] >> 12] + (++a % w ? '' : '\n');
      fs.mkdirSync(o = OUT + '/' + id);
      fs.writeFileSync(o + '/solution.txt', s);
    }
    return diff;
  };
});

// round-robin over the unsolved puzzles until all are solved or the work budget is spent
while (puzzles[0] && work > 0) puzzles = puzzles.filter((f) => f());
puzzles.map((f) => f(1));   // anything unsolved still gets a well-formed grid
