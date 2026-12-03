// Nonogram solver: divide-and-concur with two replicas per cell (one owned by its row, one by its column).
// Each round projects every row and every column onto its nearest valid line (exact, small DP over the
// slack of the clue), then moves both replicas by a relaxed-reflect-reflect step with a slowly weakening
// pull back to the projection. A puzzle is solved when the row picture and the column picture agree.
// Integer arithmetic only, no clock, no randomness: the start values come from a fixed formula, a puzzle
// restarts from a shifted start after 3000 rounds, then 6000, 12000, ... (each try twice as long, with the
// pull weakening at half the speed), and one shared work counter bounds the whole set.
const fs = require('fs');
const ONE = 4096;      // fixed-point 1.0
let work = 2.5e8;       // cells x rounds allowed for the whole set

// the grader's fixed mount points: /input/<id>/puzzle.txt in, /output/<id>/solution.txt out (ids are i001..i010)
let puzzles = fs.globSync('/input/*/*').map((file) => {
  // clues[0] = [width, height]; clues[1..height] = rows; then the columns
  const clues = (fs.readFileSync(file) + '').split('\n').map((s) => s.split(' ').map(Number));
  const [[w, h]] = clues, n = w * h;
  const X = new Int32Array(n + n);   // replicas: [0,n) row copy, [n,2n) column copy, both row-major
  const Y = X.slice();               // projections of the replicas
  const dp = X.slice();              // dp[0..len] = prefix sums of one line; dp[199 + block*slack + shift] = best score, running max over shift
  let round = 0;       // rounds since the last restart
  let period = 1500;   // half the length of the first try; doubled before every try

  // one round; returns 0 when the puzzle is finished: rows and columns agree, or the work budget is spent
  // (then the current row picture is written, so an unsolved puzzle still gets a well-formed grid)
  return () => {
    const x = X, y = Y, p = dp, z = dp;
    let a, at, step, len, slack, g, o, i, s, j, best, t, leak, diff, r, c, l, b, v;
    if (!(round % period)) for (period *= 2, round = 0, a = n; a--;) x[a] = x[a + n] = (a + period) * 7919 % ONE;
    for (y.fill(l = 0); l < w + h;) {
      [at, step, len] = l < h ? [l * w, 1, w] : [n + l - h, w, h];
      b = clues[++l];
      for (i = 0; i < len;) p[i + 1] = p[i] + x[at + i++ * step];
      slack = len + 2; for (v of b) slack -= v + 1;
      g = 199; o = 0;                      // z[199-slack .. 199) is never written, so it reads as zeros
      for (v of b) {                       // block of length v, leftmost start o, shifted right by s
        best = -1e9;
        for (s = 0; s < slack; s++) {
          t = z[g + s - slack] + p[o + s + v] - p[o + s];
          z[g + s] = best ^= (best ^ t) & best - t >> 31;   // best = max(best, t) without a branch
        }
        o += v + 1; g += slack;
      }
      s = slack - 1;
      for (v of b.toReversed()) {                            // walk back, paint the chosen blocks
        o -= v + 1; g -= slack;
        for (; s && z[g + s] == z[g + s - 1]; s--);
        for (i = o + s; i < o + s + v;) y[at + i++ * step] = ONE;
      }
    }
    leak = 32 + 150 * round++ / period;
    for (diff = a = 0; a < n; a++) {
      r = y[a]; c = y[a + n]; s = x[a] + x[a + n] >> 1; diff |= c ^ r;
      x[a] += (13 * (c - s) >> 4) - ((x[a] - r) / leak | 0);
      x[a + n] += (13 * (r - s) >> 4) - ((x[a + n] - c) / leak | 0);
    }
    work -= n;
    if (!(diff *= 0 < work)) {
      for (s = '', a = 0; a < n;) s += '.#'[y[a] >> 12] + (++a % w ? '' : '\n');
      fs.mkdirSync(o = '/output' + file.slice(6, 11));
      fs.writeFileSync(o + '/solution.txt', s);
    }
    return diff;
  };
});

// round-robin over the unfinished puzzles
for (; puzzles[0];) puzzles = puzzles.filter((f) => f());
