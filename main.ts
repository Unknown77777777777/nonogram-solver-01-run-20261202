// Nonogram solver: belief propagation + decimation, exact DP line solving,
// propagation, DFS endgame and large-neighbourhood repair.
// Deterministic work-unit budget (no clock or Math.random; env only for I/O paths).
const builtin = m => { try { return require(m); } catch (e) { return process.getBuiltinModule(m); } };
const fs = builtin('node:fs');
const path = builtin('node:path');

const TOTAL_BUDGET = 11000000; // work units for all puzzles; worst case ~13 s locally
const BUDGET_ERR = { budget: true };
const SOFT_ERR = { soft: true };
const PROBE_ERR = { probe: true };

// ---- per-puzzle globals ----
let W = 0, H = 0, N = 0, NL = 0;
let lineClue = [];   // clue array per line (rows 0..H-1, cols H..H+W-1)
let lineCells = [];  // Int32Array of cell indices per line
let lineLen = [], bandLo = [], bandHi = []; // feasible block-count band per position
let prior = 0;       // log-odds of filled from clue density
let budgetLimit = 0, budgetUsed = 0, totalUsed = 0, softLimit = Infinity;
let probeLimit = -1, probeUsed = 0;
let bestGrid = null, bestProbR = null, bestProbC = null, bestUnknown = 1e9;
let bestFull = null, bestFullOk = -1; // best complete candidate by lines satisfied
let strat = null;
let msgR = null, msgC = null, belief = null; // BP messages / beliefs
let bpBeta = 1;

// scratch buffers (line solvers are not reentrant)
const cells = new Int8Array(128);
const prefE = new Int32Array(129), prefF = new Int32Array(129);
const fwd = new Float64Array(129 * 72), bwd = new Float64Array(129 * 72);
const diffF = new Float64Array(130), diffE = new Float64Array(130);
const wf = new Float64Array(128), we = new Float64Array(128), aval = new Float64Array(128);
const pw = new Float64Array(129 * 72); // placement weights for BP
const queue = new Int32Array(4096);
let inQueue = new Uint8Array(0);

function charge(cost) {
  budgetUsed += cost; totalUsed += cost;
  if (budgetUsed > budgetLimit) throw BUDGET_ERR;
  if (budgetUsed > softLimit) throw SOFT_ERR;
  if (probeLimit >= 0) { probeUsed += cost; if (probeUsed > probeLimit) throw PROBE_ERR; }
}
function lineCost(li) { return 1 + ((lineLen[li] * (lineClue[li].length + 2)) >> 6); }

function makeState() {
  const lineUnknown = new Int32Array(NL);
  for (let i = 0; i < H; i++) lineUnknown[i] = W;
  for (let i = 0; i < W; i++) lineUnknown[H + i] = H;
  return {
    grid: new Int8Array(N), unknown: N, lineUnknown,
    lineCount: new Float64Array(NL),
    probR: new Uint8Array(N).fill(128), probC: new Uint8Array(N).fill(128),
  };
}
function cloneState(s) {
  return {
    grid: s.grid.slice(), unknown: s.unknown,
    lineUnknown: s.lineUnknown.slice(), lineCount: s.lineCount.slice(),
    probR: s.probR.slice(), probC: s.probC.slice(),
  };
}
function setCell(s, idx, v) {
  const cur = s.grid[idx];
  if (cur === v) return true;
  if (cur !== 0) return false;
  s.grid[idx] = v; s.unknown--;
  s.lineUnknown[(idx / W) | 0]--; s.lineUnknown[H + (idx % W)]--;
  return true;
}

// Exact DP over one line: fills cells/fwd/bwd scratch, returns #placements (0 = contradiction)
function lineDP(li, grid) {
  const idxs = lineCells[li], L = lineLen[li], b = lineClue[li], k = b.length;
  for (let p = 0; p < L; p++) cells[p] = grid[idxs[p]];
  prefE[0] = 0;
  for (let p = 0; p < L; p++) prefE[p + 1] = prefE[p] + (cells[p] === 2 ? 1 : 0);
  const S = k + 1, size = (L + 1) * S;
  fwd.fill(0, 0, size); bwd.fill(0, 0, size);
  const lo = bandLo[li], hi = bandHi[li];
  fwd[0] = 1;
  for (let i = 0; i < L; i++) {
    const ci = cells[i];
    for (let j = lo[i]; j <= hi[i]; j++) {
      const val = fwd[i * S + j];
      if (val === 0) continue;
      if (ci !== 1) fwd[(i + 1) * S + j] += val;
      if (j < k) {
        const e = i + b[j];
        if (e <= L && prefE[e] === prefE[i] && (e === L || cells[e] !== 1)) {
          fwd[(e < L ? e + 1 : L) * S + j + 1] += val;
        }
      }
    }
  }
  const total = fwd[L * S + k];
  if (total === 0) return 0;
  bwd[L * S + k] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const ci = cells[i];
    for (let j = lo[i]; j <= hi[i]; j++) {
      let sum = 0;
      if (ci !== 1) sum += bwd[(i + 1) * S + j];
      if (j < k) {
        const e = i + b[j];
        if (e <= L && prefE[e] === prefE[i] && (e === L || cells[e] !== 1)) {
          sum += bwd[(e < L ? e + 1 : L) * S + j + 1];
        }
      }
      bwd[i * S + j] = sum;
    }
  }
  return total;
}

// Process one line exactly: apply forced cells, update caches, enqueue cross lines.
function processLine(li, s, qState) {
  charge(lineCost(li));
  const L = lineLen[li], b = lineClue[li], k = b.length;
  const idxs = lineCells[li];
  if (k === 0) {
    s.lineCount[li] = 1;
    for (let p = 0; p < L; p++) {
      const idx = idxs[p], cur = s.grid[idx];
      if (cur === 1) return false;
      if (li < H) s.probR[idx] = 0; else s.probC[idx] = 0;
      if (cur === 0) { setCell(s, idx, 2); enqueueCross(li, idx, qState); }
    }
    return true;
  }
  const total = lineDP(li, s.grid);
  if (total === 0) return false;
  s.lineCount[li] = total;
  const S = k + 1, lo = bandLo[li], hi = bandHi[li];
  diffF.fill(0, 0, L + 1); diffE.fill(0, 0, L + 1);
  for (let i = 0; i < L; i++) {
    const ci = cells[i];
    for (let j = lo[i]; j <= hi[i]; j++) {
      const fv = fwd[i * S + j];
      if (fv === 0 || bwd[i * S + j] === 0) continue;
      if (ci !== 1) {
        const bv = bwd[(i + 1) * S + j];
        if (bv > 0) { const v = fv * bv; diffE[i] += v; diffE[i + 1] -= v; }
      }
      if (j < k) {
        const e = i + b[j];
        if (e <= L && prefE[e] === prefE[i] && (e === L || cells[e] !== 1)) {
          const bv = bwd[(e < L ? e + 1 : L) * S + j + 1];
          if (bv > 0) {
            const v = fv * bv;
            diffF[i] += v; diffF[e] -= v;
            if (e < L) { diffE[e] += v; diffE[e + 1] -= v; }
          }
        }
      }
    }
  }
  let accF = 0, accE = 0;
  const prob = li < H ? s.probR : s.probC;
  for (let p = 0; p < L; p++) {
    accF += diffF[p]; accE += diffE[p];
    const idx = idxs[p];
    prob[idx] = Math.round(255 * accF / total);
    if (s.grid[idx] === 0) {
      if (accF === 0) { setCell(s, idx, 2); enqueueCross(li, idx, qState); }
      else if (accE === 0) { setCell(s, idx, 1); enqueueCross(li, idx, qState); }
    }
  }
  return true;
}
function enqueueCross(li, idx, qState) {
  const cross = li < H ? H + (idx % W) : (idx / W) | 0;
  if (!inQueue[cross]) { inQueue[cross] = 1; qState.q[qState.tail++] = cross; }
}
function propagate(s, initLines) {
  inQueue.fill(0);
  const qState = { q: queue, tail: 0 };
  for (const li of initLines) {
    if (!inQueue[li]) { inQueue[li] = 1; qState.q[qState.tail++] = li; }
  }
  let head = 0;
  while (head < qState.tail) {
    const li = qState.q[head++];
    inQueue[li] = 0;
    if (!processLine(li, s, qState)) return false;
    if (qState.tail > queue.length - NL - 2) {
      queue.copyWithin(0, head, qState.tail);
      qState.tail -= head; head = 0;
    }
  }
  return true;
}
function allLines() { const a = []; for (let li = 0; li < NL; li++) a.push(li); return a; }

function lineOk(grid, li) {
  const idxs = lineCells[li], L = lineLen[li], b = lineClue[li];
  let j = 0, run = 0;
  for (let p = 0; p <= L; p++) {
    if (p < L && grid[idxs[p]] === 1) run++;
    else if (run > 0) { if (j >= b.length || b[j++] !== run) return false; run = 0; }
  }
  return j === b.length;
}
function verify(grid) {
  for (let li = 0; li < NL; li++) if (!lineOk(grid, li)) return false;
  return true;
}
function noteCandidate(grid) {
  let ok = 0;
  for (let li = 0; li < NL; li++) if (lineOk(grid, li)) ok++;
  if (ok > bestFullOk) { bestFullOk = ok; bestFull = grid.slice(); }
  return ok;
}

// ---------- belief propagation ----------
function clamp(v, m) { return v > m ? m : v < -m ? -m : v; }
// One BP factor update. fixed = exact grid (0 unknown). Returns max change, -1 contradiction.
function bpUpdateLine(li, fixed, damp) {
  charge(lineCost(li));
  const idxs = lineCells[li], L = lineLen[li], b = lineClue[li], k = b.length, S = k + 1;
  const isRow = li < H, other = isRow ? msgC : msgR, msg = isRow ? msgR : msgC;
  for (let p = 0; p < L; p++) {
    const idx = idxs[p];
    cells[p] = fixed[idx];
    const a = clamp(prior + other[idx], 9);
    aval[p] = a;
    if (a >= 0) { wf[p] = 1; we[p] = Math.exp(-a); }
    else { wf[p] = Math.exp(a); we[p] = 1; }
  }
  prefE[0] = 0;
  for (let p = 0; p < L; p++) prefE[p + 1] = prefE[p] + (cells[p] === 2 ? 1 : 0);
  const size = (L + 1) * S, lo = bandLo[li], hi = bandHi[li];
  fwd.fill(0, 0, size); bwd.fill(0, 0, size);
  fwd[0] = 1;
  for (let i = 0; i < L; i++) {
    const ci = cells[i];
    for (let j = lo[i]; j <= hi[i]; j++) {
      const val = fwd[i * S + j];
      let w = 0;
      if (j < k) {
        const e = i + b[j];
        if (e <= L && prefE[e] === prefE[i] && (e === L || cells[e] !== 1)) {
          w = e < L ? we[e] : 1;
          for (let p = i; p < e; p++) w *= wf[p];
        }
      }
      pw[i * S + j] = w;
      if (val === 0) continue;
      if (ci !== 1) fwd[(i + 1) * S + j] += val * we[i];
      if (w > 0) { const e = i + b[j]; fwd[(e < L ? e + 1 : L) * S + j + 1] += val * w; }
    }
  }
  if (fwd[L * S + k] === 0) return -1;
  bwd[L * S + k] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const ci = cells[i];
    for (let j = lo[i]; j <= hi[i]; j++) {
      let sum = 0;
      if (ci !== 1) sum += we[i] * bwd[(i + 1) * S + j];
      const w = pw[i * S + j];
      if (w > 0) { const e = i + b[j]; sum += w * bwd[(e < L ? e + 1 : L) * S + j + 1]; }
      bwd[i * S + j] = sum;
    }
  }
  diffF.fill(0, 0, L + 1); diffE.fill(0, 0, L + 1);
  for (let i = 0; i < L; i++) {
    const ci = cells[i];
    for (let j = lo[i]; j <= hi[i]; j++) {
      const fv = fwd[i * S + j];
      if (fv === 0 || bwd[i * S + j] === 0) continue;
      if (ci !== 1) {
        const v = fv * we[i] * bwd[(i + 1) * S + j];
        if (v > 0) { diffE[i] += v; diffE[i + 1] -= v; }
      }
      const w = pw[i * S + j];
      if (w > 0) {
        const e = i + b[j];
        const v = fv * w * bwd[(e < L ? e + 1 : L) * S + j + 1];
        if (v > 0) {
          diffF[i] += v; diffF[e] -= v;
          if (e < L) { diffE[e] += v; diffE[e + 1] -= v; }
        }
      }
    }
  }
  let accF = 0, accE = 0, maxChange = 0;
  for (let p = 0; p < L; p++) {
    accF += diffF[p]; accE += diffE[p];
    const idx = idxs[p];
    if (fixed[idx] !== 0) continue;
    let prob = accF / (accF + accE);
    prob = prob > 1 - 1e-10 ? 1 - 1e-10 : prob < 1e-10 ? 1e-10 : prob;
    const computed = clamp(bpBeta * (Math.log(prob / (1 - prob)) - aval[p]), 7);
    const nv = (1 - damp) * computed + damp * msg[idx];
    const ch = Math.abs(nv - msg[idx]);
    if (ch > maxChange) maxChange = ch;
    msg[idx] = nv;
  }
  return maxChange;
}
function bpRun(fixed, iters, damp, eps) {
  for (let it = 0; it < iters; it++) {
    let mc = 0;
    // alternate sweep direction to reduce ordering bias
    if (it % 2 === 0) {
      for (let li = 0; li < NL; li++) { const r = bpUpdateLine(li, fixed, damp); if (r < 0) return false; if (r > mc) mc = r; }
    } else {
      for (let li = NL - 1; li >= 0; li--) { const r = bpUpdateLine(li, fixed, damp); if (r < 0) return false; if (r > mc) mc = r; }
    }
    if (mc < eps) break;
  }
  return true;
}
function computeBeliefs() {
  for (let i = 0; i < N; i++) belief[i] = prior + msgR[i] + msgC[i];
}
function roundedGrid(fixed) {
  computeBeliefs();
  const g = new Int8Array(N);
  for (let i = 0; i < N; i++) g[i] = fixed && fixed[i] !== 0 ? fixed[i] : (belief[i] >= 0 ? 1 : 2);
  return g;
}
function jitter(idx, seed) {
  let x = Math.imul(idx + 1, 2654435761) ^ Math.imul(seed, 40503);
  x = Math.imul(x ^ (x >>> 13), 0x5bd1e995);
  return ((x ^ (x >>> 15)) >>> 0) / 4294967296;
}

// ---------- exact DFS ----------
function cellProb(s, idx) {
  const pr = s.probR[idx] / 255, pc = s.probC[idx] / 255;
  const a = pr * pc, c = (1 - pr) * (1 - pc);
  return a + c === 0 ? 0.5 : a / (a + c);
}
function topCells(s, m) {
  const cand = [];
  for (let idx = 0; idx < N; idx++) {
    if (s.grid[idx] !== 0) continue;
    let score;
    if (strat.cellMode === 'ambig') score = -Math.abs(belief[idx]) + strat.jitterAmt * jitter(idx, strat.seed);
    else if (strat.cellMode === 'conf') score = Math.abs(belief[idx]) + strat.jitterAmt * jitter(idx, strat.seed);
    else { const p = cellProb(s, idx); score = Math.min(p, 1 - p) + strat.jitterAmt * jitter(idx, strat.seed); }
    if (cand.length < m) cand.push([score, idx]);
    else {
      let worst = 0;
      for (let t = 1; t < cand.length; t++) if (cand[t][0] < cand[worst][0]) worst = t;
      if (score > cand[worst][0]) cand[worst] = [score, idx];
    }
  }
  cand.sort((a, b2) => b2[0] - a[0] || a[1] - b2[1]);
  return cand.map(c => c[1]);
}
function probing(s, depth) {
  if (strat.probeM <= 0 || depth > strat.probeDepth) return true;
  for (let round = 0; round < 3; round++) {
    if (s.unknown === 0) return true;
    const cands = topCells(s, strat.probeM);
    let deduced = false;
    for (const idx of cands) {
      if (s.grid[idx] !== 0) continue;
      const children = [null, null];
      let aborted = false;
      for (let t = 0; t < 2; t++) {
        const child = cloneState(s);
        setCell(child, idx, t === 0 ? 1 : 2);
        probeUsed = 0; probeLimit = strat.probeCost;
        let ok = false;
        try { ok = propagate(child, [(idx / W) | 0, H + (idx % W)]); }
        catch (e) {
          probeLimit = -1;
          if (e === PROBE_ERR) { aborted = true; break; }
          throw e;
        }
        probeLimit = -1;
        children[t] = ok ? child : null;
      }
      if (aborted) continue;
      if (!children[0] && !children[1]) return false;
      const forced = [];
      if (!children[0] || !children[1]) forced.push([idx, children[0] ? 1 : 2]);
      else {
        const g0 = children[0].grid, g1 = children[1].grid;
        for (let i = 0; i < N; i++) {
          if (s.grid[i] === 0 && g0[i] !== 0 && g0[i] === g1[i]) forced.push([i, g0[i]]);
        }
      }
      if (forced.length > 0) {
        const init = [];
        for (const [i, v] of forced) {
          if (!setCell(s, i, v)) return false;
          init.push((i / W) | 0, H + (i % W));
        }
        if (!propagate(s, init)) return false;
        deduced = true;
        break;
      }
    }
    if (!deduced) return true;
  }
  return true;
}
function enumeratePlacements(li, s) {
  const L = lineLen[li], b = lineClue[li], k = b.length, S = k + 1;
  lineDP(li, s.grid);
  const out = [];
  const assign = new Int8Array(L).fill(2);
  (function rec(i, j) {
    if (out.length > 4096) return;
    if (i === L) { if (j === k) out.push(assign.slice()); return; }
    if (cells[i] !== 1 && bwd[(i + 1) * S + j] > 0) { assign[i] = 2; rec(i + 1, j); }
    if (j < k) {
      const e = i + b[j];
      if (e <= L && prefE[e] === prefE[i] && (e === L || cells[e] !== 1) &&
          bwd[(e < L ? e + 1 : L) * S + j + 1] > 0) {
        for (let p = i; p < e; p++) assign[p] = 1;
        if (e < L) assign[e] = 2;
        rec(e < L ? e + 1 : L, j + 1);
        for (let p = i; p < e; p++) assign[p] = 2;
      }
    }
  })(0, 0);
  const idxs = lineCells[li];
  const cross = li < H ? s.probC : s.probR;
  const scored = out.map(a => {
    let score = 0;
    for (let p = 0; p < L; p++) {
      const idx = idxs[p];
      if (s.grid[idx] !== 0) continue;
      const pc = Math.min(254, Math.max(1, cross[idx])) / 255;
      score += Math.log(a[p] === 1 ? pc : 1 - pc);
      if (belief) score += 0.5 * (a[p] === 1 ? belief[idx] : -belief[idx]);
    }
    return [score, a];
  });
  scored.sort((x, y) => (strat.flip ? x[0] - y[0] : y[0] - x[0]));
  return scored.map(x => x[1]);
}
function noteBest(s) {
  if (s.unknown < bestUnknown) {
    bestUnknown = s.unknown; bestGrid = s.grid.slice();
    bestProbR = s.probR.slice(); bestProbC = s.probC.slice();
  }
}
function dfs(s, initLines, depth) {
  if (!propagate(s, initLines)) return null;
  noteBest(s);
  if (s.unknown === 0) return verify(s.grid) ? s.grid : null;
  if (!probing(s, depth)) return null;
  if (s.unknown === 0) return verify(s.grid) ? s.grid : null;
  noteBest(s);
  let bestLine = -1, bestCount = Infinity;
  for (let li = 0; li < NL; li++) {
    if (s.lineUnknown[li] === 0) continue;
    const c = s.lineCount[li];
    if (c < bestCount) { bestCount = c; bestLine = li; }
  }
  if (bestLine >= 0 && bestCount <= strat.placementMax) {
    const placements = enumeratePlacements(bestLine, s);
    const idxs = lineCells[bestLine], L = lineLen[bestLine];
    for (const a of placements) {
      const child = cloneState(s);
      const init = [];
      for (let p = 0; p < L; p++) {
        const idx = idxs[p];
        if (child.grid[idx] === 0) {
          setCell(child, idx, a[p]);
          init.push(bestLine < H ? H + (idx % W) : (idx / W) | 0);
        }
      }
      const r = dfs(child, init, depth + 1);
      if (r) return r;
    }
    return null;
  }
  const idx = topCells(s, 1)[0];
  let first;
  if (belief && strat.cellMode !== 'entropy') first = belief[idx] >= 0 ? 1 : 2;
  else first = cellProb(s, idx) >= 0.5 ? 1 : 2;
  if (strat.flip) first = first === 1 ? 2 : 1;
  for (const v of [first, first === 1 ? 2 : 1]) {
    const child = cloneState(s);
    setCell(child, idx, v);
    const r = dfs(child, [(idx / W) | 0, H + (idx % W)], depth + 1);
    if (r) return r;
  }
  return null;
}

// ---------- local search (min-conflicts on line flip-distance) ----------
const lsFwd = new Int32Array(129 * 72), lsBwd = new Int32Array(129 * 72);
const lsFill = new Int32Array(128), lsEmpty = new Int32Array(128);
const INF = 1000000000;
// Line cost = min flips to satisfy the clue; also per-cell flip marginals.
function lineMarginals(li, grid, flipR, flipC) {
  const idxs = lineCells[li], L = lineLen[li], b = lineClue[li], k = b.length, S = k + 1;
  const lo = bandLo[li], hi = bandHi[li];
  prefF[0] = 0;
  for (let p = 0; p < L; p++) prefF[p + 1] = prefF[p] + (grid[idxs[p]] === 1 ? 1 : 0);
  lsFwd.fill(INF, 0, (L + 1) * S); lsBwd.fill(INF, 0, (L + 1) * S);
  lsFwd[0] = 0;
  for (let i = 0; i < L; i++) {
    const ci = grid[idxs[i]];
    for (let j = lo[i]; j <= hi[i]; j++) {
      const val = lsFwd[i * S + j];
      if (val >= INF) continue;
      const skip = val + (ci === 1 ? 1 : 0);
      if (skip < lsFwd[(i + 1) * S + j]) lsFwd[(i + 1) * S + j] = skip;
      if (j < k) {
        const e = i + b[j];
        if (e <= L) {
          const cost = val + (b[j] - (prefF[e] - prefF[i])) + (e < L && grid[idxs[e]] === 1 ? 1 : 0);
          const dest = (e < L ? e + 1 : L) * S + j + 1;
          if (cost < lsFwd[dest]) lsFwd[dest] = cost;
        }
      }
    }
  }
  lsBwd[L * S + k] = 0;
  for (let i = L - 1; i >= 0; i--) {
    const ci = grid[idxs[i]];
    for (let j = lo[i]; j <= hi[i]; j++) {
      let best = (ci === 1 ? 1 : 0) + lsBwd[(i + 1) * S + j];
      if (j < k) {
        const e = i + b[j];
        if (e <= L) {
          const cost = (b[j] - (prefF[e] - prefF[i])) + (e < L && grid[idxs[e]] === 1 ? 1 : 0) +
            lsBwd[(e < L ? e + 1 : L) * S + j + 1];
          if (cost < best) best = cost;
        }
      }
      lsBwd[i * S + j] = best;
    }
  }
  lsFill.fill(INF, 0, L); lsEmpty.fill(INF, 0, L);
  for (let i = 0; i < L; i++) {
    const ci = grid[idxs[i]];
    for (let j = lo[i]; j <= hi[i]; j++) {
      const fv = lsFwd[i * S + j];
      if (fv >= INF) continue;
      const vSkip = fv + (ci === 1 ? 1 : 0) + lsBwd[(i + 1) * S + j];
      if (vSkip < lsEmpty[i]) lsEmpty[i] = vSkip;
      if (j < k) {
        const e = i + b[j];
        if (e <= L) {
          const v = fv + (b[j] - (prefF[e] - prefF[i])) + (e < L && grid[idxs[e]] === 1 ? 1 : 0) +
            lsBwd[(e < L ? e + 1 : L) * S + j + 1];
          for (let p = i; p < e; p++) if (v < lsFill[p]) lsFill[p] = v;
          if (e < L && v < lsEmpty[e]) lsEmpty[e] = v;
        }
      }
    }
  }
  const flip = li < H ? flipR : flipC;
  for (let p = 0; p < L; p++) {
    const idx = idxs[p];
    flip[idx] = grid[idx] === 1 ? lsEmpty[p] : lsFill[p];
  }
  return lsFwd[L * S + k];
}
function localSearch(candidate, maxSteps, seed) {
  const grid = candidate.slice();
  const flipR = new Int32Array(N), flipC = new Int32Array(N);
  const costs = new Int32Array(NL);
  let total = 0;
  for (let li = 0; li < NL; li++) { costs[li] = lineMarginals(li, grid, flipR, flipC); total += costs[li]; }
  charge(NL * 8);
  let best = total, bestGrid = grid.slice();
  let rngState = (Math.imul(seed + 1, 2654435761) ^ N) >>> 0;
  const rnd = () => {
    rngState ^= rngState << 13; rngState ^= rngState >>> 17; rngState ^= rngState << 5;
    return (rngState >>> 0) / 4294967296;
  };
  const violated = [], posIn = new Int32Array(NL).fill(-1);
  for (let li = 0; li < NL; li++) if (costs[li] > 0) { posIn[li] = violated.length; violated.push(li); }
  const syncViolated = li => {
    if (costs[li] > 0 && posIn[li] < 0) { posIn[li] = violated.length; violated.push(li); }
    else if (costs[li] === 0 && posIn[li] >= 0) {
      const p = posIn[li], last = violated[violated.length - 1];
      violated[p] = last; posIn[last] = p; violated.pop(); posIn[li] = -1;
    }
  };
  const ties = [];
  const flipCount = new Int32Array(N);
  for (let step = 0; step < maxSteps && total > 0; step++) {
    if (budgetUsed > budgetLimit - 200) break;
    charge(45);
    const li = violated[(rnd() * violated.length) | 0];
    const idxs = lineCells[li];
    let chosen;
    if (rnd() < 0.08) chosen = idxs[(rnd() * idxs.length) | 0];
    else {
      let bestDelta = INF;
      ties.length = 0;
      for (let t = 0; t < idxs.length; t++) {
        const idx = idxs[t];
        const delta = (flipR[idx] - 1 - costs[(idx / W) | 0]) + (flipC[idx] - 1 - costs[H + (idx % W)]);
        if (delta < bestDelta) { bestDelta = delta; ties.length = 0; ties.push(idx); }
        else if (delta === bestDelta) ties.push(idx);
      }
      chosen = ties[(rnd() * ties.length) | 0];
    }
    const r = (chosen / W) | 0, c = H + (chosen % W);
    grid[chosen] = grid[chosen] === 1 ? 2 : 1;
    flipCount[chosen]++;
    const nr = lineMarginals(r, grid, flipR, flipC);
    const nc = lineMarginals(c, grid, flipR, flipC);
    total += nr + nc - costs[r] - costs[c];
    costs[r] = nr; costs[c] = nc;
    syncViolated(r); syncViolated(c);
    if (total < best) { best = total; bestGrid = grid.slice(); }
  }
  noteCandidate(bestGrid);
  // uncertain cells: near-neutral flips in the best grid, or often flipped
  for (let li = 0; li < NL; li++) costs[li] = lineMarginals(li, bestGrid, flipR, flipC);
  charge(NL * 8);
  const uncertain = [];
  for (let idx = 0; idx < N; idx++) {
    const delta = (flipR[idx] - 1 - costs[(idx / W) | 0]) + (flipC[idx] - 1 - costs[H + (idx % W)]);
    if (delta <= 1 || flipCount[idx] >= 3) uncertain.push(idx);
  }
  return { grid: bestGrid, cost: best, uncertain };
}

// ---------- repair (large neighbourhood search) ----------
// candidate: complete grid near a solution. Free cells in violated lines
// (plus expanding sets of uncertain / adjacent cells) and re-solve exactly.
const REPAIR_DFS = { probeM: 0, probeDepth: 0, probeCost: 0, placementMax: 64, flip: false, seed: 17, jitterAmt: 0, cellMode: 'ambig' };
function repair(candidate, uncertain) {
  strat = REPAIR_DFS;
  const violated = [];
  for (let li = 0; li < NL; li++) if (!lineOk(candidate, li)) violated.push(li);
  if (violated.length === 0) return candidate;
  if (violated.length > NL * 0.45) return null;
  computeBeliefs();
  const byConf = [];
  for (let i = 0; i < N; i++) byConf.push(i);
  byConf.sort((x, y) => Math.abs(belief[x]) - Math.abs(belief[y]) || x - y);
  for (let round = 0; round < 7; round++) {
    const free = new Uint8Array(N);
    const freeLine = li => { for (const idx of lineCells[li]) free[idx] = 1; };
    for (const li of violated) {
      freeLine(li);
      if (round >= 3) { // adjacent parallel lines
        if (li < H) { if (li > 0) freeLine(li - 1); if (li < H - 1) freeLine(li + 1); }
        else { if (li > H) freeLine(li - 1); if (li < NL - 1) freeLine(li + 1); }
      }
    }
    if (round >= 1 && uncertain) for (const idx of uncertain) free[idx] = 1;
    const extra = Math.max(0, round - 1) * Math.ceil(N * 0.05);
    for (let t = 0; t < extra && t < N; t++) free[byConf[t]] = 1;
    const s = makeState();
    for (let i = 0; i < N; i++) if (!free[i]) setCell(s, i, candidate[i]);
    const remain = budgetLimit - budgetUsed;
    if (remain <= 2000) return null;
    softLimit = budgetUsed + Math.min(remain, Math.floor(remain * 0.35) + 1, N * (round === 6 ? 90 : 45));
    let sol = null;
    try { sol = dfs(s, allLines(), 0); }
    catch (e) { if (e !== SOFT_ERR) { softLimit = Infinity; throw e; } }
    softLimit = Infinity;
    if (sol) return sol;
  }
  return null;
}

function lsRepair(candidate, cfg) {
  const ls = localSearch(candidate, cfg.lsSteps || 3000, cfg.seed);
  if (ls.cost === 0 && verify(ls.grid)) return ls.grid;
  return repair(ls.grid, ls.uncertain);
}

// ---------- attempts ----------
function bpAttempt(cfg) {
  strat = cfg.dfs;
  const s = makeState();
  if (!propagate(s, allLines())) return null;
  if (s.unknown === 0) return verify(s.grid) ? s.grid : null;
  msgR = new Float64Array(N); msgC = new Float64Array(N); belief = new Float64Array(N);
  bpBeta = cfg.beta || 1;
  if (cfg.jitter > 0) {
    for (let i = 0; i < N; i++) {
      msgR[i] = cfg.jitter * (jitter(i, cfg.seed) - 0.5);
      msgC[i] = cfg.jitter * (jitter(i, cfg.seed + 1000) - 0.5);
    }
  }
  let candidate = null;
  if (!bpRun(s.grid, cfg.initIter, cfg.damp, 0.02)) return null;
  candidate = roundedGrid(s.grid); noteCandidate(candidate);
  while (s.unknown > cfg.switchUnknown) {
    computeBeliefs();
    const unfixed = [];
    for (let i = 0; i < N; i++) if (s.grid[i] === 0) unfixed.push(i);
    unfixed.sort((x, y) =>
      (Math.abs(belief[y]) + cfg.rankJitter * jitter(y, cfg.seed)) -
      (Math.abs(belief[x]) + cfg.rankJitter * jitter(x, cfg.seed)) || x - y);
    const take = Math.max(1, Math.ceil(unfixed.length * cfg.batch));
    const init = [];
    for (let t = 0; t < take; t++) {
      const i = unfixed[t];
      setCell(s, i, belief[i] >= 0 ? 1 : 2);
      init.push((i / W) | 0, H + (i % W));
    }
    if (!propagate(s, init)) { candidate = roundedGrid(null); noteCandidate(candidate); return lsRepair(candidate, cfg); }
    if (s.unknown === 0) return verify(s.grid) ? s.grid : lsRepair(s.grid.slice(), cfg);
    if (!bpRun(s.grid, cfg.roundIter, cfg.damp, 0.02)) {
      candidate = roundedGrid(null); noteCandidate(candidate); return lsRepair(candidate, cfg);
    }
    candidate = roundedGrid(s.grid); noteCandidate(candidate);
    if (bestFullOk === NL) return bestFull;
  }
  // exact endgame on the remaining cells, with a soft budget slice so
  // repair still gets a chance if the endgame thrashes
  computeBeliefs();
  const remain = budgetLimit - budgetUsed;
  softLimit = budgetUsed + Math.min(Math.floor(remain * 0.45) + 1, N * 70);
  let sol = null;
  try { sol = dfs(s, [], 0); }
  catch (e) { if (e !== SOFT_ERR) { softLimit = Infinity; throw e; } }
  softLimit = Infinity;
  if (sol) return sol;
  candidate = roundedGrid(null); noteCandidate(candidate);
  return lsRepair(candidate, cfg);
}
function exactAttempt(cfg) {
  strat = cfg.dfs;
  belief = new Float64Array(N);
  const s = makeState();
  return dfs(s, allLines(), 0);
}

const DFS_END = { probeM: 0, probeDepth: 0, probeCost: 0, placementMax: 64, flip: false, seed: 1, jitterAmt: 0, cellMode: 'ambig' };
const DFS_END2 = { probeM: 2, probeDepth: 999, probeCost: 800, placementMax: 128, flip: false, seed: 5, jitterAmt: 0, cellMode: 'ambig' };
const DFS_END3 = { probeM: 0, probeDepth: 0, probeCost: 0, placementMax: 32, flip: false, seed: 9, jitterAmt: 0.02, cellMode: 'conf' };
const EXACT_CFG = { type: 'exact', dfs: { probeM: 2, probeDepth: 999, probeCost: 600, placementMax: 32, flip: false, seed: 3, jitterAmt: 0, cellMode: 'entropy' } };
const ATTEMPTS = [
  { type: 'bp', damp: 0.15, initIter: 35, roundIter: 12, beta: 1, batch: 0.08, switchUnknown: 600, jitter: 0, rankJitter: 0, seed: 1, lsSteps: 5000, dfs: DFS_END },
  { type: 'bp', damp: 0.2, initIter: 40, roundIter: 25, beta: 1, batch: 0.02, switchUnknown: 1500, jitter: 0, rankJitter: 0, seed: 7, lsSteps: 5000, dfs: DFS_END },
  { type: 'bp', damp: 0.1, initIter: 40, roundIter: 20, beta: 1, batch: 0.03, switchUnknown: 900, jitter: 0.3, rankJitter: 0.2, seed: 13, lsSteps: 5000, dfs: DFS_END2 },
  { type: 'bp', damp: 0.3, initIter: 40, roundIter: 20, beta: 1, batch: 0.03, switchUnknown: 1200, jitter: 0.6, rankJitter: 0.4, seed: 29, lsSteps: 5000, dfs: DFS_END },
  { type: 'bp', damp: 0.15, initIter: 30, roundIter: 30, beta: 1, batch: 0.015, switchUnknown: 1800, jitter: 1.0, rankJitter: 0.7, seed: 43, lsSteps: 5000, dfs: DFS_END3 },
  { type: 'bp', damp: 0.25, initIter: 45, roundIter: 18, beta: 0.8, batch: 0.025, switchUnknown: 1000, jitter: 0.5, rankJitter: 0.9, seed: 61, lsSteps: 5000, dfs: DFS_END2 },
  { type: 'bp', damp: 0.12, initIter: 35, roundIter: 28, beta: 1, batch: 0.02, switchUnknown: 1400, jitter: 1.4, rankJitter: 0.3, seed: 79, lsSteps: 5000, dfs: DFS_END },
  { type: 'bp', damp: 0.35, initIter: 40, roundIter: 15, beta: 1, batch: 0.04, switchUnknown: 800, jitter: 0.2, rankJitter: 1.2, seed: 97, lsSteps: 5000, dfs: DFS_END3 },
  { type: 'bp', damp: 0.18, initIter: 50, roundIter: 35, beta: 0.85, batch: 0.012, switchUnknown: 2000, jitter: 0.8, rankJitter: 0.5, seed: 113, lsSteps: 5000, dfs: DFS_END2 },
  EXACT_CFG,
];

function parsePuzzle(text) {
  const lines = text.split(/\r?\n/);
  const head = (lines[0] || '').trim().split(/\s+/).map(Number);
  const w = head[0] | 0, h = head[1] | 0;
  if (!(w > 0 && h > 0 && w <= 512 && h <= 512)) throw new Error('bad dims');
  const clueAt = pos => {
    const raw = (lines[pos] || '').trim();
    if (raw === '') return [];
    return raw.split(/\s+/).map(Number).filter(x => x > 0);
  };
  const rows = [], cols = [];
  for (let y = 0; y < h; y++) rows.push(clueAt(1 + y));
  for (let x = 0; x < w; x++) cols.push(clueAt(1 + h + x));
  return { w, h, rows, cols };
}
function setup(puz) {
  W = puz.w; H = puz.h; N = W * H; NL = H + W;
  lineClue = puz.rows.concat(puz.cols);
  lineLen = []; lineCells = []; bandLo = []; bandHi = [];
  for (let y = 0; y < H; y++) {
    const a = new Int32Array(W);
    for (let x = 0; x < W; x++) a[x] = y * W + x;
    lineCells.push(a); lineLen.push(W);
  }
  for (let x = 0; x < W; x++) {
    const a = new Int32Array(H);
    for (let y = 0; y < H; y++) a[y] = y * W + x;
    lineCells.push(a); lineLen.push(H);
  }
  for (let li = 0; li < NL; li++) {
    const b = lineClue[li], k = b.length, L = lineLen[li];
    const pref = [0];
    for (let j = 0; j < k; j++) pref.push(pref[j] + b[j]);
    const lo = new Int8Array(L + 1), hi = new Int8Array(L + 1);
    for (let i = 0; i <= L; i++) {
      let mn = k, mx = 0;
      for (let j = 0; j <= k; j++) {
        const usedMin = pref[j] + (j > 0 ? j : 0); // blocks + gaps incl. trailing
        const restMin = (pref[k] - pref[j]) + Math.max(0, k - j - 1);
        const placedOk = usedMin <= i || (i === L && pref[j] + Math.max(0, j - 1) <= L);
        if (placedOk && restMin <= L - i) { if (j < mn) mn = j; if (j > mx) mx = j; }
      }
      lo[i] = mn === k && mx === 0 && k > 0 ? 0 : mn;
      hi[i] = mx;
      if (mn > mx) { lo[i] = 0; hi[i] = k; } // structurally impossible line: full band
    }
    bandLo.push(lo); bandHi.push(hi);
  }
  const filled = puz.rows.flat().reduce((a, b) => a + b, 0);
  const d = Math.min(0.95, Math.max(0.05, filled / N));
  prior = Math.log(d / (1 - d));
  inQueue = new Uint8Array(NL);
  bestGrid = null; bestUnknown = 1e9; bestFull = null; bestFullOk = -1;
  msgR = null; msgC = null; belief = null;
}
function attempt(budget, cfg) {
  budgetUsed = 0; budgetLimit = budget; softLimit = Infinity; probeLimit = -1;
  try {
    return cfg.type === 'bp' ? bpAttempt(cfg) : exactAttempt(cfg);
  } catch (e) {
    if (e === BUDGET_ERR) return null;
    throw e;
  }
}
function gridToText(grid, probR, probC) {
  let out = '';
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = y * W + x, v = grid ? grid[idx] : 0;
      if (v === 1) out += '#';
      else if (v === 2) out += '.';
      else if (probR) {
        const pr = probR[idx] / 255, pc = probC[idx] / 255;
        out += pr * pc > (1 - pr) * (1 - pc) ? '#' : '.';
      } else out += '.';
    }
    out += '\n';
  }
  return out;
}
function main() {
  const inDir = process.argv[2] || process.env.MAKEFUN_INPUT_DIR || '/input';
  const outDir = process.argv[3] || process.env.MAKEFUN_OUTPUT_DIR || '/output';
  let ids = [];
  try {
    ids = fs.readdirSync(inDir, { withFileTypes: true })
      .filter(d => d.isDirectory()).map(d => d.name).sort();
  } catch (e) { return; }
  const items = [];
  for (const id of ids) {
    let puz = null;
    try { puz = parsePuzzle(fs.readFileSync(path.join(inDir, id, 'puzzle.txt'), 'utf8')); }
    catch (e) { continue; }
    items.push({ id, puz, area: puz.w * puz.h, solution: null, fallback: null });
  }
  const order = items.slice().sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));
  let remaining = TOTAL_BUDGET;
  for (let pass = 0; pass < ATTEMPTS.length && remaining > 1000; pass++) {
    const unsolved = order.filter(it => !it.solution);
    if (unsolved.length === 0) break;
    const wsum = unsolved.reduce((acc, it) => acc + Math.pow(it.area, 1.5), 0);
    for (const it of unsolved) {
      if (remaining <= 1000) break;
      const share = Math.max(30000, Math.floor(remaining * Math.pow(it.area, 1.5) / wsum));
      // cap each attempt so one thrashing attempt cannot eat the whole pool;
      // later passes (restarts with different parameters) get their chance
      const capPerArea = pass >= ATTEMPTS.length - 1 ? 1400 : pass >= ATTEMPTS.length - 3 ? 900 : 550;
      const budget = Math.min(remaining, share, it.area * capPerArea);
      setup(it.puz);
      const before = totalUsed;
      let sol = null;
      let cfg = ATTEMPTS[pass];
      if (it.area <= 1000 && pass === 2) cfg = EXACT_CFG; // small: exact search early
      if (it.area > 1000 && it.area <= 2500 && pass === 4) cfg = EXACT_CFG;
      try { sol = attempt(budget, cfg); } catch (e) { sol = null; }
      remaining -= (totalUsed - before);
      if (sol && verify(sol)) it.solution = { grid: sol.slice() };
      else if (bestFull && (!it.fallback || bestFullOk > it.fallback.ok)) {
        it.fallback = { grid: bestFull, ok: bestFullOk, full: true };
      } else if (!it.fallback && bestGrid) {
        it.fallback = { grid: bestGrid, probR: bestProbR, probC: bestProbC, ok: -1, full: false };
      }
    }
  }
  for (const it of items) {
    try {
      W = it.puz.w; H = it.puz.h;
      const text = it.solution
        ? gridToText(it.solution.grid, null, null)
        : it.fallback
          ? gridToText(it.fallback.grid, it.fallback.probR || null, it.fallback.probC || null)
          : gridToText(null, null, null);
      const dir = path.join(outDir, it.id);
      fs.mkdirSync(dir, { recursive: true });
      fs.writeFileSync(path.join(dir, 'solution.txt'), text);
    } catch (e) { /* other puzzles still get output */ }
  }
}
main();
