// Nonogram solver, written from scratch for make.fun's
// nonogram-solver-01-run-20261202 bounty.
// Method: exact per-line DP propagation to a fixed point, bounded
// single-cell probing, then depth-first search branching on the
// most-constrained line. Work is budgeted in line-solve steps, never
// by the clock, so two runs write identical bytes. Unsolved puzzles
// still get a grid in the stated format (unknown cells as '.').
// Node 22, TypeScript-erasable syntax only, no dependencies.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Total line-solve steps shared by the whole set of 10 puzzles.
// Tuned on the practice set so a run stays well inside 60 s.
const TOTAL_WORK = 220000;
// Probing only pays off when a line is already nearly settled.

let work = 0;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Solve one line exactly: every arrangement of its blocks consistent
// with the cells already known. `line` is read, `out` is written with
// the cells every arrangement agrees on (others stay UNKNOWN).
// Returns false when no arrangement fits. Uses forward/backward DP
// over the blocks with prefix sums for O(1) segment checks.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const emptyPref = new Int32Array(W);
  const filledPref = new Int32Array(W);
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  // fwd[j*W+i]: blocks 0..j-1 fit in cells [0,i).
  const fwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1;
        }
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  // bwd[j*W+i]: blocks j..k-1 fit in cells [i,L).
  const bwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        }
      }
      bwd[j * W + i] = ok ? 1 : 0;
    }
  }
  // Cells some placement fills: mark every feasible block position.
  const fillMark = new Int32Array(W);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let i = 0; i < L; i++) {
    run += fillMark[i];
    if (line[i] !== UNKNOWN) { out[i] = line[i]; continue; }
    const canFill = run > 0;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + i] === 1 && bwd[j * W + i + 1] === 1) { canEmpty = true; break; }
    }
    if (!canEmpty && !canFill) return false;
    out[i] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
  }
  return true;
}

// Propagate line solving to a fixed point, in place.
// Returns 'solved', 'stuck' or 'contradiction'. Counts work in
// line solves so the search budget is clock-independent.
function propagate(puzzle, grid, seed = -1) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seed >= 0) {
    rowDirty[(seed / W) | 0] = 1;
    colDirty[seed % W] = 1;
  } else {
    rowDirty.fill(1);
    colDirty.fill(1);
  }
  const lineBuf = new Int8Array(Math.max(W, H));
  const outBuf = new Int8Array(Math.max(W, H));
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x];
      work++;
      if (work > TOTAL_WORK) return 'stuck';
      if (!solveLine(lineBuf.subarray(0, W), rows[y], outBuf.subarray(0, W))) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (outBuf[x] !== lineBuf[x]) {
          grid[y * W + x] = outBuf[x];
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
      work++;
      if (work > TOTAL_WORK) return 'stuck';
      if (!solveLine(lineBuf.subarray(0, H), cols[x], outBuf.subarray(0, H))) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (outBuf[y] !== lineBuf[y]) {
          grid[y * W + x] = outBuf[y];
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// The unknown cell of the line with the fewest unknown cells.
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// Full probing: try both values for unknown cells, most-constrained
// first; a value that contradicts is ruled out, cells both trials
// agree on are fixed. Bounded by the shared work cap.
function probeFull(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  for (;;) {
    if (work > TOTAL_WORK) return 'stuck';
    // Order unknown cells by the fewest unknowns in their best line.
    const rowUnknown = new Int32Array(H);
    const colUnknown = new Int32Array(W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { rowUnknown[y]++; colUnknown[x]++; }
    const cells = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const y = (i / W) | 0;
      const x = i % W;
      cells.push([Math.min(rowUnknown[y], colUnknown[x]), i]);
    }
    cells.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let moved = false;
    for (const [, cell] of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work > TOTAL_WORK) return 'stuck';
      let solvedTrial = null;
      let contradictionCount = 0;
      let firstTrial = null;
      for (const v of [FILLED, EMPTY]) {
        const trial = grid.slice();
        trial[cell] = v;
        const status = propagate(puzzle, trial, cell);
        if (status === 'solved') { solvedTrial = trial; break; }
        if (status === 'contradiction') { contradictionCount++; continue; }
        if (!firstTrial) firstTrial = trial;
        else {
          // Both trials stuck: fix cells they agree on.
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && firstTrial[i] !== UNKNOWN && firstTrial[i] === trial[i]) {
              grid[i] = trial[i];
              moved = true;
            }
          }
        }
      }
      if (solvedTrial) { grid.set(solvedTrial); return 'solved'; }
      if (contradictionCount === 2) return 'contradiction';
      if (contradictionCount === 1) {
        // The non-contradicting trial's value is forced; redo it fully.
        // firstTrial holds the stuck trial if the other contradicted;
        // recompute cleanly: set the surviving value and propagate.
        const trial = grid.slice();
        // Find surviving value: the one whose trial did not contradict.
        // firstTrial is the stuck one; its cell value is the survivor.
        trial[cell] = firstTrial[cell];
        const status = propagate(puzzle, trial, cell);
        if (status === 'solved') { grid.set(trial); return 'solved'; }
        if (status === 'contradiction') return 'contradiction';
        grid.set(trial);
        moved = true;
      }
    }
    if (!moved) return 'stuck';
    const settled = propagate(puzzle, grid);
    if (settled === 'solved') return 'solved';
    if (settled === 'contradiction') return 'contradiction';
  }
}

// Depth-first search with propagation at every node. Iterative, with
// snapshots, so deep searches cannot overflow the call stack.
function search(puzzle, start) {
  const stack = [{ grid: start, tried: 0, seed: -1 }];
  while (stack.length > 0) {
    if (work > TOTAL_WORK) return null;
    const frame = stack[stack.length - 1];
    if (frame.tried === 0) {
      const status = propagate(puzzle, frame.grid, frame.seed);
      if (status === 'solved') return frame.grid;
      if (status === 'contradiction') { stack.pop(); continue; }
    }
    if (frame.tried >= 2) { stack.pop(); continue; }
    const cell = branchCell(puzzle, frame.grid);
    if (cell < 0) return frame.grid;
    const value = frame.tried === 0 ? FILLED : EMPTY;
    frame.tried++;
    const next = frame.grid.slice();
    next[cell] = value;
    stack.push({ grid: next, tried: 0, seed: cell });
  }
  return null;
}

function solvePuzzle(puzzle) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const first = propagate(puzzle, grid);
  if (first === 'solved') return grid;
  if (first !== 'contradiction') {
    const probed = probeFull(puzzle, grid);
    if (probed === 'solved') return grid;
    if (probed === 'contradiction') return grid;
    const solved = search(puzzle, grid);
    if (solved) return solved;
  }
  return grid;
}

function gridText(puzzle, grid) {
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) {
      line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
