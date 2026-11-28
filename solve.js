// A faster drop-in for makefun-diff 1.0.0 (make.fun's own line diff, MIT; derived from jsdiff 9.0.0's Myers
// line diff, BSD-3-Clause). run(input) returns exactly makefun-diff 1.0.0's patch of { old, new } for every
// input, by the same rule:
//
// Lines are cut after every "\n" (the only separator; a "\r" is part of its line), a last line with no "\n"
// is a line too, and the empty text has no lines. Two lines are equal when they are the same code units,
// newline or its absence included. The longest common prefix of lines is kept, then the longest common
// suffix of the lines left; between them Myers's greedy search keeps, on each diagonal, the path reaching
// furthest into the old text, preferring the deletion when a deletion and an insertion reach the same
// point; a move past either end is no candidate, no edge diagonal is pruned, and every run of equal lines
// is followed as far as it goes. The patch: a header line, then hunks of up to 3 kept lines of context
// around each change run (runs at most 6 kept lines apart share a hunk), deletions before insertions, and
// a "%" line after a line that ends its text with no newline.
//
// The speed comes from doing the same search with no per-step allocation: lines are hashed to integer ids
// once, the search runs on Int32Arrays (one furthest-x value per diagonal, -1 for unreachable), the V
// array of each edit count d is snapshotted for the backtrack, and the backtrack replays the same
// furthest-reaching, deletion-on-tie choice to recover the identical edit script.

const FORMAT = 'makefun-diff/1';
const CONTEXT = 3;
const KEEP = 0;
const DELETE = 1;
const INSERT = 2;
const OP = ['=', '-', '+'];

/** A text's lines, each with its "\n" (the last one without, when the text does not end in one). */
function tokenize(text) {
  const lines = [];
  const len = text.length;
  let start = 0;
  while (start < len) {
    const idx = text.indexOf('\n', start);
    if (idx === -1) {
      lines.push(text.slice(start));
      break;
    }
    lines.push(text.slice(start, idx + 1));
    start = idx + 1;
  }
  return lines;
}

/**
 * The runs of the edit script of A[a0..a1) into B[b0..b1) (integer line ids): a flat array
 * [kind, count, kind, count, ...] in order, by makefun-diff's rule (the header).
 */
function editRuns(A, a0, a1, B, b0, b1) {
  const N = a1 - a0;
  const M = b1 - b0;
  if (N === 0 && M === 0) return [];
  const aA = A.subarray(a0, a1);
  const bB = B.subarray(b0, b1);
  const maxD = N + M;
  const offset = maxD + 1;
  const V = new Int32Array(2 * maxD + 3).fill(-1);
  const trace = [];
  const snapshot = (d) => { trace.push(V.slice(offset - d, offset + d + 1)); };

  // d = 0: the snake from (0, 0).
  let x = 0;
  let y = 0;
  while (x < N && y < M && aA[x] === bB[y]) {
    x++;
    y++;
  }
  V[offset] = x;
  snapshot(0);
  let foundD = -1;
  let foundK = 0;
  if (x === N && y === M) {
    foundD = 0;
    foundK = 0;
  } else {
    outer: for (let d = 1; d <= maxD; d++) {
      for (let idx = offset - d, k = -d; k <= d; k += 2, idx += 2) {
        const fromDel = V[idx - 1]; // furthest x on diagonal k-1 at d-1, -1 when unreachable
        const fromIns = V[idx + 1]; // furthest x on diagonal k+1 at d-1
        const canDel = fromDel >= 0 && fromDel < N;
        const canIns = fromIns >= 0 && fromIns - (k + 1) < M;
        if (!canDel && !canIns) {
          V[idx] = -1;
          continue;
        }
        // The candidate further into the old text, and the deletion when both reach one point.
        const byDel = canDel ? fromDel + 1 : -1;
        const byIns = canIns ? fromIns : -1;
        let px = byDel >= byIns ? byDel : byIns;
        let py = px - k;
        while (px < N && py < M && aA[px] === bB[py]) {
          px++;
          py++;
        }
        V[idx] = px;
        if (px === N && py === M) {
          foundD = d;
          foundK = k;
          break outer;
        }
      }
      snapshot(d);
    }
  }
  if (foundD === -1) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Backtrack from (N, M) at foundD, replaying the same choice at every step. Ops are collected in
  // reverse as [kind, count] pairs and merged.
  const rev = []; // flat [kind, count, ...] in reverse order
  const pushRev = (kind, count) => {
    if (count === 0) return;
    const n = rev.length;
    if (n >= 2 && rev[n - 2] === kind) rev[n - 1] += count;
    else rev.push(kind, count);
  };
  let cx = N;
  let cy = M;
  for (let d = foundD; d > 0; d--) {
    const k = cx - cy;
    const prev = trace[d - 1];
    const pi = k + (d - 1);
    const fromDel = k - 1 >= -(d - 1) ? prev[pi - 1] : -1;
    const fromIns = k + 1 <= d - 1 ? prev[pi + 1] : -1;
    const canDel = fromDel >= 0 && fromDel < N;
    const canIns = fromIns >= 0 && fromIns - (k + 1) < M;
    const byDel = canDel ? fromDel + 1 : -1;
    const byIns = canIns ? fromIns : -1;
    if (byDel >= byIns) {
      // Came by a deletion from diagonal k-1: snake first (in reverse), then the deletion.
      pushRev(KEEP, cx - byDel);
      pushRev(DELETE, 1);
      cx = fromDel;
      cy = cx - (k - 1);
    } else {
      pushRev(KEEP, cx - byIns);
      pushRev(INSERT, 1);
      cx = fromIns;
      cy = cx - (k + 1);
    }
  }
  pushRev(KEEP, cx); // the d = 0 snake
  // Reverse into forward order.
  const runs = [];
  for (let i = rev.length - 2; i >= 0; i -= 2) runs.push(rev[i], rev[i + 1]);
  return runs;
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.endsWith('\n') ? `${op}${line}` : `${op}${line}\n%\n`;
}

/** makefun-diff 1.0.0's answer for one case's input: its patch of input.old into input.new. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const a = tokenize(input.old);
  const b = tokenize(input.new);
  const n = a.length;
  const m = b.length;

  // Hash every distinct line to an integer id, so the search compares integers.
  const ids = new Map();
  const A = new Int32Array(n);
  const B = new Int32Array(m);
  for (let i = 0; i < n; i++) {
    const line = a[i];
    let id = ids.get(line);
    if (id === undefined) {
      id = ids.size;
      ids.set(line, id);
    }
    A[i] = id;
  }
  for (let i = 0; i < m; i++) {
    const line = b[i];
    let id = ids.get(line);
    if (id === undefined) {
      id = ids.size;
      ids.set(line, id);
    }
    B[i] = id;
  }

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;

  const mid = editRuns(A, prefix, n - suffix, B, prefix, m - suffix);
  // Full run list as flat [kind, count, ...].
  const runs = [];
  if (prefix > 0) runs.push(KEEP, prefix);
  for (let i = 0; i < mid.length; i++) runs.push(mid[i]);
  if (suffix > 0) runs.push(KEEP, suffix);

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o
  // and new line p (flat [o, p, dels, ins, ...]).
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let i = 0; i < runs.length; i += 2) {
    const kind = runs[i];
    const count = runs[i + 1];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    const ci = changes.length - 4;
    if (ci < 0 || changes[ci] + changes[ci + 2] !== o || changes[ci + 1] + changes[ci + 3] !== p) {
      changes.push(o, p, 0, 0);
    }
    const at = changes.length - 4;
    if (kind === DELETE) {
      changes[at + 2] += count;
      o += count;
      deleted += count;
    } else {
      changes[at + 3] += count;
      p += count;
      inserted += count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one. A hunk is a range of change
  // indexes [h0, h1) into the flat changes array.
  const hunks = [];
  for (let c = 0; c < changes.length; c += 4) {
    const hi = hunks.length - 2;
    if (hi >= 0) {
      const prev = hunks[hi + 1] - 4; // last change of the open hunk
      if (changes[c] - (changes[prev] + changes[prev + 2]) <= 2 * CONTEXT) {
        hunks[hi + 1] = c + 4;
        continue;
      }
    }
    hunks.push(c, c + 4);
  }

  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length / 2} deleted=${deleted} inserted=${inserted}\n`];
  for (let h = 0; h < hunks.length; h += 2) {
    const first = hunks[h];
    const last = hunks[h + 1] - 4;
    const oldStart = Math.max(0, changes[first] - CONTEXT);
    const newStart = changes[first + 1] - (changes[first] - oldStart);
    const after = Math.min(CONTEXT, n - (changes[last] + changes[last + 2]));
    const oldEnd = changes[last] + changes[last + 2] + after;
    const newEnd = changes[last + 1] + changes[last + 3] + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let c = first; c <= last; c += 4) {
      const co = changes[c];
      const cp = changes[c + 1];
      const dels = changes[c + 2];
      const ins = changes[c + 3];
      for (; at < co; at++) out.push(written(OP[KEEP], a[at]));
      for (let i = 0; i < dels; i++) out.push(written(OP[DELETE], a[co + i]));
      for (let i = 0; i < ins; i++) out.push(written(OP[INSERT], b[cp + i]));
      at = co + dels;
    }
    for (; at < oldEnd; at++) out.push(written(OP[KEEP], a[at]));
  }
  return out.join('');
}
