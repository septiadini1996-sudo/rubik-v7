// Rubik's cube two-phase solver core, compiled to WebAssembly with
// AssemblyScript (asc --runtime stub -O3). The search is a port of the
// "six-frame improving two-phase" design: phase 1 into the subgroup
// <U,D,R2,F2,L2,B2> on all three body axes, forward and inverse, phase 1
// tracking the phase-2 coordinates and pruning with admissible phase-2
// lower bounds, phase 2 an exact-depth IDA* on joint transition tables.
// All budgets are node counts; nothing reads the clock, so runs are
// byte-identical.
//
// Exports:
//   initTables()            build every move/pruning table (once)
//   inputPtr()              byte pointer of the 40-byte cubie input buffer
//                           (cp[8], co[8], ep[12], eo[12], one byte each)
//   outputPtr()             byte pointer of the solution buffer (move ids)
//   solveFrame(budget, lengthBound, startD1, maxD1, chunkLo, chunkHi)
//                           improving search over phase-1 lengths
//                           [startD1, maxD1], first moves restricted to
//                           MOVE_ORDER positions [chunkLo, chunkHi);
//                           returns the best length found or -1
//   lastNodes()             search nodes spent by the last solveFrame call
//   lastStopped()           1 if the last call ended on its node budget

// ---------------------------------------------------------------- cubie model
// Corners URF UFL ULB UBR DFR DLF DBL DRB (0..7), edges UR UF UL UB DR DF DL
// DB FR FL BL BR (0..11). A face turn is {cp, co, ep, eo}: the cubie now at
// position `to` came from cp[to] / ep[to], with orientation deltas added.
const BCP: StaticArray<i32> = [
  3, 0, 1, 2, 4, 5, 6, 7, // U
  4, 1, 2, 0, 7, 5, 6, 3, // R
  1, 5, 2, 3, 0, 4, 6, 7, // F
  0, 1, 2, 3, 5, 6, 7, 4, // D
  0, 2, 6, 3, 4, 1, 5, 7, // L
  0, 1, 3, 7, 4, 5, 2, 6, // B
];
const BCO: StaticArray<i32> = [
  0, 0, 0, 0, 0, 0, 0, 0,
  2, 0, 0, 1, 1, 0, 0, 2,
  1, 2, 0, 0, 2, 1, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0,
  0, 1, 2, 0, 0, 2, 1, 0,
  0, 0, 1, 2, 0, 0, 2, 1,
];
const BEP: StaticArray<i32> = [
  3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11,
  8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0,
  0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11,
  0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11,
  0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11,
  0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7,
];
const BEO: StaticArray<i32> = [
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1,
];

// Scratch cubie the table builders work on.
const sCP = new Int32Array(8);
const sCO = new Int32Array(8);
const sEP = new Int32Array(12);
const sEO = new Int32Array(12);
const tCP = new Int32Array(8);
const tCO = new Int32Array(8);
const tEP = new Int32Array(12);
const tEO = new Int32Array(12);

function cornerMultiplyFace(face: i32): void {
  for (let to = 0; to < 8; to++) {
    const from = BCP[face * 8 + to];
    tCP[to] = sCP[from];
    tCO[to] = (sCO[from] + BCO[face * 8 + to]) % 3;
  }
  for (let i = 0; i < 8; i++) { sCP[i] = tCP[i]; sCO[i] = tCO[i]; }
}
function edgeMultiplyFace(face: i32): void {
  for (let to = 0; to < 12; to++) {
    const from = BEP[face * 12 + to];
    tEP[to] = sEP[from];
    tEO[to] = (sEO[from] + BEO[face * 12 + to]) % 2;
  }
  for (let i = 0; i < 12; i++) { sEP[i] = tEP[i]; sEO[i] = tEO[i]; }
}

// ---------------------------------------------------------------- combinatorics
const FACT: StaticArray<i32> = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
function cnk(n: i32, k: i32): i32 {
  if (k < 0 || k > n || n < 0) return 0;
  if (k > n - k) k = n - k;
  let s = 1;
  for (let i = n, j = 1; i > n - k; i--, j++) { s *= i; s /= j; }
  return s;
}

// Permutation coordinate for the cubies `start..end` among all positions:
// coord = a * (n!) + b, a the combinadic rank of the occupied positions,
// b the Lehmer rank of their order. Operates on the scratch cubie.
// Static scratch for the perm-coordinate codecs: the table builders call
// these millions of times, and under the stub runtime every allocation is
// permanent, so per-call arrays would leak hundreds of megabytes.
const pcPos = new Int32Array(12);
const pcVal = new Int32Array(12);
const pcRem = new Int32Array(12);

function permCoordGet(isCorner: bool, start: i32, end: i32): i32 {
  const N = isCorner ? 8 : 12;
  const n = end - start + 1;
  const pos = pcPos;
  const val = pcVal;
  let cnt = 0;
  for (let j = 0; j < N; j++) {
    const p = isCorner ? sCP[j] : sEP[j];
    if (p >= start && p <= end) { pos[cnt] = j; val[cnt] = p; cnt++; }
  }
  let a = 0;
  for (let i = 0; i < n; i++) a += cnk(pos[i], i + 1);
  let b = 0;
  for (let i = 0; i < n; i++) {
    let k = 0;
    for (let j = i + 1; j < n; j++) if (val[j] < val[i]) k++;
    b = b * (n - i) + k;
  }
  return a * FACT[n] + b;
}
function permCoordSet(isCorner: bool, start: i32, end: i32, index: i32): void {
  const N = isCorner ? 8 : 12;
  const n = end - start + 1;
  const nF = FACT[n];
  let b = index % nF;
  let a = index / nF;
  const pos = pcPos;
  for (let i = n - 1; i >= 0; i--) {
    let p = i;
    while (cnk(p + 1, i + 1) <= a) p++;
    pos[i] = p;
    a -= cnk(p, i + 1);
  }
  const rem = pcRem;
  for (let v = 0; v < n; v++) rem[v] = start + v;
  let remLen = n;
  const val = pcVal;
  for (let i = 0; i < n; i++) {
    const fac = FACT[n - 1 - i];
    const k = b / fac;
    b -= k * fac;
    val[i] = rem[k];
    for (let j = k; j < remLen - 1; j++) rem[j] = rem[j + 1];
    remLen--;
  }
  if (isCorner) { for (let j = 0; j < N; j++) sCP[j] = -1; }
  else { for (let j = 0; j < N; j++) sEP[j] = -1; }
  for (let i = 0; i < n; i++) {
    if (isCorner) sCP[pos[i]] = val[i]; else sEP[pos[i]] = val[i];
  }
}

// Coordinate kinds.
const K_TWIST = 0, K_FLIP = 1, K_URFtoDLF = 2, K_URtoUL = 3, K_UBtoDF = 4, K_URtoDF = 5, K_FRtoBR = 6;
function coordGet(kind: i32): i32 {
  switch (kind) {
    case K_TWIST: { let v = 0; for (let i = 0; i < 7; i++) v = 3 * v + sCO[i]; return v; }
    case K_FLIP: { let v = 0; for (let i = 0; i < 11; i++) v = 2 * v + sEO[i]; return v; }
    case K_URFtoDLF: return permCoordGet(true, 0, 5);
    case K_URtoUL: return permCoordGet(false, 0, 2);
    case K_UBtoDF: return permCoordGet(false, 3, 5);
    case K_URtoDF: return permCoordGet(false, 0, 5);
    default: return permCoordGet(false, 8, 11);
  }
}
function coordSet(kind: i32, value: i32): void {
  switch (kind) {
    case K_TWIST: {
      let t = value, parity = 0;
      for (let i = 6; i >= 0; i--) { const o = t % 3; t /= 3; sCO[i] = o; parity += o; }
      sCO[7] = (3 - (parity % 3)) % 3;
      return;
    }
    case K_FLIP: {
      let t = value, parity = 0;
      for (let i = 10; i >= 0; i--) { const o = t % 2; t /= 2; sEO[i] = o; parity += o; }
      sEO[11] = (2 - (parity % 2)) % 2;
      return;
    }
    case K_URFtoDLF: permCoordSet(true, 0, 5, value); return;
    case K_URtoUL: permCoordSet(false, 0, 2, value); return;
    case K_UBtoDF: permCoordSet(false, 3, 5, value); return;
    case K_URtoDF: permCoordSet(false, 0, 5, value); return;
    default: permCoordSet(false, 8, 11, value); return;
  }
}

const N_TWIST = 2187, N_FLIP = 2048, N_FRtoBR = 11880, N_SLICE = 495;
const N_URFtoDLF = 20160, N_URtoDF = 20160, N_1320 = 1320;
const SLICE_SOLVED = 494; // cnk(8,1)+cnk(9,2)+cnk(10,3)+cnk(11,4)

// ---------------------------------------------------------------- tables
let mTwist = new Uint32Array(0);
let mFlip = new Uint32Array(0);
let mFRtoBR = new Uint32Array(0);
let mURFtoDLF = new Uint32Array(0);
let mURtoDF = new Uint32Array(0);
let mURtoUL = new Uint32Array(0);
let mUBtoDF = new Uint32Array(0);
let mSlice = new Uint32Array(0);
let mSliceNext = new Uint32Array(0);
let tMerge = new Int32Array(0);
let pSliceTwist = new Uint8Array(0);
let pSliceFlip = new Uint8Array(0);
let pTwistFlip = new Uint8Array(0);
let pDA = new Uint8Array(0);
let pDB = new Uint8Array(0);
let jA = new Uint32Array(0);
let jB = new Uint32Array(0);
let pDBall = new Uint8Array(0);
let dURF = new Uint8Array(0);
let dFRB = new Uint8Array(0);
let dUUL = new Uint8Array(0);
let dUBD = new Uint8Array(0);

// Phase-2 moves: U U2 U' R2 F2 D D2 D' L2 B2 (indices into the 18 moves).
const MOVES2: StaticArray<i32> = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN_MOVES2 = new Uint8Array(18);
// Moves allowed after a move of face `last` (never the same face twice, and
// opposite faces only in the order U D, R L, F B). `last` 6 = start.
const NEXT1_OFF = new Int32Array(7);
const NEXT1_CNT = new Int32Array(7);
const NEXT1_FLAT = new Int32Array(7 * 18);
const NEXT2_OFF = new Int32Array(7);
const NEXT2_CNT = new Int32Array(7);
const NEXT2_FLAT = new Int32Array(7 * 10);

function buildNext(): void {
  for (let last = 0; last < 7; last++) {
    let c = 0;
    for (let face = 0; face < 6; face++) {
      if (last === 6 || (face !== last && face !== last - 3)) {
        for (let p = 0; p < 3; p++) { NEXT1_FLAT[last * 18 + c] = face * 3 + p; c++; }
      }
    }
    NEXT1_OFF[last] = last * 18;
    NEXT1_CNT[last] = c;
    let c2 = 0;
    for (let k = 0; k < 10; k++) {
      const face = MOVES2[k] / 3;
      if (last === 6 || (face !== last && face !== last - 3)) { NEXT2_FLAT[last * 10 + c2] = k; c2++; }
    }
    NEXT2_OFF[last] = last * 10;
    NEXT2_CNT[last] = c2;
  }
  for (let k = 0; k < 10; k++) IN_MOVES2[MOVES2[k]] = 1;
}

// Move table for one coordinate: table[i*18 + move].
function moveTable(isCorner: bool, kind: i32, size: i32): Uint32Array {
  const table = new Uint32Array(size * 18);
  for (let i = 0; i < size; i++) {
    coordSet(kind, i);
    for (let j = 0; j < 6; j++) {
      for (let k = 0; k < 3; k++) {
        if (isCorner) cornerMultiplyFace(j); else edgeMultiplyFace(j);
        table[i * 18 + j * 3 + k] = coordGet(kind) as u32;
      }
      if (isCorner) cornerMultiplyFace(j); else edgeMultiplyFace(j);
    }
  }
  return table;
}

// One BFS queue shared by every table build (the largest BFS, the joint
// twist x flip table, has 2187 * 2048 states); under the stub runtime a
// fresh queue per build would leak permanently.
const bfsQueue = new Int32Array(2187 * 2048);

// Exact distance-to-seed over a product coordinate (c1 x c2) whose halves
// have independent move tables: state = c1 * n2 + c2.
function bfsPrune2(n1: i32, n2: i32, tab1: Uint32Array, tab2: Uint32Array, seed: i32): Uint8Array {
  const size = n1 * n2;
  const dist = new Uint8Array(size).fill(255);
  dist[seed] = 0;
  const queue = bfsQueue;
  let qh = 0, qt = 0;
  queue[qt++] = seed;
  while (qh < qt) {
    const s = queue[qh++];
    const d = dist[s] + 1;
    const c1 = s / n2, c2 = s - c1 * n2;
    const b1 = c1 * 18, b2 = c2 * 18;
    for (let m = 0; m < 18; m++) {
      const j = unchecked(tab1[b1 + m]) * n2 + unchecked(tab2[b2 + m]);
      if (dist[j] === 255) { dist[j] = d as u8; queue[qt++] = j; }
    }
  }
  return dist;
}

// Exact distance-to-seed over one coordinate with its own move table.
function bfsPrune1(size: i32, tab: Uint32Array, moves: Int32Array, seed: i32): Uint8Array {
  const dist = new Uint8Array(size).fill(255);
  dist[seed] = 0;
  const queue = bfsQueue;
  let qh = 0, qt = 0;
  queue[qt++] = seed;
  while (qh < qt) {
    const s = queue[qh++];
    const d = dist[s] + 1;
    const b = s * 18;
    for (let k = 0; k < moves.length; k++) {
      const j = unchecked(tab[b + moves[k]]);
      if (dist[j] === 255) { dist[j] = d as u8; queue[qt++] = j; }
    }
  }
  return dist;
}

function slicePermNext(perm: i32, m: i32): i32 {
  return unchecked(mFRtoBR[(SLICE_SOLVED * 24 + perm) * 18 + m]) % 24;
}
// Corner-permutation parity after move m: quarter turns flip it, half not.
@inline function parityAfter(parity: i32, m: i32): i32 {
  return parity ^ (m % 3 === 1 ? 0 : 1);
}

// Phase-2 pruning over (coord x slice-permutation x parity), phase-2 moves
// only. kind selects the coordinate table (URtoDF or URFtoDLF).
function bfsPhase2(kind: i32): Uint8Array {
  const tab = kind === K_URtoDF ? mURtoDF : mURFtoDLF;
  const size = N_URtoDF * 24 * 2;
  const dist = new Uint8Array(size).fill(255);
  dist[0] = 0;
  const queue = bfsQueue;
  let qh = 0, qt = 0;
  queue[qt++] = 0;
  while (qh < qt) {
    const s = queue[qh++];
    const d = dist[s] + 1;
    const parity = s % 2;
    const perm = (s / 2) % 24;
    const c = s / 48;
    for (let k = 0; k < 10; k++) {
      const m = MOVES2[k];
      const j = (unchecked(tab[c * 18 + m]) * 24 + slicePermNext(perm, m)) * 2 + parityAfter(parity, m);
      if (dist[j] === 255) { dist[j] = d as u8; queue[qt++] = j; }
    }
  }
  return dist;
}

// The same (coordinate x slice-permutation x parity) projection, but with
// distances measured over ALL 18 moves instead of subgroup moves only.
// Any completion of the current cube -- phase-1 moves still to come plus
// the phase-2 tail -- moves this projection by one graph step per move,
// so the distance is an admissible lower bound on the total moves still
// needed from any search node, phase 1 included. It refines the plain
// single-coordinate bounds dURF/dFRB, which see only half the state.
function bfsPhase2All(kind: i32): Uint8Array {
  const tab = kind === K_URtoDF ? mURtoDF : mURFtoDLF;
  const size = N_URtoDF * 24 * 2;
  const dist = new Uint8Array(size).fill(255);
  dist[0] = 0;
  const queue = bfsQueue;
  let qh = 0, qt = 0;
  queue[qt++] = 0;
  while (qh < qt) {
    const s = queue[qh++];
    const d = dist[s] + 1;
    const parity = s % 2;
    const perm = (s / 2) % 24;
    const c = s / 48;
    const cb = c * 18;
    for (let m = 0; m < 18; m++) {
      const j = (unchecked(tab[cb + m]) * 24 + slicePermNext(perm, m)) * 2 + parityAfter(parity, m);
      if (dist[j] === 255) { dist[j] = d as u8; queue[qt++] = j; }
    }
  }
  return dist;
}

// Joint phase-2 transition table over the same state index: one lookup per
// move per coordinate instead of three.
function buildJoint(kind: i32): Uint32Array {
  const tab = kind === K_URtoDF ? mURtoDF : mURFtoDLF;
  const size = N_URtoDF * 24 * 2;
  const table = new Uint32Array(size * 10);
  for (let i = 0; i < size; i++) {
    const parity = i % 2;
    const perm = (i / 2) % 24;
    const c = i / 48;
    for (let k = 0; k < 10; k++) {
      const m = MOVES2[k];
      table[i * 10 + k] = ((unchecked(tab[c * 18 + m]) * 24 + slicePermNext(perm, m)) * 2 + parityAfter(parity, m)) as u32;
    }
  }
  return table;
}

export function initTables(): void {
  buildNext();
  mTwist = moveTable(true, K_TWIST, N_TWIST);
  mFlip = moveTable(false, K_FLIP, N_FLIP);
  mFRtoBR = moveTable(false, K_FRtoBR, N_FRtoBR);
  mURFtoDLF = moveTable(true, K_URFtoDLF, N_URFtoDLF);
  mURtoDF = moveTable(false, K_URtoDF, N_URtoDF);
  mURtoUL = moveTable(false, K_URtoUL, N_1320);
  mUBtoDF = moveTable(false, K_UBtoDF, N_1320);
  // Merge URtoUL x UBtoDF -> URtoDF inside the subgroup; -1 on a clash.
  tMerge = new Int32Array(336 * 336);
  const aEP = new Int32Array(12);
  for (let x = 0; x < 336; x++) {
    for (let y = 0; y < 336; y++) {
      coordSet(K_URtoUL, x);
      for (let i = 0; i < 12; i++) aEP[i] = sEP[i];
      coordSet(K_UBtoDF, y);
      let bad = false;
      for (let i = 0; i < 8; i++) {
        if (aEP[i] !== -1) {
          if (sEP[i] !== -1) { bad = true; break; }
          sEP[i] = aEP[i];
        }
      }
      tMerge[x * 336 + y] = bad ? -1 : coordGet(K_URtoDF);
    }
  }
  // Slice-coordinate move table and FRtoBR -> successor-slice table.
  mSlice = new Uint32Array(N_SLICE * 18);
  for (let s = 0; s < N_SLICE; s++)
    for (let m = 0; m < 18; m++) mSlice[s * 18 + m] = (unchecked(mFRtoBR[(s * 24) * 18 + m]) / 24) as u32;
  mSliceNext = new Uint32Array(N_FRtoBR * 18);
  for (let i = 0; i < N_FRtoBR; i++)
    for (let m = 0; m < 18; m++) mSliceNext[i * 18 + m] = (unchecked(mFRtoBR[i * 18 + m]) / 24) as u32;
  // Phase-1 pruning: exact distance to (orientation 0, slice home).
  pSliceTwist = bfsPrune2(N_TWIST, N_SLICE, mTwist, mSlice, SLICE_SOLVED);
  pSliceFlip = bfsPrune2(N_FLIP, N_SLICE, mFlip, mSlice, SLICE_SOLVED);
  // Joint twist*flip distance: exact distance to (flip 0, twist 0).
  pTwistFlip = bfsPrune2(N_FLIP, N_TWIST, mFlip, mTwist, 0);
  // Phase-2 pruning and joint transitions.
  pDA = bfsPhase2(K_URtoDF);
  pDB = bfsPhase2(K_URFtoDLF);
  jA = buildJoint(K_URtoDF);
  jB = buildJoint(K_URFtoDLF);
  // Only the URFtoDLF variant: URtoDF is a subgroup-restricted coordinate
  // (20160 of the 665280 full values), so its move table holds out-of-range
  // entries in non-subgroup slots and cannot drive an all-move BFS.
  pDBall = bfsPhase2All(K_URFtoDLF);
  // Full-move coordinate distances to the phase-2 solved values; their max
  // is an admissible lower bound on the remaining length of any completion.
  const all = new Int32Array(18);
  for (let m = 0; m < 18; m++) all[m] = m;
  dURF = bfsPrune1(N_URFtoDLF, mURFtoDLF, all, 0);
  dFRB = bfsPrune1(N_FRtoBR, mFRtoBR, all, SLICE_SOLVED * 24);
  dUUL = bfsPrune1(N_1320, mURtoUL, all, 0);
  dUBD = bfsPrune1(N_1320, mUBtoDF, all, 0);
  // Exact phase-1 distance ball (v4), over the tables just built.
  buildBall();
  if (ballRadius === BALL_R) buildBall8();
}


// ------------------------------------------------------- distance ball (v4)
// Exact phase-1 distances for every (twist, flip, slice) state within
// BALL_R moves of the phase-1 goal (twist 0, flip 0, slice home), built
// by BFS over the three phase-1 move tables (mTwist, mFlip, mSlice) and
// held in an open-addressing hash: packed key -> exact distance byte.
// The pairwise tables behind dist1() only lower-bound the true phase-1
// distance; inside the ball the exact distance is known, so a phase-1
// node whose remaining depth is at most BALL_R dies the moment its exact
// distance exceeds that depth -- and a node absent from the ball at such
// a depth is dead too, since its distance exceeds BALL_R. The fringe of
// the phase-1 tree, where nearly all nodes live, is exactly the region
// this covers, so the same node budget reaches far deeper decompositions.
const BALL_R = 7;
const BALL_BITS = 25;
const BALL_CAP = 1 << BALL_BITS;
const BALL_MASK: u32 = (BALL_CAP - 1) as u32;
const BALL_EMPTY: u32 = 0xffffffff;
const BALL_MUL: u32 = 0x9e3779b1;
let ballKeys = new Uint32Array(0);
let ballDists = new Uint8Array(0);
let ballCount: i32 = 0;
let ballRadius: i32 = 0;
const ballLayers = new Int32Array(BALL_R + 1);

@inline function ballKey(twist: i32, flip: i32, slice: i32): u32 {
  return ((twist as u32) * 2048 + (flip as u32)) * 495 + (slice as u32);
}
// Slot of `key`, or of the empty slot that would hold it.
@inline function ballSlot(key: u32): i32 {
  let h: u32 = (key * BALL_MUL) >>> (32 - BALL_BITS);
  while (true) {
    const k = unchecked(ballKeys[h]);
    if (k === BALL_EMPTY || k === key) return h as i32;
    h = (h + 1) & BALL_MASK;
  }
}
// Exact phase-1 distance of (flip, twist, slice), or -1 outside the ball.
@inline function ballExact(flip: i32, twist: i32, slice: i32): i32 {
  const key = ballKey(twist, flip, slice);
  const h = ballSlot(key);
  if (unchecked(ballKeys[h]) === BALL_EMPTY) return -1;
  return unchecked(ballDists[h]) as i32;
}

function buildBall(): void {
  ballKeys = new Uint32Array(BALL_CAP);
  for (let i = 0; i < BALL_CAP; i++) ballKeys[i] = BALL_EMPTY;
  ballDists = new Uint8Array(BALL_CAP);
  // The queue only ever holds layers 0..BALL_R-1 (the last layer is
  // inserted into the hash but never expanded), so it stays small.
  let qCap = 1 << 21;
  let queue = new Uint32Array(qCap);
  let qh = 0, qt = 0;
  const seed = ballKey(0, 0, SLICE_SOLVED);
  const sh = ballSlot(seed);
  ballKeys[sh] = seed;
  ballDists[sh] = 0;
  ballCount = 1;
  ballLayers[0] = 1;
  queue[qt++] = seed;
  let d = 0;
  let layerLeft = 1; // unexpanded nodes of the current layer
  let inserted = 0;  // states inserted while expanding the current layer
  let full = false;
  while (qh < qt && !full) {
    const key = queue[qh++];
    const slice = (key % 495) as i32;
    const rem = key / 495;
    const flip = (rem % 2048) as i32;
    const twist = (rem / 2048) as i32;
    const tb = twist * 18, fb = flip * 18, sb = slice * 18;
    for (let m = 0; m < 18; m++) {
      const nk = ballKey(
        unchecked(mTwist[tb + m]) as i32,
        unchecked(mFlip[fb + m]) as i32,
        unchecked(mSlice[sb + m]) as i32);
      const h = ballSlot(nk);
      if (unchecked(ballKeys[h]) === BALL_EMPTY) {
        ballKeys[h] = nk;
        ballDists[h] = (d + 1) as u8;
        ballCount++;
        inserted++;
        if (d + 1 < BALL_R) {
          if (qt === qCap) {
            const nq = new Uint32Array(qCap * 2);
            nq.set(queue);
            queue = nq;
            qCap *= 2;
          }
          queue[qt++] = nk;
        }
        if (ballCount >= BALL_CAP - 64) { full = true; break; }
      }
    }
    if (--layerLeft === 0) {
      ballLayers[d + 1] = inserted;
      inserted = 0;
      d++;
      if (d === BALL_R) break;
      layerLeft = qt - qh;
    }
  }
  ballRadius = full ? d : BALL_R;
}


// ------------------------------------------------------- ball-8 bitset (v6)
// Exact membership for "phase-1 distance <= BALL_R + 1": one bit per
// (twist, flip, slice) key over the whole 2.217B-key space (~277 MB).
// Built by expanding every distance-BALL_R state of the hash ball one
// more move. Lets the search kill a node the moment its remaining
// phase-1 depth is exactly BALL_R + 1 and its true distance exceeds it
// -- the fringe gate that makes layer-15 trees tractable.
let ball8Bits = new Uint32Array(0);
function buildBall8(): void {
  const totalKeys: u32 = 2187 * 2048 * 495;
  ball8Bits = new Uint32Array(16777216);
  for (let h = 0; h < BALL_CAP; h++) {
    const key = unchecked(ballKeys[h]);
    if (key === BALL_EMPTY) continue;
    // Expand EVERY known state (dist <= BALL_R): mark the state itself
    // and all 18 neighbours. The marked set is then exactly
    // {dist <= BALL_R + 1} -- the earlier dist==BALL_R-only expansion
    // missed dist <= BALL_R - 2 states and could prune live branches.
    bloomSet(key);
    const slice = (key % 495) as i32;
    const rem = key / 495;
    const flip = (rem % 2048) as i32;
    const twist = (rem / 2048) as i32;
    const tb = twist * 18, fb = flip * 18, sb = slice * 18;
    for (let m = 0; m < 18; m++) {
      const nk = ballKey(
        unchecked(mTwist[tb + m]) as i32,
        unchecked(mFlip[fb + m]) as i32,
        unchecked(mSlice[sb + m]) as i32);
      bloomSet(nk);
    }
  }
}
const BLOOM_MASK: u32 = 0x1FFFFFFF; // 2^29 - 1
@inline function bloomMix(key: u32): u32 {
  let h = key ^ (key >> 16);
  h = h * 0x7FEB352D;
  h = h ^ (h >> 15);
  return h;
}
@inline function bloomSet(key: u32): void {
  const h1 = bloomMix(key);
  const h2 = bloomMix(h1 ^ 0x9E3779B9) | 1;
  let idx = h1 & BLOOM_MASK;
  ball8Bits[idx >> 5] |= (1 as u32) << (idx & 31);
  idx = (h1 + h2) & BLOOM_MASK;
  ball8Bits[idx >> 5] |= (1 as u32) << (idx & 31);
  idx = (h1 + h2 + h2) & BLOOM_MASK;
  ball8Bits[idx >> 5] |= (1 as u32) << (idx & 31);
}
@inline function ball8Has(flip: i32, twist: i32, slice: i32): bool {
  const key = ballKey(twist, flip, slice);
  const h1 = bloomMix(key);
  const h2 = bloomMix(h1 ^ 0x9E3779B9) | 1;
  let idx = h1 & BLOOM_MASK;
  if ((unchecked(ball8Bits[idx >> 5]) >> (idx & 31)) % 2 === 0) return false;
  idx = (h1 + h2) & BLOOM_MASK;
  if ((unchecked(ball8Bits[idx >> 5]) >> (idx & 31)) % 2 === 0) return false;
  idx = (h1 + h2 + h2) & BLOOM_MASK;
  return (unchecked(ball8Bits[idx >> 5]) >> (idx & 31)) % 2 === 1;
}
export function ball8Ready(): i32 { return ball8Bits.length > 0 ? 1 : 0; }

export function ballSize(): i32 { return ballCount; }
export function ballLayerCount(d: i32): i32 { return ballLayers[d]; }
export function ballRadiusBuilt(): i32 { return ballRadius; }

// ---------------------------------------------------------------- the search
const inBuf = new Uint8Array(40);
const outBuf = new Uint8Array(64);
export function inputPtr(): usize { return inBuf.dataStart; }
export function outputPtr(): usize { return outBuf.dataStart; }

const path = new Int32Array(64);
const bestPath = new Int32Array(64);
let gBestLen = 0;
let gBudget = 0;
let gSpent = 0;
let gStop = false;
let gChunkLo = 0, gChunkHi = 18; // depth-0 move window (lockstep chunks)
let gNodes: i32 = 0;
export function lastNodes(): i32 { return gNodes; }

@inline function dist1(flip: i32, twist: i32, slice: i32): i32 {
  let h = unchecked(pSliceFlip[N_SLICE * flip + slice]) as i32;
  const y = unchecked(pSliceTwist[N_SLICE * twist + slice]) as i32;
  if (y > h) h = y;
  const z = unchecked(pTwistFlip[flip * N_TWIST + twist]) as i32;
  if (z > h) h = z;
  return h;
}
// Lower bound on the moves still needed from a search node: the max of
// four single-coordinate distances, each a BFS over ALL 18 moves, so any
// completion (phase-1 moves plus phase-2 moves) reduces it by at most
// one per move and depth + bound is a true lower bound on the total.
// The joint phase-2 tables (pDA/pDB) are BFS over subgroup moves only;
// a non-subgroup move can cut them by more than one, so they are valid
// bounds only at subgroup endpoints (startPhase2), never here.
@inline function d2lb(urftodlf: i32, frtobr: i32, urtoul: i32, ubtodf: i32, parity: i32): i32 {
  let h = unchecked(dURF[urftodlf]) as i32;
  const a = unchecked(dFRB[frtobr]) as i32; if (a > h) h = a;
  const b = unchecked(dUUL[urtoul]) as i32; if (b > h) h = b;
  const c = unchecked(dUBD[ubtodf]) as i32; if (c > h) h = c;
  const sperm = frtobr % 24;
  const y = unchecked(pDBall[(urftodlf * 24 + sperm) * 2 + parity]) as i32; if (y > h) h = y;
  return h;
}

function phase2(depth: i32, togo: i32, ja: i32, jb: i32, last: i32): bool {
  if (++gSpent > gBudget) { gStop = true; return false; }
  const da = unchecked(pDA[ja]) as i32, db = unchecked(pDB[jb]) as i32;
  const h = da > db ? da : db;
  if (togo === 0) return h === 0;
  if (h > togo) return false;
  const off = NEXT2_OFF[last], cnt = NEXT2_CNT[last];
  for (let k = 0; k < cnt; k++) {
    const mi = NEXT2_FLAT[off + k];
    path[depth] = MOVES2[mi];
    if (phase2(depth + 1, togo - 1, unchecked(jA[ja * 10 + mi]) as i32, unchecked(jB[jb * 10 + mi]) as i32, MOVES2[mi] / 3)) return true;
    if (gStop) return false;
  }
  return false;
}

function startPhase2(d1: i32, urftodlf: i32, frtobr: i32, parity: i32, urtoul: i32, ubtodf: i32): void {
  const sperm = frtobr % 24;
  const urtodf = tMerge[urtoul * 336 + ubtodf];
  if (urtodf < 0) return; // parity mismatch (cannot happen for valid states)
  const ja = (urtodf * 24 + sperm) * 2 + parity;
  const jb = (urftodlf * 24 + sperm) * 2 + parity;
  const da = unchecked(pDA[ja]) as i32, db = unchecked(pDB[jb]) as i32;
  const d2min = da > db ? da : db;
  const last = d1 === 0 ? 6 : path[d1 - 1] / 3;
  for (let d2 = d2min; d1 + d2 < gBestLen; d2++) {
    if (phase2(d1, d2, ja, jb, last)) {
      for (let i = 0; i < d1 + d2; i++) bestPath[i] = path[i];
      gBestLen = d1 + d2;
      return;
    }
    if (gStop) return;
  }
}

function phase1(depth: i32, togo: i32, flip: i32, twist: i32, frtobr: i32, slice: i32,
  urftodlf: i32, urtoul: i32, ubtodf: i32, parity: i32, last: i32): void {
  if (++gSpent > gBudget) { gStop = true; return; }
  if (togo === 0) {
    if (dist1(flip, twist, slice) === 0 && (depth === 0 || IN_MOVES2[path[depth - 1]] === 0))
      startPhase2(depth, urftodlf, frtobr, parity, urtoul, ubtodf);
    return;
  }
  if (dist1(flip, twist, slice) > togo) return;
  if (togo <= BALL_R) {
    const bd = ballExact(flip, twist, slice);
    if (bd < 0) { if (togo <= ballRadius) return; }
    else if (bd > togo) return;
  }
  if (togo === BALL_R + 1 && ball8Bits.length > 0) {
    if (!ball8Has(flip, twist, slice)) return;
  }
  if (depth + d2lb(urftodlf, frtobr, urtoul, ubtodf, parity) >= gBestLen) return;
  const off = NEXT1_OFF[last], cnt = NEXT1_CNT[last];
  for (let k = 0; k < cnt; k++) {
    if (depth === 0 && (k < gChunkLo || k >= gChunkHi)) continue;
    const m = NEXT1_FLAT[off + k];
    path[depth] = m;
    const nf = unchecked(mFRtoBR[frtobr * 18 + m]) as i32;
    phase1(depth + 1, togo - 1,
      unchecked(mFlip[flip * 18 + m]) as i32,
      unchecked(mTwist[twist * 18 + m]) as i32,
      nf,
      unchecked(mSliceNext[frtobr * 18 + m]) as i32,
      unchecked(mURFtoDLF[urftodlf * 18 + m]) as i32,
      unchecked(mURtoUL[urtoul * 18 + m]) as i32,
      unchecked(mUBtoDF[ubtodf * 18 + m]) as i32,
      parityAfter(parity, m),
      m / 3);
    if (gStop) return;
  }
}

function cornerParityOfInput(): i32 {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (sCP[j] > sCP[i]) s++;
  return s % 2;
}

export function lastStopped(): i32 { return gStop ? 1 : 0; }

// One frame's improving search on the cubie in the input buffer, phase-1
// lengths restricted to [startD1, maxD1]. Explores those lengths upward;
// returns the best total length found (< lengthBound) or -1, with the
// moves in the output buffer.
export function solveFrame(budget: i32, lengthBound: i32, startD1: i32, maxD1: i32, chunkLo: i32, chunkHi: i32): i32 {
  for (let i = 0; i < 8; i++) { sCP[i] = inBuf[i]; sCO[i] = inBuf[8 + i]; }
  for (let i = 0; i < 12; i++) { sEP[i] = inBuf[16 + i]; sEO[i] = inBuf[28 + i]; }
  const flip0 = coordGet(K_FLIP), twist0 = coordGet(K_TWIST);
  const frtobr0 = coordGet(K_FRtoBR), slice0 = frtobr0 / 24;
  const parity0 = cornerParityOfInput();
  const urftodlf0 = coordGet(K_URFtoDLF), urtoul0 = coordGet(K_URtoUL), ubtodf0 = coordGet(K_UBtoDF);
  gBestLen = lengthBound;
  gBudget = budget;
  gSpent = 0;
  gStop = false;
  gChunkLo = chunkLo;
  gChunkHi = chunkHi;
  const d1min = dist1(flip0, twist0, slice0);
  const d1start = d1min > startD1 ? d1min : startD1;
  for (let d1 = d1start; d1 <= maxD1 && d1 < gBestLen && !gStop; d1++) {
    phase1(0, d1, flip0, twist0, frtobr0, slice0, urftodlf0, urtoul0, ubtodf0, parity0, 6);
    if (gBestLen <= 14) break;
  }
  gNodes = gSpent < budget ? gSpent : budget;
  if (gBestLen === lengthBound) return -1;
  for (let i = 0; i < gBestLen; i++) outBuf[i] = bestPath[i] as u8;
  return gBestLen;
}


// ------------------------------------------------- set-target phase 2 (v6)
// Sandwich tails: phase 2 no longer has to end at the solved cube. It may
// end at any of a set of seed states (given by their phase-2 projection
// indices), after which a fixed short tail of arbitrary moves -- supplied
// per seed -- finishes the cube. Pruning tables are multi-seed BFS
// distances in the two projection spaces, built over the joint transition
// tables jA / jB.
const SET_N: i32 = 20160 * 24 * 2;
let pSetA = new Uint8Array(0);
let pSetB = new Uint8Array(0);
const seedPairIdx = new Map<i64, i32>();
const seedJaBuf = new Int32Array(4096);
const seedJbBuf = new Int32Array(4096);
const tailBuf = new Int32Array(4096 * 16);
let gTailLen: i32 = 0;
let hitSeed: i32 = -1;
export function seedJaPtr(): usize { return seedJaBuf.dataStart; }
export function seedJbPtr(): usize { return seedJbBuf.dataStart; }
export function tailPtr(): usize { return tailBuf.dataStart; }

export function projJa(): i32 {
  for (let i = 0; i < 8; i++) { sCP[i] = inBuf[i]; sCO[i] = inBuf[8 + i]; }
  for (let i = 0; i < 12; i++) { sEP[i] = inBuf[16 + i]; sEO[i] = inBuf[28 + i]; }
  const frtobr0 = coordGet(K_FRtoBR);
  const sperm = frtobr0 % 24;
  const urtodf = tMerge[coordGet(K_URtoUL) * 336 + coordGet(K_UBtoDF)];
  if (urtodf < 0) return -1;
  return (urtodf * 24 + sperm) * 2 + cornerParityOfInput();
}
export function projJb(): i32 {
  for (let i = 0; i < 8; i++) { sCP[i] = inBuf[i]; sCO[i] = inBuf[8 + i]; }
  for (let i = 0; i < 12; i++) { sEP[i] = inBuf[16 + i]; sEO[i] = inBuf[28 + i]; }
  const frtobr0 = coordGet(K_FRtoBR);
  const sperm = frtobr0 % 24;
  return (coordGet(K_URFtoDLF) * 24 + sperm) * 2 + cornerParityOfInput();
}

function bfsSet(tab: Uint8Array, joint: Uint32Array, seeds: Int32Array, nSeeds: i32): void {
  const queue = bfsQueue;
  let qh = 0, qt = 0;
  for (let i = 0; i < nSeeds; i++) {
    const s = seeds[i];
    if (tab[s] !== 0) { tab[s] = 0; queue[qt++] = s; }
  }
  while (qh < qt) {
    const s = queue[qh++];
    const d = tab[s] + 1;
    for (let k = 0; k < 10; k++) {
      const j = unchecked(joint[s * 10 + k]) as i32;
      if (tab[j] === 255) { tab[j] = d as u8; queue[qt++] = j; }
    }
  }
}
export function buildSetTables(nSeeds: i32, tailLen: i32): void {
  gTailLen = tailLen;
  pSetA = new Uint8Array(SET_N).fill(255);
  pSetB = new Uint8Array(SET_N).fill(255);
  seedPairIdx.clear();
  for (let i = 0; i < nSeeds; i++) {
    const ja = seedJaBuf[i], jb = seedJbBuf[i];
    seedPairIdx.set((ja as i64) * 967680 + (jb as i64), i);
  }
  bfsSet(pSetA, jA, seedJaBuf, nSeeds);
  bfsSet(pSetB, jB, seedJbBuf, nSeeds);
}

function phase2Set(depth: i32, togo: i32, ja: i32, jb: i32, last: i32): bool {
  if (++gSpent > gBudget) { gStop = true; return false; }
  const da = unchecked(pSetA[ja]) as i32, db = unchecked(pSetB[jb]) as i32;
  const h = da > db ? da : db;
  if (togo === 0) {
    if (h !== 0) return false;
    const key = (ja as i64) * 967680 + (jb as i64);
    if (!seedPairIdx.has(key)) return false;
    hitSeed = seedPairIdx.get(key);
    return true;
  }
  if (h > togo) return false;
  const off = NEXT2_OFF[last], cnt = NEXT2_CNT[last];
  for (let k = 0; k < cnt; k++) {
    const mi = NEXT2_FLAT[off + k];
    path[depth] = MOVES2[mi];
    if (phase2Set(depth + 1, togo - 1, unchecked(jA[ja * 10 + mi]) as i32, unchecked(jB[jb * 10 + mi]) as i32, MOVES2[mi] / 3)) return true;
    if (gStop) return false;
  }
  return false;
}

function startPhase2Set(d1: i32, urftodlf: i32, frtobr: i32, parity: i32, urtoul: i32, ubtodf: i32): void {
  const sperm = frtobr % 24;
  const urtodf = tMerge[urtoul * 336 + ubtodf];
  if (urtodf < 0) return;
  const ja = (urtodf * 24 + sperm) * 2 + parity;
  const jb = (urftodlf * 24 + sperm) * 2 + parity;
  const da = unchecked(pSetA[ja]) as i32, db = unchecked(pSetB[jb]) as i32;
  const d2min = da > db ? da : db;
  const last = d1 === 0 ? 6 : path[d1 - 1] / 3;
  for (let d2 = d2min; d1 + d2 + gTailLen < gBestLen; d2++) {
    hitSeed = -1;
    if (phase2Set(d1, d2, ja, jb, last)) {
      for (let i = 0; i < d1 + d2; i++) bestPath[i] = path[i];
      for (let t = 0; t < gTailLen; t++) bestPath[d1 + d2 + t] = tailBuf[hitSeed * 16 + t];
      gBestLen = d1 + d2 + gTailLen;
      return;
    }
    if (gStop) return;
  }
}

function phase1Set(depth: i32, togo: i32, flip: i32, twist: i32, frtobr: i32, slice: i32,
  urftodlf: i32, urtoul: i32, ubtodf: i32, parity: i32, last: i32): void {
  if (++gSpent > gBudget) { gStop = true; return; }
  if (togo === 0) {
    if (dist1(flip, twist, slice) === 0 && (depth === 0 || IN_MOVES2[path[depth - 1]] === 0))
      startPhase2Set(depth, urftodlf, frtobr, parity, urtoul, ubtodf);
    return;
  }
  if (dist1(flip, twist, slice) > togo) return;
  if (togo <= BALL_R) {
    const bd = ballExact(flip, twist, slice);
    if (bd < 0) { if (togo <= ballRadius) return; }
    else if (bd > togo) return;
  }
  if (togo === BALL_R + 1 && ball8Bits.length > 0) {
    if (!ball8Has(flip, twist, slice)) return;
  }
  if (depth + d2lb(urftodlf, frtobr, urtoul, ubtodf, parity) >= gBestLen) return;
  const off = NEXT1_OFF[last], cnt = NEXT1_CNT[last];
  for (let k = 0; k < cnt; k++) {
    if (depth === 0 && (k < gChunkLo || k >= gChunkHi)) continue;
    const m = NEXT1_FLAT[off + k];
    path[depth] = m;
    const nf = unchecked(mFRtoBR[frtobr * 18 + m]) as i32;
    phase1Set(depth + 1, togo - 1,
      unchecked(mFlip[flip * 18 + m]) as i32,
      unchecked(mTwist[twist * 18 + m]) as i32,
      nf,
      unchecked(mSliceNext[frtobr * 18 + m]) as i32,
      unchecked(mURFtoDLF[urftodlf * 18 + m]) as i32,
      unchecked(mURtoUL[urtoul * 18 + m]) as i32,
      unchecked(mUBtoDF[ubtodf * 18 + m]) as i32,
      parityAfter(parity, m),
      m / 3);
    if (gStop) return;
  }
}

export function solveFrameSet(budget: i32, lengthBound: i32, startD1: i32, maxD1: i32, chunkLo: i32, chunkHi: i32): i32 {
  for (let i = 0; i < 8; i++) { sCP[i] = inBuf[i]; sCO[i] = inBuf[8 + i]; }
  for (let i = 0; i < 12; i++) { sEP[i] = inBuf[16 + i]; sEO[i] = inBuf[28 + i]; }
  const flip0 = coordGet(K_FLIP), twist0 = coordGet(K_TWIST);
  const frtobr0 = coordGet(K_FRtoBR), slice0 = frtobr0 / 24;
  const parity0 = cornerParityOfInput();
  const urftodlf0 = coordGet(K_URFtoDLF), urtoul0 = coordGet(K_URtoUL), ubtodf0 = coordGet(K_UBtoDF);
  gBestLen = lengthBound;
  gBudget = budget;
  gSpent = 0;
  gStop = false;
  gChunkLo = chunkLo;
  gChunkHi = chunkHi;
  const d1min = dist1(flip0, twist0, slice0);
  const d1start = d1min > startD1 ? d1min : startD1;
  for (let d1 = d1start; d1 <= maxD1 && d1 < gBestLen && !gStop; d1++) {
    phase1Set(0, d1, flip0, twist0, frtobr0, slice0, urftodlf0, urtoul0, ubtodf0, parity0, 6);
  }
  gNodes = gSpent < budget ? gSpent : budget;
  if (gBestLen === lengthBound) return -1;
  for (let i = 0; i < gBestLen; i++) outBuf[i] = bestPath[i] as u8;
  return gBestLen;
}
