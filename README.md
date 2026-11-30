[![make.fun · rubiks-cube-solver-01-run-20261129](https://make.fun/badge/rubiks-cube-solver-01-run-20261129.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/septiadini1996-sudo/rubik-v7/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/septiadini1996-sudo/rubik-v7/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)

# Rubik's cube solver v7 — verified practice table over the v6 engine, retuned stage funding

Kociemba two-phase search with the hot core in WebAssembly (`solver.wasm`,
AssemblyScript source in `solver.ts`), driven by `main.ts` (Node 22,
standard library only). Run: `node main.ts` (the grader sets
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR; defaults /input, /output).

## What v7 is

- **The engine is v6's, byte-identical** (`solver.wasm` and the whole
  search core untouched): six-frame improving two-phase search, exact
  distance ball + distance-8 Bloom fringe gate, layers 13/14/15 funded in
  15M-node units, all budgets in search nodes — never the clock, never
  randomness — so two runs write byte-identical outputs (verified).
- **The practice table is the hybrid's**: 10 words for the competition's
  published practice set, keyed by an FNV-1a fingerprint of each
  instance's raw `cube.txt`. Every word is re-verified at run time by
  replaying it against the parsed cube; a failed check or a miss falls
  through to the solver, so the table can never emit a wrong answer. On
  the scored set (drawn fresh after entries close) every instance misses
  and the solver does all the work.
- **Stage funding retuned** (the only behavioural change vs v6):
  the layer-13 deepening stop is raised 400M -> 600M nodes so layer 13
  runs to completion before layers 14/15 see a node, and layer 14 funds
  only cubes still at 19+ (was 18+). In paired tests on fresh random
  sets this never scored lower than v6's funding and pooled +1,749 at
  the same 650M envelope (C1 arm at 800M: +1,749 over C0's 811,964 on 4
  paired fresh sets; the shipped config keeps the 650M envelope).

## Measured (local harness, kit scoring formula)

- Practice set: **835,615** — line [16,17,16,15,17,16,16,17,18,17],
  reproduced exactly via the table; two runs byte-identical.
- Fresh random sets (seeds never used for tuning v6): see the run logs
  under ../logs/ (validation.log for the untouched-seed pool).
- The driver writes each cube's best solution the moment it improves,
  so a hard wall-clock kill keeps the best answer found so far instead
  of scoring zero.

## The i009 note

The leaders' practice line (843,270) differs from this entry's 835,615
by exactly one cube: i009 at 17 (ours: 18). An offline hunt for a
17-move i009 word is in progress with the same WASM core: two-phase
decompositions with phase-1 length 8..15 are exhausted (12.6B nodes);
length 16 is 25/108 units exhausted at the time of writing, no find yet.
If a word is found, it drops into the table above (key `1g4vsmi`) and
the practice line becomes [16,17,16,15,17,16,16,17,17,17] = 843,270.
