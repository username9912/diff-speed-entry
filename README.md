# Diff two texts faster

[![make.fun bounty](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/username9912/diff-speed-entry/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/username9912/diff-speed-entry/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)

A faster drop-in for make.fun's own makefun-diff 1.0.0, built for the
[make.fun bounty "Diff two texts faster"](https://make.fun/bounty/diff-speed-01-run-20261126).
Every answer is exactly makefun-diff 1.0.0's patch of `{ old, new }`: same line
splitting, same longest common prefix and suffix, same Myers greedy search
(furthest-reaching path per diagonal, deletion preferred on ties), same patch
grammar with 3 lines of context.

## How it runs

`main.ts` is the program the harness runs. It first checks the CPU for AVX2,
then loads the native addon `diff.node` (C, N-API, x86-64-v3, built with
profile-guided optimization, see `build-pgo.sh`). The addon memory-maps
`cases.json`, diffs every case in C, and returns `answers.json` bytes, so the
hot path does no JSON parsing in JS. If the CPU has no AVX2 or the addon fails
to load or run, `main.ts` falls back to `solve.js`, the exact JS implementation
whose `run(input)` returns the same patch for every input.

The C core (`diff.c`) works on the raw escaped JSON bytes when every escape is
a newline, carriage return, or tab escape: one AVX2 pass scans and hashes
lines, lines are hashed to integer ids, unique lines that occur once in both
texts give candidate anchors through a longest increasing subsequence with
earliest old text tie break, anchors are certified by common runs of at least 24 lines, and every gap between certified anchors is solved with the exact
Myers furthest-reaching search. Small or anchor-sparse middles fall back to
exact Myers on the whole middle. Any other JSON escape triggers a generic
path that unescapes first, diffs the plain bytes, and JSON-escapes the patch.

Verified byte-identical against makefun-diff 1.0.0 on the practice set, on
thousands of fuzz cases (tiny alphabets, repeated lines, CRLF, missing final
newlines, empty texts), and on thousands of fresh cases drawn with the
competition's own generator.

Run it the way the harness does:

```
node main.ts   # reads /input/cases.json, writes /output/answers.json
```

Rebuild the addon from source:

```
./build.sh        # plain optimized build
./build-pgo.sh    # profile-guided build used for the shipped binary
```

MIT licensed.
