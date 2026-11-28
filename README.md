# Diff two texts faster

[![make.fun bounty](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/username9912/diff-speed-entry/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/username9912/diff-speed-entry/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)

A faster drop-in for make.fun's own makefun-diff 1.0.0, built for the
[make.fun bounty "Diff two texts faster"](https://make.fun/bounty/diff-speed-01-run-20261126).
`solve.js` exports `run(input)`, which returns exactly makefun-diff 1.0.0's patch of
`{ old, new }` for every input: same line splitting, same longest common prefix and suffix,
same Myers greedy search (furthest-reaching path per diagonal, deletion preferred on ties),
same patch grammar with 3 lines of context.

The speed comes from doing the identical search with no per-step allocation: lines are
hashed to integer ids once, the search runs on `Int32Array`s (one furthest-x value per
diagonal), each edit count's V array is snapshotted for the backtrack, and the backtrack
replays the same furthest-reaching, deletion-on-tie choice to recover the identical edit
script. Verified byte-identical against makefun-diff 1.0.0 on the practice set, on
thousands of fuzz cases (tiny alphabets, repeated lines, CRLF, missing final newlines,
empty texts), and on fresh cases drawn with the competition's own generator.

Run it the way the harness does:

```
node main.ts   # reads /input/cases.json, writes /output/answers.json
```

MIT licensed.
