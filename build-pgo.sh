#!/bin/sh
# Two stage PGO build. Stage 1 builds an instrumented diff.node, runs the
# practice + generator training workload through Node, stage 2 rebuilds
# with profile data. Run from this folder. Requires node, the kit
# practice cases, and pgo-cases.json (node gen-cases.mjs).
set -e
cd "$(dirname "$0")"
CERT="${CERT_MIN_RUN:-24}"
FLAGS="-O3 -march=x86-64-v3 -flto -fno-plt -fvisibility=hidden -fno-semantic-interposition -fPIC -shared -I/usr/include/node -DCERT_MIN_RUN=$CERT"
rm -rf /tmp/diff-pgo-profile
mkdir -p /tmp/diff-pgo-profile
gcc $FLAGS -fprofile-generate=/tmp/diff-pgo-profile -o diff.node addon.c diff.c
node -e "const fs=require('fs');const n=require('./diff.node');const raw=fs.readFileSync('../diff-speed-01-run-20261126-kit/diff-speed-01-run-20261126-kit/practice/input/cases.json');const gen=fs.readFileSync('./pgo-cases.json');for(let i=0;i<15;i++){n.solveCases(raw);n.solveCases(gen);}for(let i=0;i<200;i++)n.diff(Buffer.from('a\\nb\\nc\\nx\\n'.repeat(50)),Buffer.from('a\\nB\\nc\\nx\\ny\\n'.repeat(50)));"
gcc $FLAGS -fprofile-use=/tmp/diff-pgo-profile -fprofile-correction -o diff.node addon.c diff.c
strip diff.node
ls -l diff.node
