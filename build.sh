#!/bin/sh
set -e
cd "$(dirname "$0")"
CERT="${CERT_MIN_RUN:-24}"
gcc -O3 -march=x86-64-v3 -flto -fno-plt -fvisibility=hidden -fno-semantic-interposition -fPIC -shared -I/usr/include/node \
  -DCERT_MIN_RUN="$CERT" \
  -o diff.node addon.c diff.c
strip diff.node
ls -l diff.node
