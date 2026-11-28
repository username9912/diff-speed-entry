// Driver for the Diff Speed entry. The harness runs `node /bot/main.ts`.
// Hot path: native N-API addon (diff.node, x86-64-v3) mmaps cases.json,
// diffs every case in C, and returns answers.json bytes. No JSON.parse
// in JS on this path.
// Fallback: if the CPU has no AVX2 or the addon fails to load or run,
// the exact JS implementation in solve.js answers every case, so the
// gate still passes at JS speed instead of failing to run.

import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createRequire } from 'node:module';
import { setFlagsFromString } from 'node:v8';

setFlagsFromString('--no-incremental-marking');

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const inputPath = join(INPUT_DIR, 'cases.json');
const outputPath = join(OUTPUT_DIR, 'answers.json');

type NativeAddon = {
  solveCases: (buf: Buffer) => Buffer;
  solveCasesFile?: (path: string) => Buffer;
  hasAvx2?: boolean;
};

let native: NativeAddon | null = null;
try {
  const cpu = readFileSync('/proc/cpuinfo', 'utf8');
  if (cpu.includes('avx2')) {
    const require2 = createRequire(import.meta.url);
    const loaded = require2('./diff.node') as NativeAddon;
    if (loaded && loaded.hasAvx2 !== false && typeof loaded.solveCases === 'function') {
      native = loaded;
    }
  }
} catch {
  native = null;
}

let done = false;
if (native) {
  try {
    let out: Buffer;
    if (typeof native.solveCasesFile === 'function') {
      out = native.solveCasesFile(inputPath);
    } else {
      out = native.solveCases(readFileSync(inputPath));
    }
    writeFileSync(outputPath, out);
    done = true;
  } catch {
    done = false;
  }
}

if (done) {
  process.exit(0);
} else {
  const { run } = (await import(new URL('./solve.js', import.meta.url).href)) as {
    run: (input: unknown) => unknown;
  };
  const cases = JSON.parse(readFileSync(inputPath, 'utf8')) as { id: string; input: unknown }[];
  const answers: unknown[] = [];
  for (const c of cases) answers.push(run(c.input));
  writeFileSync(outputPath, JSON.stringify(answers));
}
