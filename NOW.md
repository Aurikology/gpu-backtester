# NOW — gpu-backtester

_Last updated 2026-12-16 (results page)._

## State

- 56 tests in the NVIDIA build (fewer in the CPU-only build CI runs). RTX 4050 via WSL2 `Ubuntu-24.04`.
- **Results page (2026-12-16):** https://aurikology.github.io/gpu-backtester/ shows the walk-forward
  result and a coin-flip simulation of selection bias. `scripts/build_site.py` fills
  `docs/site/index.html` from `results/walkforward-2026-12-14.txt` and fails if the file does not add
  up; `pages.yml` publishes it. The simulation averages +80 R for the best of 152,064 (theory: 80)
  and 0 afterwards.
- **CSV input (2026-12-16):** found by following the README from a fresh clone. `gbt data` read
  `2024-01-02 09:30:00` as the number 2024, kept 0 sessions and exited 0; `sweep` then segfaulted.
  Fields now have to parse whole, offsets are applied, no sessions is an error with the reason, and
  a mistyped flag is an error. The real Dukascopy CSV still imports to the same bytes.
- **Variant sort** (default since 2026-11-27): bias, window, gap, tp2, stop, tp1. `sim_shared`
  352 -> ~250 ms on default, 1,957 -> ~1,390 ms on large; checksums unchanged
  (`a6bb0fa189bff7ee`, `a72cfddb9ccc5ff1`). End to end ~0.5 s, ~35x the 16-thread CPU.
  - sort itself vs grid order: 1.43x (`results/ab-sort.txt`)
  - tp2 ahead of the stop keys: a further 1.0-1.3% (`results/ab-tp2-order.txt`)
- **Shared entry scan (default since 2026-11-27, `sim_grouped`):** scan once per
  (bias, window, gap, stop) group, manage per variant. Kernel 252 -> 131 ms default (1.92x),
  1,400 -> 727 ms large (1.93x), checksums unchanged (`results/ab-shared-scan.txt`). Sweep wall
  0.34-0.45 s default, 1.2 s large. Uses group-major order (the tp2 key only applies with
  `--no-share`).
- **Block 256 for the shared scan (default since 2026-12-14):** one-binary A/B over 64/128/256/512
  (`scripts/ab-block.sh`, `results/ab-block.txt`, AC power): 128.3 -> 122.1 ms default (1.05x),
  710.6 -> 666.9 ms large (1.07x), checksums unchanged at every size. Other kernels keep 128.
  `SweepOptions::block_size = 0` now means per-kernel default; a test covers it.
- **README charts (2026-12-14):** `scripts/plot_readme.py` draws `docs/img/engines-*.svg` (fresh
  full-grid bench, `results/bench-backends-2026-12-14.txt`: 1.8M / 17M / 91M / 1.48B sims/s, warm,
  one checksum) and `docs/img/kernel-*.svg` (370 -> 122 ms, from perf-log + ab-block). Light and dark
  variants via `<picture>`. Re-run it whenever those result files change.
- **Walk-forward (2026-12-14):** `gbt walkforward [--train 3 --test 1]` re-ranks the grid every
  year in one process (`results/walkforward-2026-12-14.txt`). Stitched OOS of the yearly in-sample
  winner: -10.5 R over 774 trades vs +13.0 R for the median variant; winner beat the median in
  2 of 5 years. GPU 0.74-0.94 s for all five sweeps (first 0.27-0.40 s with start-up, then
  0.11-0.13 s each), CPU 16 threads 41 s, tables identical. This is candidate 5 in practice:
  several sweeps in one process pay the GPU context once.
- **Sweep workspace (default in `walkforward` since 2026-12-14):** caller-owned `SweepWorkspace`
  keeps the sort (reused only for a byte-identical grid), the grid on the device and grow-only
  buffers. Windows 2-5: 0.109-0.114 -> 0.072-0.074 s (1.53x); whole walk-forward 0.68-0.80 ->
  0.51-0.60 s; tables identical in all 10 runs (`results/ab-workspace.txt`, old path
  `--no-workspace`). Measured first with `--spans` (`results/walkforward-spans-2026-12-14.txt`).
  Left per re-sweep: kernels ~64 ms, unsort ~4 ms, bars re-upload ~2 ms. 52 tests.
- **Single-loop kernel: 0.81x, kept off** (`--fused`, `results/ab-fused.txt`).
- **Divergence model** `gbt divergence [--explore]`: CPU replay of loop counts per warp. Predicted
  the sort at 1.35-1.55x vs 1.43x measured; predicted tp2-outer at 3.4% vs ~1.2% measured. Ranks
  orders correctly, overstates small gains ~2.5x. Shipped order is ~80% warp-efficient, so even
  perfect packing is worth at most ~1.25x more.
- **Host spans** in the sweep report: GPU context, sort/unsort, alloc/free (`results/sweep-wall-breakdown.txt`).
- Workflow: `scripts/verify.sh` (double check) -> commit -> push both -> ls-remote. Rules in `CLAUDE.md`.

## Where the time goes now (default grid, 2026-12-14, AC, before the block change)

| span | ms | note |
|---|---|---|
| GPU context creation | 170-200 | **now the largest span**, bigger than the kernel; fixed per process |
| `sim_grouped` | ~122 at block 256 (was ~128-139 at 128) | shared scan |
| sort + unsort (host) | ~20 | packed-key radix sort since 2026-12-08 |
| alloc + free buffers | ~17 | |
| upload, `metrics`, download | ~20 | `metrics` at ~90% of measured peak: done |

**Aurik, human-only:** Nsight Compute works under WSL2 but the counters are blocked
(`ERR_NVGPUCTRPERM`). NVIDIA Control Panel (Windows) -> Desktop menu -> Enable Developer
Settings -> Developer -> Manage GPU Performance Counters -> "Allow access to the GPU
performance counters to all users". Needs admin. Then `ncu` gives real warp efficiency, and
the software model can be checked against it.

## Candidates (Aurik ranks)

1. **Run on AMD Developer Cloud** (MI300X): wave64 numbers + rocprofv3. Costs money; price unchecked.
2. **Small ROCm upstream PR** (rocPRIM/hipCUB docs or tests): free, but he writes and sends it.
3. **DONE 2026-11-27 (1.92x), kept for the record:** share the entry scan (measured ceiling ~2x). 62% of useful iterations are the
   entry scan, and the scan never reads tp1/tp2, so each of the 13,824 distinct scans
   (default grid) is repeated by 11 variants. Sharing it removes at most 56.7% of iterations
   (`results/scan-share.txt`; large grid 56.4%). Packing tweaks are capped at ~1.25x, so this is
   the lever. Design: kernel 1, one thread per (session, scan group) -> entry bar, direction,
   entry price, stop, risk; kernel 2, one thread per (session, variant) manages from that entry.
   Bit-identity is checkable (same expressions); host maps variant -> group. The model has
   overstated small gains ~2.5x, so expect less than 2x; measure.
4. **Host overhead:** buffer reuse (21-28 ms). Packed sort key DONE 2026-12-08: 1.35x default /
   1.7x large on the sort span, not "a few ms": ranking 8 fields per variant is most of what is left
   (`results/ab-packed-sort.txt`; old path `--tuple-sort`). Wall time moves within noise on default.
6. **DONE 2026-12-14 (1.53x per re-sweep):** `SweepWorkspace` (see State).
5. **GPU context is now the biggest cost (170-200 ms, kernel ~122 ms).** Only a long-lived
   process avoids it: e.g. `gbt sweep` taking several grids or data files in one run, so the
   context is paid once. Free; measure wall per sweep with 1 vs N sweeps in one process.
