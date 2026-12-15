# Talking points

How to explain this project out loud, from 30 seconds to a full technical interview.
Every number here comes from `results/` and can be regenerated with the commands in the
README.

## The 30-second version

> "I trade Nasdaq futures on paper and wanted to know which version of my rules actually
> works. Testing one rule change over seven years of minute data took seconds; testing
> every combination took hours. So I wrote a backtester in C++ and HIP, AMD's GPU
> language, that runs **152,064 strategy variants over 2,013 trading days in
> under half a second**, 40-50x faster than my 16-thread CPU version, and
> the GPU agrees with the CPU to the last bit. Then I built a Monte Carlo simulator on top
> that tells me my odds of passing a prop-firm evaluation at each position size."

## The 2-minute walkthrough (one sentence per stage)

1. **Data.** 3.4 million one-minute bars become 2,013 New York trading sessions. I wrote the
   daylight-saving conversion by hand and tested its exact switch-over minutes, because a
   one-hour shift silently breaks every intraday rule.
2. **One strategy function, two compilers.** The trading rules are one `__host__ __device__`
   function. The CPU and the GPU run literally the same code, so I can demand bit-identical
   results and catch GPU bugs as test failures instead of as suspicious profits.
3. **Four engines, each measured.** One CPU thread, a 16-thread pool, a naive GPU kernel,
   and a shared-memory GPU kernel. Each step is a hypothesis about where the time goes,
   and the benchmark either confirms it or does not.
4. **The key optimisation.** In the naive kernel every thread fetches its own day's bars
   from global memory: the same bars get re-read once per variant, and neighbouring threads
   read addresses 1.5 KB apart. The shared-memory kernel gives each block one trading day:
   the block copies that day's 390 bars on-chip once and every thread tests a different
   variant against them. Result: 6.7x.
5. **Primitives.** I wrote reduce and scan from warp shuffles up, the same building blocks
   as AMD's rocPRIM, and benchmarked them against hipCUB. My first scan ran at 0.67x
   hipCUB, and I'd predicted that before measuring: reduce-then-scan moves about 3n bytes,
   a single-pass scan moves 2n, so a memory-bound kernel should run at two thirds. Then I
   built the single-pass version (decoupled look-back) and it matched hipCUB, 0.92-1.02x,
   at about 100% of measured bandwidth.
6. **Profiler.** Device-event timing per kernel, exported as a Perfetto timeline, with
   bandwidth judged against a peak I measured (174 GB/s), not the spec sheet. CPU
   hardware counters through `perf_event_open`, which degrade honestly to "unavailable"
   under WSL2 where the PMU is hidden.
7. **Auto-tuner.** A search loop that tries launch configurations and *rejects any whose
   checksum differs from the CPU reference*. Wrong is never fast.
8. **What it told me about trading.** One variant made +184R from 2019 to mid-2024, then
   *lost* 36R on the held-out 2024 to 2026 data. Most top variants stayed positive, but at
   a fraction of their in-sample returns. A deflated Sharpe ratio over all 152,064 trials
   gives that +184R variant 0.00, and no top-15 row reaches 0.95. And the Monte Carlo showed my mechanical rules
   give a 56% pass rate at best, against ~100% for my 312 hand-traded journal trades: the discretion is
   where the edge is, if it survives live trading.

## Questions you will get, and answers

**Does the best strategy actually work?**
I tested that directly with a walk-forward: every year, rank all 152,064 variants on the
previous three years and trade the winner on the next one. Stitched over 2022-2026 the
winners lost 10.5R, while the median variant made 13R; the winner beat the median in only
2 of 5 years. So the search mostly finds noise, and the tool is what showed it. The five
full sweeps take under a second on the GPU in one process and 41 seconds on 16 CPU threads,
with identical tables. Profiling the repeat sweeps showed ~40% of each was redoing the same sort,
upload and allocations, so a reusable workspace keeps them: 1.53x per repeat sweep, same bits.

**Why a GPU for a backtest? Isn't it sequential?**
One backtest is sequential in time, yes: the equity curve is a running sum. But a parameter
sweep is (variants x days) independent simulations, and each day is independent once
positions are flat at the close. That's millions of independent tasks. The sequential
part (the equity curve per variant) runs as one thread per variant afterwards.

**Why HIP and not CUDA?**
HIP is AMD's API, and it is nearly 1:1 with CUDA. On an AMD GPU it compiles with ROCm; on
my NVIDIA laptop GPU, HIP's headers map every call to CUDA at compile time. Same source,
both vendors. The one thing I had to make portable by hand is warp width: NVIDIA warps are
32 lanes, AMD Instinct wavefronts are 64, so no code hard-codes 32.

**How do you know the GPU results are right?**
Three layers. Hand-built sessions with known answers (a stop that's hit on the same bar as
the target must lose). A mirror-image property test: flip every price, longs become shorts,
the R must be identical. And the CPU reference: every GPU configuration must produce the
same checksum over every metric's exact bits. I turned off fused multiply-add on both
compilers so that's achievable.

**What limits the GPU kernel now?**
Two kernels, two different answers. The metrics kernel runs at 90% of measured peak
bandwidth, so it's memory-bound and nearly done. The simulation kernel uses 2% of
bandwidth, so memory isn't the problem: it's branch divergence. Lanes of one warp hold
different parameters and close their trades on different bars, and the warp waits for the
slowest lane.

**So what did you do about the divergence?**
I looked at the grid order first. The bias filter was the innermost loop, so every warp
mixed all three filters, and they disagree on whether the day trades at all, where the
entry can be, even the direction. I sort the variants on the host by the parameters that
decide whether and where a trade opens, leave only the targets varying inside a warp,
and scatter the results back. The kernel got 1.43x faster on both grids with the same
checksum. The host-side sort and unsort cost 15-27 ms, up to a quarter of what they save. Later I replaced
the tuple comparison sort with dense-ranked fields packed into one 64-bit key and a stable LSD
radix sort: 1.35x on the default grid, 1.7x on the large one, tested to give the identical order.
The first version was slower, because the per-field lookups cost more than the sort saved;
reading the 32-byte structs row by row once instead of once per field fixed it.
End to end it's less, 0.57 to 0.48 s, because creating the GPU context costs 0.18-0.28 s per
process, about as much as the kernel itself. I only know that because I made the profiler time
the host side too; at first I'd guessed the sort was 1% and the start-up was 0.2 s.

**What was the biggest speed-up after shared memory?**
Not doing work twice. The hardware counters were locked on my laptop, so I wrote a CPU
model that replays the strategy and counts loop iterations per warp. First I checked it
against a number I'd already measured: it predicted my variant sort at 1.35-1.55x, and
I'd measured 1.43x. Then it showed 62% of the work was the entry scan, and the scan
doesn't depend on the profit targets, so every scan was being run by 11 variants. I
split the strategy into find-entry and manage-trade, proved the two halves equal the
original to the bit, and made each block scan once per group into shared memory and then
manage all of that group's trades. 1.92x on the kernel, same checksums. The first
version was actually 0.71x, because a fixed 20 KB shared array killed occupancy; sizing
it to the block fixed that. Afterwards I re-ran the block size for the new kernel instead of
inheriting the old one's: 256 beat 128 by 5-7%, with the answers unchanged, so only that
kernel's default moved.

**Did anything you tried not work?**
Yes. I thought the nested loops (scan for an entry, then manage the trade) made lanes that
entered on different bars run their trades one after another, so I rewrote the rules as one
loop over bars with a state flag. Bit-identical, same register count, and 19% slower. After
the sort, lanes in a warp mostly enter on the same bar anyway, so the nested version was
already converging, and the single loop pays for both halves every bar. I kept it behind a
flag and wrote the number down, because a measured "no" tells you where the time isn't.

**Walk me through decoupled look-back.**
Each tile of 2,048 elements computes its own sum and publishes it right away as one 64-bit
word, flag plus value, so nobody can read a flag with a stale value. Then it walks
backwards over its predecessors: it adds their published sums until it reaches one that
has published a full prefix, publishes its own full prefix, and writes its output. The trap
is deadlock: if tile 5 spins on tile 4 and tile 4 was never scheduled, it waits forever.
So tiles take their number from an atomic counter when they start, not from blockIdx. A
tile's predecessors are then always already running.

**Why did 16 CPU threads give only 8.3x?**
The laptop CPU has 6 performance cores and 4 efficiency cores. Of its 16 threads, 6 are
hyper-threads sharing a core. And with static partitioning, the slowest core decides when
the job finishes.

**How did you avoid fooling yourself about the trading results?**
The last 30% of days are held out and never used for ranking. Fills are pessimistic: if one
bar touches both the stop and the target, the stop wins, and stops pay a tick of slippage.
The top in-sample variants mostly lost money out of sample, and I report that rather than
hiding it.

**What would you do with an AMD GPU?**
Run the same code on an MI300X through AMD's Developer Cloud, compare wave64 vs my wave32
numbers, and profile with rocprofv3 to check my own profiler's kernel times against AMD's.

**What did you use AI tools for?**
I built it with Claude Code as a pair programmer and used the test suite and the CPU
checksum as the oracle: nothing an agent proposed counted unless it matched the reference.
The auto-tuner is the same idea automated.

## Resume bullets

- Built a C++20/HIP GPU backtesting engine that evaluates 152,064 parameter variants over
  7 years of 1-minute Nasdaq futures data in under 0.5 s, 40-50x a 16-thread
  CPU baseline, with bit-identical CPU/GPU results enforced by tests.
- Raised kernel throughput 6.7x by staging each trading day in shared memory
  and switching to a session-major layout for coalesced writes, then a further 1.43x by
  reordering variants to cut warp divergence and 1.92x by sharing redundant entry scans
  across variants, found with a CPU warp-efficiency model; profiled with a custom Perfetto
  timeline and measured-peak bandwidth reporting.
- Implemented warp-shuffle reduce and a single-pass decoupled look-back scan matching hipCUB
  (0.92-1.02x, ~100% of measured bandwidth); built a GPU Monte Carlo simulator estimating
  prop-firm evaluation pass rates across position sizes.
