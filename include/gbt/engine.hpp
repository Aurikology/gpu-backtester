#pragma once
// Sweep engines: run every parameter variant over every session and summarise each
// variant. Four backends, slowest to fastest, so each speed-up can be measured:
//
//   Cpu1      one CPU thread, the reference everything else is checked against
//   CpuN      std::thread pool, one contiguous block of variants per thread
//   GpuNaive  one GPU thread per (variant, session); every thread reads its bars
//             from global memory
//   GpuShared one GPU block per (session, 256 variants); the block stages that
//             session's bars in shared memory once and every thread reuses them

#include <memory>
#include <string>
#include <vector>

#include "gbt/data.hpp"
#include "gbt/strategy.hpp"

namespace gbt {

class Timeline;  // profiler.hpp

// Reused state for several GPU sweeps in one process (walk-forward runs one per window). Holds
// the variant order of the last grid (reused when the next grid is byte-identical) and grow-only
// device buffers, so later sweeps skip the sort, the grid upload and every alloc/free. Bars and
// sessions are still uploaded each sweep. Results are bit-identical with or without one.
// Not thread-safe: one workspace per sweeping thread.
class SweepWorkspace {
 public:
  SweepWorkspace();
  ~SweepWorkspace();  // frees the device buffers
  SweepWorkspace(const SweepWorkspace&) = delete;
  SweepWorkspace& operator=(const SweepWorkspace&) = delete;
  struct Impl;
  std::unique_ptr<Impl> impl;
};

enum class Backend { Cpu1, CpuN, GpuNaive, GpuShared };
Backend parse_backend(const std::string& name);
const char* backend_name(Backend b);
bool gpu_available();  // false in a CPU-only build or with no device

struct VariantResult {
  Metrics in_sample;      // sessions before the split date
  Metrics out_of_sample;  // sessions after it, never used for ranking
};

struct SweepOptions {
  Backend backend = Backend::GpuShared;
  double oos_fraction = 0.3;  // last 30% of sessions are held out
  int threads = 0;            // CpuN: 0 = hardware concurrency
  int block_size = 0;         // GPU threads per block; 0 = per-kernel default (kSharedScanBlock
                              // for the shared scan, kDefaultBlock otherwise)
  size_t max_batch_bytes = size_t(1) << 30;  // GPU result buffer per batch
  // GpuShared: run variants in an order where neighbouring lanes take the same branches
  // (bias filter outermost, targets innermost), then return results in the caller's order.
  bool sort_variants = true;
  // GpuShared: simulate with the single-loop simulate_session_fused() instead of the
  // nested-loop simulate_session(). Same bits; the CPU always runs the nested one.
  // Off: measured 0.81x on both grids (results/ab-fused.txt). Kept as an ablation.
  bool fused_loop = false;
  // GpuShared + sort_variants: run each (bias, window, gap, stop) group's entry scan once
  // and manage every variant's trade from it (sim_grouped). Same bits as simulate_session.
  bool share_scan = true;
  // sort_variants: build the order with packed_order() (dense-ranked fields packed into one
  // uint64, integer sort) rather than std::stable_sort over a tuple. Same order, bit for bit.
  bool packed_sort = true;
  Timeline* timeline = nullptr;               // optional profiling
  SweepWorkspace* workspace = nullptr;        // GPU backends: reuse across sweeps (see above)
};

// Index of the first out-of-sample session.
size_t oos_split(size_t num_sessions, double oos_fraction);

std::vector<VariantResult> run_sweep(const BarSeries& bars, const std::vector<Params>& grid,
                                     const SweepOptions& opt);

// GPU entry point (gpu_engine.cu). Not available in CPU-only builds.
std::vector<VariantResult> run_sweep_gpu(const BarSeries& bars, const std::vector<Params>& grid,
                                         const SweepOptions& opt);

// Per-trade R list of one variant, date order (feeds the Lucid simulator).
std::vector<float> trades_of(const BarSeries& bars, const Params& p, size_t first_session = 0,
                             size_t last_session = SIZE_MAX);

// The order the GPU runs variants in (sort_variants): bias, window, gap, stop outer,
// targets inner, so neighbouring lanes take the same branches. order[i] = grid index.
std::vector<uint32_t> divergence_order(const std::vector<Params>& grid);

// The shared-scan launch order: scan groups (bias, window, gap, stop) contiguous, then tp2,
// then tp1 inside each group.
std::vector<uint32_t> scan_group_order(const std::vector<Params>& grid);

// A Params field, for packed_order().
enum class Field { Bias, WinStart, WinLen, MinGap, StopLookback, StopBuf, Tp1, Tp2 };
// The sort keys of divergence_order() and scan_group_order(), outermost first.
extern const std::vector<Field> kDivergenceFields, kScanGroupFields;

// The order std::stable_sort would give with a lexicographic key over `fields`, computed by
// dense-ranking each field (grids have a handful of distinct values per field), packing the
// ranks and the grid index into one uint64 and sorting plain integers. Falls back to the
// comparison sort when the ranks and index don't fit in 64 bits.
std::vector<uint32_t> packed_order(const std::vector<Params>& grid,
                                   const std::vector<Field>& fields);
// Same order by std::stable_sort over a tuple: the reference packed_order() must match.
std::vector<uint32_t> tuple_order(const std::vector<Params>& grid,
                                  const std::vector<Field>& fields);

// Software model of warp divergence for one launch order (no hardware counters needed).
// Lanes are consecutive variants in `order`, `warp` lanes per warp, one warp per
// (session, chunk). Per session, lane costs come from simulate_session<true>:
//   lockstep    a warp costs its slowest lane's scan + manage iterations
//   serialised  a warp costs its longest scan plus, for each distinct entry bar, the
//               longest trade opened on that bar (lanes that enter together run
//               together; a group that enters later waits for the earlier one)
//   useful      sum of every lane's own iterations / warp width
struct DivergenceModel {
  double lockstep = 0, serialised = 0, useful = 0;  // totals over sampled warps
  double useful_scan = 0, useful_manage = 0;        // useful, split by loop
  double efficiency_lockstep() const { return lockstep > 0 ? useful / lockstep : 0; }
  double efficiency_serialised() const { return serialised > 0 ? useful / serialised : 0; }
};
DivergenceModel model_divergence(const BarSeries& bars, const std::vector<Params>& grid,
                                 const std::vector<uint32_t>& order, int warp = 32,
                                 int session_stride = 1, int threads = 0);

// Order-independent fingerprint of a sweep, used to prove two backends agree.
uint64_t checksum(const std::vector<VariantResult>& results);

}  // namespace gbt
