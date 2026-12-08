#include "gbt/engine.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>

#include "gbt/profiler.hpp"

namespace gbt {

Backend parse_backend(const std::string& name) {
  if (name == "cpu1") return Backend::Cpu1;
  if (name == "cpu") return Backend::CpuN;
  if (name == "gpu-naive") return Backend::GpuNaive;
  if (name == "gpu" || name == "gpu-shared") return Backend::GpuShared;
  throw std::invalid_argument("backend must be cpu1, cpu, gpu-naive or gpu");
}

const char* backend_name(Backend b) {
  switch (b) {
    case Backend::Cpu1: return "cpu1";
    case Backend::CpuN: return "cpu";
    case Backend::GpuNaive: return "gpu-naive";
    case Backend::GpuShared: return "gpu";
  }
  return "?";
}

size_t oos_split(size_t num_sessions, double oos_fraction) {
  const double f = std::clamp(oos_fraction, 0.0, 1.0);
  return num_sessions - size_t(double(num_sessions) * f);
}

// One variant over all sessions, in date order. This loop is the CPU reference.
static VariantResult run_variant(const BarSeries& b, const Params& p, size_t split) {
  VariantResult res;
  float eq_is = 0, pk_is = 0, eq_oos = 0, pk_oos = 0;
  const float *o = b.open.data(), *h = b.high.data(), *l = b.low.data(), *c = b.close.data();
  for (size_t s = 0; s < b.sessions.size(); ++s) {
    const size_t i = size_t(b.sessions[s].begin);
    const float r = simulate_session(o + i, h + i, l + i, c + i, p);
    if (s < split) metrics_add(res.in_sample, eq_is, pk_is, r);
    else metrics_add(res.out_of_sample, eq_oos, pk_oos, r);
  }
  return res;
}

static std::vector<VariantResult> run_cpu(const BarSeries& bars, const std::vector<Params>& grid,
                                          const SweepOptions& opt, int threads) {
  const size_t split = oos_split(bars.num_sessions(), opt.oos_fraction);
  std::vector<VariantResult> out(grid.size());
  const double items = double(grid.size()) * double(bars.num_sessions());
  CpuSpan span(opt.timeline, threads == 1 ? "cpu1 sweep" : "cpu sweep", 0, items);
  if (threads <= 1) {
    for (size_t v = 0; v < grid.size(); ++v) out[v] = run_variant(bars, grid[v], split);
    return out;
  }
  // Static partitioning: variants cost roughly the same, so equal contiguous chunks
  // balance well and each thread writes its own slice of `out` (no sharing, no locks).
  std::vector<std::thread> pool;
  const size_t n = grid.size();
  for (int t = 0; t < threads; ++t) {
    const size_t lo = n * size_t(t) / size_t(threads), hi = n * size_t(t + 1) / size_t(threads);
    pool.emplace_back([&, lo, hi] {
      for (size_t v = lo; v < hi; ++v) out[v] = run_variant(bars, grid[v], split);
    });
  }
  for (auto& th : pool) th.join();
  return out;
}

std::vector<VariantResult> run_sweep(const BarSeries& bars, const std::vector<Params>& grid,
                                     const SweepOptions& opt) {
  switch (opt.backend) {
    case Backend::Cpu1:
      return run_cpu(bars, grid, opt, 1);
    case Backend::CpuN: {
      int t = opt.threads > 0 ? opt.threads : int(std::thread::hardware_concurrency());
      return run_cpu(bars, grid, opt, std::max(t, 1));
    }
    case Backend::GpuNaive:
    case Backend::GpuShared:
      if (!gpu_available()) throw std::runtime_error("no GPU backend in this build or no device");
      return run_sweep_gpu(bars, grid, opt);
  }
  throw std::logic_error("bad backend");
}

std::vector<float> trades_of(const BarSeries& b, const Params& p, size_t first, size_t last) {
  std::vector<float> r;
  last = std::min(last, b.num_sessions());
  for (size_t s = first; s < last; ++s) {
    const size_t i = size_t(b.sessions[s].begin);
    const float x = simulate_session(&b.open[i], &b.high[i], &b.low[i], &b.close[i], p);
    if (is_trade(x)) r.push_back(x);
  }
  return r;
}

// Divergence-aware order. A warp runs until its slowest lane finishes, so lanes should
// share as much control flow as possible. In make_grid() the bias filter is the innermost
// axis, so every warp mixes all three filters: different early exits, different entry
// bars, opposite trade directions. Sorting by the parameters that decide *whether and
// where* a trade opens (bias, window, gap, stop) and leaving only the targets, which
// decide *when it closes*, to vary inside a warp keeps lanes on the same path longer.
//
// Within that, the runner target tp2 goes before the stop parameters: it decides how
// long a trade stays open, so lanes sharing tp2 finish closer together. The divergence
// model (gbt divergence --explore) scored this ~3.4% fewer warp iterations than putting
// both targets last, and it was the best of the eight orders tried.
const std::vector<Field> kDivergenceFields = {Field::Bias, Field::WinStart, Field::WinLen,
                                               Field::MinGap, Field::Tp2, Field::StopLookback,
                                               Field::StopBuf, Field::Tp1};
// Shared scan: the scan group (bias, window, gap, stop) outermost, then tp2, then tp1.
const std::vector<Field> kScanGroupFields = {Field::Bias, Field::WinStart, Field::WinLen,
                                              Field::MinGap, Field::StopLookback, Field::StopBuf,
                                              Field::Tp2, Field::Tp1};

std::vector<uint32_t> divergence_order(const std::vector<Params>& grid) {
  return packed_order(grid, kDivergenceFields);
}

std::vector<uint32_t> scan_group_order(const std::vector<Params>& grid) {
  return packed_order(grid, kScanGroupFields);
}

namespace {
// Every field as a double: int32 and float both convert exactly, so order and equality
// are the same as comparing the fields themselves.
double field_value(const Params& p, Field f) {
  switch (f) {
    case Field::Bias: return p.bias;
    case Field::WinStart: return p.win_start;
    case Field::WinLen: return p.win_len;
    case Field::MinGap: return p.min_gap;
    case Field::StopLookback: return p.stop_lookback;
    case Field::StopBuf: return p.stop_buf;
    case Field::Tp1: return p.tp1_r;
    case Field::Tp2: return p.tp2_r;
  }
  return 0;
}

int bits_for(size_t n) {  // bits to hold 0..n-1
  int b = 0;
  while ((size_t(1) << b) < n) ++b;
  return b;
}
}  // namespace

std::vector<uint32_t> tuple_order(const std::vector<Params>& grid,
                                  const std::vector<Field>& fields) {
  std::vector<uint32_t> idx(grid.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = uint32_t(i);
  std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
    for (Field f : fields) {
      const double x = field_value(grid[a], f), y = field_value(grid[b], f);
      if (x < y) return true;
      if (y < x) return false;
    }
    return false;
  });
  return idx;
}

std::vector<uint32_t> packed_order(const std::vector<Params>& grid,
                                   const std::vector<Field>& fields) {
  const size_t V = grid.size();
  constexpr size_t kMaxDistinct = 1 << 12;  // more than this per field: not a grid, fall back
  // Distinct values per field, sorted. Grids have a handful each, so a sorted insert is cheap.
  // One row-major pass (the grid is an array of 32-byte structs: a pass per field would read
  // it eight times), and each field remembers its last value: grids repeat values in runs.
  const size_t F = fields.size();
  std::vector<std::vector<double>> uniq(F);
  std::vector<double> last(F);
  bool fits = true;
  for (size_t i = 0; i < V && fits; ++i)
    for (size_t f = 0; f < F; ++f) {
      const double v = field_value(grid[i], fields[f]);
      if (i > 0 && v == last[f]) continue;
      last[f] = v;
      auto& u = uniq[f];
      const auto it = std::lower_bound(u.begin(), u.end(), v);
      if (it == u.end() || *it != v) u.insert(it, v);
      if (u.size() > kMaxDistinct) { fits = false; break; }
    }
  std::vector<int> shift(F);
  int key_bits = 0;
  for (size_t f = F; f-- > 0 && fits;) {  // last field in the lowest bits
    shift[f] = key_bits;
    key_bits += bits_for(uniq[f].size());
  }
  const int idx_bits = bits_for(V);
  if (!fits || key_bits + idx_bits > 64) return tuple_order(grid, fields);
  // Ranks packed most-significant field first, again row-major with the last lookup cached.
  std::vector<uint64_t> packed(V);
  std::vector<uint64_t> last_rank(F, 0);
  for (size_t i = 0; i < V; ++i) {
    uint64_t k = 0;
    for (size_t f = 0; f < F; ++f) {
      const double v = field_value(grid[i], fields[f]);
      if (i == 0 || v != last[f]) {
        last[f] = v;
        last_rank[f] = uint64_t(std::lower_bound(uniq[f].begin(), uniq[f].end(), v) -
                                uniq[f].begin());
      }
      k |= last_rank[f] << shift[f];
    }
    packed[i] = k;
  }
  for (size_t i = 0; i < V; ++i) packed[i] = (packed[i] << idx_bits) | i;  // index breaks ties
  // Stable LSD radix sort on the key bits only, 11 bits a pass. The input is already in index
  // order and each pass is stable, so equal keys keep grid order without sorting the index.
  {
    constexpr int kDigit = 11;
    std::vector<uint64_t> tmp(V);
    std::vector<size_t> count(size_t(1) << kDigit);
    for (int lo = idx_bits; lo < idx_bits + key_bits; lo += kDigit) {
      const uint64_t mask = (uint64_t(1) << kDigit) - 1;
      std::fill(count.begin(), count.end(), 0);
      for (uint64_t x : packed) ++count[(x >> lo) & mask];
      size_t sum = 0;
      for (auto& c : count) { const size_t n = c; c = sum; sum += n; }
      for (uint64_t x : packed) tmp[count[(x >> lo) & mask]++] = x;
      packed.swap(tmp);
    }
  }
  std::vector<uint32_t> order(V);
  const uint64_t idx_mask = (uint64_t(1) << idx_bits) - 1;  // idx_bits <= 32: V fits uint32
  for (size_t i = 0; i < V; ++i) order[i] = uint32_t(packed[i] & idx_mask);
  return order;
}

DivergenceModel model_divergence(const BarSeries& b, const std::vector<Params>& grid,
                                 const std::vector<uint32_t>& order, int warp,
                                 int session_stride, int threads) {
  if (threads <= 0) threads = int(std::max(1u, std::thread::hardware_concurrency()));
  const size_t S = b.num_sessions(), V = order.size(), W = size_t(std::max(1, warp));
  const size_t stride = size_t(std::max(1, session_stride));
  std::vector<DivergenceModel> part(static_cast<size_t>(threads));
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      DivergenceModel m;
      std::vector<StepCount> lane(W);
      std::vector<std::pair<int, int>> groups;  // (entry bar, manage iterations)
      for (size_t s = size_t(t) * stride; s < S; s += stride * size_t(threads)) {
        const size_t i = size_t(b.sessions[s].begin);
        const float *o = &b.open[i], *h = &b.high[i], *l = &b.low[i], *c = &b.close[i];
        for (size_t v0 = 0; v0 < V; v0 += W) {
          const size_t n = std::min(W, V - v0);
          int max_total = 0, max_scan = 0;
          long sum = 0, sum_scan = 0;
          groups.clear();
          for (size_t k = 0; k < n; ++k) {
            lane[k] = StepCount{};
            simulate_session<true>(o, h, l, c, grid[order[v0 + k]], &lane[k]);
            const int total = lane[k].scan + lane[k].manage;
            max_total = std::max(max_total, total);
            max_scan = std::max(max_scan, lane[k].scan);
            sum += total;
            sum_scan += lane[k].scan;
            if (lane[k].entry >= 0) groups.push_back({lane[k].entry, lane[k].manage});
          }
          std::sort(groups.begin(), groups.end());
          long ser = max_scan;
          for (size_t g = 0; g < groups.size();) {
            int longest = 0;
            const int e = groups[g].first;
            for (; g < groups.size() && groups[g].first == e; ++g)
              longest = std::max(longest, groups[g].second);
            ser += longest;
          }
          m.lockstep += double(max_total);
          m.serialised += double(ser);
          m.useful += double(sum) / double(W);
          m.useful_scan += double(sum_scan) / double(W);
          m.useful_manage += double(sum - sum_scan) / double(W);
        }
      }
      part[size_t(t)] = m;
    });
  }
  for (auto& th : pool) th.join();
  DivergenceModel total;
  for (const auto& m : part) {
    total.lockstep += m.lockstep;
    total.serialised += m.serialised;
    total.useful += m.useful;
    total.useful_scan += m.useful_scan;
    total.useful_manage += m.useful_manage;
  }
  return total;
}

uint64_t checksum(const std::vector<VariantResult>& results) {
  // FNV-1a over the exact bits of every metric: equal only if the backends agree to
  // the last bit, which they should, because both run the same IEEE float operations
  // in the same order (FMA contraction is disabled on both compilers).
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](const void* p, size_t n) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  };
  for (const auto& r : results)
    for (const Metrics* m : {&r.in_sample, &r.out_of_sample}) {
      mix(&m->total_r, 4);
      mix(&m->max_dd, 4);
      mix(&m->sum_sq, 4);
      mix(&m->trades, 4);
      mix(&m->wins, 4);
    }
  return h;
}

}  // namespace gbt
