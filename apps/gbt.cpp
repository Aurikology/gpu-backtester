// gbt: command-line front end.
//
//   gbt info                         GPU, measured bandwidth, CPU threads
//   gbt data  <csv> [--out f.gbt]    parse bars into sessions, cache as binary
//   gbt sweep --data f.gbt ...       run a parameter grid, rank in-sample, show out-of-sample
//   gbt walkforward --data f.gbt     rolling yearly windows: rank on train years, trade the next
//   gbt bench --data f.gbt ...       same work on every backend: speed + exact agreement
//   gbt bench-prims                  hand-written reduce/scan vs hipCUB
//   gbt divergence --data f.gbt      software model of warp divergence per launch order
//   gbt lucid --r trades.csv ...     prop-firm evaluation pass odds by dollar risk
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "gbt/data.hpp"
#include "gbt/engine.hpp"
#include "gbt/gpu_info.hpp"
#include "gbt/montecarlo.hpp"
#include "gbt/profiler.hpp"
#include "gbt/stats.hpp"
#include "gbt/strategy.hpp"

using namespace gbt;

namespace {

struct Args {
  std::string cmd;
  std::vector<std::string> pos;
  std::map<std::string, std::string> kv;
  bool has(const std::string& k) const { return kv.count(k) > 0; }
  std::string str(const std::string& k, const std::string& d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
  double num(const std::string& k, double d) const {
    auto it = kv.find(k);
    if (it == kv.end()) return d;
    size_t used = 0;
    double v = 0;
    try {
      v = std::stod(it->second, &used);
    } catch (const std::exception&) {
      used = 0;
    }
    if (used == 0 || used != it->second.size())
      throw std::invalid_argument("--" + k + " needs a number, got '" + it->second + "'");
    return v;
  }
};

Args parse(int argc, char** argv) {
  Args a;
  if (argc > 1) a.cmd = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string s = argv[i];
    if (s.rfind("--", 0) == 0) {
      const std::string key = s.substr(2);
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a.kv[key] = argv[++i];
      else a.kv[key] = "1";
    } else {
      a.pos.push_back(s);
    }
  }
  return a;
}

// A mistyped flag must not run the default and look like it worked.
const std::map<std::string, std::set<std::string>> kFlags = {
    {"info", {}},
    {"data", {"out"}},
    {"sweep", {"data", "sessions", "grid", "backend", "oos", "block", "no-sort", "fused", "no-share",
               "tuple-sort", "min-trades", "top", "save-best-r", "trace"}},
    {"walkforward", {"data", "sessions", "grid", "train", "test", "min-trades", "backend", "block",
                     "spans", "no-workspace"}},
    {"bench", {"data", "sessions", "grid", "variants", "backends", "json", "block", "no-sort", "fused",
               "no-share", "tuple-sort"}},
    {"bench-prims", {"reps"}},
    {"divergence", {"data", "sessions", "grid", "warp", "every", "explore"}},
    {"lucid", {"r", "target", "max-dd", "static", "no-lock", "daily-limit", "cost", "days", "risk",
               "paths", "seed", "cpu"}},
};

void check_flags(const Args& a) {
  const auto it = kFlags.find(a.cmd);
  if (it == kFlags.end()) return;
  for (const auto& [key, value] : a.kv)
    if (!it->second.count(key))
      throw std::invalid_argument("gbt " + a.cmd + " has no option --" + key + " (see gbt --help)");
}

double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

BarSeries load_data(const Args& a) {
  const std::string path = a.str("data", "");
  if (path.empty() || path == "synthetic") {
    const int n = int(a.num("sessions", 1900));
    std::fprintf(stderr, "using %d synthetic sessions (pass --data for real bars)\n", n);
    return make_synthetic(n, 12345);
  }
  return load_any(path);
}

std::string date_str(int32_t d) {
  char b[16];
  std::snprintf(b, sizeof b, "%04d-%02d-%02d", d / 10000, d / 100 % 100, d % 100);
  return b;
}

// ---------------------------------------------------------------------------

int cmd_info(const Args&) {
  std::printf("GPU:          %s\n", gpu_device_name().c_str());
  if (gpu_available()) std::printf("GPU peak:     %.1f GB/s (measured device copy)\n", gpu_measured_peak_gbs());
  std::printf("CPU threads:  %u\n", std::thread::hardware_concurrency());
  PerfCounters pc;
  pc.start();
  volatile double x = 0;
  for (int i = 0; i < 1000000; ++i) x += i * 0.5;
  CounterValues cv = pc.stop();
  if (cv.available) std::printf("HW counters:  available (IPC %.2f on a test loop)\n", cv.ipc());
  else std::printf("HW counters:  unavailable: %s\n", cv.why_unavailable.c_str());
  return 0;
}

int cmd_data(const Args& a) {
  if (a.pos.empty()) throw std::invalid_argument("usage: gbt data <bars.csv> [--out bars.gbt]");
  const auto t = std::chrono::steady_clock::now();
  LoadStats st;
  BarSeries b = load_csv(a.pos[0], &st);
  std::printf("read %zu rows in %.1fs: %zu in regular hours\n", st.rows_read, seconds_since(t), st.rth_rows);
  std::printf("sessions kept %zu, dropped %zu (holidays, half days, flat placeholder days)\n",
              st.sessions_kept, st.sessions_dropped);
  std::printf("missing minutes forward-filled: %zu (%.3f%% of kept bars)\n", st.minutes_filled,
              b.num_bars() ? 100.0 * double(st.minutes_filled) / double(b.num_bars()) : 0.0);
  if (b.sessions.empty()) throw std::runtime_error(why_no_sessions(st));
  std::printf("range %s to %s\n", date_str(b.sessions.front().date).c_str(),
              date_str(b.sessions.back().date).c_str());
  if (st.rows_unreadable)
    std::printf("warning: %zu rows could not be read, the first is: %s\n", st.rows_unreadable,
                st.first_unreadable.c_str());
  if (st.rows_without_zone)
    std::printf("note: times have no zone and were read as UTC. If they are New York times, the "
                "sessions are wrong: add the offset or export in UTC.\n");
  if (a.has("out")) {
    save_binary(b, a.str("out", ""));
    std::printf("wrote %s\n", a.str("out", "").c_str());
  }
  return 0;
}

// Recovery factor: in-sample R earned per R of worst drawdown. Ranking on total R alone
// rewards variants that make money by surviving one huge hole.
double score(const Metrics& m, int min_trades) {
  if (m.trades < min_trades) return -1e30;
  return double(m.total_r) / std::max(1.0, double(m.max_dd));
}

int cmd_sweep(const Args& a) {
  BarSeries bars = load_data(a);
  const auto grid = make_grid(parse_grid(a.str("grid", "default")));
  SweepOptions opt;
  opt.backend = parse_backend(a.str("backend", gpu_available() ? "gpu" : "cpu"));
  opt.oos_fraction = a.num("oos", 0.3);
  opt.block_size = int(a.num("block", 0));
  opt.sort_variants = !a.has("no-sort");
  opt.fused_loop = a.has("fused");
  opt.share_scan = !a.has("no-share");
  opt.packed_sort = !a.has("tuple-sort");
  Timeline tl;
  opt.timeline = &tl;
  const size_t split = oos_split(bars.num_sessions(), opt.oos_fraction);

  std::printf("%zu sessions (%s to %s), %zu variants, backend %s\n", bars.num_sessions(),
              date_str(bars.sessions.front().date).c_str(),
              date_str(bars.sessions.back().date).c_str(), grid.size(), backend_name(opt.backend));
  std::printf("in-sample: first %zu sessions (to %s); out-of-sample: last %zu, never used to rank\n",
              split, date_str(bars.sessions[split - 1].date).c_str(), bars.num_sessions() - split);

  const auto t = std::chrono::steady_clock::now();
  auto res = run_sweep(bars, grid, opt);
  const double secs = seconds_since(t);
  const double sims = double(grid.size()) * double(bars.num_sessions());
  std::printf("%.3g session simulations in %.2fs = %.3g per second\n\n", sims, secs, sims / secs);

  const int min_trades = int(a.num("min-trades", 50));
  std::vector<size_t> idx(res.size());
  std::iota(idx.begin(), idx.end(), size_t(0));
  std::sort(idx.begin(), idx.end(), [&](size_t x, size_t y) {
    return score(res[x].in_sample, min_trades) > score(res[y].in_sample, min_trades);
  });

  // Deflated Sharpe: every variant tried counts as a trial, so the best in-sample Sharpe is
  // compared with the best that N variants with no edge would be expected to reach. The
  // variants are correlated, so N overstates the independent trials: this is conservative.
  std::vector<double> trial_sharpes;
  trial_sharpes.reserve(res.size());
  for (const auto& r : res) trial_sharpes.push_back(sharpe_of(r.in_sample));
  size_t trials = 0;
  const double sr0 = sr0_of(trial_sharpes, &trials);
  std::printf("deflated Sharpe: %zu in-sample trials; with no edge the best is expected to reach\n"
              "SR0 = %.3f per trade. DSR = P(true Sharpe > SR0) for that row's in-sample trades.\n\n",
              trials, sr0);

  const int top = int(a.num("top", 15));
  std::printf("%-4s %-62s | %6s %6s %5s %5s %5s %5s | %6s %6s %5s\n", "rank", "variant", "IS R",
              "IS DD", "trd", "win%", "SR", "DSR", "OOS R", "OOS DD", "trd");
  int shown = 0, oos_positive = 0, dsr_pass = 0;
  for (size_t k = 0; k < idx.size() && shown < top; ++k) {
    const auto& r = res[idx[k]];
    if (r.in_sample.trades < min_trades) break;
    const auto& is = r.in_sample;
    const auto& os = r.out_of_sample;
    const double dsr = psr(trades_of(bars, grid[idx[k]], 0, split), sr0);
    std::printf("%-4d %-62s | %6.1f %6.1f %5d %4.0f%% %5.3f %5.2f | %6.1f %6.1f %5d\n", shown + 1,
                describe(grid[idx[k]]).c_str(), is.total_r, is.max_dd, is.trades,
                100.0 * is.wins / std::max(1, is.trades), sharpe_of(is), dsr, os.total_r,
                os.max_dd, os.trades);
    oos_positive += os.total_r > 0 ? 1 : 0;
    dsr_pass += dsr >= 0.95 ? 1 : 0;
    ++shown;
  }
  if (shown == 0) std::printf("(no variant reached %d in-sample trades)\n", min_trades);
  else
    std::printf("\n%d of the top %d stayed profitable out of sample. The best in-sample row is\n"
                "the most overfit one by construction: judge a rule by its OOS column.\n",
                oos_positive, shown);
  if (shown > 0)
    std::printf("%d of the top %d have DSR >= 0.95: their in-sample Sharpe survives %zu trials.\n",
                dsr_pass, shown, trials);

  if (a.has("save-best-r") && shown > 0) {
    const auto r = trades_of(bars, grid[idx[0]]);
    std::ofstream f(a.str("save-best-r", ""));
    for (float x : r) f << x << "\n";
    std::printf("wrote %zu per-trade R values of rank 1 to %s (feed it to `gbt lucid --r`)\n",
                r.size(), a.str("save-best-r", "").c_str());
  }
  if (a.has("trace")) {
    tl.write_chrome_trace(a.str("trace", ""));
    std::printf("trace: %s (open in https://ui.perfetto.dev)\n", a.str("trace", "").c_str());
  }
  std::printf("\n%s", tl.report(gpu_available() ? gpu_measured_peak_gbs() : 0).c_str());
  return 0;
}

// Walk-forward: rank the grid on `train` years, then trade the winner on the next `test` years
// it never saw; slide one year and repeat. Every window runs in this one process, so the GPU
// context (170-200 ms, now the largest fixed cost of a sweep) is paid once, not per window.
// The stitched out-of-sample R is the honest score of "pick the best in-sample rule each year".
// The median variant's out-of-sample R is printed beside it: what a pick with no skill gets.
int cmd_walkforward(const Args& a) {
  BarSeries all = load_data(a);
  const auto grid = make_grid(parse_grid(a.str("grid", "default")));
  const int train = int(a.num("train", 3)), test = int(a.num("test", 1));
  const int min_trades = int(a.num("min-trades", 50));
  if (train < 1 || test < 1) throw std::runtime_error("--train and --test must be >= 1 year");
  SweepOptions opt;
  opt.backend = parse_backend(a.str("backend", gpu_available() ? "gpu" : "cpu"));
  opt.block_size = int(a.num("block", 0));
  Timeline tl;  // --spans: where the time goes, summed over every window's sweep
  if (a.has("spans")) opt.timeline = &tl;
  // One workspace for every window: the grid is sorted and uploaded once and the device buffers
  // are kept. --no-workspace runs each window as a standalone sweep (the A/B baseline).
  SweepWorkspace ws;
  if (!a.has("no-workspace") && opt.backend != Backend::Cpu1 && opt.backend != Backend::CpuN)
    opt.workspace = &ws;

  // First session index of each calendar year, plus an end sentinel.
  std::vector<int> years;
  std::vector<size_t> start;
  for (size_t s = 0; s < all.num_sessions(); ++s) {
    const int y = all.sessions[s].date / 10000;
    if (years.empty() || y != years.back()) { years.push_back(y); start.push_back(s); }
  }
  start.push_back(all.num_sessions());
  const int nyears = int(years.size());
  if (nyears < train + test) throw std::runtime_error("not enough years of data for one window");

  std::printf("%zu sessions, %d to %d; %zu variants; train %d y, test %d y, backend %s\n",
              all.num_sessions(), years.front(), years.back(), grid.size(), train, test,
              backend_name(opt.backend));
  std::printf("%-11s %-5s | %-62s | %6s %5s | %6s %5s | %7s\n", "train", "test", "best in-sample variant",
              "IS R", "trd", "OOS R", "trd", "median");

  // The engine reads bars through sessions[s].begin, so a window is the same bar arrays with a
  // slice of the session list: swap the arrays in and out instead of copying 54 MB per window.
  BarSeries win;
  win.open.swap(all.open); win.high.swap(all.high); win.low.swap(all.low); win.close.swap(all.close);
  double stitched = 0, stitched_median = 0, first_wall = 0, rest_wall = 0;
  int stitched_trades = 0, windows = 0, beat_median = 0;
  const auto t_all = std::chrono::steady_clock::now();
  for (int w = 0; w + train + test <= nyears; ++w) {
    const size_t s0 = start[w], s1 = start[w + train], s2 = start[w + train + test];
    win.sessions.assign(all.sessions.begin() + long(s0), all.sessions.begin() + long(s2));
    // oos_split floors n * f: aim half a session past the boundary so it lands exactly on s1.
    opt.oos_fraction = (double(s2 - s1) + 0.5) / double(s2 - s0);
    if (oos_split(win.num_sessions(), opt.oos_fraction) != s1 - s0)
      throw std::runtime_error("walk-forward split did not land on the year boundary");

    const auto t = std::chrono::steady_clock::now();
    const auto res = run_sweep(win, grid, opt);
    (windows == 0 ? first_wall : rest_wall) += seconds_since(t);

    size_t best = 0;
    for (size_t i = 1; i < res.size(); ++i)
      if (score(res[i].in_sample, min_trades) > score(res[best].in_sample, min_trades)) best = i;
    std::vector<float> oos(res.size());
    for (size_t i = 0; i < res.size(); ++i) oos[i] = res[i].out_of_sample.total_r;
    std::nth_element(oos.begin(), oos.begin() + long(oos.size() / 2), oos.end());
    const double median = oos[oos.size() / 2];

    const auto& is = res[best].in_sample;
    const auto& os = res[best].out_of_sample;
    char span[16];
    std::snprintf(span, sizeof span, "%d-%d", years[w], years[w + train - 1]);
    std::printf("%-11s %-5d | %-62s | %6.1f %5d | %6.1f %5d | %7.1f\n", span, years[w + train],
                is.trades >= min_trades ? describe(grid[best]).c_str() : "(none reached --min-trades)",
                is.total_r, is.trades, os.total_r, os.trades, median);
    if (is.trades >= min_trades) {
      stitched += os.total_r;
      stitched_trades += os.trades;
      beat_median += os.total_r > median ? 1 : 0;
    }
    stitched_median += median;
    ++windows;
  }
  const double total = seconds_since(t_all);
  all.open.swap(win.open); all.high.swap(win.high); all.low.swap(win.low); all.close.swap(win.close);

  std::printf("\nstitched out-of-sample: %+.1f R over %d trades in %d windows; the median variant: %+.1f R\n",
              stitched, stitched_trades, windows, stitched_median);
  std::printf("the in-sample winner beat the median variant out of sample in %d of %d windows\n",
              beat_median, windows);
  if (opt.timeline) std::printf("\nspans, summed over %d windows:\n%s", windows, tl.report(0).c_str());
  const bool gpu = opt.backend != Backend::Cpu1 && opt.backend != Backend::CpuN;
  std::printf("%d sweeps of %zu variants in %.2f s: first window %.2f s%s, the other %d averaged %.3f s\n",
              windows, grid.size(), total, first_wall, gpu ? " (includes GPU start-up)" : "", windows - 1,
              windows > 1 ? rest_wall / (windows - 1) : 0.0);
  return 0;
}

// Every backend runs the same subset of the grid; checksums must match to the bit.
int cmd_bench(const Args& a) {
  BarSeries bars = load_data(a);
  auto full = make_grid(parse_grid(a.str("grid", "default")));
  const size_t want = size_t(a.num("variants", 4096));
  std::vector<Params> grid;
  const size_t step = std::max<size_t>(1, full.size() / want);  // spread across the grid
  for (size_t i = 0; i < full.size() && grid.size() < want; i += step) grid.push_back(full[i]);

  std::vector<std::string> names = {"cpu1", "cpu", "gpu-naive", "gpu"};
  if (a.has("backends")) {
    names.clear();
    std::string s = a.str("backends", "");
    size_t p = 0;
    while (p <= s.size()) {
      size_t q = s.find(',', p);
      names.push_back(s.substr(p, q == std::string::npos ? std::string::npos : q - p));
      if (q == std::string::npos) break;
      p = q + 1;
    }
  }
  const bool json = a.has("json");
  const double sims = double(grid.size()) * double(bars.num_sessions());
  if (!json)
    std::printf("%zu variants x %zu sessions = %.3g session simulations per backend\n\n", grid.size(),
                bars.num_sessions(), sims);

  double base = 0;
  uint64_t ref_sum = 0;
  bool all_match = true;
  if (!json)
    std::printf("%-10s %10s %14s %9s %18s  %s\n", "backend", "seconds", "sims/second", "speed-up",
                "checksum", "CPU counters");
  for (const auto& name : names) {
    SweepOptions opt;
    opt.backend = parse_backend(name);
    opt.block_size = int(a.num("block", 0));
    opt.sort_variants = !a.has("no-sort");
    opt.fused_loop = a.has("fused");
    opt.share_scan = !a.has("no-share");
    opt.packed_sort = !a.has("tuple-sort");
    if ((opt.backend == Backend::GpuNaive || opt.backend == Backend::GpuShared) && !gpu_available()) {
      if (!json) std::printf("%-10s (no GPU)\n", name.c_str());
      continue;
    }
    PerfCounters pc;
    if (opt.backend == Backend::GpuShared || opt.backend == Backend::GpuNaive)
      run_sweep(bars, grid, opt);  // warm-up: first launch pays context + module load
    pc.start();
    const auto t = std::chrono::steady_clock::now();
    auto res = run_sweep(bars, grid, opt);
    const double secs = seconds_since(t);
    CounterValues cv = pc.stop();
    const uint64_t sum = checksum(res);
    if (base == 0) { base = secs; ref_sum = sum; }
    all_match = all_match && sum == ref_sum;
    if (json) {
      std::printf("{\"backend\":\"%s\",\"block\":%d,\"seconds\":%.6f,\"sims_per_s\":%.6g,"
                  "\"checksum\":\"%016llx\"}\n",
                  name.c_str(), opt.block_size, secs, sims / secs, (unsigned long long)sum);
      continue;
    }
    char counters[96] = "-";
    if (opt.backend == Backend::Cpu1 || opt.backend == Backend::CpuN) {
      if (cv.available)
        std::snprintf(counters, sizeof counters, "IPC %.2f, %.1f%% branch-miss/instr",
                      cv.ipc(), 100.0 * double(cv.branch_misses) / double(std::max<uint64_t>(1, cv.instructions)));
      else
        std::snprintf(counters, sizeof counters, "unavailable");
    }
    std::printf("%-10s %10.3f %14.3g %8.1fx %18llx  %s\n", name.c_str(), secs, sims / secs,
                base / secs, (unsigned long long)sum, counters);
  }
  if (!json)
    std::printf("\nall backends agree to the bit: %s\n", all_match ? "yes" : "NO (bug)");
  return all_match ? 0 : 2;
}

// Software divergence model: how much of each warp's time is spent waiting for its
// slowest lane, for the grid order and the sorted order. CPU only, no GPU counters.
int cmd_divergence(const Args& a) {
  BarSeries bars = load_data(a);
  const auto grid = make_grid(parse_grid(a.str("grid", "default")));
  const int warp = int(a.num("warp", 32));
  const int stride = int(a.num("every", 1));
  std::vector<uint32_t> plain(grid.size());
  std::iota(plain.begin(), plain.end(), 0u);
  std::vector<std::pair<const char*, std::vector<uint32_t>>> orders = {
      {"grid order", plain}, {"sorted", divergence_order(grid)}};
  if (a.has("explore")) {
    // Candidate orders, scored by the model before anything runs on the GPU.
    auto by = [&](auto key) {
      std::vector<uint32_t> idx = plain;
      std::stable_sort(idx.begin(), idx.end(),
                       [&](uint32_t x, uint32_t y) { return key(grid[x]) < key(grid[y]); });
      return idx;
    };
    orders.push_back({"targets-mid", by([](const Params& p) {
                        return std::make_tuple(p.bias, p.win_start, p.win_len, p.min_gap,
                                               p.tp1_r, p.tp2_r, p.stop_lookback, p.stop_buf);
                      })});
    orders.push_back({"by-end", by([](const Params& p) {
                        return std::make_tuple(p.bias, p.win_start + p.win_len, p.win_start,
                                               p.min_gap, p.stop_lookback, p.stop_buf, p.tp1_r,
                                               p.tp2_r);
                      })});
    orders.push_back({"gap-first", by([](const Params& p) {
                        return std::make_tuple(p.bias, p.min_gap, p.win_start, p.win_len,
                                               p.stop_lookback, p.stop_buf, p.tp1_r, p.tp2_r);
                      })});
    orders.push_back({"targets-last", by([](const Params& p) {  // the sort before 2026-11-27 pm
                        return std::make_tuple(p.bias, p.win_start, p.win_len, p.min_gap,
                                               p.stop_lookback, p.stop_buf, p.tp1_r, p.tp2_r);
                      })});
    orders.push_back({"tp2-tp1", by([](const Params& p) {
                        return std::make_tuple(p.bias, p.win_start, p.win_len, p.min_gap,
                                               p.tp2_r, p.tp1_r, p.stop_lookback, p.stop_buf);
                      })});
    orders.push_back({"tp2-pre-gap", by([](const Params& p) {
                        return std::make_tuple(p.bias, p.win_start, p.win_len, p.tp2_r,
                                               p.min_gap, p.stop_lookback, p.stop_buf, p.tp1_r);
                      })});
    orders.push_back({"tp2-first", by([](const Params& p) {
                        return std::make_tuple(p.bias, p.tp2_r, p.win_start, p.win_len,
                                               p.min_gap, p.stop_lookback, p.stop_buf, p.tp1_r);
                      })});
  }
  std::printf("%zu variants, every %d%s of %zu sessions, warp %d\n\n", grid.size(), stride,
              stride == 1 ? "st" : "th", bars.num_sessions(), warp);
  std::printf("%-12s %14s %14s %14s %9s %9s %10s %10s\n", "order", "useful", "lockstep",
              "serialised", "eff lock", "eff ser", "pred lock", "pred ser");
  double base_lock = 0, base_ser = 0;
  for (const auto& [name, order] : orders) {
    const auto t = std::chrono::steady_clock::now();
    const DivergenceModel m = model_divergence(bars, grid, order, warp, stride);
    if (base_lock == 0) { base_lock = m.lockstep; base_ser = m.serialised; }
    std::printf("%-12s %14.4g %14.4g %14.4g %8.1f%% %8.1f%% %9.2fx %9.2fx   (%.1fs)\n", name,
                m.useful, m.lockstep, m.serialised, 100 * m.efficiency_lockstep(),
                100 * m.efficiency_serialised(), base_lock / m.lockstep, base_ser / m.serialised,
                seconds_since(t));
  }
  std::printf("\nuseful = iterations each lane needs; lockstep / serialised = iterations the warp"
              "\nspends under each model. pred = predicted kernel speed-up vs grid order.\n");
  // The entry scan does not read the targets, so variants differing only in (tp1, tp2)
  // repeat it exactly. This is the ceiling on what sharing the scan could remove.
  const DivergenceModel m = model_divergence(bars, grid, divergence_order(grid), warp, stride);
  std::set<std::tuple<int, int, int, float, int, float>> scan_groups;
  for (const Params& p : grid)
    scan_groups.insert({p.bias, p.win_start, p.win_len, p.min_gap, p.stop_lookback, p.stop_buf});
  const double share = m.useful_scan / m.useful;
  const double per_group = double(grid.size()) / double(scan_groups.size());
  std::printf("\nuseful work: %.1f%% entry scan, %.1f%% trade management.\n"
              "%zu distinct scans for %zu variants (%.1f variants repeat each scan).\n"
              "Sharing the scan would remove at most %.1f%% of the useful iterations.\n",
              100 * share, 100 * (1 - share), scan_groups.size(), grid.size(), per_group,
              100 * share * (1 - 1 / per_group));
  return 0;
}

int cmd_bench_prims(const Args& a) {
  std::vector<size_t> sizes = {size_t(1) << 16, size_t(1) << 20, size_t(1) << 24, size_t(1) << 26};
  std::printf("GPU: %s\n%s", gpu_device_name().c_str(), bench_prims(sizes, int(a.num("reps", 20))).c_str());
  return 0;
}

std::vector<float> parse_range(const std::string& s) {  // "lo:hi:step" or "a,b,c"
  std::vector<float> v;
  if (s.find(':') != std::string::npos) {
    float lo, hi, step;
    if (std::sscanf(s.c_str(), "%f:%f:%f", &lo, &hi, &step) != 3 || step <= 0)
      throw std::invalid_argument("--risk lo:hi:step");
    for (float x = lo; x <= hi + 1e-3f; x += step) v.push_back(x);
  } else {
    size_t p = 0;
    while (p < s.size()) {
      size_t q = s.find(',', p);
      v.push_back(std::stof(s.substr(p, q == std::string::npos ? std::string::npos : q - p)));
      if (q == std::string::npos) break;
      p = q + 1;
    }
  }
  return v;
}

int cmd_lucid(const Args& a) {
  if (!a.has("r")) throw std::invalid_argument("usage: gbt lucid --r <trades.csv | r-list.txt> [options]");
  const auto r = load_r_samples(a.str("r", ""));
  if (r.empty()) throw std::runtime_error("no R values found");
  EvalRules rules;
  rules.profit_target = float(a.num("target", 3000));
  rules.max_drawdown = float(a.num("max-dd", 2000));
  rules.trailing = !a.has("static");
  rules.lock_at_start = !a.has("no-lock");
  rules.daily_loss_limit = float(a.num("daily-limit", 0));
  rules.cost_per_trade = float(a.num("cost", 0));
  rules.max_days = int(a.num("days", 60));
  McOptions opt;
  opt.risks = parse_range(a.str("risk", "50:1000:50"));
  opt.paths = int(a.num("paths", 100000));
  opt.seed = uint64_t(a.num("seed", 42));
  opt.use_gpu = !a.has("cpu");

  double mean = 0, wins = 0;
  for (float x : r) { mean += x; wins += x > 0; }
  mean /= double(r.size());
  std::printf("%zu trades in the sample: mean %+.2fR, win rate %.0f%%\n", r.size(), mean,
              100.0 * wins / double(r.size()));
  std::printf("rules: target $%.0f, %s drawdown $%.0f%s, %d days max, cost $%.2f/trade%s\n",
              rules.profit_target, rules.trailing ? "trailing" : "static", rules.max_drawdown,
              rules.trailing && rules.lock_at_start ? " (locks at start balance)" : "", rules.max_days,
              rules.cost_per_trade, rules.daily_loss_limit > 0 ? ", daily loss limit on" : "");
  std::printf("%d simulated attempts per risk level on the %s, one trade a day\n\n", opt.paths,
              opt.use_gpu && gpu_available() ? "GPU" : "CPU");

  const auto t = std::chrono::steady_clock::now();
  auto res = run_montecarlo(r, rules, opt);
  const double secs = seconds_since(t);

  size_t best = 0;
  for (size_t i = 0; i < res.size(); ++i)
    if (res[i].pass > res[best].pass) best = i;
  std::printf("%10s %8s %8s %11s %14s\n", "risk/trade", "pass", "fail", "unresolved", "days to pass");
  for (size_t i = 0; i < res.size(); ++i) {
    const auto& o = res[i];
    std::printf("%9.0f$ %7.1f%% %7.1f%% %10.1f%% %14.1f%s\n", o.risk, 100 * o.pass, 100 * o.fail,
                100 * o.unresolved, o.mean_days_to_pass, i == best ? "   <- best" : "");
  }
  // 95% binomial interval on the best pass rate, so the "best" is not read as exact.
  const double p = res[best].pass, se = std::sqrt(p * (1 - p) / opt.paths);
  std::printf("\nbest: risk $%.0f per trade -> %.1f%% pass (+/- %.1f%% simulation error)\n",
              res[best].risk, 100 * p, 196 * se);
  std::printf("caveat: assumes future trades look like this sample. %zu trades is %s.\n", r.size(),
              r.size() < 100 ? "a small sample: treat the curve's shape as the result, not the digits"
                             : "a usable sample, but regimes change");
  std::printf("%.3g paths in %.2fs\n", double(opt.paths) * double(res.size()), secs);
  return 0;
}

void usage() {
  std::puts(
      "gbt - GPU backtester for NQ intraday strategies\n\n"
      "  gbt info\n"
      "  gbt data <bars.csv> [--out bars.gbt]\n"
      "  gbt sweep [--data bars.gbt] [--grid small|default|large] [--backend cpu1|cpu|gpu-naive|gpu]\n"
      "            [--oos 0.3] [--top 15] [--min-trades 50] [--trace trace.json] [--save-best-r r.txt]\n"
      "            [--no-sort]   (run variants in grid order: the pre-divergence-fix baseline)\n"
      "            [--fused]     (GPU single-loop strategy: an experiment, 0.81x, same bits)\n"
      "            [--no-share]  (every variant runs its own entry scan: the pre-shared-scan kernel)\n"
      "            [--tuple-sort] (host sort by std::stable_sort over a tuple: the pre-packed-key baseline)\n"
      "  gbt walkforward [--data bars.gbt] [--grid small|default|large] [--train 3] [--test 1] [--min-trades 50] [--backend ...] [--spans] [--no-workspace]\n"
      "  gbt bench [--data bars.gbt] [--grid default] [--variants 4096] [--backends cpu1,cpu,gpu-naive,gpu] [--block N, default 256 shared scan / 128 others] [--no-sort] [--fused] [--no-share] [--tuple-sort] [--json]\n"
      "  gbt bench-prims [--reps 20]\n"
      "  gbt divergence [--data bars.gbt] [--grid default] [--every 1] [--warp 32] [--explore]\n"
      "  gbt lucid --r <trades.csv|r.txt> [--target 3000] [--max-dd 2000] [--static] [--no-lock]\n"
      "            [--daily-limit 0] [--cost 0] [--days 60] [--risk 50:1000:50] [--paths 100000] [--cpu]\n\n"
      "Without --data, sweep and bench use synthetic sessions.");
}

}  // namespace

int main(int argc, char** argv) {
  const Args a = parse(argc, argv);
  try {
    check_flags(a);
    if (a.cmd == "info") return cmd_info(a);
    if (a.cmd == "data") return cmd_data(a);
    if (a.cmd == "sweep") return cmd_sweep(a);
    if (a.cmd == "walkforward") return cmd_walkforward(a);
    if (a.cmd == "bench") return cmd_bench(a);
    if (a.cmd == "bench-prims") return cmd_bench_prims(a);
    if (a.cmd == "divergence") return cmd_divergence(a);
    if (a.cmd == "lucid") return cmd_lucid(a);
    usage();
    return a.cmd.empty() || a.cmd == "help" || a.cmd == "--help" ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
