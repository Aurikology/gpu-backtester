#!/usr/bin/env python3
"""README charts, drawn only from committed result files.

  docs/img/engines-{light,dark}.svg   session simulations per second, per engine
                                      (results/bench-backends-2026-12-14.txt)
  docs/img/kernel-{light,dark}.svg    kernel time per kept optimisation, default grid
                                      (results/perf-log.tsv + results/ab-block.txt)

usage: python scripts/plot_readme.py        (needs matplotlib)
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
MODES = {  # transparent background: GitHub draws its own light or dark page behind it
    "light": dict(ink="#191919", ink2="#666666", grid="#e7e7e7", accent="#257de0", rest="#b8b8b8"),
    "dark": dict(ink="#efefef", ink2="#9c9c9c", grid="#303030", accent="#338ced", rest="#5c5c5c"),
}


def engines():
    rows = []
    text = (ROOT / "results" / "bench-backends-2026-12-14.txt").read_text()
    for line in text.splitlines():
        m = re.match(r"^(cpu1|cpu|gpu-naive|gpu)\s+([\d.]+)\s+([\d.e+]+)\s+([\d.]+)x", line)
        if m:
            rows.append((m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    names = {"cpu1": "CPU, 1 thread", "cpu": "CPU, 16 threads",
             "gpu-naive": "GPU, naive kernel", "gpu": "GPU, tuned kernel"}
    return [(names[b], s, sps, x) for b, s, sps, x in rows]


def kernel_steps():
    log = {}
    for line in (ROOT / "results" / "perf-log.tsv").read_text().splitlines()[1:]:
        f = line.split("\t")
        log[f[7]] = float(f[5]) if f[5] != "-" else None
    ab = (ROOT / "results" / "ab-block.txt").read_text().split("grid large")[0]

    def med(tag):
        v = sorted(float(x) for x in re.findall(rf"b{tag}\s+([\d.]+) ms", ab.split("# Re-check")[0]))
        return v[len(v) // 2]

    return [
        ("Baseline", log["baseline-before-sort"]),
        ("Sort variants by branch", log["divergence-sort-final"]),
        ("Share each entry scan", log["shared-scan-final"]),
        ("Block 256", med(256)),
    ]


PREVIEW = None  # --preview DIR: also write PNGs on the page colour, to look at before committing


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", transparent=True)
    if PREVIEW:
        bg = "#0d1117" if name.endswith("dark") else "#ffffff"
        fig.savefig(Path(PREVIEW) / f"{name}.png", dpi=110, facecolor=bg)


def style(ax, c):
    ax.set_facecolor("none")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(c["grid"])
    ax.tick_params(colors=c["ink2"], length=0, labelsize=10)
    ax.xaxis.grid(True, color=c["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for t in ax.get_yticklabels():
        t.set_color(c["ink"])


def draw_engines(mode, c, data):
    fig, ax = plt.subplots(figsize=(8, 2.9))
    labels = [d[0] for d in data][::-1]
    vals = [d[2] / 1e6 for d in data][::-1]
    xs = [d[3] for d in data][::-1]
    colors = [c["accent"] if "tuned" in l else c["rest"] for l in labels]
    ax.barh(labels, vals, color=colors, height=0.62)
    top = max(vals)
    for y, (v, x) in enumerate(zip(vals, xs)):
        ax.text(v + top * 0.012, y, (f"{v:,.1f}" if v < 10 else f"{v:,.0f}") + f"M/s  ({x:,.0f}x)", va="center", fontsize=10,
                color=c["ink"], fontweight="bold" if v == top else "normal")
    ax.set_xlim(0, top * 1.28)
    ax.set_xlabel("session simulations per second (millions)", color=c["ink2"], fontsize=10)
    style(ax, c)
    fig.suptitle("Same 306M simulations, same answers to the bit", x=0.01, ha="left",
                 color=c["ink"], fontsize=12, fontweight="bold")
    fig.text(0.01, 0.86, "152,064 variants x 2,013 NQ trading days, RTX 4050 laptop; warm GPU, one-time 0.2 s start-up excluded",
             color=c["ink2"], fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, f"engines-{mode}")
    plt.close(fig)


def draw_kernel(mode, c, steps):
    fig, ax = plt.subplots(figsize=(8, 2.9))
    labels = [s[0] for s in steps][::-1]
    vals = [s[1] for s in steps][::-1]
    colors = [c["accent"] if i == 0 else c["rest"] for i in range(len(vals))]
    ax.barh(labels, vals, color=colors, height=0.62)
    base = steps[0][1]
    for y, v in enumerate(vals):
        ax.text(v + base * 0.012, y, f"{v:.0f} ms" + ("" if v == base else f"  ({base / v:.2f}x)"),
                va="center", fontsize=10, color=c["ink"], fontweight="bold" if y == 0 else "normal")
    ax.set_xlim(0, base * 1.25)
    ax.set_xlabel("simulation kernel time, full default grid (ms)", color=c["ink2"], fontsize=10)
    style(ax, c)
    fig.suptitle(f"Kernel time, {base:.0f} ms to {vals[0]:.0f} ms, checksum unchanged at every step",
                 x=0.01, ha="left", color=c["ink"], fontsize=12, fontweight="bold")
    fig.text(0.01, 0.86, "each step kept only after an A/B on one binary (results/)",
             color=c["ink2"], fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, f"kernel-{mode}")
    plt.close(fig)


def main():
    global PREVIEW
    import sys
    if "--preview" in sys.argv:
        PREVIEW = sys.argv[sys.argv.index("--preview") + 1]
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.fonttype"] = "path"  # text as outlines: same look on every viewer's OS
    plt.rcParams["font.family"] = "DejaVu Sans"
    e, k = engines(), kernel_steps()
    for mode, c in MODES.items():
        draw_engines(mode, c, e)
        draw_kernel(mode, c, k)
    for row in e:
        print("engine", row)
    for row in k:
        print("kernel", row)


if __name__ == "__main__":
    main()
