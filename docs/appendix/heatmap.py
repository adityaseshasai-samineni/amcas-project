#!/usr/bin/env python3
"""Heatmaps of what we varied against the result: DRAM cycles relative to the default configuration.

Run from the repo root:  python3 docs/appendix/heatmap.py
Writes docs/appendix/heatmap_cpu_ddr5.png, heatmap_cpu_ddr4.png, heatmap_gpu.png.

CPU: cluster-data/results/fullscale/grid/*/replay.json (Ramulator 2.1, saturated, 4M-read window at 30% of one
decode step). 2 MiB THP placement. Ratio = cycles / cycles(identity RoBaRaCoCh, Open) of the same workload and DRAM.
GPU: cluster-data/results/gpu/campaign_20261120 runs/*/ctx_*/policy_grid/results.json (per-window grid, XOR masks
fitted in-sample) and hybrid/results.json (fixed configurations, nothing fitted on the window). Packed placement.
Ratio = cycles / cycles(identity, 256 B interleave, Open) of the same window. Below 1 = fewer cycles.
"""
import glob, json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

OUT = "docs/appendix"
INK, INK2, SURF, NA = "#14262A", "#3F5457", "#FFFFFF", "#E4E6E1"
GOOD, MID, BAD = "#146568", "#F1F1EC", "#A84B17"
CMAP = LinearSegmentedColormap.from_list("amcas_div", [GOOD, "#7FB3AE", MID, "#E3A27A", BAD])
NORM = Normalize(-1.0, 1.0)  # log2(ratio), clipped to 0.5 .. 2
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})

NAME = {"q7_1k": "7B 1k", "q7_8k": "7B 8k", "q05_short": "0.5B short", "q7_32k": "7B 32k", "q7_32k_t2": "7B 32k tok 2",
        "q05_32k": "0.5B 32k", "q7_B16P512": "7B 16×512", "q7_B4P8192": "7B 4×8k", "q7_B4P32768": "7B 4×32k",
        "q7_pf32": "7B prefill 25", "q7_ub32": "7B prefill 512", "q30_short": "30B short", "q30_1k": "30B 1k",
        "q30_32k": "30B 32k", "q30_n4": "30B 4 steps", "q30_B4P512": "30B 4×512", "q30_B16P512": "30B 16×512",
        "q30_B4P8192": "30B 4×8k", "q30_B4P32768": "30B 4×32k", "q30_pf32": "30B prefill",
        "g5_q05_1024_decode": "0.5B 1k", "g5_q05_short_decode": "0.5B short", "g5_s15_1024_decode": "s15M 1k",
        "g5_s15_4096_decode": "s15M 4k", "g5_s15_short_decode": "s15M short", "g5_s15_short_prefill": "s15M prefill"}
CLASSES = [("dense short", ["q7_1k", "q7_8k", "q05_short"]), ("dense 32k", ["q7_32k", "q7_32k_t2", "q05_32k"]),
           ("dense batched", ["q7_B16P512", "q7_B4P8192", "q7_B4P32768"]), ("dense prefill", ["q7_pf32", "q7_ub32"]),
           ("MoE decode", ["q30_short", "q30_1k", "q30_32k", "q30_n4"]),
           ("MoE batched", ["q30_B4P512", "q30_B16P512", "q30_B4P8192", "q30_B4P32768"]), ("MoE prefill", ["q30_pf32"]),
           ("small-model controls", ["g5_q05_1024_decode", "g5_q05_short_decode", "g5_s15_1024_decode",
                                     "g5_s15_4096_decode", "g5_s15_short_decode", "g5_s15_short_prefill"])]
MAPN = {"xor_global": "XOR bank hash", "xor_global_chan": "XOR bank + channel", "chan": "XOR channel hash",
        "region": "per-region XOR", "mop": "MOP4CL", "mopxor": "MOP4CLXOR", "chra": "ChRaBaRoCo", "bitrev": "bit reversal",
        "naive": "naive XOR", "expert_hash": "expert-aware hash", "expert_lin": "expert-aware linear"}
POLN = {"ClosedCAP": "Closed page (CAP)", "Timeout16": "Timeout 16", "Timeout64": "Timeout 64", "Timeout256": "Timeout 256",
        "Region": "Region", "HAPPY": "HAPPY", "HAPPYcnt": "HAPPY counter", "Adaptive": "Adaptive", "Adaptive7_4": "Adaptive 7/4"}


def gm(xs):
    xs = [x for x in xs if x is not None]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def draw(cols, groups, blocks, title, sub, path, highlight=()):
    """cols: [(label, class)], blocks: [(block title, [(row label, [ratio or None per col])])]"""
    rows = [(b, lab, v) for b, rs in blocks for lab, v in rs]
    k = 1.0 if title else 1.3  # slide versions: larger type
    ncol = len(cols) + 1  # + geomean column
    gap = 0.35
    # x positions: a small gap between classes and before the geomean column
    xs, x, prev = [], 0.0, None
    for lab, c in cols:
        if prev is not None and c != prev: x += gap
        xs.append(x); x += 1; prev = c
    xs.append(x + gap * 1.6)
    ys, y, prevb = [], 0.75, None  # room for the first block title below the class headers
    for b, lab, v in rows:
        if prevb is not None and b != prevb: y += 0.75
        ys.append(y); y += 1; prevb = b
    W, H = xs[-1] + 1, y
    cw, rh, LM, RM = 0.62, 0.46, 3.3 * k, 0.3  # inches
    TM = 2.15 if title else 1.35
    BM = 0.35 + 0.083 * k * max(len(l) for l, _ in cols) * math.sin(math.radians(40))
    FW, FH = LM + W * cw + RM, TM + H * rh + BM
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([LM / FW, BM / FH, W * cw / FW, H * rh / FH])
    ax.set_xlim(-0.05, W + 0.05); ax.set_ylim(H + 0.05, -0.05); ax.axis("off")
    for (b, lab, v), yy in zip(rows, ys):
        vals = list(v) + [gm(v)]
        for xx, r in zip(xs, vals):
            if r is None:
                ax.add_patch(Rectangle((xx + 0.04, yy + 0.04), 0.92, 0.92, color=NA, lw=0))
                ax.text(xx + 0.5, yy + 0.5, "–", ha="center", va="center", fontsize=10 * k, color=INK2)
                continue
            z = max(-1.0, min(1.0, math.log2(r)))
            col = CMAP(NORM(z))
            ax.add_patch(Rectangle((xx + 0.04, yy + 0.04), 0.92, 0.92, color=col, lw=0))
            lum = 0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2]
            ax.text(xx + 0.5, yy + 0.52, f"{r:.2f}", ha="center", va="center", fontsize=9.6 * k,
                    color="#FFFFFF" if lum < 0.5 else INK, fontweight="bold" if xx == xs[-1] else "normal")
        bold = lab in highlight
        ax.text(-0.25, yy + 0.52, lab, ha="right", va="center", fontsize=11.5 * k, color=INK, fontweight="bold" if bold else "normal")
        if bold:
            ax.add_patch(Rectangle((xs[0] - 0.02, yy + 0.0), xs[-1] + 1.04 - xs[0], 1.0, fill=False, ec=INK, lw=1.8))
    # block titles
    seen = set()
    for (b, lab, v), yy in zip(rows, ys):
        if b in seen: continue
        seen.add(b)
        from matplotlib.transforms import blended_transform_factory
        ax.text(0.18 / FW, yy - 0.12, b.upper(), ha="left", va="bottom", fontsize=10 * k, color=INK2, fontweight="bold",
                transform=blended_transform_factory(fig.transFigure, ax.transData), clip_on=False)
    # column labels and class headers
    for (lab, c), xx in zip(cols, xs):
        ax.text(xx + 0.5, H + 0.25, lab, ha="right", va="top", rotation=40, rotation_mode="anchor", fontsize=10.5 * k, color=INK)
    ax.text(xs[-1] + 0.5, H + 0.25, "geomean", ha="right", va="top", rotation=40, rotation_mode="anchor", fontsize=10.5 * k,
            color=INK, fontweight="bold")
    for g in groups:
        idx = [i for i, (lab, c) in enumerate(cols) if c == g]
        if not idx: continue
        x0, x1 = xs[idx[0]], xs[idx[-1]] + 1
        ax.plot([x0 + 0.06, x1 - 0.06], [-0.32, -0.32], color=INK2, lw=1.2, clip_on=False)
        ax.text((x0 + x1) / 2, -0.45, g, ha="center", va="bottom", fontsize=10.5 * k, color=INK, clip_on=False)
    import numpy as np, textwrap
    if title:  # slide versions leave the title and caption to the slide
        fig.text(0.18 / FW, 1 - 0.18 / FH, title, ha="left", va="top", fontsize=17, color=INK, fontweight="bold")
        wrap = int((FW * 0.70 - 0.2) * 72 / (11.5 * 0.56))
        fig.text(0.18 / FW, 1 - 0.62 / FH, "\n".join(textwrap.wrap(sub, wrap)), ha="left", va="top", fontsize=11.5, color=INK2, linespacing=1.45)
    # colour key, top right
    k0, k1 = (0.75, 0.97) if title else (0.25 / FW, (LM - 0.4) / FW)  # slide versions: top-left, above the row labels
    kx = fig.add_axes([k0, 1 - 0.95 / FH, k1 - k0, 0.2 / FH])
    kx.imshow(np.linspace(-1, 1, 256)[None, :], cmap=CMAP, norm=NORM, aspect="auto", extent=(-1, 1, 0, 1))
    kx.set_yticks([]); kx.set_xticks([-1, math.log2(2 / 3), math.log2(0.8), 0, math.log2(1.25), math.log2(1.5), 1])
    kx.set_xticklabels(["≤0.5", "0.67", "0.8", "1", "1.25", "1.5", "≥2"], fontsize=10, color=INK)
    for sp in kx.spines.values(): sp.set_visible(False)
    kx.tick_params(length=2, pad=2)
    fig.text(k0, 1 - 0.70 / FH, "fewer cycles (faster)", ha="left", va="bottom", fontsize=10.5, color=GOOD, fontweight="bold")
    fig.text(k1, 1 - 0.70 / FH, "more cycles (slower)", ha="right", va="bottom", fontsize=10.5, color=BAD, fontweight="bold")
    fig.text(k0, 1 - 0.40 / FH, "cycles ÷ default", ha="left", va="bottom", fontsize=11, color=INK, fontweight="bold")
    fig.savefig(path, dpi=150, facecolor=SURF)
    plt.close(fig)
    print("wrote", path)


# ------------------------------------------------------------------------------------------------ CPU
cpu = {}
for p in sorted(glob.glob("cluster-data/results/fullscale/grid/*/replay.json")):
    t = p.split("/")[-2]
    for r in json.load(open(p)):
        cpu[(t, r["placement"], r["dram"], r["mapping"], r["policy"])] = r["cycles"]
ctraces = sorted({k[0] for k in cpu})
for dram, dname, fname in (("x16", "DDR5-4800, 16 sub-channels", "heatmap_cpu_ddr5.png"),
                           ("d4r6", "DDR4-2933, 6 channels (the real node's memory)", "heatmap_cpu_ddr4.png")):
    cols = [(NAME[t], c) for c, ts in CLASSES for t in ts if t in ctraces]
    tr = [t for c, ts in CLASSES for t in ts if t in ctraces]
    pl = "thp"
    def ratio(t, m, pol, place=pl):
        b, v = cpu.get((t, pl, dram, "identity", "Open")), cpu.get((t, place, dram, m, pol))
        return v / b if b and v else None
    blocks = [("Mapping · Open page", [(MAPN[m] + (" (proposal)" if m == "xor_global" else ""), [ratio(t, m, "Open") for t in tr])
                                     for m in MAPN]),
              ("Page policy · default mapping", [(POLN[p], [ratio(t, "identity", p) for t in tr]) for p in POLN]),
              ("Placement · default mapping, Open", [("packed instead of 2 MiB THP", [ratio(t, "identity", "Open", "packed") for t in tr])])]
    n = sum(1 for t in tr for k in cpu if k[0] == t and k[2] == dram and k[4] != "OracleRec")
    draw(cols, [c for c, _ in CLASSES], blocks,
         f"CPU · {dname}: what we varied vs DRAM cycles",
         f"Ramulator 2.1, saturated replay of a 4M-read window per workload; 2 MiB pages. Each cell = cycles ÷ default (RoBaRaCoCh, Open) "
         f"on the same workload. XOR masks searched per workload. – = not run (expert maps need MoE; two region replays missing). {n:,} replays on this DRAM. "
         f"Saturated replay favours the channel hashes and MOP4CL(XOR); in the closed-loop model the channel hashes stop helping and MOP4CLXOR loses, which is why the bank hash is the proposal (report §7.2).",
         f"{OUT}/{fname}", highlight=("XOR bank hash (proposal)",))
    draw(cols, [c for c, _ in CLASSES], blocks, None, None, f"{OUT}/slide_{fname}", highlight=("XOR bank hash (proposal)",))

# ------------------------------------------------------------------------------------------------ GPU
ROOT = "cluster-data/results/gpu/campaign_20261120"
grid = {}
for f in sorted(glob.glob(f"{ROOT}/runs/*/ctx_*/policy_grid/results.json")):
    case, ctx = f.split("/")[-4], f.split("/")[-3]
    if case.endswith(("_c4", "_p520")): continue
    r = json.load(open(f)); r = r if isinstance(r, list) else r["results"]
    grid[f"{case}/{ctx}"] = {(x["mapping"], x["channel_interleave_bytes"], x["policy"]): x["cycles"] for x in r if x["placement"] == "packed"}
hyb = {}
for x in json.load(open(f"{ROOT}/hybrid/results.json")):
    hyb.setdefault((x["eval"], x["placement"]), {})[(x["mapping"], x["policy"])] = x["cycles"]


def krow(case):
    f = f"{ROOT}/runs/{case}/capture.tensors.tsv"
    if os.path.exists(f):
        for line in open(f):
            p = line.rstrip("\n").split("\t")
            if len(p) > 7 and p[1] == "cache_k_l0":
                return int(p[6]) * {"f16": 2, "f32": 4, "bf16": 2, "q8_0": 1}.get(p[4], 2)
    return 0


evals, cols = [], []
for c, ts in CLASSES:
    for t in ts:
        ctxs = sorted(e for e in grid if e.split("/")[0] == t)
        for i, e in enumerate(ctxs):
            evals.append(e); cols.append((NAME[t] + (f" · GPU {'ab'[i]}" if len(ctxs) > 1 else ""), c))


def g(e, m, il, pol):
    b, v = grid[e].get(("identity", 256, "Open")), grid[e].get((m, il, pol))
    return v / b if b and v else None


def h(e, m, pol, pl="packed"):
    R = hyb.get((e, pl), {}); b = hyb.get((e, "packed"), {}).get(("identity", "Open"))
    if m == "gated":
        m = "hyb_kv2k_chan" if krow(e.split("/")[0]) >= 1024 else "chan_pooled"
    v = R.get((m, pol))
    return v / b if b and v else None


GMAP = ["xor_global", "chan", "xor_global_chan", "region", "mop", "mopxor", "chra", "bitrev", "naive"]
blocks = [("Mapping · 256 B interleave, Open (masks fitted on the window)", [(MAPN[m], [g(e, m, 256, "Open") for e in evals]) for m in GMAP]),
          ("Channel interleave · Open", [("2 KiB, default mapping", [g(e, "identity", 2048, "Open") for e in evals]),
                                         ("2 KiB, XOR channel hash", [g(e, "chan", 2048, "Open") for e in evals])]),
          ("Page policy · default mapping, 256 B", [(POLN[p], [g(e, "identity", 256, p) for e in evals]) for p in POLN]),
          ("Fixed configurations · nothing fitted on the window", [
              ("channel hash (pooled) + T256", [h(e, "chan_pooled", "Timeout256") for e in evals]),
              ("2 KiB everywhere + T256", [h(e, "identity_2k", "Timeout256") for e in evals]),
              ("hybrid (proposal)", [h(e, "hyb_kv2k_chan", "Timeout256") for e in evals]),
              ("size-gated hybrid", [h(e, "gated", "Timeout256") for e in evals])]),
          ("Placement · default", [("2 MiB THP instead of packed", [h(e, "identity", "Open", "thp") for e in evals])])]
n = sum(len(grid[e]) for e in evals)
draw(cols, [c for c, _ in CLASSES], blocks,
     "GPU · V100 HBM2 (32 channels): what we varied vs DRAM cycles",
     f"Ramulator 2.1, saturated replay of a 4M-sector window per GPU context (35 windows, packed placement). Each cell = cycles ÷ default "
     f"(RoBaRaCoCh, 256 B interleave, Open) on the same window. Hybrid = KV pages 2 KiB, other pages 256 B + channel hash, Timeout 256.",
     f"{OUT}/heatmap_gpu.png", highlight=("hybrid (proposal)",))
# slide versions: dense + small-model windows, and MoE windows, so the numbers stay readable on a 1920 x 1080 slide
# The deck covers only the 20 Qwen workloads (29 windows): the gem5-matched control windows are left out of the slide versions.
G5Q = "0.5B (gem5)"
for part, keep in (("dense", lambda c: not c.startswith("MoE")), ("moe", lambda c: c.startswith("MoE"))):
    idx = [i for i, (lab, c) in enumerate(cols) if keep(c) and not evals[i].startswith("g5_")]
    sb = [(bt, [(lab, [v[i] for i in idx]) for lab, v in rs]) for bt, rs in blocks]
    sc = [(cols[i][0], G5Q if cols[i][1] == "small-model controls" else cols[i][1]) for i in idx]
    groups = [G5Q if c == "small-model controls" else c for c, _ in CLASSES]
    draw(sc, groups, sb, None, None, f"{OUT}/slide_heatmap_gpu_{part}.png", highlight=("hybrid (proposal)",))
    if part == "dense":  # numbers quoted on the slide
        for bt, rs in sb:
            for lab, v in rs:
                if lab in ("hybrid (proposal)", "size-gated hybrid", "2 KiB, default mapping", "ChRaBaRoCo", "bit reversal", "Closed page (CAP)"):
                    vv = [x for x in v if x]
                    print(f"  {lab}: geomean {gm(vv):.3f}  min {min(vv):.2f}  max {max(vv):.2f}  n={len(v)}")
