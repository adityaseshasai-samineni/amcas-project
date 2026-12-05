#!/usr/bin/env python3
"""Figures for the AMCAS term paper (docs/paper/amcas_paper.tex).

Run from the repo root:  python3 docs/paper/gpu_tables.py && python3 docs/paper/make_figs.py
Writes docs/paper/figs/*.pdf. Every number comes from files already in the repository:
  analysis/fullscale/tables.md     (DRAM reads attributed by tensor class, CPU DynamoRIO runs)
  analysis/fullscale/headline.md   (H1: global XOR bank hash vs default, saturated, THP, 12M-read window)
  docs/paper/gpu_tables.json       (GPU fixed configurations per window, from gpu_tables.py)
"""
import json, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = "docs/paper/figs"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": "#59636e",
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
INK, INK2, GRID = "#14262A", "#59636e", "#d9dee3"
CPU, GPU = "#A84B17", "#146568"
CLS = {"dense weights": "#2F6DB5", "expert weights": "#7FA7D9", "KV cache": "#C4511F", "activations": "#D9A23A"}


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)


# ---------------------------------------------------------------- 1. pipeline diagram
def pipeline():
    fig, ax = plt.subplots(figsize=(7.16, 2.7))
    ax.set_xlim(0, 100); ax.set_ylim(-2.2, 33); ax.axis("off")
    def box(x, y, w, h, title, body, col, dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc="white", ec=col,
                                    lw=1.0, ls="--" if dashed else "-"))
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=6.8, color=col, weight="bold")
        ax.text(x + w / 2, y + h - 4.2, body, ha="center", va="top", fontsize=5.7, color=INK, linespacing=1.2)
    def arrow(x1, y1, x2, y2, col):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, mutation_scale=8))
    W, H = 15.9, 12.0
    xs = [0.3 + 16.75 * i for i in range(6)]
    cpu = [("Native run", "llama.cpp, Xeon\nGold 6226R, 4 thr;\nstep timestamps"),
           ("Memory trace", "DynamoRIO 11.3\ndrmemtrace: every\nload/store + PC"),
           ("Step windows", "record_filter cuts\none decode step;\nloading dropped"),
           ("Cache model", "drcachesim, 22 MiB\n11-way LLC + stride\nprefetch; LLC misses"),
           ("Classify + place", "tensor class per\nmiss; packed or\n2 MiB pages"),
           ("DRAM replay", "Ramulator 2.1\nDDR4-2933 6 ch,\nDDR5 16 sub-ch")]
    gpu = [("Native run", "llama.cpp CUDA,\n2x V100; one step\nin profiler window"),
           ("SASS trace", "NVBit: every warp\ninstruction + thread\naddresses"),
           ("GPU timing sim", "Accel-Sim V100\n(80 SM, 6 MB L2);\nL2->DRAM export"),
           ("Sector stream", "32 B sectors on\n2 MiB pages,\npacked / THP"),
           ("DRAM replay", "Ramulator 2.1 +\nDRAMsim3; HBM2,\n128 MB windows"),
           ("Proposal tests", "fixed mask, hybrid\ninterleave, held-out\nwindows")]
    ax.text(0.3, 32.8, "CPU route (19 workloads, DDR)", fontsize=7.5, color=CPU, weight="bold", va="top")
    ax.text(0.3, 16.4, "GPU route (20 workloads, 29 windows, HBM2)", fontsize=7.5, color=GPU, weight="bold", va="top")
    for i, (t, b) in enumerate(cpu):
        box(xs[i], 18.2, W, H, t, b, CPU)
        if i: arrow(xs[i - 1] + W + 0.15, 24.2, xs[i] - 0.15, 24.2, CPU)
    for i, (t, b) in enumerate(gpu):
        box(xs[i], 1.8, W, H, t, b, GPU)
        if i: arrow(xs[i - 1] + W + 0.15, 7.8, xs[i] - 0.15, 7.8, GPU)
    ax.text(50, -1.9, "Gates: traced output = untraced output (all runs); GPU DRAM bytes per kernel vs Nsight Compute on the real V100.",
            ha="center", va="bottom", fontsize=6.4, color=INK2, style="italic")
    fig.savefig(f"{OUT}/fig_pipeline.pdf", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- 2. DRAM traffic per decode token by class (CPU)
def traffic():
    txt = open("analysis/fullscale/tables.md").read()
    sec = txt.split("## Attribution of DRAM reads by tensor class")[1].split("\n## ")[0]
    gb = {}
    for line in sec.splitlines():
        p = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(p) >= 4 and p[1] in CLS:
            gb.setdefault(p[0], {}).setdefault(p[1], float(p[3]))  # first table in the section = GB per token
    runs = [("0.5B\nshort", "qwen25-05b-q4_0_attr"), ("0.5B\n32k", "qwen25-05b-q4_0_attr_c32k"),
            ("7B\n1k", "qwen2.5-7b-instruct-q4_k_m_attr_c1k"), ("7B\n8k", "qwen2.5-7b-instruct-q4_k_m_attr_c8k"),
            ("7B\n32k", "qwen2.5-7b-instruct-q4_k_m_attr_c32k"), ("30B\nshort", "Qwen3-30B-A3B-Q4_K_M_attr"),
            ("30B\n1k", "Qwen3-30B-A3B-Q4_K_M_attr_c1k"), ("30B\n32k", "Qwen3-30B-A3B-Q4_K_M_attr_c32k")]
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    for i, (lab, run) in enumerate(runs):
        bottom = 0.0
        for c, col in CLS.items():
            v = gb[run].get(c, 0.0)
            if v > 0:
                ax.bar(i, v, 0.66, bottom=bottom, color=col, edgecolor="white", lw=0.5, label=c if i == 5 or (i == 4 and c != "expert weights") else None)
                bottom += v
        ax.text(i, bottom + 0.2, f"{bottom:.1f}", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.set_xticks(range(len(runs))); ax.set_xticklabels([r[0] for r in runs])
    ax.set_ylabel("DRAM reads per token (GB)"); ax.set_ylim(0, 15.5); clean(ax)
    h, l = ax.get_legend_handles_labels(); d = dict(zip(l, h))
    ax.legend([d[k] for k in CLS if k in d], [k for k in CLS if k in d], loc="upper left", frameon=False, ncol=2)
    fig.savefig(f"{OUT}/fig_traffic.pdf", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- 3. address layouts and where the proposals act
def mapping():
    rows = [("DDR4-2933, 6 ch\n(per channel)", [("row", 17, "#6A5ACD"), ("bank", 5, CPU), ("column", 7, "#3A9E8C"), ("line", 6, "#C9CED3")],
             "channel = (addr >> 8) mod 6"),
            ("DDR5-4800,\n16 sub-ch", [("row", 16, "#6A5ACD"), ("bank", 5, CPU), ("col", 4, "#3A9E8C"), ("ch", 4, GPU), ("col", 2, "#3A9E8C"), ("line", 6, "#C9CED3")], ""),
            ("HBM2, 256 B\ninterleave", [("row", 14, "#6A5ACD"), ("bank", 5, "#D08A5C"), ("col", 2, "#3A9E8C"), ("channel", 5, GPU), ("col", 3, "#3A9E8C"), ("32 B", 5, "#C9CED3")], ""),
            ("HBM2, 2 KiB\ninterleave", [("row", 14, "#6A5ACD"), ("bank", 4, "#D08A5C"), ("channel", 5, GPU), ("b", 1, "#D08A5C"), ("column", 5, "#3A9E8C"), ("32 B", 5, "#C9CED3")], "")]
    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    ax.set_xlim(-11.5, 40); ax.set_ylim(-3.1, len(rows) * 2.2 + 0.4); ax.axis("off")
    scale = 1.0
    for r, (name, fields, note) in enumerate(rows):
        y = (len(rows) - 1 - r) * 2.2 + 0.6
        tot = sum(f[1] for f in fields); x = 40 - tot * scale; hi = tot - 1
        ax.text(-11.5, y + 0.45, name, va="center", ha="left", fontsize=6.6, color=INK, linespacing=1.1)
        for lab, n, col in fields:
            ax.add_patch(Rectangle((x, y), n * scale, 0.9, fc=col, ec="white", lw=0.8))
            short = {"column": "col", "channel": "chan", "bank": "bank"}.get(lab, lab) if n >= 4 else {"channel": "ch", "column": "c", "bank": "b", "col": "c", "line": "ln", "32 B": "32B"}.get(lab, lab[:2])
            ax.text(x + n * scale / 2, y + 0.45, short, ha="center", va="center", fontsize=5.4 if n >= 4 else 5.0,
                    color="white" if col not in ("#C9CED3",) else INK)
            ax.text(x + n * scale / 2, y - 0.08, f"{hi}-{hi - n + 1}" if n > 1 else f"{hi}", ha="center", va="top", fontsize=4.8, color=INK2)
            x += n * scale; hi -= n
        if note:
            ax.text(40, y + 1.05, note, ha="right", va="bottom", fontsize=5.6, color=INK2, style="italic")
    ax.text(-11.5, -3.0, "CPU proposal: bank bit k $\\leftarrow$ bank bit k $\\oplus$ up to 3 row bits (DDR).\n"
            "GPU proposal: KV-cache pages use the 2 KiB layout; other pages 256 B\nwith channel bits $\\oplus$ row bits.",
            fontsize=6.2, color=INK, va="bottom", linespacing=1.25)
    fig.savefig(f"{OUT}/fig_mapping.pdf", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- 4. CPU: XOR bank hash per workload (H1)
def cpu_xor():
    txt = open("analysis/fullscale/headline.md").read()
    sec = txt.split("## H1.")[1].split("\n## ")[0]
    d = {}
    for line in sec.splitlines():
        p = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(p) >= 4 and p[1] in ("DDR4 1ch", "DDR5 16 sub-ch"):
            d.setdefault(p[0], {})[p[1]] = float(p[3].rstrip("%"))
    order = ["7B 1k", "7B 8k", "7B 32k", "0.5B 32k", "30B short", "30B 1k", "30B 32k", "7B B=4, 8k each", "7B B=4, 32k each",
             "7B B=16, 512 each", "30B B=4, 512 each", "30B B=16, 512 each", "7B prefill (30 tok)", "7B prefill (512 tok, ub32)", "30B prefill (30 tok)"]
    lab = {"7B B=4, 8k each": "7B 4x8k", "7B B=4, 32k each": "7B 4x32k", "7B B=16, 512 each": "7B 16x512",
           "30B B=4, 512 each": "30B 4x512", "30B B=16, 512 each": "30B 16x512", "7B prefill (30 tok)": "7B prefill",
           "7B prefill (512 tok, ub32)": "7B prefill 512", "30B prefill (30 tok)": "30B prefill"}
    order = [o for o in order if o in d]
    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    ys = range(len(order))
    for k, (dram, col, off) in enumerate((("DDR5 16 sub-ch", CPU, -0.19), ("DDR4 1ch", "#E3A27A", 0.19))):
        ax.barh([y + off for y in ys], [d[o][dram] for o in order], 0.36, color=col, label=dram.replace("1ch", "1 channel"))
    ax.set_yticks(list(ys)); ax.set_yticklabels([lab.get(o, o) for o in order]); ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.6); ax.set_xlabel("DRAM cycles vs default mapping (%), open page")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(f"{OUT}/fig_cpu_xor.pdf", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- 5. GPU: fixed configurations on every window
def gpu_windows():
    G = json.load(open("docs/paper/gpu_tables.json"))
    name = {"q7_1k": "7B 1k", "q7_8k": "7B 8k", "q05_short": "0.5B short", "q7_32k": "7B 32k", "q7_32k_t2": "7B 32k t2",
            "q05_32k": "0.5B 32k", "q7_B16P512": "7B 16x512", "q7_B4P8192": "7B 4x8k", "q7_B4P32768": "7B 4x32k",
            "q7_pf32": "7B pf", "q7_ub32": "7B pf512", "q30_short": "30B short", "q30_1k": "30B 1k", "q30_32k": "30B 32k",
            "q30_n4": "30B 4 steps", "q30_B4P512": "30B 4x512", "q30_B16P512": "30B 16x512", "q30_B4P8192": "30B 4x8k",
            "q30_B4P32768": "30B 4x32k", "q30_pf32": "30B pf"}
    cls = G["classes"]
    W = sorted(G["per_window"], key=lambda w: (cls.index(w["class"]), w["case"], w["eval"]))
    seen = {}
    labels = []
    for w in W:
        n = sum(1 for v in W if v["case"] == w["case"])
        seen[w["case"]] = seen.get(w["case"], 0) + 1
        labels.append(name[w["case"]] + (f" {'ab'[seen[w['case']] - 1]}" if n > 1 else ""))
    fig, ax = plt.subplots(figsize=(7.16, 2.35))
    x = range(len(W))
    series = [("2 KiB everywhere + T256", "#E3A27A", "s"), ("channel hash + T256", "#7FB3AE", "^"), ("hybrid (proposal)", GPU, "o")]
    for k, (s, col, mk) in enumerate(series):
        ax.scatter([i + (k - 1) * 0.22 for i in x], [w[s] for w in W], s=13 if s != "hybrid (proposal)" else 18, color=col, marker=mk,
                   label=s, zorder=3, edgecolors="white", linewidths=0.4)
    ax.axhline(1.0, color=INK, lw=0.7); ax.set_yscale("log")
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]); ax.set_yticklabels(["0.5", "0.6", "0.7", "0.8", "0.9", "1.0", "1.2", "1.5"]); ax.minorticks_off()
    ax.set_ylim(0.48, 2.25); ax.set_ylabel("DRAM cycles / default")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=6.2)
    prev, start = None, 0
    for i, w in enumerate(W + [None]):
        c = w["class"] if w else None
        if c != prev and prev is not None:
            ax.text((start + i - 1) / 2, 2.2, prev.replace(" ", "\n"), ha="center", va="top", fontsize=6.0, color=INK2, linespacing=1.0)
            if w: ax.axvline(i - 0.5, color=GRID, lw=0.7)
            start = i
        prev = c
    ax.set_xlim(-0.6, len(W) - 0.4); clean(ax)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(f"{OUT}/fig_gpu_windows.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    pipeline(); traffic(); mapping(); cpu_xor(); gpu_windows()
    print("wrote figs to", OUT)
