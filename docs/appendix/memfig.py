import csv, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#9c9c9c"})
BLUE, ORANGE, AQUA, YELLOW, MAG, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
INK, INK2, GRID, SURF = "#1f2328", "#59636e", "#d0d7de", "#ffffff"
CLS = {"weights": BLUE, "KV cache": ORANGE, "activations": AQUA}
def cls(n):
    if n.startswith("cache_k") or n.startswith("cache_v"): return "KV cache"
    if n.endswith(".weight") or n.endswith(".bias"): return "weights"
    return "activations"
def tensors(path):
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    st = max(int(r["step"]) for r in rows)
    return [(int(r["data"], 16), int(r["nbytes"]), cls(r["name"]), r["name"]) for r in rows if int(r["step"]) == st]

def addr_map(ax, path, title):
    T = tensors(path); lo = min(a for a, b, c, n in T); hi = max(a + b for a, b, c, n in T)
    G = 2**30
    for a, b, c, n in sorted(T, key=lambda t: -t[1]):
        ax.add_patch(Rectangle(((a - lo) / G, 0.15), max(b / G, 0.004), 0.7, color=CLS[c], lw=0))
    ax.set_xlim(0, (hi - lo) / G); ax.set_ylim(0, 1); ax.set_yticks([])
    ax.set_xlabel(f"virtual address − {lo:#x}  (GiB)", color=INK2)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    agg = {}
    for a, b, c, n in T:
        g = agg.setdefault(c, [1 << 64, 0, 0]); g[0] = min(g[0], a); g[1] = max(g[1], a + b); g[2] += b
    big = {}
    for a, b, c, n in T:
        if c not in big or b > big[c][1]: big[c] = (a, b)
    for c, (a, e, b) in agg.items():
        mid = (big[c][0] + big[c][1] / 2 - lo) / G if c != "weights" else ((a + e) / 2 - lo) / G
        lvl = 1.62 if c == "activations" else 1.18
        ax.annotate((f"{c}\n{b/2**20:,.0f} MiB" if b >= 2**20 else f"{c}\n{b/1024:,.0f} KiB"), (mid, 0.85), (mid, lvl), ha="center", va="bottom", fontsize=10.5, color=INK,
                    xycoords="data", textcoords="data", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=92)

def kv_detail(ax, path):
    T = sorted([t for t in tensors(path) if t[2] == "KV cache"])
    a0 = T[0][0]; M = 2**20
    for i, (a, b, c, n) in enumerate(T[:8]):
        x = (a - a0) / M
        ax.add_patch(Rectangle((x, 0.15), b / M - 1.5, 0.7, color=ORANGE if "_k_" in n else "#f9a77d", lw=0))
        ax.text(x + b / M / 2, 0.5, n.replace("cache_", "").replace("_l", " L"), ha="center", va="center", fontsize=9.5, color=INK)
    ax.set_xlim(0, (T[7][0] + T[7][1] - a0) / M); ax.set_ylim(0, 1); ax.set_yticks([])
    ax.set_xlabel("MiB from start of the KV cache (first 4 of 28 layers; each K or V = 32,768 tokens × 4 heads × 128 × f16 = 32 MiB)", color=INK2, fontsize=10)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)

def bitfield(ax, y, fields, label, total=None):
    total = sum(f[1] for f in fields)
    # fields: list of (name, nbits, color) from MSB to LSB
    x = 0
    for name, n, col in fields:
        ax.add_patch(Rectangle((x, y), n - 0.08, 0.62, color=col, lw=0))
        hi_bit = total - 1 - x; lo_bit = hi_bit - n + 1
        ax.text(x + n / 2, y + 0.31, name, ha="center", va="center", fontsize=9.5 if n >= 3 else 8.5,
                color="white" if col not in (YELLOW, "#d0d7de", AQUA) else INK)
        ax.text(x + n / 2, y - 0.17, f"{hi_bit}" if n == 1 else f"{hi_bit}–{lo_bit}", ha="center", va="center", fontsize=8, color=INK2)
        x += n
    ax.text(-0.6, y + 0.31, label, ha="right", va="center", fontsize=10.5, color=INK)

def bits_panel(ax, rows, total, title, note):
    for i, (label, f) in enumerate(rows):
        bitfield(ax, (len(rows) - 1 - i) * 1.15, f, label, total)
    ax.set_xlim(-14, total + 0.5); ax.set_ylim(-0.5, len(rows) * 1.15); ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12.5, color=INK)
    ax.text(-14, -0.55, note, fontsize=9.5, color=INK2, va="top")

which = sys.argv[1]
if which == "cpu":
    fig = plt.figure(figsize=(13, 13.2)); gs = fig.add_gridspec(4, 1, height_ratios=[3.3, 1.5, 1.0, 2.4], hspace=0.9)
    ax = fig.add_subplot(gs[0]); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(-1.5, 5.2)
    ax.set_title("(a) node01 physical memory, read from EDAC on 2026-12-03: 16 × 32 GB DDR4 DIMMs (EDAC: 'Unbuffered-DDR4', x4), 512 GB", loc="left", fontsize=12.5, color=INK)
    pop = {(0, 0): 2, (0, 1): 2, (0, 2): 1, (1, 0): 1, (1, 1): 1, (1, 2): 1}
    for s in range(2):
        x0 = 0.2 + s * 6.5
        ax.add_patch(FancyBboxPatch((x0, 0.2), 6.1, 4.6, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#f6f8fa", ec=GRID))
        ax.text(x0 + 0.2, 4.45, f"Socket {s} · Xeon Gold 6226R · 16 cores · 256 GB", fontsize=10, color=INK)
        for mc in range(2):
            mx = x0 + 0.2 + mc * 2.95
            ax.add_patch(Rectangle((mx, 0.45), 2.75, 3.65, fc="white", ec=GRID))
            ax.text(mx + 1.375, 3.8, f"memory controller {mc}", ha="center", fontsize=9.5, color=INK2)
            for ch in range(3):
                cx = mx + 0.15 + ch * 0.88
                ax.text(cx + 0.38, 3.35, f"ch {ch}", ha="center", fontsize=9, color=INK2)
                for slot in range(2):
                    on = slot < pop[(mc, ch)]
                    ax.add_patch(Rectangle((cx + 0.08, 0.75 + slot * 1.25), 0.6, 1.1, fc=BLUE if on else "white", ec=BLUE if on else GRID, ls="-" if on else "--"))
                    ax.text(cx + 0.38, 1.3 + slot * 1.25, "32 GB" if on else "empty", rotation=90, ha="center", va="center", fontsize=8.5, color="white" if on else INK2)
    ax.text(0.2, 0.0, "6 DDR4 channels per socket (12 in the node). Channels 0 and 1 of controller 0 carry two DIMMs, the other four one each. DIMM speed is not readable without root;\nDDR4-2933 (the 6226R's rated maximum) is assumed in the 'd4r6' model: one socket, 6 channels, ≈141 GB/s peak.", fontsize=9.5, color=INK2, va="top")
    addr_map(fig.add_subplot(gs[1]), sys.argv[2], "(b) Virtual address space of llama.cpp, Qwen2.5-7B Q4_K_M, 32k context, decode step 16 (from tensors.tsv)")
    kv_detail(fig.add_subplot(gs[2]), sys.argv[2])
    O, C, B, R, CH = "#d0d7de", AQUA, ORANGE, VIOLET, BLUE
    bits_panel(fig.add_subplot(gs[3]), [
        ("DDR4-2933, 6 ch\n(d4r6, per channel)", [("row 17", 17, R), ("bank 5", 5, B), ("column 7", 7, C), ("64 B line", 6, O)]),
        ("DDR5-4800, 16 sub-ch\n(x16)", [("row 16", 16, R), ("bank 5", 5, B), ("col 4", 4, C), ("channel 4", 4, CH), ("col 2", 2, C), ("64 B line", 6, O)]),
    ], 37, "(c) How a physical address is split (default RoBaRaCoCh; the XOR proposal rewrites bank bits as bank ⊕ f(row bits))",
       "d4r6: channel = (address >> 8) mod 6, i.e. 256 B chunks rotate over the 6 channels; fields = address inside one channel (35 bits);\nbank 5 = rank (1) + bank group (2) + bank (2) of a dual-rank 16Gb x8 DIMM.\nx16: 256 B channel interleave, then 16 sub-channels; 37-bit physical address. Placement before this: packed, shuffled 4 KiB pages, or 2 MiB pages (THP) on random frames of a 32 GB pool.")
    fig.savefig(sys.argv[3], dpi=110, bbox_inches="tight", facecolor=SURF)
else:
    fig = plt.figure(figsize=(13, 14.2)); gs = fig.add_gridspec(4, 1, height_ratios=[4.0, 1.5, 1.0, 2.9], hspace=0.9)
    ax = fig.add_subplot(gs[0]); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(-1.6, 4.3)
    ax.set_title("(a) Tesla V100-PCIE-16GB (node04 has two): 4 HBM2 stacks × 8 channels = 32 channels, 4096-bit, 877 MHz, ECC on", loc="left", fontsize=12.5, color=INK)
    ax.add_patch(FancyBboxPatch((3.2, 1.0), 6.6, 2.3, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#f6f8fa", ec=GRID))
    ax.text(6.5, 2.75, "GV100 die: 80 SMs · 6 MB L2 (64 slices) · 32 memory partitions", ha="center", fontsize=10.5, color=INK)
    ax.text(6.5, 2.25, "Accel-Sim SM7_QV100: core 1447 MHz, DRAM 850 MHz, FR-FCFS", ha="center", fontsize=9.5, color=INK2)
    ax.text(6.5, 1.75, "Ramulator 2.1: HBM2_2Gb, 1600 Mbps, 32 controllers", ha="center", fontsize=9.5, color=INK2)
    for k, (sx, sy) in enumerate([(0.3, 2.4), (0.3, 0.3), (10.2, 2.4), (10.2, 0.3)]):
        ax.add_patch(FancyBboxPatch((sx, sy), 2.5, 1.6, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec=BLUE))
        ax.text(sx + 1.25, sy + 1.32, f"HBM2 stack {k} · 4 GB", ha="center", fontsize=9.5, color=INK)
        for c in range(8):
            ax.add_patch(Rectangle((sx + 0.12 + c * 0.285, sy + 0.2), 0.24, 0.85, fc=BLUE, lw=0))
        ax.text(sx + 1.25, sy - 0.02, f"channels {8*k}–{8*k+7}", ha="center", va="top", fontsize=8.5, color=INK2)
    ax.text(0.3, -0.15, "Each channel modelled as 2 pseudo-channels × 4 bank groups × 4 banks = 32 banks; 2^14 rows; 1 KiB row per pseudo-channel bank (32 sectors of 32 B).\nhit / miss / conflict = 12 / 24 / 36 memory cycles (CL = tRCD = tRP = 12).", fontsize=9.5, color=INK2, va="top")
    addr_map(fig.add_subplot(gs[1]), sys.argv[2], "(b) GPU virtual address space (cudaMalloc), Qwen2.5-7B Q4_K_M, 32k context, traced decode step (from capture.tensors.tsv)")
    kv_detail(fig.add_subplot(gs[2]), sys.argv[2])
    O, C, B, R, CH = "#d0d7de", AQUA, ORANGE, VIOLET, BLUE
    bits_panel(fig.add_subplot(gs[3]), [
        ("256 B interleave\n(default; weights\nin the hybrid)", [("row 14", 14, R), ("bank 5", 5, B), ("col 2", 2, C), ("channel 5", 5, CH), ("col 3", 3, C), ("32 B", 5, O)]),
        ("2 KiB interleave\n(KV-cache pages\nin the hybrid)", [("row 14", 14, R), ("bank 4", 4, B), ("channel 5", 5, CH), ("b", 1, B), ("column 5", 5, C), ("32 B", 5, O)]),
    ], 34, "(c) How a 34-bit (16 GB) physical address is split on HBM2",
       "Pages are 2 MiB (bits 0–20 stay inside a page): 'packed' gives frames in first-touch order, 'thp' permutes them over 8,192 frames (seed 1).\nThe hybrid proposal uses the 2 KiB layout on pages that are mostly KV cache and the 256 B layout plus a fixed channel hash elsewhere,\nimplemented as a permutation of bits 8–15 inside each KV page, so pages never move.")
    fig.savefig(sys.argv[3], dpi=110, bbox_inches="tight", facecolor=SURF)
print("ok", sys.argv[3])
