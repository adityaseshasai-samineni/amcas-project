#!/usr/bin/env python3
"""GPU fixed-configuration numbers over the 29 workload windows (no gem5-matched controls), for the term paper.

Same method as trace-pipeline/gpu/gpu_proposal_report.py (packed placement; ratio = cycles / cycles of identity, 256 B,
Open on the same window; geometric means). Writes docs/paper/gpu_tables.json.
"""
import collections, json, math, os
R = "cluster-data/results/gpu/campaign_20261120"
CLASS = {"q7_1k": "dense short", "q7_8k": "dense short", "q05_short": "dense short",
         "q7_32k": "dense 32k", "q7_32k_t2": "dense 32k", "q05_32k": "dense 32k",
         "q7_B16P512": "dense batched", "q7_B4P8192": "dense batched", "q7_B4P32768": "dense batched",
         "q7_pf32": "dense prefill", "q7_ub32": "dense prefill",
         "q30_short": "MoE decode", "q30_1k": "MoE decode", "q30_32k": "MoE decode", "q30_n4": "MoE decode",
         "q30_B4P512": "MoE batched", "q30_B16P512": "MoE batched", "q30_B4P8192": "MoE batched", "q30_B4P32768": "MoE batched",
         "q30_pf32": "MoE prefill"}
ORDER = ["dense short", "dense 32k", "dense batched", "dense prefill", "MoE decode", "MoE batched", "MoE prefill"]
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))


def krow(case):
    for line in open(f"{R}/runs/{case}/capture.tensors.tsv"):
        p = line.rstrip("\n").split("\t")
        if len(p) > 7 and p[1] == "cache_k_l0":
            return int(p[6]) * {"f16": 2, "f32": 4, "bf16": 2, "q8_0": 1}.get(p[4], 2)
    return 0


H = collections.defaultdict(dict); meta = {}
for x in json.load(open(f"{R}/hybrid/results.json")):
    if x["placement"] != "packed" or x["case"].startswith("g5_") or x["case"].endswith(("_c4", "_p520")):
        continue
    H[x["eval"]][(x["mapping"], x["policy"])] = x
    meta[x["eval"]] = x["case"]
X = collections.defaultdict(dict)
for x in json.load(open(f"{R}/xworkload/results.json")):
    if x["placement"] == "packed":
        X[x["eval"]][(x["mapping"], x["channel_interleave_bytes"], x["policy"])] = x["cycles"]
evals = sorted(H)
assert len(evals) == 29, len(evals)
cfgs = {"Timeout 256 only": ("identity", "Timeout256"), "channel hash + T256": ("chan_pooled", "Timeout256"),
        "2 KiB everywhere + T256": ("identity_2k", "Timeout256"), "hybrid (proposal)": ("hyb_kv2k_chan", "Timeout256")}
ratio = {}
for name, key in cfgs.items():
    ratio[name] = {e: H[e][key]["cycles"] / H[e][("identity", "Open")]["cycles"] for e in evals}
ratio["size-gated hybrid"] = {e: H[e][("hyb_kv2k_chan" if krow(meta[e]) >= 1024 else "chan_pooled", "Timeout256")]["cycles"]
                              / H[e][("identity", "Open")]["cycles"] for e in evals}
ratio["in-sample ceiling"] = {e: min(v for (m, _, _), v in X[e].items() if m == "identity" or m.endswith("_oracle"))
                              / X[e][("identity", 256, "Open")] for e in evals}
table = {}
for name, r in ratio.items():
    row = {c: round(gm([r[e] for e in evals if CLASS[meta[e]] == c]), 3) for c in ORDER}
    w = max(r, key=r.get)
    row.update(all=round(gm(list(r.values())), 3), worst=round(r[w], 3), worst_case=meta[w], worse=sum(v > 1.005 for v in r.values()))
    table[name] = row
per_window = [{"eval": e, "case": meta[e], "class": CLASS[meta[e]], "kv_share": H[e][("identity", "Open")].get("kv_sector_share"),
               "hit_default": H[e][("identity", "Open")]["row_hit_rate"],
               **{n: round(ratio[n][e], 4) for n in ratio}} for e in evals]
json.dump({"classes": ORDER, "table": table, "per_window": per_window}, open("docs/paper/gpu_tables.json", "w"), indent=1)
for n, row in table.items():
    print(f"{n:26s}", " ".join(f"{row[c]:.3f}" for c in ORDER), "| all", row["all"], "worst", row["worst"], row["worst_case"], "worse", row["worse"])
