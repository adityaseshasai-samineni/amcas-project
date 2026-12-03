# AMCAS: DRAM address mapping and row-buffer policy for transformer inference

**Final report, 2 December 2026.** Aditya Samineni (2026701023), Prasanna N R (2024102056).

This document collects the whole project in one place: the problem, every pipeline in detail, every experiment that was run, and what was observed. All numbers are traceable to generated tables in the repository (sources are listed in section 9). Where a number was later corrected, only the corrected value appears here.

**Contents**

1. Problem statement
2. Background: what "mapping" and "row-buffer policy" mean here
3. Pipelines in detail
4. Experiments done
5. Observations and results: validation
6. Observations and results: characterisation
7. Observations and results: mappings, policies and the proposals
8. Limitations
9. Where everything is

---

## 1. Problem statement

> **Address-Mapping and Row-Buffer Policy Optimization for Transformer Attention Access Patterns.**
> Attention and MoE (mixture-of-experts) workloads produce access patterns very different from classical HPC (irregular gather over KV-cache, expert-routing indirection). Using DRAMSim/Ramulator, characterize row-buffer hit rates for representative traces and propose an address-interleaving or row-buffer management policy tuned for this access class. **Deliverable:** trace-driven simulation study, proposed mapping policy, hit-rate/latency improvement numbers.

The statement asks for three things, and the report is organised around them:

| Asked for | Where it is answered |
|---|---|
| Representative attention and MoE DRAM traces, characterised for row-buffer hit rate with DRAMsim3 and Ramulator | Sections 3–6 |
| A proposed address-interleaving or row-buffer management policy for this access class | Section 7 (one proposal per platform: a bank XOR hash for CPU DDR, a class-aware channel interleave for GPU HBM2) |
| Hit-rate and latency improvement numbers against baselines and existing techniques | Section 7, with the caveats in section 8 |

**The gap we set out to fill** (from the literature survey): prior work on DRAM mapping (bit reversal, Shao and Davis 2005; GF(2) XOR mappings, Rotaru et al. 2026; HSRAI, Yuan 2026) and page policy (HAPPY, Ghasempour et al. 2016) does not study transformer attention and MoE traffic, and the closest LLM memory characterisation (Banasik 2025) stops at the CPU caches. Nobody had measured what LLM inference traffic looks like *at the DRAM controller* and which mapping and policy suit it.

---

## 2. Background: what "mapping" and "row-buffer policy" mean here

- **Address mapping** decides which channel, bank and row a physical address lands in. The default in both simulators is *RoBaRaCoCh* (row bits highest, then bank, rank, column, channel lowest), with consecutive 256 B chunks going to consecutive channels on the GPU (256 B channel interleave).
- **Interleave granularity** is how many consecutive bytes go to one channel before moving to the next. A coarser interleave (2 KiB) keeps a longer run in one channel; a finer one spreads it.
- **XOR hashing** replaces a bank or channel bit by the XOR of itself and some higher (row) bits. It costs a handful of XOR gates and breaks up power-of-two strides that would otherwise hit the same bank or channel.
- **Row buffer:** each bank keeps one row open. A *hit* reads the open row (fast, CL); a *miss* opens a row in an idle bank (tRCD + CL); a *conflict* first closes another row (tRP + tRCD + CL).
- **Row-buffer (page) policy** decides when to close a row: *Open* keeps it open until a conflict, *ClosedCAP* closes after each access, *Timeout-N* closes after N idle cycles, and *HAPPY* / *Adaptive* predict reuse.
- **Physical placement** is separate from mapping: how the OS places virtual pages in physical memory (we model packed 4 KiB, randomly placed 4 KiB, and 2 MiB huge pages, "THP").

---

## 3. Pipelines in detail

Every pipeline has the same three stages. The DRAM simulators never see the raw load/store trace: it first goes through a cache model, and only what leaves the last-level cache (misses, write-backs, prefetches) is replayed.

```
real llama.cpp inference ──► instruction / memory trace ──► cache model ──► DRAM request stream
         (output-identity gate)                                                  │
                                    same stream replayed many times ◄────────────┘
                                    (mapping × placement × page policy) in Ramulator 2.1 and DRAMsim3
                                                                                 │
                                    cycles, row hit/miss/conflict, latency vs the default configuration
```

There are three capture routes, built in this order: gem5 (small models, the validation reference), DynamoRIO (full-size models on the Xeon CPU), and NVBit + Accel-Sim (full-size models on the V100 GPU).

### 3.1 Workloads and models

| Model | Type | Format | Used on |
|---|---|---|---|
| stories15M | dense, tiny | Q8_0 | gem5, GPU control |
| Qwen2.5-0.5B | dense | Q4_0 | gem5, CPU, GPU |
| tinymoe4 (TinyLlama-MoE, 2 experts, top-2) | MoE, tiny | Q8_0 | gem5 |
| Qwen2.5-7B-Instruct | dense, GQA (28 query / 4 KV heads) | Q4_K_M | CPU, GPU |
| Qwen3-30B-A3B | MoE, 128 experts, 8 active per token | Q4_K_M | CPU, GPU (two V100s) |

The engine is llama.cpp throughout. Prompts come from one shared text corpus. Phases covered: single-sequence decode at short (12–30 tokens), 1k, 8k and 32k context; batched decode with 4 or 16 sequences at 512, 8k and 32k each; a prefill graph window (25–30 tokens); and a 32-token micro-batch of a 512-token prefill.

### 3.2 gem5 pipeline (small models; the validation reference)

1. **Build.** gem5 26.0 (X86, SE mode) with `gem5.fast` and tcmalloc; llama.cpp built static, SSE2-only (gem5's X86 model has no AVX and miscomputes SSSE3). Logging inline (SE mode cannot `clone()` a logger thread); `HOME` set so glibc NSS works.
2. **Patches** (`patches/apply_patches.py`, idempotent): a virtual-address field in gem5's packet trace; llama.cpp wraps each graph compute in `m5_work_begin/end` and dumps every tensor's address range to `amcas_tensors.tsv`.
3. **Simulated machine** (`configs/llm_trace.py`): one 3 GHz O3 core with a Cascade Lake-sized window (224 ROB), 32 KiB L1s, 1 MiB L2 with a stride prefetcher, a 2 or 22 MiB L3, one DDR4-2400 channel. A `CommMonitor` between the memory bus and the DRAM controller records exactly what the controller receives: LLC misses, write-backs and prefetches, with physical and virtual address, tick and PC.
4. **Run.** The prompt is fast-forwarded on an atomic CPU with warm caches; the model switches to O3 at a work-item boundary; phase 0 is the prompt and each later phase one generated token. Long prompts are evaluated natively, saved as a llama.cpp session, and restored inside gem5.
5. **Decode** (`tools/pkt2bin.c`): the protobuf trace is hand-parsed into 40-byte records (gem5's Python decoder cannot handle hundreds of millions of records).
6. **Analysis** (`tools/analyze.py`): checks trace counts against `stats.txt`, attributes each access to a tensor by virtual address, and exports DRAMsim3 and Ramulator traces. Only detailed (O3) phases count.
7. **Replay** (`06_dram_sims.sh`): DRAMsim3 at trace timestamps (two mappings × open/close page) and Ramulator 2.1 saturated (RoBaRaCoCh / MOP4CLXOR / ChRaBaRoCo × Open / ClosedCAP).

### 3.3 CPU full-scale pipeline (DynamoRIO, Xeon, DDR4/DDR5)

1. **Native run** on node01/node03 (2× Xeon Gold 6226R/6226, AVX-512): llama.cpp `build-fast` with OpenMP, 4 threads. `decode_stamp.so` (LD_PRELOAD) logs the wall-clock start and end of each `llama_process` call. Batched runs use our driver `llama-drbatch`; single-step capture uses `llama-drattr`.
2. **DynamoRIO memtrace** (11.3.0) of the whole run: every load and store with PC and virtual address, converted with `drraw2trace -compress gzip` (the default zip output fails past ~4 GB per thread).
3. **Windows.** `record_filter -trim_before/after_timestamp` cuts the trace into `load` and `stepK` windows using the decode_stamp times (DynamoRIO timestamps are µs since 1601). Model loading (~65% of a short run's instructions) is discarded; only step windows are analysed.
4. **Cache model.** `drcachesim` on each window from cold: 4 × 32 KiB L1, a shared 22 MiB 11-way LLC (the node's real L3), stride prefetcher on. DRAM reads = LL misses + prefetch misses. A second run without the prefetcher writes the demand-miss address stream.
5. **Tensor attribution.** Each miss is classed by the tensor address map as expert weights, KV cache, dense weights or activations. (Check: KV appends measure exactly 57,344 B per token for 7B = 28 layers × 2 × 4 heads × 128 × 2 B.)
6. **Physical placement** (no root access, so modelled): `packed` (virtual order, untouched pages dropped), `4k` (shuffled 4 KiB pages), `thp` (2 MiB pages on random frames).
7. **Replay.**
   - Ramulator 2.1: DDR4 (1 channel; the node's real DDR4-2933 with 6 and 12 channels), DDR5 (16 sub-channels; DDR5-4800 8 channels), and LPDDR5/6, HBM3/4, GDDR6 variants whose bit layouts were derived from Ramulator's source and checked with a probe.
   - DRAMsim3 as a cross-check.
   - **Saturated** replay (issue as fast as the controller accepts; a bandwidth-bound upper bound) and **closed loop** (4 SimpleO3 cores with constant compute gaps, calibrated to native bandwidth: 26.2 GB/s modelled vs 25.7 native for short-context 7B; 8.6–10.8 GB/s for 32k at 4 threads; ~40–46 GB/s at the 24–32-thread plateau), including `tools/dramsim3_loop.cc` for DRAMsim3 closed loop.
8. **Held-out test.** The XOR searched on decode token 1 is applied to token 2.

### 3.4 GPU pipeline (V100, HBM2): Accel-Sim campaign

This is the final, most complete pipeline: 20 workloads giving 29 GPU contexts (two-GPU MoE runs have one CUDA context per GPU), plus 6 gem5-matched small-model control captures, for 35 GPU windows in all.

**A. Capture on node04 (2× V100 16 GB)** — `capture_array.sh` → `run_case.py`

1. **Case definition** (`cases/<case>.json`): model, number of sequences and prompt length, decode steps (one skipped, one traced), full GPU offload, flash attention auto.
2. **Native run** with our driver `llama-gpu-batch-v3` (`gpu_batch_main.cpp`): loads the model, prefills all sequences, decodes token by token, and brackets the selected step with `cudaProfilerStart/Stop` on every GPU (the region of interest). It saves token IDs, step boundaries and the tensor address map. Gate: run completes, every layer offloaded, valid output.
3. **NVBit capture**: the same binary under the NVBit Accel-Sim tracer (patched for multi-GPU and for the profiler window). For each kernel in the window it writes a full SASS instruction trace — every warp instruction with PC, active mask, register operands, and the address of every active thread for memory instructions — one `kernel-N.trace.xz` per kernel and one kernel list per CUDA context. **Gate: generated and prompt tokens byte-identical to the native run.**
4. **Hardware reference** (`hardware_case.py`): the same binary under Nsight Compute, profiling only the same window, collecting `dram__bytes_read.sum` and `dram__bytes_write.sum` per kernel. **Gates: kernel count equals the traced count; tokens equal native.** This gives measured DRAM byte counts per kernel (not addresses or order).

**B. Replay on node03** — `simulate_case_node03.sh` → `simulate_case.py`

5. **Copy** traces node04 → node03 with rsync; file count and bytes must match exactly.
6. **Accel-Sim timing simulation**, once per GPU context, with the validated V100 configuration (SM7_QV100: 80 SMs, L1/shared memory, 6 MB L2 in 32 slices, 32 memory channels, FR-FCFS queues of 64). It re-executes every traced warp instruction through the core, L1, L2 and interconnect models, kernel by kernel in launch order (L2 warm across the window's kernels, cold at its start). Our patch (`AMCAS_DRAM_EXPORT`) writes every L2 → DRAM request: sequence, cycle, partition, address, read/write, bytes and 4-bit sector mask. **Checks:** every kernel launched and completed; the launch UID equals the kernel count; per-channel `n_req` totals equal the exported packet count.
7. **Sector export** (`export_masked_sectors`): each 32–128 B packet is split into 32 B sectors by its mask, giving the request stream `masked.dram`. **Physical placement:** each 2 MiB virtual page gets a physical frame in first-touch order over the whole stream (`packed`); `thp` permutes those frames randomly over 16 GB (seed 1).
8. **Reconcile** (`reconcile_case.py`): simulated read and write bytes vs Nsight, per case (`validation.json`), and per kernel when needed (`kernel_read_gap.py`).
9. **Long replays.** q7_B4P32768 (817 kernels, ~2 days) was replayed on node07 from a verified copy (`simulate_case_relocated.sh`); a 4-way split replay (`chunked_replay.py`) run as a deadline fallback agreed with the full run to 0.2% in requests and 0.02 in every headline ratio.

**C. Mapping × policy grid** — `prepare_policy.py` → `policy_case.sh` → `policy_grid.py`

10. **Window:** 4,000,000 sectors (128 MB) starting at 30% of each context's stream: 0.7–13% of one 7B/30B context's decode-step stream (0.7% for 7B 4 × 32k, about 13% for each GPU of 30B short decode). Three stories15M control streams are shorter than 4M sectors (0.50M, 3.12M, 3.84M) and are replayed whole.
11. **Placements:** packed and THP. **Channel interleave:** 256 B and 2 KiB. HBM2 layout: 32 channels, 32 banks (pseudo-channel, bank group, bank), 14 row bits, 5 column bits per 32 B sector.
12. **Mappings** (each an invertible bit transform; injectivity asserted): `identity` (RoBaRaCoCh, the default); `xor_global` (bank bits XOR a searched GF(2) combination of row bits); `chan` (channel bits XOR hashed row bits); `xor_global_chan` (both, searched jointly); `mop`, `mopxor` (Ramulator MOP4CLXOR, ± bank XOR); `chra` (ChRaBaRoCo); `bitrev` (Shao 2005); `naive` (textbook row-XOR); `region` (per tensor class, when attribution covers ≥ 50%); `expert_hash`, `expert_lin` (MoE windows with expert traffic). In this grid the masks are fitted on the window they are scored on (in-sample, an upper bound).
13. **Page policies:** Open, ClosedCAP, Timeout 16/64/256, Region, HAPPY (two variants), Adaptive (two settings).
14. **Ramulator 2.1:** 32 HBM2 controllers (HBM2 2Gb, 1600 Mbps, FR-FCFS, all-bank refresh), fed saturated; records cycles to drain the window and row hit/miss/conflict counts. Asserts: read and write counts equal the trace's; every read is served or forwarded.
15. **DRAMsim3** (`ds3_cross.py`) on the same transformed stream with matched timings, reporting measured read latency including queueing.

**D. Tests of the proposal** (after the grids)

16. **Held-out windows** (`holdout.py`): masks fitted at 30% applied unchanged at 10% and 70% of the same stream, vs masks refitted there.
17. **One fixed mask for all workloads** (`xworkload.py`): masks fitted once on a trainer (q7_32k, q30_32k, or the three 32k windows pooled) applied unchanged to every window — the form a real controller would use.
18. **Class-aware hybrid interleave** (`hybrid.py`): the GPU proposal. KV-cache pages (2 MiB frames whose sectors are mostly KV cache) get a 2 KiB channel interleave; all other pages keep 256 B plus the fixed pooled channel hash. Implemented as a page-preserving permutation of address bits 8–15 on KV pages. Run on all 35 windows and, from the full streams, on 44 windows at 10% and 70% of the stream.

### 3.5 Validation gates, summarised

| Gate | gem5 | CPU (DynamoRIO) | GPU (Accel-Sim) |
|---|---|---|---|
| Traced run produces the same text as the untraced run | ✓ all runs | ✓ all runs (batched: positional) | ✓ all 20 workloads (native = capture = hardware tokens) |
| Trace counts equal the simulator's own counters | ✓ controller counters | – | ✓ per-channel n_req = exported packets |
| DRAM traffic vs an independent reference | instructions/token vs native | reads/token vs gem5 (0.7%) | bytes vs Nsight on real V100 (section 5) |
| Kernel / phase identity | ✓ | ✓ step windows by timestamp | ✓ kernel count = Nsight in all 20 |
| Every remapping is a bijection | ✓ | ✓ | ✓ asserted per replay (and page-preserving for the hybrid) |
| Independent scripts reproduce each other | – | – | ✓ hybrid vs cross-workload test: 420 of 420 shared cells identical |

---

## 4. Experiments done

### 4.1 gem5 (10 runs)

stories15M at 28/1023/4095 tokens with 2 and 22 MiB LLC and with/without prefetcher; Qwen2.5-0.5B at 24 and 1023 tokens; tinymoe4 short and 1023 tokens. Each replayed in DRAMsim3 (timed) and Ramulator (saturated).

### 4.2 CPU full scale

- **Workloads:** 0.5B / 7B / 30B-A3B decode at short, 1k, 8k and 32k; 7B and 30B prefill (30 tokens) and 512-token micro-batch; batch 4 × 8k, 4 × 32k, 16 × 512 (7B) and 4 × 512, 16 × 512 (30B); a held-out second token; a 4-consecutive-token MoE run.
- **Replays:** saturated Ramulator on DDR4 1-channel and DDR5 16 sub-channel for every workload (THP, packed, 4 KiB placements); whole-token replays on DDR5-4800 8 channels; the real node's DDR4-2933 6/12 channels; LPDDR5/6, HBM3/4, GDDR6 sensitivity; closed loop at four operating points; DRAMsim3 saturated and closed loop.
- **Mappings and policies:** the same families as the GPU grid (section 3.4 step 12), plus fixed matrices transferred between models (`T7`, `T30`, `pool`), a placement sweep from random to fully contiguous 2 MiB pages, and Open / ClosedCAP / Timeout / Region / HAPPY policies (150 non-Open cells).

### 4.3 GPU campaign (V100, Accel-Sim) — all 20 planned workloads

| workload | class | model · GPUs | sequences × prompt tokens | phase | kernels (sim = Nsight) | reads sim vs hw | writes sim vs hw | default row hit | best per-window (in-sample) | proposal (hybrid + chan + T256) |
|---|---|---|---|---|---|---|---|---|---|---|
| q7_1k | dense short | Qwen2.5-7B · 1× V100 | 1 × 961 | decode | 538 | -0.1% | -22.4% | 0.818 | 0.936 | 0.958 |
| q7_8k | dense short | Qwen2.5-7B · 1× V100 | 1 × 7,365 | decode | 538 | -0.0% | -16.2% | 0.816 | 0.932 | 0.950 |
| q05_short | dense short | Qwen2.5-0.5B · 1× V100 | 1 × 12 | decode | 462 | -0.0% | -55.8% | 0.930 | 0.935 | 1.037 |
| q7_32k | dense 32k | Qwen2.5-7B · 1× V100 | 1 × 31,004 | decode | 538 | -15.5% | -16.7% | 0.883 | 0.602 | 0.608 |
| q7_32k_t2 | dense 32k (2nd token) | Qwen2.5-7B · 1× V100 | 1 × 31,004 | decode | 538 | -15.6% | -16.6% | 0.883 | 0.610 | 0.616 |
| q05_32k | dense 32k | Qwen2.5-0.5B · 1× V100 | 1 × 31,004 | decode | 462 | -1.6% | -35.7% | 0.886 | 0.993 | 1.375 |
| q7_B16P512 | dense batched | Qwen2.5-7B · 1× V100 | 16 × 512 | batched decode | 957 | -2.5% | -1.6% | 0.741 | 0.833 | 0.878 |
| q7_B4P8192 | dense batched | Qwen2.5-7B · 1× V100 | 4 × 8,192 | batched decode | 817 | -8.9% | -5.3% | 0.916 | 0.662 | 0.601 |
| q7_B4P32768 | dense batched | Qwen2.5-7B · 1× V100 | 4 × 32,768 | batched decode | 817 | -30.0% | -5.7% | 0.858 | 0.530 | 0.529 |
| q7_pf32 | dense prefill | Qwen2.5-7B · 1× V100 | 1 × 25 | prefill window | 896 | -1.3% | -2.7% | 0.716 | 0.921 | 0.953 |
| q7_ub32 | dense prefill (micro-batch) | Qwen2.5-7B · 1× V100 | 1 × 512 | prefill window | 896 | -1.2% | -5.0% | 0.721 | 0.935 | 0.942 |
| q30_short | MoE decode | Qwen3-30B-A3B · 2× V100 | 1 × 12 | decode | 1110 | -0.0% | -24.9% | 0.883 / 0.882 | 0.970 / 0.971 | 0.983 / 0.987 |
| q30_1k | MoE decode | Qwen3-30B-A3B · 2× V100 | 1 × 961 | decode | 1110 | -0.0% | -15.2% | 0.883 / 0.885 | 0.970 / 0.971 | 0.981 / 0.981 |
| q30_32k | MoE decode | Qwen3-30B-A3B · 2× V100 | 1 × 30,994 | decode | 1110 | +0.1% | -9.2% | 0.907 / 0.895 | 0.933 / 0.976 | 0.889 / 0.936 |
| q30_n4 | MoE decode (4 steps) | Qwen3-30B-A3B · 2× V100 | 1 × 12 | decode | 4440 | -0.0% | -24.7% | 0.891 / 0.884 | 0.975 / 0.977 | 0.987 / 0.996 |
| q30_B4P512 | MoE batched | Qwen3-30B-A3B · 2× V100 | 4 × 512 | batched decode | 1301 | -0.1% | -8.0% | 0.819 / 0.835 | 0.934 / 0.935 | 0.961 / 0.949 |
| q30_B16P512 | MoE batched | Qwen3-30B-A3B · 2× V100 | 16 × 512 | batched decode | 1781 | -2.8% | -5.1% | 0.775 / 0.835 | 0.914 / 0.963 | 0.914 / 0.994 |
| q30_B4P8192 | MoE batched | Qwen3-30B-A3B · 2× V100 | 4 × 8,192 | batched decode | 1301 | -0.0% | -8.1% | 0.850 / 0.859 | 0.954 / 0.980 | 0.918 / 0.958 |
| q30_B4P32768 | MoE batched | Qwen3-30B-A3B · 2× V100 (44/49 layers) | 4 × 32,768 | batched decode | 1178 | +0.1% | -8.0% | 0.875 / 0.879 | 0.954 / 0.881 | 0.922 / 0.927 |
| q30_pf32 | MoE prefill | Qwen3-30B-A3B · 2× V100 | 1 × 25 | prefill window | 1678 | -0.4% | -4.2% | 0.806 / 0.826 | 0.873 / 0.940 | 0.889 / 0.969 |

Two values separated by "/" are the two GPUs (CUDA contexts) of a MoE run. Ratios are DRAM cycles divided by the default configuration's (identity, 256 B interleave, Open) on the same window; below 1 is better. The 20 workloads give 29 GPU windows; six gem5-matched small-model controls (stories15M and Qwen 0.5B, captured on the V100 like the rest) bring the total to 35.

**Replay counts (GPU):** 15,284 Ramulator grid replays and 3,064 DRAMsim3 replays over 35 windows; 1,296 held-out-window replays (18 contexts); 3,640 cross-workload fixed-mask replays; 700 hybrid replays plus 440 at held-out positions.

---

## 5. Observations and results: validation

1. **gem5:** generated text matches native in all 10 runs; per-phase trace counts equal the controller's counters; instructions per token match native (stories15M 1024: 147.8M vs 148.2M; Qwen 1024: 3,799M vs 3,801M; tinymoe4: 6,354M vs 6,353M).
2. **CPU DynamoRIO vs gem5:** DRAM reads per token on Qwen 0.5B agree within **0.7%**.
3. **GPU, earlier NVBit-filter route:** an L2 model indexed by plain modulo overcounted 32k reads by 32%; an XOR-hashed set index matched Nsight (7B short 4.39 vs 4.39 GB, 8k 4.82 vs 4.81, 32k 7.32 vs 7.40). This route was superseded by the Accel-Sim campaign.
4. **GPU Accel-Sim campaign vs Nsight on the real V100** (all 20 workloads): kernel counts equal in every case; native, capture and hardware tokens identical in every case. DRAM reads within 0–3% in 16 of 20 workloads (every MoE case −2.8% to +0.1%). Writes are under-counted 1.6–56%, but writes are a small share of traffic on hardware: at most 1.5% for decode up to batch 4, 3.1–4.5% at batch 16, 5.7–10.1% in the prefill windows.
5. **The one systematic gap is in flash attention's KV reads** and grows with KV size: −8.9% (7B, 4 × 8k), −15.5% (7B, 32k), −30.0% (7B, 4 × 32k). Per-kernel comparison puts it entirely in `flash_attn_ext_vec` (q7_32k: 3,125 MB on hardware vs 1,963 MB simulated; every other kernel within 0.2–0.5%). The V100 re-fetches KV after its 6 MB L2 evicts it (query heads sharing a KV head), about 1.6× per token; Accel-Sim reads it about once. The CPU study saw the same 1.6–1.9× KV amplification with a 22 MB LLC. So the GPU simulation **under-represents** KV traffic; the KV-related gains reported below are, if anything, conservative.

---

## 6. Observations and results: characterisation

### 6.1 What reaches DRAM

- **Decode is a sweep over the weights.** At short context each token reads about the whole model once: 4.40 GB for 7B (94% of the file), 0.35 GB for 0.5B, 1.94 GB for 30B-A3B (only 8 of 128 experts per layer). The LLC gives no reuse.
- **KV becomes most of the traffic at long context:** 61% of 7B reads at 32k on the CPU. 7B at 32k reads 9.8–11.5 GB per token (1.6–1.9× weights plus one KV pass); 30B at 32k 14.3 GB.
- **Batching:** dense 7B traffic per sequence falls 14× at batch 16; the MoE only 3.2×, because the experts touched per layer grow 8 → 23 → 57 at batch 1/4/16.
- **On the GPU,** the KV share of a 4M-sector window ranges from ~0 (prefill, short decode) to 54% (7B 32k), 50% and 73% (30B 32k, the two GPUs) and 99.7% (7B 4 × 32k), and KV and weights never share a 2 MiB page.
- **gem5's tinymoe4 has no routing behaviour** (2 experts, both used every token); real routing was studied on Qwen3-30B-A3B.

### 6.2 Row-buffer behaviour on the CPU (DDR4/DDR5)

| Stream | Row hit, default mapping, open page | Why |
|---|---|---|
| Weights, any context | 0.96–0.98 | near-sequential sweep |
| 7B 32k, 2 MiB pages | 0.85 (DDR5), 0.86 (DDR4 1 ch) | KV head buffers collide in banks |
| 30B 32k, 2 MiB pages | 0.80 | same, larger KV share |
| 7B batch 4 × 32k, 2 MiB pages | 0.71 (DDR4) | same |
| 4 KiB pages | 0.53–0.75 | pages scattered; no bank hash can help |
| Close page, any | 0.15–0.25 lower | rows closed before reuse |

Per data class (2 MiB pages): weights 0.98, KV 0.72–0.81, activations 0.74.

**Cause.** Inside a 2 MiB page physical offset equals virtual offset. llama.cpp stores each KV head's K and V at power-of-two strides, so different heads share bank bits and differ only in row bits: they conflict in the same banks. This is a layout property, not fragmentation (random and contiguous 2 MiB placements give the same conflicts).

### 6.3 Row-buffer behaviour on the GPU (HBM2, V100)

Default configuration, packed placement (`analysis/gpu/proposal.md` section 1):

| class | windows | row hit | modelled read latency (cycles) | 2 KiB interleave alone | close page | best per window (upper bound) |
|---|---|---|---|---|---|---|
| dense short | 3 | 0.855 | 15.2 | 1.113 | 1.197 | 0.934 |
| dense 32k | 3 | 0.884 | 14.5 | 0.857 | 1.259 | 0.715 |
| dense batched | 3 | 0.838 | 15.5 | 0.689 | 1.235 | 0.664 |
| dense prefill | 2 | 0.718 | 18.4 | 1.009 | 1.063 | 0.928 |
| MoE decode | 8 | 0.889 | 14.4 | 1.100 | 1.255 | 0.968 |
| MoE batched | 8 | 0.841 | 15.5 | 1.073 | 1.215 | 0.939 |
| MoE prefill | 2 | 0.816 | 16.1 | 1.131 | 1.201 | 0.906 |
| gem5-matched small models | 6 | 0.913 | 13.8 | 1.401 | 1.417 | 0.949 |

**Observations.**
1. **GPU row hit is already 0.72–0.91, and row hit is not the GPU bottleneck.** About 70 SMs read different rows at once; a single SM's weight stream hits 0.87, merged 0.76. A static bank hash does nothing on the V100 (`xor_global` with Open page ≈ 1.00 of default). (Single-SM vs merged hit rates are from the earlier NVBit-filter route, `ANALYSIS_FULLSCALE.md` section 7.)
2. **The lever on HBM2 is channel parallelism.** With 256 B interleave, a KV stream concentrates on few channels; spreading it (coarser 2 KiB interleave, or a channel hash) cuts cycles by up to half on KV-heavy windows while *lowering* the row-hit rate (q7_32k: 0.883 → 0.835 with the proposal, cycles −39%).
3. **Gains concentrate where KV streaming dominates:** 7B at 32k and 7B batched decode with 4 sequences reach 0.53–0.66 of default cycles (in-sample best per window; class geomeans 0.66–0.72), 7B batch 16 × 512 reaches 0.83, while 0.5B at 32k barely moves (0.99). MoE long context reaches 0.88–0.98; short decode, prefill and MoE weight streaming gain 2–13% (best per window 0.87–0.98).
4. **2 KiB interleave is not a general fix:** neutral to 40% worse on the non-KV classes.
5. **Single-window numbers depend on where the window sits.** 2 KiB alone on q7_B4P32768: 0.540 at 30% of the stream, 0.686 at 70%, 1.199 at 10%. The traffic mix changes along the stream.

---

## 7. Observations and results: mappings, policies and the proposals

### 7.1 Page policy (both platforms)

- **CPU:** across 150 non-Open cells the best is 0.968 of Open (HAPPY, one closed-loop cell); nothing else beats 0.976. ClosedCAP costs 12–38% saturated. Timeout is worst in closed loop.
- **GPU:** close page loses in every window (1.06–1.76 per window; class geomeans 1.06–1.42). A 256-cycle row timeout alone gains about 1% (0.989 geomean over 35 windows). HAPPY, Adaptive and Region never change the picture.
- **Verdict:** for LLM inference traffic the mapping, not the page policy, matters. **Keep open page** (with a long timeout on the GPU).

### 7.2 CPU proposal: one global XOR bank hash

Each bank-index bit is XORed with a few row bits, using one matrix searched offline once. Cost: 5–6 two-input XOR gates typical (at most 13), at most 2 logic levels; a programmable version is ~144 register bits and ~800 gate equivalents (`docs/xor_hardware_cost.md`).

**Results (2 MiB pages):**

| Test | Result |
|---|---|
| 7B 32k, DDR5 16 sub-ch, saturated, Open / ClosedCAP | **−16.7% / −29.1% cycles; row hit 0.847 → 0.951; read latency 249 → 199 cycles** |
| Same, whole token (179M reads), DDR5-4800 8 ch | −14.7% / −27.7% |
| Qwen3-30B-A3B 32k, DDR5 | **−22.4% / −34.4%; row hit 0.801 → 0.953; latency 297 → 220** |
| Qwen 0.5B 32k, DDR5 | −11.7% / −18.5% |
| Held-out token (fitted on token 1, tested on token 2) | 0.844 / 0.712 vs 0.840 / 0.698 refitted |
| One fixed matrix across models and contexts | within 1.1 pt (Open) / 3.2 pt (ClosedCAP) of a self-searched one |
| Placement sweep (random → contiguous 2 MiB) | never hurts (all ratios ≤ 0.874) |
| Closed loop, ~19 GB/s demand (memory-bound) | −16.4% cycles, −21% latency |
| Real node DDR4-2933, 6 ch | −9.9% saturated, −4.6% fast core, −1.2% plateau |
| DRAMsim3 (same streams) | same direction; −2.7% (6 ch) / −6.6% (12 ch) saturated; closed loop −4.3% / −9.2% vs Ramulator −4.6% / −7.2% |
| LPDDR5/6, HBM3/4, GDDR6 (7B 32k, saturated Open) | −24% to −55%; the gain grows with smaller rows and more, narrower channels |
| 8k context / 1k / prefill | −6.6% / −1.7% / < 2% (DDR5) |

**What it means for token time.** Native 7B 32k decode runs at ~10 GB/s with 4 threads (compute-bound: ~0% saving), ~32 GB/s with 16 threads (≈ −7% token time from the closed-loop model) and plateaus at ~43 GB/s (1–2%). The DRAM-side gains turn into token time only where decode is memory-bound.

**CPU negative results:** per-region XOR equals the global XOR within 0.5–2% (not worth a tag table); expert-aware mapping within 1% of default; bit reversal up to 2.4× slower; the channel hash helps only saturated; MOP4CLXOR wins only in saturated DDR4 (by 5–25%) and loses in closed loop (+4% to +38%).

### 7.3 GPU proposal: class-aware hybrid channel interleave

**Definition.** The KV-cache allocator marks its 2 MiB pages. The memory controller uses a **2 KiB channel interleave for marked (KV) pages** and **256 B interleave plus one fixed channel-XOR hash for all other pages**, with **Open page and a 256-cycle row timeout**. Hardware cost: one page-attribute bit, a mux on the channel-select bits, and a few XOR gates. The closest precedent is FACIL (HPCA 2025, per-huge-page mapping). Nothing is fitted on the window being scored.

**Why a hybrid.** Neither single configuration works everywhere: 2 KiB interleave is the big win for KV streaming but hurts weight streaming, and the channel hash helps a little everywhere. The hybrid gives each traffic class the interleave that suits it.

**Results — one fixed configuration on all 35 windows** (packed; THP within 0.015):

| configuration | dense 32k | dense batched | MoE decode | MoE batched | MoE prefill | small models | all (geomean) | worst window | windows worse than default |
|---|---|---|---|---|---|---|---|---|---|
| Timeout256 only | 0.996 | 0.988 | 0.993 | 0.985 | 0.973 | 0.998 | 0.989 | 1.015 | 2 of 35 |
| channel hash (one pooled mask) + T256 | 0.820 | 0.839 | 0.991 | 0.981 | 0.926 | 0.997 | 0.953 | 1.053 | 8 of 35 |
| 2 KiB interleave everywhere + T256 | 0.833 | 0.672 | 1.084 | 1.045 | 1.083 | 1.401 | 1.048 | 1.629 | 23 of 35 |
| **hybrid (proposal)** | **0.802** | **0.654** | **0.967** | **0.943** | **0.928** | 1.003 | **0.918** | 1.375 | 5 of 35 |
| size-gated hybrid (see below) | 0.723 | 0.654 | 0.967 | 0.943 | 0.928 | 0.997 | **0.909** | 1.025 | 4 of 35 |
| per-window refit ceiling (in-sample, XOR family) | 0.722 | 0.668 | 0.971 | 0.941 | 0.909 | 0.987 | 0.906 | 1.000 | 0 of 35 |

**Headline numbers** (hybrid vs default, DRAM cycles to serve the window = service time per request):

| workload | cycles | row hit | note |
|---|---|---|---|
| 7B, 4 × 32k batched decode | **−47%** (0.529) | 0.858 → 0.774 | |
| 7B, 4 × 8k batched decode | **−40%** (0.601) | 0.916 → 0.847 | beats the in-sample ceiling (0.662) |
| 7B, 32k decode | **−39%** (0.608) | 0.883 → 0.835 | |
| 30B MoE, 32k decode | −11% / −6% | | per GPU |
| 30B MoE, 4 × 32k | −8% / −7% | | per GPU |
| 30B MoE, prefill | −11% / −3% | | per GPU |
| 30B MoE, short decode | −1% to −2% | | |

**It is robust to window position.** On 44 windows at 10% and 70% of the stream (22 contexts), the hybrid averages **0.887**, identical to its 0.887 on the 30% windows of the same contexts; 2 KiB everywhere averages 0.971 there with a worst window of 1.260. The hybrid's worst held-out window (1.045, q30_n4 at 70%) has no KV traffic, so the cost there is the channel hash's.

**Masks transfer.** Masks fitted at 30% are at most 0.035 worse than masks refitted at 10% or 70% (18 contexts, 36 windows; mean 0.005). One pooled channel mask applied to every workload keeps almost all of the refit gain on the workloads that benefit.

**Known failure and the size gate.** On Qwen 0.5B at 32k the hybrid is 37% *slower* (1.375). That model's K row is 256 B per token per layer (7B and 30B: 1 KiB; stories15M: 576 B), so a 2 KiB channel unit holds 8 consecutive tokens instead of 2. A gate that applies 2 KiB only when the K row is ≥ 1 KiB fixes it (0.909 overall, worst 1.025; on the 27 Qwen 7B/30B windows 0.883 and never worse than default). **The gate was chosen after seeing this case**, so it is a hypothesis supported by one counterexample, not a validated rule.

**Latency.** DRAMsim3 agrees on direction (2 KiB on q7_32k: 0.48 of default cycles; MoE short decode 1.03–1.06; small models 1.03–1.25), but its measured read latency *rises* where cycles fall (q7_32k 74.5 → 93.2 cycles), because in a saturated replay per-request latency mostly reflects queue depth. Ramulator's modelled row latency also rises slightly (hit rate falls). **The improvement claimed is DRAM service time (cycles per request), not per-access latency.**

### 7.4 Simulator agreement (GPU)

DRAMsim3 and Ramulator agree on ranking for identity, channel hash and interleave. They disagree on `mop` / `mopxor`: DRAMsim3 models 64 independent pseudo-channels each with its own command bus, while real HBM2 pseudo-channels share their channel's command bus (diagnosed with a queue-depth test that refuted the first hypothesis and a pseudo-channel command-bus test that confirmed this one). DRAMsim3's mop/mopxor rankings are therefore not quoted.

### 7.5 Summary of the proposals

| Platform | Proposal | Gain where it matters | Never-worse check |
|---|---|---|---|
| CPU (DDR4/DDR5, 2 MiB pages) | One global XOR bank hash, open page | 7B 32k −16.7% (Open) / −29.1% (ClosedCAP) saturated; −16.4% memory-bound closed loop; 30B 32k −22.4%; row hit 0.85 → 0.95 | never worse across placements, models and contexts |
| GPU (HBM2) | KV pages at 2 KiB interleave, other pages 256 B + channel XOR hash, open page + 256-cycle timeout | 7B long-context / batched −39% to −47%; MoE long-context −6% to −11%; geomean over 35 windows −8.2% | 5 of 35 windows worse (one by 37%: the small-KV model), fixed by a post-hoc size gate |

**Common thread.** In both platforms the problem is the KV cache's power-of-two layout meeting a mapping designed for sequential streams. On DDR it collides in banks (fixed by a bank hash, row hit rises); on HBM2 it collides in channels (fixed by giving KV pages a coarser, channel-spreading interleave, row hit falls). Weights and MoE expert streams are already well served by the defaults.

### 7.6 Everything we varied, at a glance (heatmaps)

Each heatmap puts one varied setting per row and one workload per column. The cell is DRAM cycles divided by the default configuration on the same workload (CPU: RoBaRaCoCh, Open page; GPU: RoBaRaCoCh, 256 B interleave, Open page). Below 1 (teal) is faster, above 1 (rust) is slower, and the colour saturates at 0.5 and 2. One setting changes per row; the others stay at the default. The last column is the geometric mean, and the proposal row is outlined. The script is `docs/appendix/heatmap.py`; the CPU data is `cluster-data/results/fullscale/grid/*/replay.json` (2 MiB pages, 4M-read window) and the GPU data is the campaign's per-window grids plus `hybrid/results.json` (packed placement, 4M-sector window).

![CPU, DDR5-4800 16 sub-channels: what we varied vs DRAM cycles](appendix/heatmap_cpu_ddr5.png)

![CPU, DDR4-2933 6 channels: what we varied vs DRAM cycles](appendix/heatmap_cpu_ddr4.png)

![GPU, V100 HBM2: what we varied vs DRAM cycles](appendix/heatmap_gpu.png)

**How to read them.**
- **Rows that are rust everywhere** are settings that never help: close page (geomean 1.24–1.29 on the CPU, 1.25 on the GPU), the HAPPY counter predictor (1.20–1.35), ChRaBaRoCo (1.29–1.35 CPU, 7.05 GPU) and bit reversal (1.08–1.19 CPU, 6.50 GPU). Timeout 256, HAPPY and Adaptive sit at 0.99–1.03.
- **Columns that turn teal** are the KV-heavy workloads (7B and 30B at 32k, batched 4 × 8k and 4 × 32k). Weight-streaming columns (short decode, prefill) stay near 1.00 whatever the row.
- **CPU:** the XOR bank hash is 0.94 overall and 0.76–0.92 on the 32k columns. In this saturated replay the channel hashes (DDR5, 0.86–0.87) and MOP4CL(XOR) (DDR4, 0.76) look better still, but in the closed-loop model the channel hashes stop helping and MOP4CLXOR loses (§7.2), so the bank hash is the proposal. Expert-aware maps are 1.00 on every MoE column.
- **GPU:** 2 KiB interleave alone is 0.54–0.69 on the 7B KV columns but up to 1.6 on 0.5B at 32k and the small-model controls. The hybrid keeps the gains and drops most of the losses (0.92 overall). The size gate removes the one large loss (0.5B 32k: 1.37 → 1.01; 0.91 overall). THP and packed placement give the same cycles on the GPU (1.00).

---

## 8. Limitations

1. **DRAM-side metric.** Saturated open-loop replay measures how fast DRAM serves a fixed request stream. On the GPU, stalls do not feed back into request timing, so "−39% cycles" is DRAM service time for the window, not token latency. (The CPU closed-loop model covers this for the CPU proposal; an end-to-end GPU number needs the mapping inside Accel-Sim's own DRAM model.)
2. **GPU KV re-reads are under-counted** (−8.9% to −30.0% reads in KV-heavy cases), which makes KV-page gains conservative.
3. **Window coverage.** One 128 MB window per GPU context (0.7–13% of a 7B/30B context's decode-step stream) for the grid, plus held-out windows at 10% and 70% for 18 contexts (mask transfer) and 22 contexts (hybrid). Quote held-out ranges alongside the 30% numbers.
4. **Latency.** Ramulator latency is modelled from hit/miss/conflict counts without queueing; DRAMsim3's measured latency is dominated by queueing in saturated replay.
5. **Paged attention is not represented.** llama.cpp stores KV contiguously per sequence, so the irregular block gather of vLLM-style paged attention is not in the traces.
6. **Deviations.** q30_B4P32768 ran with 44 of 49 layers on the GPUs (layers 0–4 on the CPU, absent from its trace). The GPU size gate is post hoc. GPU writes are under-counted (at most 1.5% of hardware traffic for decode up to batch 4; up to 10% in prefill windows).
7. **Physical placement and vendor hashes are modelled.** Reading real physical addresses needs root, and Intel/NVIDIA don't document their address hashes.

---

## 9. Where everything is

| What | File |
|---|---|
| Running log of every job, decision and correction | `context.md` |
| Appendix A: CPU hardware, tool inputs and outputs, memory layout, terminal captures | [`docs/APPENDIX_A_CPU.md`](APPENDIX_A_CPU.html) |
| Appendix B: GPU hardware, tool inputs and outputs, memory layout, terminal captures | [`docs/APPENDIX_B_GPU.md`](APPENDIX_B_GPU.html) |
| GPU pipeline walkthrough and final audit | `PIPELINE_WALKTHROUGH.md` |
| GPU characterisation, fixed configurations, hybrid, held-out windows, measured latency | `analysis/gpu/proposal.md` (generated by `trace-pipeline/gpu/gpu_proposal_report.py`) |
| Every GPU grid cell, both simulators | `analysis/gpu/latency.md`, `latency.csv` (generated by `trace-pipeline/gpu/gpu_latency_report.py`) |
| CPU full-scale analysis | `ANALYSIS_FULLSCALE.md`, `analysis/fullscale/headline.md`, `tables.md` |
| gem5-era analysis | `ANALYSIS.md`, `analysis/tables.md` |
| Hardware cost of the XOR hashes | `docs/xor_hardware_cost.md` |
| Related work (2023–2026) | `related_work_2023_2026.md` |
| Experiment tables page | `docs/experiments.html` |
| Raw GPU results | `cluster-data/results/gpu/campaign_20261120/` (runs, holdout, xworkload, hybrid); raw traces in GitHub releases |
| GPU campaign scripts | `trace-pipeline/gpu/campaign_20261120/` |
