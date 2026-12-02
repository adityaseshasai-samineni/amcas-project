# AMCAS experiment pipeline: step-by-step walkthrough and audit

Written 2026-11-27, updated 2026-12-02 after the campaign finished (all 20 workloads) and a final audit against the problem statement. This explains what each experiment actually executes, what is compared, and where it does and does not meet the problem statement. Job IDs and raw numbers are in `context.md`. Generated tables: `analysis/gpu/proposal.md` (characterisation, deployable proposal, held-out checks, measured latency) and `analysis/gpu/latency.md` (every grid cell, both simulators). For the GPU, these supersede section 7 of `ANALYSIS_FULLSCALE.md` (2026-11-14, before the Accel-Sim campaign).

## 0. The question each experiment answers

The problem statement asks us to:
1. Characterise DRAM row-buffer hit rates for representative attention/KV and MoE traces, using DRAMsim3 and Ramulator.
2. Propose an address-interleaving or row-buffer policy for that access class.
3. Report the hit-rate and latency improvement over baseline configurations.

Both pipelines (CPU and GPU) follow the same three stages:

```
real inference ──► instruction/memory trace ──► cache model ──► DRAM request stream
                                                                   │
                       same stream, replayed many times ◄──────────┘
                       (mapping × placement × page policy) in Ramulator 2.1 and DRAMsim3
                                                                   │
                       compare cycles, row hit/miss/conflict, read latency vs identity + Open
```

**What is replayed into the DRAM simulators is never the raw NVBit or DynamoRIO address trace.** The raw trace contains every load and store, and most of those hit in the caches. It first goes through a cache model: drcachesim on the CPU side, the full Accel-Sim V100 timing model on the GPU side. Only what leaves the last-level cache (misses, write-backs, prefetches) becomes the DRAM request stream.

---

## 1. GPU pipeline (V100, HBM2), step by step

### 1a. Capture on node04 (the 2× V100 node): `capture_array.sh` → `run_case.py`

1. **Case definition** (`cases/<case>.json`). Each case sets:
   - the model (Qwen2.5-0.5B/7B, or Qwen3-30B-A3B Q4_K_M MoE, which needs both GPUs);
   - `AMCAS_B` sequences, each with an `AMCAS_P`-token prompt taken from the shared corpus (the CPU runs use the same text);
   - `AMCAS_NGEN` decode steps, of which `AMCAS_SKIP_STEPS=1` are skipped and `AMCAS_TRACE_STEPS=1` is traced;
   - full GPU offload (`AMCAS_GPU_LAYERS=99`) and flash-attention auto.
2. **Native run** (`run_case.py --mode native`, no tools). The custom driver `llama-gpu-batch-v3` (`gpu_batch_main.cpp`) runs as follows:
   - It loads the model, tokenises the prompts and prefills all B sequences.
   - It then decodes token by token.
   - Around the selected decode step it calls `cudaProfilerStart()` on every GPU, and `cudaProfilerStop()` after that step. This is the region of interest (ROI).
   - It writes the generated token IDs, the prompt tokens, the step boundaries and a tensor address map (`native.tensors.tsv`).
   - Gate: the run must finish, offload every layer to the GPU and produce valid output.
3. **Capture run** (`--mode capture`). The same binary runs with `LD_PRELOAD` = the NVBit Accel-Sim tracer, patched for multiple GPUs and the profiler window (`ACTIVE_FROM_START=0`).
   - The tracer instruments every kernel's SASS, but enables recording only while the profiler window is open.
   - For each kernel inside the ROI it writes a **full SASS instruction trace**: every warp instruction with its PC, active mask, and register and memory operands. Load and store instructions carry the address of every active thread.
   - It writes one compressed `kernel-N-ctx_X.trace.xz` per kernel and one `kernelslist` per CUDA context, i.e. one per GPU.
   - Gate: the capture's generated tokens and prompt tokens must be byte-identical to the native run's. This proves the tracer didn't change the computation.
   - Then `post-traces-processing` converts the traces into Accel-Sim input.
   - **Why it is slow (measured 2026-11-27):** even outside the ROI, the tracer's launch hook does the following on every kernel launch:
     - `cudaDeviceSynchronize()` twice;
     - an extra `flush_channel` kernel, followed by another sync;
     - a busy-wait for its receiver thread;
     - opens and closes a stats file twice.

     That costs about 19 ms per launch with both GPUs idle. A 30B MoE prefill launches about 44k kernels per 512-token batch. As a result, capture takes 430–2,700× the native time, and the 4 × 8192 MoE prefill alone takes about 17 h. A fix (early return for kernels outside the ROI) has been proposed but not applied.
4. **Hardware reference** (`hardware_case.py`, Nsight Compute):
   - The same binary and environment are run without NVBit, under `ncu --profile-from-start off`, so only the same ROI kernels are profiled.
   - It collects `dram__bytes_read.sum` and `dram__bytes_write.sum` per kernel.
   - Gates: the kernel count must equal the traced kernel count, and the output tokens must equal the native run's.
   - This yields per-kernel DRAM byte counts measured on the real V100. It is not a DRAM trace (no addresses or ordering).

### 1b. Replay on node03: `simulate_case_node03.sh` → `simulate_case.py`

5. **Copy** the traces from node04 to node03 with rsync (retried), and check that the file count and byte total match exactly.
6. **Accel-Sim timing simulation, once per GPU context.** `accel-sim.out` runs with the validated V100 configuration:
   - SM7_QV100: 80 SMs, L1/shared memory, a 6 MB L2 in 32 slices and 32 memory channels with FR-FCFS queues of 64.
   - It **re-executes every traced instruction of every warp** through this model, including the cores, the L1 and L2 caches and the interconnect, kernel by kernel in launch order. The L2 stays warm across the ROI kernels, but the window starts cold.
   - A patch (`AMCAS_DRAM_EXPORT`) writes every L2 → DRAM request to `dram.csv`: sequence, core cycle, partition, address, read/write, bytes and sector mask.
   - Checks:
     - every kernel launched and completed;
     - the launch UID equals the kernel count;
     - the per-channel `n_req` totals equal the number of exported packets.
   - Scope: each GPU is modelled independently, and GPU-to-GPU transfers aren't timed.
7. **Sector export** (`export_masked_sectors`):
   - Each DRAM packet (32–128 B, with a 4-bit sector mask) is split into 32 B sectors, one 64-bit word each: `(sector address >> 5) << 1 | write`. This produces `masked.dram`, the request stream.
   - **Physical placement:** each 2 MiB virtual page gets a physical frame in first-touch order over the whole stream (`masked.dram.packed`). This is the "packed" placement.
8. **Reconcile** (`reconcile_case.py`): compares total model read and write bytes against Nsight's hardware totals and records the relative errors in `validation.json`. Section 3 has the results.
9. **Replays that would not fit on node03** (q7_B4P32768, 817 kernels, about 2 days):
   - `simulate_case_relocated.sh` copies the node03 trace to node07 (file count and bytes must equal the node04 → node03 copy record) and replays there. Accel-Sim is deterministic in trace and config, so the node does not matter.
   - As a deadline fallback the same case was also replayed split into 4 contiguous kernel ranges run in parallel (`chunked_replay.py`, alias `q7_B4P32768_c4`; each range starts cold). The full continuous replay then finished and agreed: requests −0.19%, and every headline grid ratio within 0.02 (best configuration identical, 0.530). The full run is the reported result; the split run is a validated cross-check only.

### 1c. Policy grid on node03/node01: `prepare_policy.py` → `policy_case.sh` → `policy_grid.py`

10. **Window:** take 4,000,000 sectors (128 MB) starting 30% into each context's stream. For the 7B and 30B models this is 2–5% of one decode step.
11. **Placements:**
    - `packed` (first-touch, as above);
    - `thp`: the same 2 MiB pages permuted randomly over 16 GB (seed 1), imitating an OS with transparent huge pages.
12. **Channel interleave:** 256 B or 2 KiB. The HBM2 layout has 32 channels, 32 banks (pseudo-channel, bank group and bank), 14 row bits and 5 column bits per 32 B sector.
13. **Mappings.** Each one is an invertible bit transform of the physical address (injectivity is asserted).

    | mapping | what it is |
    |---|---|
    | `identity` | RoBaRaCoCh (baseline) |
    | `xor_global` | bank bits XOR a GF(2) combination of row bits, searched with a row-conflict cost model |
    | `chan` | channel bits XOR hashed bits |
    | `xor_global_chan` | both of the above, searched jointly |
    | `mop`, `mopxor` | Ramulator MOP4CLXOR, optionally with the searched bank XOR |
    | `chra` | ChRaBaRoCo |
    | `bitrev` | bit-reversal (Shao 2005) |
    | `naive` | a simple row-XOR |
    | `region` | per-tensor-class XOR, only when tensor attribution covers ≥ 50% |
    | `expert_hash`, `expert_lin` | expert-aware XOR, for MoE only |

    **All searched masks are fitted on the same window they are evaluated on (in-sample).**
14. **Page policies:**
    - Open, ClosedCAP;
    - Timeout 16, 64 and 256;
    - Region;
    - HAPPY (two variants; Ghasempour 2016);
    - Adaptive (two counter settings).
15. **Ramulator 2.1 replay** (one per mapping × policy):
    - 32 HBM12 controllers, HBM2 2Gb at 1600 Mbps, FR-FCFS, all-bank refresh, read and write buffers of 32.
    - The trace has no timestamps, so requests are fed **saturated**: as fast as the controllers accept them.
    - Recorded: cycles to drain the window, and row hit, miss and conflict counts.
    - Asserts: read and write request counts equal the trace's, and every read is either served or forwarded.
16. **DRAMsim3 replay** (`ds3_cross.py`) of the same transformed stream, with timings matched to Ramulator. DRAMsim3 models 64 independent pseudo-channels, each with its own command bus. Real HBM2 pseudo-channels share their channel's command bus. This explains the earlier mopxor disagreement, so DRAMsim3's mapping ranking is not trusted where pseudo-channel balance matters.
17. **Metrics** (`gpu_latency_report.py`), each a ratio against identity + Open on the same case, placement and interleave:
    - cycle ratio;
    - row-hit rate;
    - DRAMsim3 *measured* mean read latency;
    - Ramulator *modelled* latency: hit × CL + miss × (tRCD + CL) + conflict × (tRP + tRCD + CL).
18. **Upload:** the DRAM CSV goes to the GitHub release, and results are pushed to the repo.

### 1d. Tests of the proposal (node01/node03, after the grids)

The per-window grid fits its XOR masks on the window it evaluates, so it is an upper bound. Three further tests turn it into a deployable claim. Each replays with Ramulator exactly as in step 15.

19. **Held-out windows** (`holdout.py`): masks fitted on the grid's window (30% of the stream) are applied unchanged to 4M-sector windows at 10% and 70% of the same stream, and compared with masks refitted there. Run on 12 of the 20 workloads (18 GPU contexts): q7_8k, q7_32k, q30_32k, q30_B4P512 (2026-11-27), and on 2026-12-02 q7_B4P8192, q7_B4P32768, q7_B16P512, q7_pf32, q30_B4P8192, q30_B4P32768, q30_B16P512, q30_pf32.
20. **One fixed mask for all workloads** (`xworkload.py`): XOR masks fitted once on a trainer (q7_32k, q30_32k, or the three 32k windows pooled) are applied unchanged to every window. This is the form a real controller would use. Rerun on 2026-12-02 to include the 7 windows that finished after the first run.
21. **Class-aware hybrid interleave** (`hybrid.py`, 2026-12-02): the proposal itself. KV-cache pages (2 MiB physical frames whose sectors are mostly KV cache by tensor attribution) get a 2 KiB channel interleave; every other page keeps 256 B, optionally with the pooled channel-XOR mask. It is implemented as a page-preserving permutation of address bits 8–15 on KV pages, so the simulator's 256 B interleave sees the 2 KiB layout for those pages. In hardware this is a per-page interleave attribute set by the KV-cache allocator (the closest precedent is FACIL, HPCA 2025, per-huge-page mapping). Nothing is fitted on the evaluated window. Two built-in checks: with no KV pages the hybrid equals the 256 B configuration exactly, and "2 KiB on every page" through the same permutation must reproduce `xworkload.py`'s 2 KiB cells exactly (it does: 420 of 420 shared cells). Run on all 35 grid windows (both placements) and, with `hybrid_holdout.sh`, on 44 windows at 10% and 70% of the stream.

---

## 2. CPU pipeline (Xeon, DDR4/DDR5), step by step

1. **Native run:** llama.cpp `build-fast` (AVX-512, OpenMP, 4 threads) on node01/node03, with the same models and corpus. `decode_stamp.so` (LD_PRELOAD) logs the wall-clock start and end of each `llama_process` call. A batched driver, `drbatch`, is used for B > 1.
2. **DynamoRIO memtrace** of the whole run: every load and store with its PC and virtual address, converted with `drraw2trace -compress gzip`.
3. **Windows:** `record_filter` trims the trace to the timestamp window of one decode token, using the decode_stamp times. Model loading is discarded.
4. **Cache simulation:**
   - `drcachesim` runs on each window from a cold start: per-core L1/L2 and a 22 MB 11-way LLC (`-cores 4`), with the stride prefetcher on.
   - DRAM reads = LL misses + prefetch misses. A second run without the prefetcher writes the demand-miss address stream.
   - Validated: Qwen 0.5B per-token DRAM reads match gem5 within 0.7%.
5. **DRAM request stream:**
   - Each miss is attributed to a tensor through the tensor address map: weights, KV, activations or experts.
   - It is placed physically with 4 KB pages or with 2 MB THP frames in a random permutation.
6. **Grid:** Ramulator 2.1 (DDR4 × 1 channel, DDR5 × 8 or × 16, plus HBM3, GDDR6 and LPDDR5/6 variants in `dramtech/`) and DRAMsim3, over the same mapping and policy families. Most replays are saturated open-loop; `22_chanloop.sh` adds a closed-loop check.
7. **Held-out test (already done on the CPU side):**
   - The XOR searched on decode token 1 is applied to token 2 (7B at 32k, THP).
   - Held-out gain: 14–16% on DDR5 Open, 29% on DDR5 ClosedCAP. This is within 1–2 points of the in-sample gain.

---

## 3. What is compared, exactly

There are two different comparisons. They answer different questions.

**(a) Is the simulated DRAM stream right? (validation)**
- **Output identity:** native, capture and hardware runs generate byte-identical tokens.
- **Kernel identity:** the traced kernel count equals Nsight's kernel count, in every finished case.
- **DRAM byte totals:** Accel-Sim's L2 → DRAM read bytes and write bytes vs Nsight `dram__bytes_read/write` over the same ROI kernels. This is a **count comparison (bytes), not a trace comparison.** Hardware gives no addresses or order, so the row-buffer behaviour itself cannot be validated against hardware; only the volume can.

Final, all 20 workloads (`runs/*/validation.json`):

| result | cases |
|---|---|
| reads within 0–3% of hardware | 16 of 20: every MoE case (−2.8% to +0.1%), q05_*, q7_1k, q7_8k, q7_B16P512, q7_pf32, q7_ub32 |
| reads −8.9% | q7_B4P8192 |
| reads −15.5% / −15.6% | q7_32k, q7_32k_t2 |
| reads −30.0% | q7_B4P32768 |
| writes −1.6% to −56% (writes are < 2% of decode traffic, up to 11% for ubatch/prefill cases) | all cases |

Kernel counts equal Nsight's in all 20, and native, capture and hardware runs generate identical tokens in all 20.

**The −15.5% read gap at 32k, explained (2026-11-27, per-kernel comparison):**
- The gap is entirely in `flash_attn_ext_vec`:

  | | flash-attention reads |
  |---|---|
  | hardware | 3,125 MB |
  | Accel-Sim | 1,963 MB |

- Every other kernel agrees within 0.2%; the matrix-vector kernels (`mul_mat_vec_q`), for example, read 3,118 MB vs 3,116 MB.
- The 7B KV cache at 32k is 1.88 GB. So the simulator reads the KV cache about once, while the real V100 reads it about 1.66 times: on real hardware, query heads that share a KV head re-fetch it after the 6 MB L2 has evicted it.
- The CPU study found the same effect (1.6–1.9× KV amplification at 32k with a 22 MB LLC).
- So the GPU simulation **under-represents KV re-reads**: attention is 31% of traced DRAM reads in the simulation but 42% on real hardware.
- The gap grows with the KV cache: −8.9% (4 × 8k), −15.5% (32k), −30.0% (4 × 32k; flash-attention sim/hw 0.64 there, every other kernel within 0.5%). The MoE long-context cases (q30_32k, q30_B4P32768) show no read gap (+0.1%); why the 30B attention kernels are modelled correctly was not investigated.

**(b) Which mapping or policy is better? (the study)**
- One fixed request stream is replayed under each configuration. Request counts are identical by construction (asserted).
- What differs is the time to serve the stream (cycles) and the row-buffer outcome (hit, miss or conflict), plus latency.
- Everything is a ratio against identity + Open on the same stream.

---

## 4. GPU results (all 20 workloads, 35 GPU contexts)

Numbers below are Ramulator HBM2 cycles to serve one 4M-sector window, divided by the default configuration (identity RoBaRaCoCh, 256 B channel interleave, Open page) on the **same** window; below 1 is better. Geometric means over windows. Packed placement unless stated; THP placement (random 2 MiB frames) gives the same numbers to within 0.015. Full tables: `analysis/gpu/proposal.md`.

### 4a. Characterisation: row-buffer behaviour of the default configuration

| class | windows | row hit | modelled read latency (cycles) | 2 KiB interleave alone | close page (ClosedCAP) | best found per window (upper bound) |
|---|---|---|---|---|---|---|
| dense attention, short (q05_short, q7_1k, q7_8k) | 3 | 0.855 | 15.2 | 1.113 | 1.197 | 0.934 |
| dense attention, 32k (q05_32k, q7_32k, q7_32k_t2) | 3 | 0.884 | 14.5 | 0.857 | 1.259 | 0.715 |
| dense attention, batched (q7_B16P512, q7_B4P8192, q7_B4P32768) | 3 | 0.838 | 15.5 | 0.689 | 1.235 | 0.664 |
| dense prefill (q7_pf32, q7_ub32) | 2 | 0.718 | 18.4 | 1.009 | 1.063 | 0.928 |
| MoE decode (q30_short, q30_1k, q30_32k, q30_n4) | 8 | 0.889 | 14.4 | 1.100 | 1.255 | 0.968 |
| MoE batched (q30_B4P512, q30_B16P512, q30_B4P8192, q30_B4P32768) | 8 | 0.841 | 15.5 | 1.073 | 1.215 | 0.939 |
| MoE prefill (q30_pf32) | 2 | 0.816 | 16.1 | 1.131 | 1.201 | 0.906 |
| gem5-matched small models (stories15M, Qwen 0.5B) | 6 | 0.913 | 13.8 | 1.401 | 1.417 | 0.949 |

What this shows:
- **Row hit is already high (0.72–0.91) and is not the bottleneck.** The large gains come from spreading the KV-cache stream over more channels, and they usually *lower* the row-hit rate (q7_32k: 0.883 → 0.835 with the proposal, while cycles fall 39%). The lever on HBM2 is channel parallelism, not row locality. This matches the earlier GPU finding (`ANALYSIS_FULLSCALE.md` section 7) and contrasts with the CPU result, where a bank XOR raising row hit was the lever.
- **Close page loses everywhere** (1.06–1.42). A 256-cycle row timeout alone gains about 1% (0.989); no page policy changes the picture.
- **The gain is concentrated where KV streaming dominates:** dense long-context and batched decode (best 0.53–0.72), MoE long-context (q30_32k, q30_B4P32768: 0.88–0.98 per GPU context). Short-context decode, prefill and MoE weight streaming gain 3–10%.
- **2 KiB interleave is not a general fix:** it helps the KV-heavy classes and is neutral to 40% worse on the rest (class geomeans 1.01–1.40).
- **Single-window numbers depend on position** (held-out windows, `proposal.md` section 3): 2 KiB alone on q7_B4P32768 is 0.540 at 30% of the stream, 0.686 at 70% and 1.199 at 10%. Masks fitted at 30% are at most 0.035 worse than a mask refitted at 10% or 70% (18 contexts, 36 held-out windows; mean 0.005, above 0.02 in 4 windows), so the fitting is not the problem; the traffic mix changes along the stream.

### 4b. The proposal: class-aware hybrid channel interleave

One fixed configuration, nothing fitted on the evaluated window (`hybrid.py`, 35 windows):

| configuration | dense 32k | dense batched | MoE decode | MoE batched | MoE prefill | small models | all (geomean) | worst window | windows worse than default |
|---|---|---|---|---|---|---|---|---|---|
| Timeout256 only | 0.996 | 0.988 | 0.993 | 0.985 | 0.973 | 0.998 | 0.989 | 1.015 | 2 of 35 |
| channel-XOR hash (one pooled mask) + Timeout256 | 0.820 | 0.839 | 0.991 | 0.981 | 0.926 | 0.997 | 0.953 | 1.053 | 8 of 35 |
| 2 KiB interleave on every page + Timeout256 | 0.833 | 0.672 | 1.084 | 1.045 | 1.083 | 1.401 | 1.048 | 1.629 | 23 of 35 |
| **hybrid: KV pages 2 KiB, other pages 256 B + channel hash, Timeout256** | **0.802** | **0.654** | **0.967** | **0.943** | **0.928** | 1.003 | **0.918** | 1.375 (q05_32k) | 5 of 35 |
| size-gated hybrid (2 KiB only if the model's K row ≥ 1 KiB per token per layer)* | 0.723 | 0.654 | 0.967 | 0.943 | 0.928 | 0.997 | **0.909** | 1.025 | 4 of 35 |

\* The gate was chosen after seeing q05_32k, so it is a hypothesis, not a validated rule. K row per token per layer: Qwen2.5-0.5B 256 B, stories15M 576 B, Qwen2.5-7B and Qwen3-30B-A3B 1 KiB; a 2 KiB channel unit then holds 8 consecutive 0.5B tokens but only 2 7B/30B tokens. On the 27 Qwen 7B/30B grid windows (30% position) the hybrid is never worse than the default (geomean 0.883, worst 0.996); at held-out positions its worst window is 1.045 (below).

- **Mechanism.** The KV-cache allocator marks its 2 MiB pages; the memory controller uses a 2 KiB channel interleave for marked pages and 256 B plus a fixed channel-XOR hash for all others. Hardware cost: one page attribute bit and a mux on the channel-select bits, plus a few XOR gates for the hash. The closest precedent is FACIL (HPCA 2025, per-huge-page mapping).
- **Headline numbers** (hybrid + chan + Timeout256 vs default): q7_B4P32768 0.529, q7_32k 0.608 (row hit 0.883 → 0.835), q7_B4P8192 0.601, q30_32k 0.889/0.936, q30_B4P32768 0.922/0.927, q30_pf32 0.889/0.969, MoE short decode 0.98–0.99. In DRAM service time per request this is 39–47% lower on dense KV-heavy decode and 1–11% on MoE (largest on long-context and prefill).
- **Against the in-sample upper bound:** the per-window refit (xworkload "oracle", fitted on the window it is scored on) averages 0.906 over the same 35 windows (THP 0.908). The fixed hybrid (0.918; size-gated 0.909) recovers almost all of that ceiling without fitting anything, and on dense batched decode it beats it (0.654 vs 0.668), because 2 KiB on KV pages alone is outside the XOR family the refit searches.
- **Held-out positions:** on 44 windows at 10% and 70% of the stream (22 contexts: every 7B/30B context whose stream holds at least 40M sectors; q30_short and q30_1k are too short and q7_B4P32768's stream is no longer on disk), hybrid + chan + Timeout256 averages **0.887**, identical to its 0.887 on the 30% windows of the same contexts. 2 KiB everywhere averages 0.971 there, with a worst window of 1.260. The hybrid's worst held-out window is 1.045 (q30_n4 at 70%): that window has no KV traffic, so the hybrid equals the channel hash and the cost is the hash's. Unlike 2 KiB everywhere, the hybrid does not depend on where the window sits, because it changes only KV pages.
- **DRAMsim3** agrees on direction (2 KiB on q7_32k: 0.48 of default cycles; on MoE short decode 1.03–1.06; on small models 1.12–1.25), but its measured read latency *rises* where cycles fall (q7_32k 74.5 → 93.2 cycles): in a saturated replay per-request latency mostly reflects queue depth. The improvement claim is therefore DRAM service time (cycles per request), not per-access latency.

## 5. Does the experiment meet the problem statement? (final audit, 2026-12-02)

| problem statement asks | what we have | status |
|---|---|---|
| Representative attention and MoE traces | 20 GPU workloads from real llama.cpp inference: dense Qwen2.5-0.5B/7B decode at short, 1k, 8k and 32k context, batch 4/16 at 512/8k/32k, prefill and micro-batch; Qwen3-30B-A3B MoE decode (short, 1k, 32k, 4 tokens), batch 4/16 at 512/8k/32k and prefill. Every case passes native/capture/hardware output identity and kernel-count gates. Plus the CPU study (section 2). | Met. Caveats: llama.cpp KV is contiguous per sequence, so the irregular block gather of paged attention (vLLM) is not represented; q30_B4P32768 ran with 44/49 layers on GPU (layers 0–4 on CPU, missing from its trace). |
| Use DRAMsim3 / Ramulator | Both on every window, timings matched; the one disagreement (mop/mopxor) is explained by DRAMsim3's independent pseudo-channel command buses. | Met |
| Characterise row-buffer hit rates | Hit/miss/conflict per window, class, placement, interleave, mapping and policy (section 4a; `latency.md` has every cell). | Met |
| Propose an interleaving or row-buffer policy | Class-aware hybrid channel interleave + fixed channel-XOR hash + Open page with 256-cycle timeout (section 4b). Validated without in-sample fitting on all 35 windows and at held-out stream positions; transfer of fitted masks checked along the stream (18 contexts) and across workloads (all windows). | Met, with one known failure (small-KV model at 32k) and a post-hoc gate that fixes it |
| Hit-rate / latency improvement numbers | Cycles (service time), row hit, modelled row latency (Ramulator) and measured latency with queueing (DRAMsim3) for every configuration. | Met for DRAM-side service time; see limitations 1 and 4 |
| Compare with baselines and existing techniques | identity, ChRaBaRoCo, MOP4CLXOR (± XOR), bit reversal (Shao 2005), searched GF(2) XOR (Rotaru-style), HAPPY (Ghasempour 2016), Adaptive, Timeout, close page, region- and expert-aware variants. | Met |

## 6. Limitations to state in the report

1. **DRAM-side metric only.** Saturated open-loop replay measures how fast the DRAM serves a fixed request stream. GPU stalls do not feed back into request timing, so "−39% cycles" is DRAM service time for that window, not token latency. An end-to-end figure needs the mapping inside Accel-Sim's own DRAM model; not done.
2. **GPU KV re-reads are under-counted** by Accel-Sim's L2 model, increasingly with KV size (−8.9% at 4 × 8k, −15.5% at 32k, −30.0% at 4 × 32k, all in flash attention). Real hardware sends more KV traffic to DRAM, so the KV-page gains are, if anything, understated.
3. **Window coverage.** One 128 MB window per context for the grid (2–5% of a decode step), plus 10% and 70% windows for 18 contexts (mask transfer) and 22 contexts (hybrid, 44 windows). Gains vary with position; quote the held-out ranges alongside the 30% numbers.
4. **Latency.** Ramulator latency is modelled from hit/miss/conflict counts without queueing; DRAMsim3's measured latency is dominated by queueing in saturated replay. Neither is a per-access latency improvement claim.
5. **Paged attention not represented** (llama.cpp contiguous KV), and q30_B4P32768 lacks layers 0–4.
6. **The size gate is post hoc** (one counterexample model). Writes are undercounted on GPU (< 2% of decode traffic).
7. **DRAMsim3's pseudo-channel model** is unlike HBM2, so its mop/mopxor rankings are not quoted.

**Bottom line.** The pipeline is internally consistent and checked at every stage (output identity, kernel counts, request counts, injective and page-preserving mappings, exact reproduction across independent scripts: the hybrid's 2 KiB and channel-hash cells reproduce the cross-workload test's cycles exactly in all 420 shared cells). It answers each part of the problem statement. The proposal is a deployable, non-fitted configuration whose gain comes from channel parallelism on KV-cache pages.
