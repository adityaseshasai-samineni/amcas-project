# Appendix B: GPU experiments in detail (V100, NVBit, Accel-Sim, HBM2)

A companion to section 3.4 of the final report, with the hardware, every tool's inputs and outputs, what memory looks like at each level, and terminal captures from the runs. The worked example throughout is case q7_32k: Qwen2.5-7B Q4_K_M, one sequence at 32k context, one traced decode step on one V100.

Companion pages: the [final report](AMCAS_REPORT.html) (section 3.4) and [Appendix A (CPU)](APPENDIX_A_CPU.html). The worked example is case `q7_32k`.

The GPU case reads the CPU run's prompt file (`AMCAS_LITERAL_FILE` points at the CPU capture's `prompt.txt`), so the CPU and GPU 7B 32k windows decode after the same 31,001-token prompt.

**Contents**

1. Hardware and software
2. The pipeline at a glance
3. Tools: inputs and outputs
4. What memory looks like
5. Terminal captures
6. Experiment inventory
7. Trace sizes and run times

## B.1 Hardware and software

| | node04 (capture and hardware reference) | node03 (simulation and replay) |
|---|---|---|
| GPUs | **2 × Tesla V100-PCIE-16GB** (Volta, sm_70), driver 580.65.06, CUDA 13.0 driver API, nvcc 12.6 | none used |
| GPU memory | HBM2, 4 stacks, 4096-bit bus, max memory clock 877 MHz (≈898 GB/s peak), 16,384 MiB per GPU, **ECC enabled** | — |
| GPU compute | 80 SMs, max SM clock 1380 MHz, 6 MiB L2 | — |
| Host CPU | 2 × Xeon Gold 6226R, 32 cores, 376 GiB | 4 × Xeon Gold 6226, 48 cores, 187 GiB |
| OS | Rocky Linux 8.10, kernel 4.18, glibc 2.28 | CentOS Stream 8, kernel 4.18 |
| Scratch used by the campaign | 195 GB (native and capture staging) | 595 GB (kernel traces, simulator exports) |

GPU values were read with `nvidia-smi` on 2026-12-03 (screenshot B-1). The allocation got one GPU because the other was busy; Slurm lists node04 with `gpu:2`, and the two-GPU MoE captures used both. The longest replay (q7_B4P32768, 817 kernels) ran on node07 from a verified copy.

**Software.**
- **llama.cpp** CUDA build with our driver `llama-gpu-batch-v3` (`gpu_batch_main.cpp`).
- **NVBit 1.8** with the Accel-Sim tracer (trace format version 6). We patched it for multi-GPU and for the profiler window.
- **Nsight Compute** for the hardware reference.
- **Accel-Sim** (gpgpu-sim core, SM7_QV100 config) with our `AMCAS_DRAM_EXPORT` patch.
- **Ramulator 2.1** (HBM2) and **DRAMsim3** (HBM2, our `gpu_ds3_drain.cc` driver).

## B.2 The pipeline at a glance

```
cases/q7_32k.json (model, sequences, context, steps, prompt file)
   │
   ▼  node04 ─────────────────────────────────────────────────────────────────────────────────
llama-gpu-batch-v3  (prefill 31,001 tokens, decode; cudaProfilerStart/Stop around one step)
   ├── native run ─────────► native.tokens, native.steps, native.tensors.tsv, native.status.json
   ├── under NVBit tracer ─► traces/kernel-<id>-ctx_<ctx>.trace.xz × 538, kernelslist.g, capture.tokens
   └── under Nsight Compute ► hardware.raw (dram__bytes_read/write.sum per kernel), hardware.tokens
        gates: native = capture = hardware tokens; kernel count NVBit = Nsight
   │  rsync (file count and bytes must match)
   ▼  node03 ─────────────────────────────────────────────────────────────────────────────────
Accel-Sim (SM7_QV100, kernel by kernel) + AMCAS_DRAM_EXPORT ──► dram.csv.gz (every L2→DRAM request)
   ▼
export_masked_sectors ──► masked.dram (one u64 per 32 B sector)  +  masked.dram.packed (2 MiB first-touch frames)
   ▼                       reconcile_case.py ──► validation.json (simulated vs Nsight bytes)
prepare_policy.py + policy_grid.py (window: 4M sectors at 30%)
   ├─► Ramulator 2.1, 32 HBM2 controllers, saturated ──► policy_grid/results.json (400 replays)
   └─► DRAMsim3 HBM2, timed ───────────────────────────► policy_grid/dramsim3_results.json (80 replays)
   ▼
holdout.py · xworkload.py · hybrid.py ──► holdout/*.json, xworkload/results.json, hybrid/*.json
```

## B.3 Tools: inputs and outputs

Sizes and counts are from `q7_32k` unless noted.

| # | Tool (script) | Inputs | Outputs |
|---|---|---|---|
| 1 | **Case definition** (`cases/<case>.json`, `resolve_cases.py`) | the CPU workload it mirrors | JSON: model file, `AMCAS_B` (sequences) = 1, `AMCAS_CTX` = 32768, `AMCAS_NGEN` = 3, `AMCAS_SKIP_STEPS` = 1, `AMCAS_TRACE_STEPS` = 1, `AMCAS_GPU_LAYERS` = 99 (full offload), `AMCAS_FA` = −1 (flash attention auto), prompt file and its SHA-256 |
| 2 | **llama-gpu-batch-v3**, native (`run_case.py`, `capture_array.sh`) | GGUF model, case environment | `native.tokens` (generated token IDs), `native.prompt_tokens`, `native.steps` (B/E stamps per step), `native.tensors.tsv` (address map), `native.response_seq0.txt`, `native.status.json`. Gate: run completes, every layer offloaded, valid output |
| 3 | **NVBit + Accel-Sim tracer** (same binary, `ACTIVE_FROM_START=0` so only the `cudaProfilerStart/Stop` window is traced) | the same binary and case | `traces/kernel-<id>-ctx_<ctx>.trace.xz`, one per kernel: **538 files, 15 GB**. Each is a header (kernel name, grid and block dims, shared and local memory bases) plus every warp instruction (PC, active mask, registers, opcode, and for memory instructions the addresses of all active threads, compressed as base + stride). Also `kernelslist.g` (launch order), `capture.phase_kernels.json` (kernels per step), `capture.tokens`, which must equal `native.tokens` |
| 4 | **Nsight Compute** (`hardware_case.py`), profiling only the same window | the same binary and case; metrics `dram__bytes_read.sum`, `dram__bytes_write.sum` | `hardware.raw` (CSV, one row per kernel × metric: 538 kernels), `hardware.tokens`, `hardware.status.json` (`kernels = expected_kernels = 538`, `native_output_match = true`) |
| 5 | **rsync node04 → node03** (`trace_copy_node03.txt`) | `traces/` | identical copy; file count and byte total checked |
| 6 | **Accel-Sim** `accel-sim.out -config gpgpusim.config -config trace.config -trace kernelslist_sim_<ctx>.g` (`simulate_case.py`), one run per CUDA context | kernel traces; V100 config (80 SMs; 32 memory partitions × 2 sub-partitions; L2 6 MiB = 64 × 96 KiB, 24-way, 128 B lines, 32 B sectors; clocks 1447 MHz core and L2, 850 MHz DRAM; HBM timing RCD = RP = 12) | `simulation.log` (per-kernel and final stats, per-channel `n_req`); `dram.csv.gz` (**2.0 GB, 198,329,649 controller packets**), schema `sequence,core_cycle,partition,address_hex,write,bytes,access_type,sector_mask`; `simulation.status.json`. Checks: 538 of 538 kernels launched and completed, and per-channel `n_req` totals equal the exported packets. Wall time **123,461 s (34.3 h)** |
| 7 | **export_masked_sectors** (`export_masked_sectors.cc`) | `dram.csv.gz` | `masked.dram`: one little-endian u64 per 32 B sector, `((address >> 5) << 1) + write`, **198,646,449 sectors = 1.59 GB**; `masked.dram.packed`: the same sectors with physical addresses from first-touch 2 MiB frame numbering; `conversion.json` (packet, read, write and byte totals). Invariants checked per row: sequence order, alignment, mask popcount = bytes / 32 |
| 8 | **reconcile_case.py** (and `kernel_read_gap.py` per kernel) | `conversion.json`, `hardware.raw` | `validation.json`: model vs hardware read and write bytes and kernel counts. q7_32k: 6.343 GB simulated vs 7.509 GB measured reads (−15.5%), the flash-attention long-context case the report discusses; 16 of 20 workloads are within 3% |
| 9 | **prepare_policy.py** | `masked.dram`, `.packed`, tensor map | `policy_source.json` (window: sectors 59,593,934–63,593,934 of 198,646,449, i.e. 4M from 30%); per-sector tensor class and expert features; `manifest.json` (tensor coverage; exclusions such as Region when coverage is below 50%) |
| 10 | **policy_grid.py** (Ramulator 2.1, `HBM12` controller, `HBM2_2Gb`, `HBM2_1600Mbps`, FR-FCFS, all-bank refresh, 32 controllers) | the window × {packed, thp} × {256 B, 2 KiB interleave} × 10 mappings × 10 policies | `results.json`: **400 records** `{mapping, placement, channel_interleave_bytes, reads, writes, mapper, policy, cycles, time_us, row_hit_rate, row_conflict_rate, read_forwarded, …}`; `<pl>_s<shift>_matrices.json` (searched XOR matrices); `*.ranges` (2 MiB frame → class W/K/O); `complete.json` (`passed`, `replays: 400`). Asserts: reads and writes equal the trace's, every read served or forwarded, every remap injective |
| 11 | **ds3_cross.py** (DRAMsim3 HBM2, matched timings) | the same transformed windows | `ds3_<pl>_s<shift>_<mapping>/{OPEN_PAGE,CLOSE_PAGE}/dramsim3.json.gz`; `dramsim3_results.json`: **80 records** with cycles, row hit and measured read latency including queueing |
| 12 | **holdout.py** | full streams | masks fitted at 30% applied at 10% and 70%, vs refitted: `holdout/*.json` (1,296 replays in all) |
| 13 | **xworkload.py** | all 35 windows | one fixed mask (trained on q7_32k, q30_32k, or the pooled 32k windows) applied everywhere: `xworkload/results.json` (3,640 replays) |
| 14 | **hybrid.py** | all 35 windows, plus 44 held-out windows | the proposal (2 KiB interleave on KV pages, 256 B plus the pooled channel hash elsewhere): `hybrid/results.json` (700) and `hybrid/holdout_results.json` (440) |

## B.4 What memory looks like

![GPU memory: V100 HBM2 organisation, GPU virtual address map of the 7B 32k step, KV-cache layout and HBM2 address bit fields](appendix/memory_gpu.png)

**(a) The real device and the models.** The V100 has four HBM2 stacks of 4 GB, each with 8 channels: 32 channels on a 4096-bit bus. Accel-Sim models them as 32 memory partitions, each with two L2 sub-partitions. Ramulator models each channel as 2 pseudo-channels × 4 bank groups × 4 banks = 32 banks, 2^14 rows, and 1 KiB rows (32 sectors of 32 B). A row hit costs 12 memory cycles, a miss 24, a conflict 36.

**(b) The GPU address space at the traced step** (from `capture.tensors.tsv`, step 1):

| Class | Tensors | Bytes | Virtual span |
|---|---|---|---|
| weights | 339 | 4,460 MiB | 5,162 MiB starting at `0x148448000000` |
| activations (named graph tensors) | 21 | 0.3 MiB | scattered around the KV block |
| KV cache | 56 | 1,792 MiB | one contiguous block at `0x1485f4000000` |

The KV cache has the same shape as on the CPU: K and V alternate per layer, each 512 × 32,768 f16 = 32 MiB. Weight bytes are identical to the CPU run (the same GGUF).

**(c) Physical placement and address bits.** Sectors are placed on 2 MiB pages:

- **packed**: frames numbered in first-touch order over the whole stream (frozen, not re-packed per window).
- **thp**: those frames permuted randomly over 8,192 frames of 16 GB (seed 1).

The 34-bit physical address is then cut into: 32 B sector offset, column (5 bits, split around the channel field), channel (5 bits), bank (5 bits), row (14 bits).

**Interleave.** The channel field sits at bit 8 for the default **256 B interleave**, or at bit 11 for **2 KiB**. With 2 KiB, each 2 KiB chunk stays in one channel: a full 1 KiB row in each of two banks. In a 2 MiB page, bits 0–20 never change, so a mapping that permutes bits below 21 keeps every page in place.

**The hybrid proposal** uses exactly that. On pages that hold mostly KV cache it permutes bits 8–15 into the 2 KiB layout; everywhere else it keeps 256 B and applies the fixed pooled channel hash. KV and weights never share a 2 MiB page: the KV-page share equals the KV-sector share in all 35 windows.

## B.5 Terminal captures

These are real sessions captured on 2026-12-03, then drawn as terminal windows by `docs/appendix/term2png.py`; the text is the unedited command output, and only `srun` queue messages were dropped. "laptop" sessions read the `cluster-data/` copy that the cluster publishes; node03 sessions read the kernel traces and simulator outputs still on its `/scratch`.

**B-1. The capture GPU.** Model, memory, clocks, ECC and driver from `nvidia-smi` on node04.

![nvidia-smi on node04](appendix/term_gpu_hardware.png)

**B-2. Output-identity and hardware gates for q7_32k.** The generated tokens from the native run, the NVBit capture and the Nsight run are identical. Nsight saw the same 538 kernels. Simulated vs measured DRAM reads differ by −15.5% for this long-context case.

![token identity and validation for q7_32k](appendix/term_gpu_validation.png)

**B-3. NVBit kernel traces.**
- The window holds 538 compressed kernel traces, 15 GB in all.
- `kernelslist.g` gives their launch order.
- The first kernel, `rms_norm_f32`, starts with its header.
- Its first global loads (`LDG.E.128`) show PC `0410`, the full active mask `ffffffff`, and the per-thread addresses in base + stride form (base `0x1485d8e04400`, stride 16 B).

![NVBit trace files and contents](appendix/term_gpu_nvbit.png)

**B-4. Accel-Sim configuration and its DRAM export.**
- The V100 config: 80 SMs, 32 memory partitions with 2 sub-partitions each, clocks, L2 geometry.
- The export sizes.
- The first rows of `dram.csv.gz`: four 32 B sectors of one 128 B line, sent to partition 27 within 5 cycles.
- The same requests in `masked.dram`. For example `0x1485d8e01780 >> 5 << 1 = 0x1485d8e0178`.

![Accel-Sim config and DRAM export](appendix/term_gpu_accelsim.png)

**B-5. Ramulator grid results for the q7_32k window** (THP placement). With a 256 B interleave the channel hash cuts cycles from 454,906 to 350,034 (−23%). A 2 KiB interleave gives 291,165 (−36%) while row hit falls from 0.883 to 0.851: the gain is channel parallelism, not row locality. Closed page is slower than open in every row. The hybrid, which applies the 2 KiB layout only to KV pages, gives −39% on this workload (report section 7.3). The KV-cache frame range comes from the `.ranges` file the Region policy uses.

![Ramulator HBM2 grid results for q7_32k](appendix/term_gpu_replay.png)

## B.6 Experiment inventory

| Group | Count | Where |
|---|---|---|
| Workloads (0.5B, 7B, 30B-A3B MoE on two GPUs) | 20, giving 29 GPU contexts | `cluster-data/results/gpu/campaign_20261120/runs/` |
| Small-model control captures (gem5-matched) | 6 validated (of 8 attempted; the two tinymoe4 runs have no validation) | `runs/g5_*` |
| GPU windows replayed | 35 (29 + 6) | |
| Mapping × policy grid | 15,284 Ramulator replays | `runs/*/ctx_*/policy_grid/results.json` |
| DRAMsim3 latency check | 3,064 | `runs/*/ctx_*/policy_grid/dramsim3_results.json` |
| Proposal tests | 6,076: 3,640 one-mask, 1,296 held-out, 1,140 hybrid | `xworkload/`, `holdout/`, `hybrid/` |
| **Total GPU replays** | **24,424** | |

Per-workload validation (kernels, read and write error against Nsight, token identity) is in report section 4.3. The proposal tables are in `analysis/gpu/proposal.md`.

## B.7 Trace sizes and run times

Sizes are from `du` on node03 and the run records; times are from `capture.status.json`, `hardware.status.json`, `simulation.status.json` and Slurm `sacct`. Ranges cover all 26 validated captures.

| Item | q7_32k | Range seen |
|---|---|---|
| NVBit kernel traces (`.trace.xz`, one per kernel) | 16.0 GB, 538 files | 0.12 GB (stories15M prefill) to 68 GB (q7_B4P32768, q30_B16P512) |
| Accel-Sim DRAM export `dram.csv.gz` | 2.04 GB (198 M packets) | 5 MB to 6.0 GB (q7_B4P32768) |
| Sector stream `masked.dram` (8 B per 32 B sector) | 1.59 GB (199 M sectors) | 4 MB to 4.6 GB |
| Replay window | 4M sectors = 128 MB of DRAM traffic | 3 stories15M streams shorter than 4M, replayed whole |
| Capture on node04 (native + NVBit runs) | 3.5 h | 2.6 min to 20.7 h (q30_B4P8192) |
| Nsight Compute reference | 30 s | 6 s to 2 min |
| Accel-Sim simulation per job (node03) | **34.3 h** (≈194 simulated cycles/s, 474k instructions/s) | 0.24 h to 52.7 h; median 23 h; **552 h** over 24 jobs |
| Mapping × policy grid per window (400 Ramulator + 80 DRAMsim3 replays) | 3.9 h | 0.44 h to 4.3 h; median 3.75 h; 134 h over 37 windows |

## B.8 Results heatmap

What we varied (rows) against the result (DRAM cycles ÷ default, RoBaRaCoCh with 256 B interleave and Open page, same window) for all 35 GPU windows (columns). Ramulator 2.1, packed placement, saturated 4M-sector window. The two MoE GPUs are "GPU a" and "GPU b" in CUDA-context order, matching the "/" order in the report's tables. Generated by `docs/appendix/heatmap.py`; the reading is in the report, §7.6.

![GPU, V100 HBM2: what we varied vs DRAM cycles](appendix/heatmap_gpu.png)
