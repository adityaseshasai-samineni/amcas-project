# Appendix A: CPU experiments in detail (DynamoRIO, Xeon, DDR4/DDR5)

A companion to section 3.3 of the final report, with the hardware, every tool's inputs and outputs, what memory looks like at each level, and terminal captures from the runs. The worked example throughout is Qwen2.5-7B Q4_K_M at 32k context, decode step 16, the run behind the report's CPU headline.

Companion pages: the [final report](AMCAS_REPORT.html) (section 3.3) and [Appendix B (GPU)](APPENDIX_B_GPU.html). The example run is `qwen2.5-7b-instruct-q4_k_m-00001-of-00002_s1n1t4_attr_c32k`.

**Contents**

1. Hardware and software
2. The pipeline at a glance
3. Tools: inputs and outputs
4. What memory looks like
5. Terminal captures
6. Experiment inventory
7. Trace sizes and run times

## A.1 Hardware and software

All CPU capture and replay ran on the RCE Slurm cluster. Values below were read on the nodes (lscpu, numactl, EDAC sysfs) on 2026-12-03, except where noted.

**Which node ran what.** Native benchmarks ran on node01. DynamoRIO captures ran wherever Slurm had room (from `sacct`):

- **node01:** batched, prefill, write-back and MoE runs.
- **node03:** most burst runs.
- **node06:** the single-step attributed captures, **including the 7B 32k example** (job 119180).
- **node04 / node05 CPU cores:** a few runs (no GPU used).

The caches are simulated (drcachesim with a 22 MiB 11-way LLC), so the host CPU only changes how the four threads interleave, not the cache model. node06 has 2 × Xeon Gold 5317 (Ice Lake), 12 cores each, 18 MiB L3 per socket and 512 GB, with the same AVX-512 flags.

| | node01 (native runs, batched captures, most replays) | node03 (burst captures, replays) |
|---|---|---|
| CPU | 2 × Intel Xeon Gold 6226R @ 2.90 GHz (Cascade Lake), 16 cores / 32 threads each | 4 × Intel Xeon Gold 6226 @ 2.70 GHz, 12 cores / 24 threads each |
| ISA used | AVX-512 (F, BW, VNNI); llama.cpp `build-fast` | same flags |
| Caches per socket | L1d 32 KiB, L1i 32 KiB, L2 1 MiB per core; **L3 22 MiB, 11-way** | L3 19.25 MiB |
| Memory | **16 × 32 GB DDR4 DIMMs = 512 GB** (EDAC: "Unbuffered-DDR4", x4); 2 NUMA nodes of 256 GB | 12 × 16 GB DDR4 (x8), 4 NUMA nodes, 187 GiB |
| Channels | 2 memory controllers × 3 channels per socket = 6 per socket, 12 in all; controller 0 channels 0 and 1 have 2 DIMMs, the rest 1 | 3 channels per socket in use |
| DIMM speed | not readable without root; **DDR4-2933 assumed** (the 6226R's maximum): ≈141 GB/s per socket peak | — |
| OS | CentOS Stream 8, kernel 4.18, glibc 2.28, THP `[always]` | same |

Slurm lists node01 with 384,907 MB configured. The OS sees 502 GiB and EDAC lists 16 × 32 GB, so the hardware total is 512 GB. Older notes in `CLAUDE.md` say 384 GB; that is the Slurm figure.

**Software.** llama.cpp (commit `0ec4027`, `build-fast`, OpenMP, 4 threads), DynamoRIO 11.3.0 (`drrun`, `drraw2trace`, `drcachesim`, `record_filter`), Ramulator 2.1 (Python bindings, `ramulator2-grid` build), DRAMsim3 (with our `dramsim3_drain.cc` and `dramsim3_loop.cc` drivers), Python 3 in the `gem5` micromamba env (numpy).

## A.2 The pipeline at a glance

```
GGUF model + prompt (corpus.txt, 31,001 tokens)
   │
   ▼
llama-drattr (llama.cpp, 4 threads) ──LD_PRELOAD decode_stamp.so──► steps_native.txt (B/E timestamps per llama_process call)
   │  run 1: native                      run 2: same binary, DynamoRIO attached for step 16 only ("drburst")
   ▼                                                    │
plain.out (text) ═══════ must equal ═══════ traced.out  ├─► drmemtrace.*.dir/raw   (per-thread raw memtrace)
                                                        └─► tensors.tsv            (address map of every tensor)
drraw2trace -compress gzip ──► drmemtrace.*.dir/trace/*.trace.gz
   │                       (record_filter cuts load / stepK windows by timestamp when a run spans several steps)
   ▼
drcachesim (4 cores, 4×32 KiB L1, 22 MiB 11-way LLC) ──► cachesim_*.txt (hit/miss counts) + miss.gz (one line per LLC miss)
   │
   ▼
drmiss_export.py + tensors.tsv ──► attr/summary.json, attribution.json, export.txt (class shares, strides, offline row hit)
   │
   ▼
grid_gen.py (4M-read window at 30%; placement; DRAM layout; XOR search) ──► *.trc request streams + *.ranges + manifest.json
   │
   ├─► grid_replay.py   → Ramulator 2.1 (saturated)            → replay.json / replay.txt
   ├─► dramsim3_replay.py → DRAMsim3 DDR4-2933 6 ch            → ds3.json / ds3.txt
   └─► closed-loop, real-memory, DRAM-technology, held-out and transfer studies (same streams, other drivers)
```

## A.3 Tools: inputs and outputs

Sizes are from the 7B 32k example unless noted.

| # | Tool (script) | Inputs | Outputs |
|---|---|---|---|
| 1 | **llama-drattr**: llama.cpp `build-fast` plus our step hooks (`scripts/17_drattr.sh`) | GGUF model (4.68 GB, two-part file); prompt file (116,000 chars of `corpus.txt` = 31,001 tokens); `-t 4 -tb 4 -c 32768 -n 2 --temp 0 --seed 1 --no-warmup -no-cnv` | `plain.out` (generated text), `plain.err` (llama.cpp log with timings) |
| 2 | **decode_stamp.so** (`tools/decode_stamp.c`, LD_PRELOAD) | every `llama_process` call | `steps_native.txt` / `steps_traced.txt`: `B k t` / `E k t` lines; `t` = µs since 1601 (DynamoRIO's clock), 34 lines for 17 calls |
| 3 | **DynamoRIO drmemtrace**, attached for one `llama_process` call only: call 16, the first decode call after the 16 prompt micro-batches (`AMCAS_SKIP_STEPS=16 AMCAS_TRACE_STEPS=1`, offline, `-max_trace_size 16 GiB`) | the same binary and arguments | `drmemtrace.llama-drattr.<pid>.dir/raw/` (per-thread raw files, `funclist.log`, `encodings.bin`); `traced.out`, which must match `plain.out` (checked: "same text: yes"); `traced.err` (log: `drburst: attaching at step 16`) |
| 4 | **tensor dump** (our llama.cpp patch, `AMCAS_TENSORS=`) | the ggml graph of the traced step | `tensors.tsv`: `step name data nbytes type op ne0..ne3`, 414 tensors (339 weights, 56 KV, 19 activations) |
| 5 | **drraw2trace** `-jobs 8 -compress gzip` | `raw/` | `trace/drmemtrace.*.trace.gz`, one per thread, plus `cpu_schedule.bin.zip` and `serial_schedule.bin.gz`. For the 0.5B phase run: 2.8 GB raw → 2.5 GB trace (screenshot A-2) |
| 6 | **record_filter** `-trim_before_timestamp/-trim_after_timestamp` (phase runs, `14_drmem_phases.sh`) | trace dir and the `B/E` stamps | one trace dir per window (`load`, `step0`, `step1`); e.g. "Output 307,190,440 entries from 5,556,640,112" for 0.5B step 1 |
| 7 | **drcachesim** `-cores 4 -LL_size 22M -LL_assoc 11 -data_prefetcher none -LL_miss_file miss.gz` | trace dir (one step) | `cachesim_nopf.txt` (per-core L1 and LLC stats: **179,460,712 LLC misses**, 63.5% local miss rate); `miss.gz` (619 MB): `thread,pc,address` per LLC miss. DRAM read counts with the stride prefetcher on (LL misses + prefetch misses) come from the phase runs (`drphases`, `drcheck`) |
| 8 | **drmiss_export.py** (`--tensors tensors.tsv --no-trace`) | `miss.gz`, `tensors.tsv` | `attr/summary.json` (reads, footprint 1,502,908 pages, stride histogram, offline row hit by placement × mapping); `attr/attribution.json` (per class: reads, share, MB, stride, tensors touched); `export.txt`. Here **KV 61.5% (7,062 MB), dense weights 38.1% (4,371 MB)**, activations 0.2% |
| 9 | **grid_gen.py** (`scripts/34_grid.sh`) | `miss.gz`, `tensors.tsv`; `--window 4000000 --start-frac 0.3 --placements packed,thp --drams d4r6,x16 --fanin 3` | per placement × DRAM × address transform: `<pl>_<dram>_<stream>.trc` (Ramulator load trace, one `LD 0x<physical>` line per 64 B read); `.ranges` (2 MiB granule → class W/K/O, for the Region policy); `manifest.json` (window, the searched XOR matrices such as `bank bit 1 ^= row6 ^ row11`, offline oracle counts); `make.txt` (log) |
| 10 | **grid_replay.py** (Ramulator 2.1; mappers RoBaRaCoCh, MOP4CLXOR, ChRaBaRoCo) | the `.trc` streams, `.ranges`; policies Open, ClosedCAP, Timeout 16/64/256, Region, HAPPY ×2, Adaptive ×2, and the internal oracles Oracle/OracleRec | `replay.json`: 480 records per workload, `{placement, dram, mapping, mapper, policy, reads, cycles, hit_rate, miss_rate, conflict_rate, avg_read_latency, throughput_MBps}`; `replay.txt` (one line per replay) |
| 11 | **dramsim3_replay.py** with `dramsim3_drain.cc` (DDR4-2933 16Gb x8, 2 ranks, rochrababgco, `--nch 6`) | the `d4r6` streams | `ds3.json` / `ds3.txt`: per-channel read split, then OPEN_PAGE and CLOSE_PAGE reads, row hit, latency and cycles per mapping |
| 12 | other drivers on the same streams | `miss.gz`, `tensors.tsv` | closed loop (`policy_replay.py`, `dramsim3_loop.cc`, 4 SimpleO3 cores calibrated to native GB/s); real-node model (`realmem_*.py`); DRAM technologies (`dramtech_*.py`: LPDDR5/6, HBM3/4, GDDR6); MOP4CLXOR study (`mop4_*.py`); held-out token (`heldout_remap.py`); cross-model transfer (`transfer_remap.py`); write-back stream (`drwb.c`) |

**Native reference runs** (`scripts/12_native_fullscale.sh`, `24_native_ctx.sh`). Inputs: the same GGUF files and `llama-bench` / `llama-batched-bench` arguments. Outputs: `results/fullscale/native/*.threads.json` and `*.batched.jsonl`, giving tokens/s per thread count, batch and context. These calibrate the closed-loop replays (26.2 GB/s modelled vs 25.7 GB/s native for short-context 7B).

## A.4 What memory looks like

![CPU memory: node01 DIMM population, virtual address map of the 7B 32k step, KV-cache layout and DRAM address bit fields](appendix/memory_cpu.png)

**(a) The real machine.** Each socket has two integrated memory controllers with three DDR4 channels each. On node01 every socket holds 8 × 32 GB DIMMs: two channels with 2 DIMMs per channel, four with one. The replay model `d4r6` takes one socket: 6 channels, one dual-rank 32 GB DIMM per channel, DDR4-2933 21-21-21, and 256 B chunks rotating over channels (`channel = (addr >> 8) mod 6`). Intel's real address hash is not public, so the model's default mapping is RoBaRaCoCh.

**(b) The process at decode step 16.** Taken from `tensors.tsv`, virtual addresses as llama.cpp allocated them:

| Class | Tensors | Bytes | Virtual span | Share of DRAM reads at this step |
|---|---|---|---|---|
| activations (compute buffer) | 19 | 0.9 MiB | 141 MiB, lowest addresses | 0.2% |
| KV cache | 56 (K and V for 28 layers) | 1,792 MiB | one contiguous 1,792 MiB block | 61.5% |
| weights | 339 | 4,460 MiB | spread over 7,443 MiB, with gaps | 38.1% |

**KV cache layout.** One K and one V tensor per layer, alternating (K0, V0, K1, V1, …). Each is `ne0 = 512` (4 KV heads × 128) by `ne1 = 32,768` positions in f16: 32,768 × 512 × 2 B = 32 MiB. Each new token appends 28 layers × 2 × 512 × 2 B = **57,344 B**, which the attribution measured exactly. Reading the whole context once per step is why KV dominates at 32k.

**(c) Physical placement and address bits.** The capture gives virtual addresses only (no root, so no pagemap). Physical placement is therefore modelled, in a 32 GB pool:

- **packed**: virtual order, untouched pages dropped.
- **4 KiB**: 4 KiB pages shuffled onto random frames.
- **thp**: 2 MiB pages on random 2 MiB frames, which is what the kernel's `THP [always]` setting gives large buffers.

Then the DRAM mapping cuts the physical address into fields, as in the figure:

- **DDR4 (per channel):** 6-bit line offset, 7 column bits (8 KiB row), 5 bank bits (rank, bank group, bank), 17 row bits.
- **DDR5 x16:** 256 B channel interleave over 16 sub-channels, 6 column bits split around the channel field, 5 bank bits, 16 row bits.

**The proposal.** The XOR proposal (`xor_global`) replaces each bank bit by itself XOR up to 3 row bits. The searched matrix for 7B 32k on DDR5 THP is `bank0 ^= row13 ^ row11`, `bank1 ^= row11 ^ row5`, `bank2 ^= row0`, `bank4 ^= row7` (from `make.txt`). Because the XOR is a bijection, every address keeps its own unique location.

## A.5 Terminal captures

These are real sessions captured on 2026-12-03, then drawn as terminal windows by `docs/appendix/term2png.py`; the text is the unedited command output, and only `srun` queue messages were dropped. "laptop" sessions read the `cluster-data/` copy that the cluster publishes. The raw DynamoRIO trace of the 7B 32k step was deleted after analysis (scratch space), so screenshot A-2 shows the 0.5B phase run that is still on node01's `/scratch`.

**A-1. node01, the native-run and main replay node.** CPU model, caches, NUMA sizes and the DIMMs of socket 0 as EDAC reports them.

![node01 lscpu, numactl and EDAC DIMM list](appendix/term_cpu_hardware.png)

**A-2. A raw DynamoRIO trace.** Per-thread gzip traces after `drraw2trace`: the main thread holds most of the trace, and the OpenMP workers each hold about 110 MB. The last line is the run's generated text.

![DynamoRIO trace directory on node01 scratch](appendix/term_cpu_dynamorio.png)

**A-3. Capture outputs for 7B 32k.** The step stamps, the one-step attach, the LLC simulation (179 M misses), the first LLC misses (`thread,pc,address`), and two rows of the tensor map.

![7B 32k capture outputs: steps, drcachesim LLC stats, miss stream, tensor map](appendix/term_cpu_capture.png)

**A-4. Replay results.** `grid_gen.py` reports the window (4M reads starting at read 53.8M of 179.5M, class shares W/K/O 0.49 / 0.50 / 0.005) and the searched XOR. `replay.txt` holds Ramulator's result per mapping × policy.

On DDR5 x16 with THP the XOR bank hash cuts cycles from 4.714M to 3.950M (−16.2%, Open page) and from 6.521M to 4.570M (−29.9%, ClosedCAP). Row hit rises from 0.880 to 0.957 and read latency falls from 238 to 192 cycles. The headline −16.7% / −29.1% in the report comes from the H1 replay, a 12M-read window of the same step (`region/` study); this 4M-read grid window agrees within one point.

![Ramulator results for the 7B 32k grid window](appendix/term_cpu_replay.png)

## A.6 Experiment inventory

| Group | Runs / replays | Where |
|---|---|---|
| Native benchmarks (threads, batch, context) | 3 models × thread and batch sweeps, plus 32k context | `cluster-data/results/fullscale/native/` |
| Validated DynamoRIO captures (node01, node03, node06) | 44 (single-step attributed captures, phase runs, batched and prefill windows, write-back runs, the 4-token MoE run) | `cluster-data/results/fullscale/{drattr,drphases,drbatch,drburst,drcheck,prefill,drwb,moe}/` |
| Main mapping × policy grid | 9,020 Ramulator replays: 19 workloads, each 2 placements × 2 DRAMs × 10 mappings × policies (9,840 records less 820 `OracleRec`) | `.../fullscale/grid/` |
| Region-policy study | 608 | `.../fullscale/region/` |
| Other replay and control records | 5,428 (closed loop, calibration, real-memory DDR4, DRAM technologies, MOP4CLXOR, DRAMsim3 loop, held-out, transfer, fragmentation) | `.../fullscale/{chanloop,calib,realmem,dramtech,mop4,ds3loop,heldout,transfer,frag,policy,memsys}/` |
| **Total CPU replays** | **15,056** (16,692 records, less 1,636 internal `OracleRec` rows) | |

Headline numbers derived from these are in `analysis/fullscale/headline.md` and `ANALYSIS_FULLSCALE.md`.

## A.7 Trace sizes and run times

Sizes are from `ls`/`du` and `context.md`; times are Slurm elapsed times from `sacct` (one job may include several steps).

| Item | Typical size or time | Range seen |
|---|---|---|
| Raw DynamoRIO trace, one decode step | 7B 4 × 8k batch: 16 GB | 0.53 GB (0.5B short step) to ≈100 GB (30B 4 × 32k); 7B 4 × 32k 54 GB; 7B 64-token prefill window 41 GB raw, 32 GB converted |
| Converted trace (`drraw2trace -compress gzip`) | 0.5B whole run: 2.5 GB from 2.8 GB raw | — |
| LLC miss stream `miss.gz` (one line per miss) | 7B 32k: 619 MB (179 M misses) | 7B 8k: 281 MB |
| Replay window | 4M requests (256 MB of DRAM traffic at 64 B per request) per placement × DRAM × mapping | the region study used 12M; batched 32k runs 40M |
| Native 7B 32k run (node01, 4 threads) | prompt 2,072 s (31,001 tokens, 15 tok/s); one decode token 1.24 s | — |
| Capture job (traced run, conversion, cache simulation, attribution) | 7B 32k: 4.7 h (node06) | 15 min (30B short) to 10.4 h (30B 4 × 32k) |
| drcachesim alone | 0.5B one step window: 113 s | 0.5B whole run: 2,632 s (≈1.4 M instructions/s) |
| Main Ramulator grid (9,020 replays) | 4 jobs, 9.5 h in all (≈30 parallel replays per job) | — |
| Region study (608 replays) | 10 jobs, 3.6 h in all | — |

## A.8 Results heatmaps

What we varied (rows) against the result (DRAM cycles ÷ default, RoBaRaCoCh with Open page, same workload) for all 19 CPU workloads (columns). 2 MiB pages, Ramulator 2.1, saturated 4M-read window. Generated by `docs/appendix/heatmap.py`; the reading is in the report, §7.6.

![CPU, DDR5-4800 16 sub-channels: what we varied vs DRAM cycles](appendix/heatmap_cpu_ddr5.png)

![CPU, DDR4-2933 6 channels: what we varied vs DRAM cycles](appendix/heatmap_cpu_ddr4.png)
