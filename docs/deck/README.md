# Presentation deck (source copy)

Source of the final presentation, copied on 2026-12-03 from the claude.ai Slides artifact
(https://claude.ai/artifact/U5sz789oAibobR5TZw2wtY, version 1796319782-f932). The artifact is the live, editable copy;
this folder is a snapshot for the repository.

- `deck.json`: slide order, sections (problem, pipelines, results, appendix), fonts.
- `deck.css`: the shared stylesheet (1920 × 1080 slides).
- `slides/*.html`: one `<section>` per slide; `<aside>` holds the speaker notes.

Order: cover, problem, primer, cpu, gpu, matrix, results, conclusions, thanks, then the appendix slides
apxcpu, apxcpumem, apxcputerm, apxgpu, apxgpumem, apxgputerm, apxcost.

Images in the appendix slides are stored in the artifact's asset store and referenced as `/_blob/<id>`; they do not
resolve outside the artifact. The same images are in `docs/appendix/`:

| asset id | file |
|---|---|
| 57aa60f36707e6871099ed427c166ce0 | `memory_cpu.png` |
| d5d909b6356466a6ed01b70062f547a9 | `memory_gpu.png` |
| 8f1dc7bd7ebda0f0ef8658a10b3e8a51 | `term_cpu_capture.png` |
| 5c6073e2d4030657fecfea191c318294 | `term_cpu_replay.png` |
| a7a107eb70dcea588fd8e64e8d57a2e8 | `term_cpu_hardware.png` |
| bb11aa8cd7b27a31a50fe68c32dee2e7 | `term_gpu_nvbit.png` |
| 8cb3798fb4a17f24309a95790ac141ac | `term_gpu_accelsim.png` |
| 041717ea0a5cf99c44deb3479caec6f1 | `term_gpu_hardware.png` |
| 8b70ab466dcb649873161d898fab814e | `slide_heatmap_cpu_ddr5.png` |
| 0d3fd3c7d6b4de695acb0555ba1ba787 | `slide_heatmap_cpu_ddr4.png` |
| b46f328af33d373d120670fc89c9bcfa | `slide_heatmap_gpu_dense.png` (29-window version) |
| 3ec64c1f101b000b26b168d99c8b207a | `slide_heatmap_gpu_moe.png` |
