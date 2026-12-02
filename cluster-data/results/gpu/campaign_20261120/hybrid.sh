#!/bin/bash
#SBATCH -J gpu-hybrid
#SBATCH -w node01
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 12:00:00
# Class-aware hybrid interleave test (hybrid.py) over all GPU policy windows; resumable.
set -Eeuo pipefail
A=$HOME/amcas-pro;W=$A/tracing;R=$A/results/gpu/campaign_20261120;E=$W/mamba/envs/gem5
trap 'bash "$A/tools/publish.sh" "GPU campaign class-aware hybrid interleave test"' EXIT
export PATH=$E/bin:$PATH LD_LIBRARY_PATH=$E/lib:$W/ramulator2-gpu-drain PYTHONPATH=$W/ramulator2-gpu-drain/python:$A/tools:$A/gpu OPENBLAS_NUM_THREADS=1
mkdir -p "$R/hybrid"
python "$R/hybrid.py" "${HY_OUT:-$R/hybrid/results.json}" "/scratch/$USER/amcas-hybrid${HY_SMOKE:+_smoke}" "${HY_PROCS:-16}"
