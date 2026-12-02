#!/bin/bash
#SBATCH -J gpu-hybrid-ho
#SBATCH -w node03
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 8:00:00
# hybrid.py at held-out positions (10% and 70% of each context's full stream; node03 holds the streams).
set -Eeuo pipefail
A=$HOME/amcas-pro;W=$A/tracing;R=$A/results/gpu/campaign_20261120;E=$W/mamba/envs/gem5
trap 'bash "$A/tools/publish.sh" "GPU campaign hybrid interleave at held-out windows"' EXIT
export PATH=$E/bin:$PATH LD_LIBRARY_PATH=$E/lib:$W/ramulator2-gpu-drain PYTHONPATH=$W/ramulator2-gpu-drain/python:$A/tools:$A/gpu OPENBLAS_NUM_THREADS=1
export HY_STREAM_CASES="$*"
mkdir -p "$R/hybrid"
python "$R/hybrid.py" "$R/hybrid/holdout_results.json" "/scratch/$USER/amcas-hybrid-ho" "${HY_PROCS:-16}"
