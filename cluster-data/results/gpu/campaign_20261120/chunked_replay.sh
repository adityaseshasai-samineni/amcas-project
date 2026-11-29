#!/bin/bash
#SBATCH -J accel-chunk
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 4-00:00:00
# Wrapper for chunked_replay.py (see there). Submit on the node holding the trace copy:
#   chunks: sbatch -w node07 --array=0-3 chunked_replay.sh chunk CASE ALIAS 4
#   merge:  sbatch -w node07 --dependency=afterok:<array> chunked_replay.sh merge CASE ALIAS 4
# chunk waits for runs/CASE/relocate_copy_done.txt and checks the local trace count/bytes against
# the node04->node03 copy record. merge then runs reconcile_case.py and prepare_policy.py (policy
# grids on node03). The release upload is deferred: upload_case.py prunes S/traces/*.tracez, which
# the full replay of CASE may still be reading.
set -Eeuo pipefail
MODE=$1; C=$2; AL=$3; N=$4; A=$HOME/amcas-pro;R=$A/results/gpu/campaign_20261120;E=$A/tracing/mamba/envs/gem5;O=$R/runs/$C
export PATH=$E/bin:$PATH OPENBLAS_NUM_THREADS=1
trap 'bash "$A/tools/publish.sh" "GPU campaign chunked replay $AL $MODE ${SLURM_ARRAY_TASK_ID:-}"' EXIT
S=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["scratch"])' "$O/capture.status.json")
if [ "$MODE" = chunk ]; then
 for i in $(seq 1 1440); do [ -s "$O/relocate_copy_done.txt" ] && break; sleep 60; done
 want=$(sed -n 's/.*src=\[\([0-9]* [0-9]*\)\].*/\1/p' "$O/trace_copy_node03.txt")
 have=$(find "$S" -path "$S/simulation" -prune -o -path "$S/simulation_chunked" -prune -o -type f ! -name 'kernelslist_sim_*' -printf '%s\n' | awk '{n++;b+=$1}END{print n,b}')
 echo "chunk ${SLURM_ARRAY_TASK_ID}: trace want=[$want] have=[$have] on $(hostname -s)"
 [ "$have" = "$want" ] || { echo "trace mismatch"; exit 3; }
 python "$R/chunked_replay.py" chunk "$C" "$AL" "$N" "$SLURM_ARRAY_TASK_ID"
else
 python "$R/chunked_replay.py" merge "$C" "$AL" "$N"
 python "$R/prepare_policy.py" "$AL"
fi
