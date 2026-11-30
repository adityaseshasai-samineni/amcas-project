#!/bin/bash
#SBATCH -J accel-case-reloc
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 8-00:00:00
# Replay a case on a node other than node03 (node03 /scratch was 99% full on 2026-11-29), from the
# node03 copy of its capture. Same simulator binary, V100 configs, case JSON and Python steps as
# simulate_case_node03.sh; Accel-Sim is deterministic in trace + config, so the node does not matter.
# Two jobs, because nodes accept ssh only from a node holding one of our jobs (pam_slurm_adopt):
#   copy (-w node03):  sbatch -w node03 simulate_case_relocated.sh copy CASE DSTNODE
#   sim  (-w DSTNODE): sbatch -w DSTNODE simulate_case_relocated.sh sim CASE
# The sim job waits for the copy's marker, then requires the local file count and byte total to
# equal the node04->node03 copy record (runs/CASE/trace_copy_node03.txt) before simulating.
set -Eeuo pipefail
MODE=$1; C=$2; A=$HOME/amcas-pro;R=$A/results/gpu/campaign_20261120;E=$A/tracing/mamba/envs/gem5;O=$R/runs/$C
export PATH=$E/bin:$PATH OPENBLAS_NUM_THREADS=1
S=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["scratch"])' "$O/capture.status.json")
M=$O/relocate_copy_done.txt
count() { find "$S" -path "$S/simulation" -prune -o -path "$S/simulation_chunked" -prune -o -type f ! -name 'kernelslist_sim_*' -printf '%s\n' | awk '{n++;b+=$1}END{print n,b}'; }
want=$(sed -n 's/.*src=\[\([0-9]* [0-9]*\)\].*/\1/p' "$O/trace_copy_node03.txt")
if [ "$MODE" = copy ]; then
 D=$3; rm -f "$M"
 have=$(count); [ "$have" = "$want" ] || { echo "node03 copy [$have] != record [$want]"; exit 3; }
 ssh -o BatchMode=yes "$D" "mkdir -p '$S'"
 for t in 1 2 3 4 5 6; do rsync -a --partial --timeout=600 -e 'ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=10' --exclude=/simulation/ --exclude='kernelslist_sim_*' "$S/" "$D:$S/" && break; echo "rsync retry $t"; [ $t = 6 ] && exit 2; sleep 60; done
 echo "copied node03 -> $D [$want] $(date -Is)" | tee "$M"; exit 0
fi
trap 'bash "$A/tools/publish.sh" "GPU campaign simulation (relocated) $C"' EXIT
for i in $(seq 1 1440); do [ -s "$M" ] && break; sleep 60; done
[ -s "$M" ] || { echo "no copy marker after 24 h"; exit 4; }
have=$(count); echo "trace copy node03 -> $(hostname): want=[$want] have=[$have]" | tee "$O/trace_copy_relocated.txt"
[ "$have" = "$want" ] || { echo "trace copy mismatch"; exit 3; }
python "$R/simulate_case.py" "$C"
python "$R/reconcile_case.py" "$C"
python "$R/prepare_policy.py" "$C"
for t in 1 2 3 4; do sbatch -w "$(hostname -s)" -J "upload-$C" -o "$O/upload_job.log" "$R/upload_case.sh" "$C" | tee "$O/upload_job.txt" && break; sleep 30; done
