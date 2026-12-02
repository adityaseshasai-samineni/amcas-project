#!/bin/bash
#SBATCH -J scratch-cleanup
#SBATCH -c 1
#SBATCH --mem=1G
#SBATCH -t 1-00:00:00
# Deletes /scratch/$USER/amcas-campaign20/CASE on the node it runs on (submit with -w NODE), for a
# relocated replay whose node is not the canonical trace holder (node03 keeps the capture).
# Deletes only if: runs/CASE/simulation.status.json passed, the upload job in upload_job.txt is
# COMPLETED with trace_assets.json present, and (if given) every HOLDOUT json has >= 72 replays.
# User-approved for q7_B4P32768 on node07 (2026-12-02). Logged in node04_scratch_cleanup_20261123.txt.
# Usage: sbatch -w NODE --dependency=afterok:JOB cleanup_scratch_case.sh CASE [HOLDOUT_JSON...]
set -Eeuo pipefail
C=$1; shift; A=$HOME/amcas-pro; R=$A/results/gpu/campaign_20261120; O=$R/runs/$C; E=$A/tracing/mamba/envs/gem5
trap 'bash "$A/tools/publish.sh" "scratch cleanup $C on $(hostname -s)"' EXIT
D=/scratch/$USER/amcas-campaign20/$C
"$E/bin/python" -c 'import json,sys;assert json.load(open(sys.argv[1]))["passed"]' "$O/simulation.status.json"
U=$(grep -o '[0-9]\+' "$O/upload_job.txt" | tail -1); st=$(sacct -X -n -j "$U" -o State | head -1 | tr -d ' ')
[ "$st" = COMPLETED ] && [ -s "$O/trace_assets.json" ] || { echo "upload $U $st; not deleting"; exit 1; }
for h in "$@"; do "$E/bin/python" -c 'import json,sys;assert len(json.load(open(sys.argv[1])))>=72' "$h" || { echo "holdout $h incomplete; not deleting"; exit 1; }; done
[ -d "$D" ] || { echo "no $D"; exit 1; }
nb=$(find "$D" -type f -printf '%s\n' | awk '{n++;b+=$1}END{print n,b}')
rm -rf "$D"; [ ! -e "$D" ]
echo "$C deleted $(hostname -s):$D [$nb] (relocated replay copy; node03 keeps the capture; replay passed, upload job $U COMPLETED) $(date -Is)" | tee -a "$R/node04_scratch_cleanup_20261123.txt"
