#!/bin/bash
#SBATCH -J node04-cleanup
#SBATCH -w node03
#SBATCH -c 1
#SBATCH --mem=1G
#SBATCH -t 2-00:00:00
# Deletes a case's capture dir from node04:/scratch once its node03 replay has passed (user-approved
# policy, 2026-11-29). Submit with --dependency=afterok:<sim job>. Deletes only if ALL of:
#  * runs/CASE/simulation.status.json says passed;
#  * the upload job named in runs/CASE/upload_job.txt finished COMPLETED and trace_assets.json exists
#    (controller CSVs durable in the release);
#  * every node04 file under the capture dir is on node03 at the same path with the same size, except
#    kernel-*.tracez whose kernel-*.trace.xz is on node03 (regenerable; upload_case.py removes them).
# Otherwise it exits non-zero without deleting. Result line appended to node04_scratch_cleanup_20261123.txt.
# Usage: sbatch --dependency=afterok:SIMJOB cleanup_node04_after_replay.sh CASE
set -Eeuo pipefail
C=$1; A=$HOME/amcas-pro; R=$A/results/gpu/campaign_20261120; O=$R/runs/$C; E=$A/tracing/mamba/envs/gem5
LOGF=$R/node04_scratch_cleanup_20261123.txt
trap 'bash "$A/tools/publish.sh" "node04 scratch cleanup $C"' EXIT
D=/scratch/$USER/amcas-campaign20/$C/capture
"$E/bin/python" -c 'import json,sys;assert json.load(open(sys.argv[1]))["passed"]' "$O/simulation.status.json"
# wait for the upload job the replay submitted
for i in $(seq 1 600); do [ -s "$O/upload_job.txt" ] && break; sleep 60; done
U=$(grep -o '[0-9]\+' "$O/upload_job.txt" | tail -1)
while :; do st=$(sacct -X -n -j "$U" -o State | head -1 | tr -d ' '); case "$st" in COMPLETED) break;; PENDING|RUNNING|"") sleep 300;; *) echo "upload $U $st; not deleting"; exit 1;; esac; done
[ -s "$O/trace_assets.json" ] || { echo "no trace_assets.json; not deleting"; exit 1; }
ssh -o BatchMode=yes node04 "find '$D' -type f -printf '%P\t%s\n'" | sort > "$O/cleanup_node04_list.tsv"
find "$D" -type f -printf '%P\t%s\n' | sort > "$O/cleanup_node03_list.tsv"
bad=0
while IFS=$'\t' read -r p s; do
 if grep -qxF "$p"$'\t'"$s" "$O/cleanup_node03_list.tsv"; then continue; fi
 if [[ $p == *.tracez ]] && [ -f "$D/${p%.tracez}.trace.xz" ]; then continue; fi
 echo "missing/different on node03: $p $s"; bad=$((bad+1))
done < "$O/cleanup_node04_list.tsv"
[ $bad = 0 ] || { echo "$bad files not on node03; not deleting"; exit 1; }
n=$(wc -l < "$O/cleanup_node04_list.tsv"); b=$(awk -F'\t' '{b+=$2}END{print b}' "$O/cleanup_node04_list.tsv")
ssh -o BatchMode=yes node04 "rm -rf '$D'"
ssh -o BatchMode=yes node04 "[ ! -e '$D' ]"
echo "$C deleted node04:$D [$n $b] (node03 holds every file, same name+size, .tracez regenerable from .trace.xz; replay passed, upload job $U COMPLETED) $(date -Is)" | tee -a "$LOGF"
