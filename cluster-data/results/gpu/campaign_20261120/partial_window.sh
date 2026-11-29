#!/bin/bash
#SBATCH -J partial-window
#SBATCH -w node03
#SBATCH -c 2
#SBATCH --mem=2G
#SBATCH -t 06:00:00
# Provisional policy grid from a replay that hit its time limit (q7_B4P32768 job 134150, ~520/817
# kernels). The node03 controller CSV is a prefix of the full replay's stream (same cold start), so
# the policy window's sectors and first-touch page ranks equal the full stream's as long as the
# window lies inside the prefix. Only the window position is estimated: the full stream length is
# taken as (Nsight read + write bytes) / 32 B, and the window starts at 30% of that, as prepare_policy.py
# does. The truncated last CSV row is dropped. Nothing is written to node03 /scratch except two FIFOs.
# Usage: sbatch partial_window.sh CASE ALIAS
set -Eeuo pipefail
T=; C=$1; AL=$2; A=$HOME/amcas-pro;W=$A/tracing;R=$A/results/gpu/campaign_20261120;E=$W/mamba/envs/gem5;O=$R/runs/$C;OA=$R/runs/$AL
export PATH=$E/bin:$PATH LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-} OPENBLAS_NUM_THREADS=1
trap '[ -n "$T" ] && rm -rf "$T"; bash "$A/tools/publish.sh" "GPU campaign provisional partial-replay window $AL"' EXIT
S=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["scratch"])' "$O/capture.status.json")
CTX=$(cd "$S/simulation" && ls -d ctx_0x* | head -1); P=$S/simulation/$CTX/dram.csv
read s w < <(python -c 'import json,sys;h=json.load(open(sys.argv[1]));n=(h["read_bytes"]+h["write_bytes"])/32;print(int(.3*n),4000000)' "$O/hardware.status.json")
G=$W/campaign20-grid-input/$AL/$CTX; mkdir -p "$G" "$OA/$CTX"; T=/scratch/$USER/partial_window_$SLURM_JOB_ID; mkdir -p "$T"; mkfifo "$T/o" "$T/o.packed"
slice() { python - "$1" "$2" "$3" "$4" <<'EOF'
import sys
src,dst,s,w=sys.argv[1],sys.argv[2],int(sys.argv[3])*8,int(sys.argv[4])*8
pos=0;got=0
with open(src,'rb') as f,open(dst,'wb') as o:
 while True:
  b=f.read(1<<23)
  if not b:break
  lo=max(s-pos,0);hi=min(s+w-pos,len(b))
  if hi>lo:o.write(b[lo:hi]);got+=hi-lo
  pos+=len(b)
assert got==w,(got,w,pos)
print(pos//8)
EOF
}
slice "$T/o" "$G/window.dram" "$s" "$w" > "$T/n1" & p1=$!
slice "$T/o.packed" "$G/window.dram.packed" "$s" "$w" > "$T/n2" & p2=$!
head -n -1 "$P" | "$R/export_masked_sectors" /dev/stdin "$T/o" > "$OA/$CTX/conversion_partial.json"
wait $p1; wait $p2
python - "$O" "$OA" "$CTX" "$s" "$w" "$G/window.dram" "$P" "$(cat "$T/n1")" <<'EOF'
import json,sys,hashlib,pathlib
O,OA,ctx,s,w,dst,P,n=sys.argv[1:];s,w,n=int(s),int(w),int(n);OA=pathlib.Path(OA)
conv=json.load(open(OA/ctx/'conversion_partial.json'));hw=json.load(open(pathlib.Path(O)/'hardware.status.json'))
assert conv['sectors']==n and s+w<=n
est=(hw['read_bytes']+hw['write_bytes'])/32
meta=dict(source_controller_context=ctx,source_total_32B_sectors=None,source_partial_32B_sectors=n,estimated_total_32B_sectors=est,source_window=[s,s+w],
 window_position='30% of estimated full stream (Nsight read+write bytes / 32); full replay not finished',partial_fraction_of_estimate=n/est,
 physical_page_ranks='first-touch over the replay prefix (equal to full-stream ranks for sectors in the window)',source_csv=P+' (time-limited replay 134150, truncated last row dropped)',
 input_sha256=hashlib.sha256(open(dst,'rb').read()).hexdigest(),provisional=True)
json.dump(meta,open(OA/ctx/'policy_source.json','w'),indent=2)
json.dump(dict(passed=False,provisional_partial=True,contexts=[dict(context=ctx,conversion=conv,kernels_simulated_approx=520,kernels_total=817)]),open(OA/'partial.status.json','w'),indent=2)
print(json.dumps(meta))
EOF
job=$(sbatch --parsable -J "policy-$AL" -o "$OA/$CTX/policy_job.log" "$R/policy_case.sh" "$G/window.dram" "$O/capture.tensors.tsv" "$OA/$CTX/policy_grid" "$OA/$CTX/policy_source.json")
echo "$job" > "$OA/$CTX/policy_job.txt"; echo "$AL $CTX policy_job $job"
