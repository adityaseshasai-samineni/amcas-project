#!/usr/bin/env python3
"""Accel-Sim replay of one case split into N contiguous kernel ranges run in parallel (deadline
fallback for q7_B4P32768, whose single replay needs ~4.7 days). Same binary, V100 configs and
kernel list as simulate_case.py; outputs go to a separate alias case (runs/ALIAS) and a separate
scratch dir (S/simulation_chunked), so the full replay of CASE is untouched.
Deviation (recorded in the status): each range starts with cold caches/DRAM state, and dirty L2
lines left at the end of each of the first N-1 ranges are never written back.
  chunk CASE ALIAS N K : simulate kernel range K of N (0-based)
  merge CASE ALIAS N   : concatenate the N controller CSVs in kernel order (sequence renumbered,
                         core_cycle offset by the previous ranges' last cycle), convert with
                         export_masked_sectors, write runs/ALIAS/simulation.status.json
"""
import pathlib,json,re,subprocess,os,shutil,time,sys,gzip
mode,name,alias,N=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4])
A=pathlib.Path.home()/'amcas-pro';W=A/'tracing';R=A/'results/gpu/campaign_20261120';O=R/'runs'/name;OA=R/'runs'/alias
cap=json.load(open(O/'capture.status.json'));assert cap['passed'];assert json.load(open(R/'mask_fixture/validation.json'))['passed']
S=pathlib.Path(cap['scratch']);lists=sorted(p for p in (S/'traces').glob('kernelslist*.g') if not p.name.startswith('kernelslist_sim_'));assert S/'traces'/'kernelslist.g' in lists
ctx_entries={}
for lp in lists:
 es=lp.read_text().splitlines()
 for c in set(re.search(r'ctx_0x[0-9a-fA-F]+',x).group(0) for x in es if x.startswith('kernel-')):assert c not in ctx_entries,c;ctx_entries[c]=es
assert len(ctx_entries)==1,'chunked replay implemented for single-context cases only'
ctx=next(iter(ctx_entries));subset=[x for x in ctx_entries[ctx] if not x.startswith('kernel-') or ctx in x]
# group = the non-kernel lines (memcpy etc.) preceding a kernel, plus that kernel; trailing lines go with the last group
groups=[];cur=[]
for x in subset:
 cur.append(x)
 if x.startswith('kernel-'):groups.append(cur);cur=[]
groups[-1]+=cur;n=len(groups);bounds=[round(i*n/N) for i in range(N+1)]
D=S/'simulation_chunked'/ctx;ro=OA/ctx;ro.mkdir(parents=True,exist_ok=True)
E=W/'mamba/envs/gem5';env=os.environ.copy();env.update(PATH=str(E/'bin')+':'+env['PATH'],LD_LIBRARY_PATH=str(E/'lib')+':'+str(W/'accel-build-deps/lib'))
if mode=='chunk':
 K=int(sys.argv[5]);d=D/f'k{K}';d.mkdir(parents=True,exist_ok=True)
 for pat in ['*.config','*.icnt','*.xml']:
  for p in (A/'results/gpu/cache_audit_20261117/preflight').glob(pat):shutil.copy2(p,d/p.name)
 lines=[x for g in groups[bounds[K]:bounds[K+1]] for x in g];nk=sum(x.startswith('kernel-') for x in lines)
 path=S/'traces'/f'kernelslist_sim_chunk{K}of{N}_{ctx}.g';path.write_text('\n'.join(lines)+'\n')  # kernelslist_sim_* is ignored by every list glob and copy count
 csv=d/'dram.csv';env.update(AMCAS_DRAM_EXPORT=str(csv),AMCAS_DRAM_EXPORT_MASKS='1');start=time.time()
 with open(ro/f'chunk{K}.log','w') as log,open(ro/f'chunk{K}.stderr','w') as err:
  rc=subprocess.call([str(W/'accel-sim-audit-20261117/gpu-simulator/build-cmake/accel-sim.out'),'-config','gpgpusim.config','-config','trace.config','-trace',str(path)],cwd=d,env=env,stdout=log,stderr=err)
 assert rc==0,(name,ctx,K,rc)
 log=(ro/f'chunk{K}.log').read_text(errors='replace');assert 'simulation thread exiting' in log
 launched=len(re.findall(r'(?m)^launching kernel name:',log));assert launched==nk,(launched,nk)
 uid=re.findall(r'(?m)^kernel_launch_uid = (.*?)\s*$',log);assert uid and int(uid[-1].split()[-1])==nk
 counts=[int(x) for x in re.findall(r'(?m)^n_req = (\d+)\s*$',log)];assert len(counts)>=32
 (ro/f'chunk{K}_final_stats.log').write_text(log[-1000000:]);(ro/f'chunk{K}.log').write_text('')  # keep the tail only
 json.dump(dict(chunk=K,of=N,kernel_range=[bounds[K],bounds[K+1]],kernels=nk,kernels_completed=launched,controller_packets=sum(counts[-32:]),seconds=time.time()-start,csv=str(csv)),open(ro/f'chunk{K}.status.json','w'),indent=2)
elif mode=='merge':
 st=[json.load(open(ro/f'chunk{K}.status.json')) for K in range(N)];assert [s['kernel_range'] for s in st]==[[bounds[K],bounds[K+1]] for K in range(N)]
 assert sum(s['kernels'] for s in st)==n
 out=D/'dram.csv.gz';seq=0;cyc=0;hdr='sequence,core_cycle,partition,address_hex,write,bytes,access_type,sector_mask\n'
 with subprocess.Popen(['gzip','-1'],stdin=subprocess.PIPE,stdout=open(out,'wb')) as gz:
  gz.stdin.write(hdr.encode())
  for K,s in enumerate(st):
   c0=cyc;rows=0
   with open(s['csv'],'rb') as f:
    assert f.readline().decode()==hdr
    for line in f:
     a=line.split(b',',2);c=c0+int(a[1]);gz.stdin.write(b'%d,%d,%s'%(seq,c,a[2]));seq+=1;rows+=1;cyc=c
   assert rows==s['controller_packets'],(K,rows,s['controller_packets'])
   cyc+=1
 assert gz.returncode==0
 d=D;conv=subprocess.check_output([str(R/'export_masked_sectors'),str(out),str(d/'masked.dram')],env=env,text=True);(ro/'conversion.json').write_text(conv);conv=json.loads(conv)
 assert conv['controller_packets']==sum(s['controller_packets'] for s in st)==seq
 assert (d/'masked.dram.packed').is_file()
 note=f'kernel list split into {N} contiguous ranges simulated independently (cold caches/DRAM at each range start; dirty L2 at the end of ranges 0..{N-2} not written back); CSV sequence renumbered and core_cycle offset per range'
 result=dict(context=ctx,expected_kernels=n,kernels_completed=sum(s['kernels_completed'] for s in st),seconds=max(s['seconds'] for s in st),controller_packets=seq,conversion=conv,stream=str(d/'masked.dram'),export=str(out),chunks=st,deviation=note,
   scope='independent V100 context model; no interGPU transfer/timing model; cold selectedwindow; source address placement synthetic in downstream replay; '+note)
 json.dump(result,open(ro/'simulation.status.json','w'),indent=2)
 json.dump(dict(passed=True,contexts=[result],kernels_total=n,chunked_from=name,deviation=note),open(OA/'simulation.status.json','w'),indent=2)
 print(json.dumps(dict(alias=alias,kernels=n,packets=seq,read_bytes=conv['read_bytes'],write_bytes=conv['write_bytes'])))
