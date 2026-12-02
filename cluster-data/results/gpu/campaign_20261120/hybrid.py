#!/usr/bin/env python3
"""Class-aware hybrid channel interleave for the GPU mapping proposal.

Finding so far: a coarse 2 KiB channel interleave cuts DRAM cycles 25-46% on dense long-context and
batched attention (KV streaming), but costs 8-60% on MoE and small models; a 256 B channel-XOR hash
helps a little everywhere. Proposal tested here: give KV-cache pages the 2 KiB interleave and keep
everything else at 256 B (optionally with the fixed channel-XOR mask).

  KV page   = 2 MiB physical frame whose sectors are mostly KV cache (majority vote over the window,
              as policy_grid.py's region map; tensor attribution from runs/CASE/capture.tensors.tsv).
  mechanism = a page-preserving bit permutation under the 256 B layout: for a KV page, address bits
              [8,11) and [11,16) swap places, so Ramulator's 256 B CacheLineInterleave sees exactly
              the 2 KiB layout (L8.to_intra(dest) == L11.to_intra(phys), asserted). In hardware this
              is a per-page interleave attribute (e.g. a PTE kind bit set by the KV allocator).
  maps      identity        256 B everywhere (the default; baseline)
            identity_2k     2 KiB everywhere, through the same permutation on every page (must equal
                            xworkload.py's identity at 2 KiB: consistency check of the mechanism)
            chan_pooled     256 B + fixed channel-XOR mask (pooled trainer, as xworkload.py)
            hyb_kv2k        KV pages 2 KiB, other pages identity 256 B
            hyb_kv2k_chan   KV pages 2 KiB, other pages chan_pooled 256 B
  policies  Open, Timeout256;  placements packed, thp;  every replay at 256 B CacheLineInterleave.
Masks are fitted once on the pooled trainer windows (q7_32k + q30_32k/e520 + q05_32k), never on the
evaluated window. Usage: hybrid.py OUT_JSON WORKDIR [PROCS]   (resumable; HY_SMOKE=N truncates)
"""
import json, os, pathlib, sys, multiprocessing as mp
import numpy as np
A = pathlib.Path.home() / 'amcas-pro'; sys.path[:0] = [str(A / 'tools'), str(A / 'gpu'), str(pathlib.Path(__file__).parent)]
import remap as R, region_remap as RR, memsys_study as MS, gpu_replay as G, drmiss_export as X
from holdout import replay, fit, apply, save

I = A / 'tracing/campaign20-grid-input'; RUNS = A / 'results/gpu/campaign_20261120/runs'
U = np.uint64
POLS = ['Open', 'Timeout256']
TRAIN = ['q7_32k/ctx_0x5607d28030e0', 'q30_32k/ctx_0x55f33f54e520', 'q05_32k/ctx_0x556960d1c0c0']
SMOKE = int(os.environ.get('HY_SMOKE', 0))
FRAMES = np.random.default_rng(1).permutation(8192).astype(U)
KV = X.CLASSES.index('KV cache')


def load(key, placement):
    if '@' in key:  # held-out window CASE/ctx@PCT from the full node-local stream (HY_STREAM_CASES mode)
        k, pct = key.split('@'); c, ctx = k.split('/')
        src = f"/scratch/{os.environ['USER']}/amcas-campaign20/{c}/capture/simulation/{ctx}/masked.dram"
        m = np.memmap(src, dtype=U, mode='r'); mp_ = np.memmap(src + '.packed', dtype=U, mode='r'); n = len(m); assert n == len(mp_) and n >= 10 * 4000000
        s0 = int(n * int(pct) / 100); arr = np.asarray(m[s0:s0 + 4000000]); pa = np.asarray(mp_[s0:s0 + 4000000])
    else:
        p = I / key / 'window.dram'
        arr = np.fromfile(p, dtype=U); pa = np.fromfile(str(p) + '.packed', dtype=U); assert len(arr) == len(pa)
    if SMOKE: arr, pa = arr[:SMOKE], pa[:SMOKE]
    st = (arr & U(1)).astype(bool); va = ((arr >> U(1)) << U(5)).view(np.int64)
    if placement == 'thp':
        rank = pa >> U(21); assert rank.max() < 8192
        pa = (FRAMES[rank] << U(21)) | (pa & U((1 << 21) - 1))
    return pa, st, va


def layout(s):
    R.LAYOUTS['campaign'] = dict(G.LAY['hbm2x32'], s=s); return R.Layout('campaign')


def main():
    out, work = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); work.mkdir(parents=True, exist_ok=True)
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    windows = sorted(str(d.relative_to(I)) for d in I.glob('*/ctx_*')
                     if (d / 'window.dram.packed').is_file() and not d.parent.name.endswith(('_c4', '_p520')))
    if SMOKE: windows = [w for w in windows if w.startswith(('q7_32k/', 'q30_pf32/'))][:2]
    placements = ('packed', 'thp')
    streams = os.environ.get('HY_STREAM_CASES', '').split()
    if streams:  # held-out positions: 10% and 70% of each context's full stream (the grid window is at 30%), packed only
        windows = []
        for c in streams:
            for d in sorted(pathlib.Path(f"/scratch/{os.environ['USER']}/amcas-campaign20/{c}/capture/simulation").glob('ctx_*')):
                n = (d / 'masked.dram').stat().st_size // 8
                if n < 10 * 4000000:  # 10%/30%/70% windows would overlap or crowd each other (as holdout.py requires)
                    print(f'skip {c}/{d.name}: stream {n} sectors < 40M', flush=True); continue
                windows += [f'{c}/{d.name}@{pct}' for pct in (10, 70)]
        placements = ('packed',)
    res = json.load(open(out)) if out.is_file() else []
    done = {(r['eval'], r['placement']) for r in res}
    RR.cost2.__defaults__ = (2.0, 40.0); MS.cost3.__defaults__ = (2.0, 40.0); R.cost.__defaults__ = (2.0, 40.0)
    for placement in placements:
        L11 = layout(11); L8 = layout(8)  # leave LAYOUTS['campaign'] at s=8 while fitting, as xworkload.py does
        ti, tc = L8.to_intra(np.concatenate([load(k, placement)[0] for k in TRAIN]))  # trainer = grid windows, unchanged
        pooled = fit(L8, ti, tc.astype(np.int64))
        for w in windows:
            if (w, placement) in done: continue
            case = w.split('/')[0]
            pa, st, va = load(w, placement)
            cls, tix = X.classify(va, X.load_tensors(str(RUNS / case / 'capture.tensors.tsv')))
            page = pa >> U(21); up, inv = np.unique(page, return_inverse=True)
            kvn = np.bincount(inv, weights=(cls == KV)); tot = np.bincount(inv)
            kvpage = (kvn / tot > 0.5)[inv]
            i8, c8 = L8.to_intra(pa); c8 = c8.astype(np.int64)
            i11, c11 = L11.to_intra(pa); c11 = c11.astype(np.int64)
            chan = apply(L8, i8, c8, pooled)['chan']
            maps = {'identity': (i8, c8), 'identity_2k': (i11, c11), 'chan_pooled': chan,
                    'hyb_kv2k': (np.where(kvpage, i11, i8), np.where(kvpage, c11, c8)),
                    'hyb_kv2k_chan': (np.where(kvpage, i11, chan[0]), np.where(kvpage, c11, chan[1]))}
            meta0 = dict(eval=w, case=case, placement=placement, channel_interleave_bytes=256, ramulator_interleave_bits=3,
                         reads=int((~st).sum()), writes=int(st.sum()), tensor_coverage=float((tix >= 0).mean()),
                         kv_sector_share=float((cls == KV).mean()), kv_page_sector_share=float(kvpage.mean()),
                         kv_pages=int((kvn / tot > 0.5).sum()), pages=int(len(up)))
            tasks = []
            for name, (i, c) in maps.items():
                dest = L8.from_intra(i, c.astype(U))
                assert np.unique(dest).size == np.unique(pa).size, (w, name, 'not injective')
                assert ((dest >> U(21)) == page).all(), (w, name, 'page not preserved')
                if name == 'identity_2k':
                    ri, rc = L8.to_intra(dest); assert (ri == i11).all() and (rc.astype(np.int64) == c11).all()
                p = work / f'{placement}_{name}.trc'; G.write_trace(p, st, dest)
                tasks += [(str(p), pol, dict(meta0, mapping=name)) for pol in POLS]
            with mp.get_context('spawn').Pool(procs) as pool:
                for r in pool.imap_unordered(replay, tasks):
                    res.append(r); save(res, out)
            print(w, placement, 'kv_share %.3f' % meta0['kv_sector_share'], len(tasks), 'replays', flush=True)
            for p in work.glob('*.trc'): p.unlink()


if __name__ == '__main__':
    main()
