"""Exact two-list similarity retrieval on public QM9 structures; see SCALE.md."""
from pathlib import Path
import csv
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
import platform
import random
import statistics
import struct
import subprocess
import sys
import time
import urllib.request

for env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env] = '1'

import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
DATA = HERE / 'data'
RAW = DATA / 'qm9-deepchem.csv'
CACHE = DATA / 'scale-fps.bin'
URL = 'https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/qm9.csv'
SHA = '3e668f8c34e4bc392a90d417a50a5eed3b64b842a817a633024bdc054c68ccb4'
N_BATCH = 32
K = 5
RUNS = 3
SEED = 2026
SIZES = [1000, 10000, 50000, 100000]
MAIN_BLOCK = 4096
OTHER_BLOCKS = [256, 1024, 16384]
RECORD = struct.Struct('<II')


def fetch_part(start):
    total = 29856825
    stop = min(start + 800000, total) - 1
    req = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{stop}'})
    for retry in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as f:
                if f.status != 206 or f.headers.get('Content-Range') != f'bytes {start}-{stop}/{total}':
                    raise ValueError('Range request not supported')
                data = f.read()
                if len(data) == stop - start + 1:
                    return data
        except (OSError, ValueError):
            if retry == 2:
                raise
            time.sleep(1 + retry)
    raise ValueError('Incomplete range')


def download():
    DATA.mkdir(exist_ok=True)
    if not RAW.exists():
        print('Downloading QM9 from DeepChem', flush=True)
        tmp = RAW.with_suffix('.part')
        try:
            with ThreadPoolExecutor(max_workers=6) as pool, tmp.open('wb') as f:
                for part in pool.map(fetch_part, range(0, 29856825, 800000)):
                    f.write(part)
        except (OSError, ValueError):
            with urllib.request.urlopen(URL, timeout=180) as src, tmp.open('wb') as f:
                while part := src.read(1048576):
                    f.write(part)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA:
            raise ValueError('Unexpected QM9 download; check the source.')
        tmp.replace(RAW)
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA:
        raise ValueError('QM9 file differs from the reference version.')


def prepare():
    download()
    OUT.mkdir(exist_ok=True)
    counts = dict(rows=0, invalid=0, acyclic=0, duplicates=0)
    unique = set()
    with RAW.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            counts['rows'] += 1
            m = Chem.MolFromSmiles(row['smiles'])
            if m is None:
                counts['invalid'] += 1
                continue
            if m.GetRingInfo().NumRings() == 0:
                counts['acyclic'] += 1
                continue
            s = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
            if s in unique:
                counts['duplicates'] += 1
            unique.add(s)
    counts['unique_cyclic'] = len(unique)
    if len(unique) != 119800:
        raise ValueError('Unexpected QM9 cohort. Verify the RDKit version.')
    order = sorted(unique)
    random.Random(SEED).shuffle(order)
    selected = order[:N_BATCH + max(SIZES)]
    print('Unique cyclic structures:', len(unique), 'Selected:', len(selected), flush=True)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    groups = {}
    with CACHE.open('wb') as out:
        for s in selected:
            m = Chem.MolFromSmiles(s)
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
            if not scaf:
                raise ValueError('Unexpected empty scaffold')
            gid = groups.setdefault(scaf, len(groups))
            b = gen.GetFingerprint(m).ToBinary()
            out.write(RECORD.pack(gid, len(b)))
            out.write(b)
    counts.update(query_count=N_BATCH, max_library=max(SIZES), seed=SEED,
                  selected_scaffolds=len(groups), sha256=SHA,
                  smiles_order_sha256=hashlib.sha256('\n'.join(selected).encode()).hexdigest(),
                  cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest(),
                  python=platform.python_version(), rdkit=rdkit.__version__,
                  system=platform.system(), machine=platform.machine(),
                  k=K, main_block=MAIN_BLOCK, rounds=RUNS)
    print(counts, flush=True)
    (OUT/'scale_setup.json').write_text(json.dumps(counts, indent=2)+'\n', encoding='utf-8')


def load(n):
    groups, fps = [], []
    with CACHE.open('rb') as f:
        for _ in range(n + N_BATCH):
            gid, size = RECORD.unpack(f.read(RECORD.size))
            groups.append(gid)
            fps.append(DataStructs.ExplicitBitVect(f.read(size)))
    return fps[:N_BATCH], fps[N_BATCH:], groups[N_BATCH:]

def local_rank(scores, offset, groups):
    # Stable when scores tie, as initial IDs ascend.
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    ordinary = [(scores[i],offset+i) for i in order[:K]]
    seen, diverse = set(), []
    for i in order:
        j = offset + i
        if groups[j] not in seen:
            diverse.append((scores[i],j))
            seen.add(groups[j])
            if len(diverse) == K:
                break
    return ordinary, diverse


def full(query, fps, groups, _):
    sim = DataStructs.BulkTanimotoSimilarity(query, fps)
    ordinary, diverse = local_rank(sim, 0, groups)
    return ordinary, diverse, len(fps)


def streaming(query, fps, groups, tile):
    # Score small tiles and maintain two bounded lists. Every new ID is larger
    # than every previously seen ID, so an equal score cannot displace a tie.
    ordinary, diverse = [], []
    for left in range(0, len(fps), tile):
        scores = DataStructs.BulkTanimotoSimilarity(query, fps[left:left+tile])
        for j,s in enumerate(scores, left):
            if len(ordinary) < K or s > ordinary[-1][0]:
                ordinary.append((s,j))
                ordinary.sort(key=lambda p: (-p[0],p[1]))
                del ordinary[K:]
            if len(diverse) == K and s <= diverse[-1][0]:
                continue
            for pos,(prev,idx) in enumerate(diverse):
                if groups[idx] == groups[j]:
                    if s <= prev:
                        break
                    diverse[pos] = (s,j)
                    diverse.sort(key=lambda p: (-p[0],p[1]))
                    break
            else:
                diverse.append((s,j))
                diverse.sort(key=lambda p: (-p[0],p[1]))
                del diverse[K:]
    return ordinary, diverse, 0


def blocked(query, fps, groups, tile):
    ordinary, diverse, sent = [], [], 0
    for left in range(0, len(fps), tile):
        sim = DataStructs.BulkTanimotoSimilarity(query, fps[left:left+tile])
        a,b = local_rank(sim, left, groups)
        sent += len(a)+len(b)
        ordinary = sorted(ordinary+a, key=lambda x: (-x[0],x[1]))[:K]
        seen, merged = set(), []
        for s,j in sorted(diverse+b, key=lambda x: (-x[0],x[1])):
            if groups[j] in seen:
                continue
            seen.add(groups[j])
            merged.append((s,j))
            if len(merged) == K:
                break
        diverse = merged
    return ordinary, diverse, sent


def peak_mib():
    if sys.platform == 'win32':
        import ctypes as ct
        from ctypes import wintypes as wt
        class Counters(ct.Structure):
            _fields_ = [('cb',wt.DWORD),('faults',wt.DWORD)] + [
                (x,ct.c_size_t) for x in ('peak_ws','ws','peak_paged','paged',
                                         'peak_nonpaged','nonpaged','pf','peak_pf')]
        get = ct.windll.psapi.GetProcessMemoryInfo
        get.argtypes = [wt.HANDLE,ct.POINTER(Counters),wt.DWORD]
        c = Counters()
        c.cb = ct.sizeof(c)
        if not get(wt.HANDLE(-1),ct.byref(c),c.cb):
            raise ct.WinError()
        return c.peak_ws / 1048576
    import resource
    high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return high / (1048576 if sys.platform == 'darwin' else 1024)


def worker(n, method, tile):
    queries, fps, g = load(n)
    search = {'sort':full, 'stream':streaming, 'block':blocked}[method]
    search(queries[0], fps[:256], g[:256], tile)
    gc.collect()
    peak0 = peak_mib()
    samples = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        results = [search(q, fps, g, tile) for q in queries]
        samples.append(time.perf_counter() - t0)
        if len(samples) > 1 and prev != results:
            raise ValueError('Non-deterministic nearest neighbors')
        prev = results
    peak = peak_mib()
    if any(len(a)!=K or len(b)!=K for a,b,_ in results):
        raise ValueError('Missing neighbor')
    row = dict(library=n, queries=N_BATCH, method=method, block=tile,
               pairs=n*N_BATCH, median_sec=statistics.median(samples),
               min_sec=min(samples), max_sec=max(samples),
               peak_mib=peak, before_peak_mib=peak0, peak_increase_mib=peak-peak0,
               local_candidates=sum(z for _,_,z in results) if method=='block' else '',
               **{f'sec_{i+1}':t for i,t in enumerate(samples)})
    return dict(row=row, hits=[[a,b] for a,b,_ in results])


def bench():
    cfg = json.loads((OUT/'scale_setup.json').read_text(encoding='utf-8'))
    if cfg['cache_sha256'] != hashlib.sha256(CACHE.read_bytes()).hexdigest():
        raise ValueError('Fingerprint cache changed. Re-run preparation.')
    rows, refs = [], {}
    for n in SIZES:
        plans = [('sort',0),('stream',256),('block',MAIN_BLOCK)]
        if n == max(SIZES):
            plans.extend(('block',t) for t in OTHER_BLOCKS)
        for method,tile in plans:
            child = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                    'worker',str(n),method,str(tile)],
                                   stdout=subprocess.PIPE,check=True,text=True)
            result = json.loads(child.stdout)
            hits = result['hits']
            if method == 'sort':
                refs[n] = hits
            row = result['row']
            row['both_correct'] = sum(a==b for a,b in zip(hits,refs[n]))
            if row['both_correct'] != N_BATCH:
                raise ValueError('Mismatch in neighbor IDs, ranks or scores')
            row['hits_sha256'] = hashlib.sha256(json.dumps(hits).encode()).hexdigest()
            rows.append(row)
            print(n,method,tile,f"{row['median_sec']:.4f}s",
                  f"{row['peak_mib']:.2f}MiB +{row['peak_increase_mib']:.2f}",
                  row['local_candidates'],row['both_correct'],flush=True)
            with (OUT/'scale_results.csv').open('w',encoding='utf-8',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[1] == 'worker':
        print(json.dumps(worker(int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))))
    elif sys.argv[1:] == ['--reuse']:
        bench()
    elif len(sys.argv) == 1:
        prepare()
        bench()
    else:
        sys.exit('Usage: python scale_bench.py [--reuse]')
