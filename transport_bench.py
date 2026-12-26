"""Balanced end-to-end QM9 pipe benchmark. See TRANSPORT.md for design and scope."""
from collections import Counter
from contextlib import contextmanager
import csv
from compact_codec import pack8, unpack8
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import struct
import subprocess
import sys
from time import perf_counter as now

from scale_bench import (CACHE, RAW, OUT, DATA, SEED, SHA, K, MAIN_BLOCK, N_BATCH,
                         Chem, DataStructs, rdFingerprintGenerator, load)
from parallel_scan import N, ENTRY, decode, best, block_update, boundaries, save

Q = 128
P = 4
QUERY_FILE = DATA/'transport-queries.bin'
MODES = ('split16', 'two16', 'union16', 'two8', 'union8')
# Each worker knows which protocol is active by the request byte.
# Mode -> normal lane, representative lane, union, compact.
FLAGS = {b'A': (True,False,False,False), b'B': (False,True,False,False),
         b'C': (True,True,False,False), b'D': (True,True,True,False),
         b'E': (True,True,False,True), b'F': (True,True,True,True)}
REQUESTS = dict(zip(MODES, (b'AB', b'C', b'D', b'E', b'F')))
HEADER = struct.Struct('<HBBI')  # queries, A and B sizes, payload bytes
STATS = struct.Struct('<ddd')  # requested separately after the timed request


def digest(items):
    return hashlib.sha256('\n'.join(items).encode()).hexdigest()


def prepare():
    setup = json.loads((OUT/'scale_setup.json').read_text(encoding='utf8'))
    if (hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA or
        hashlib.sha256(CACHE.read_bytes()).hexdigest() != setup['cache_sha256']):
        raise ValueError('QM9 source or generated cache changed. Re-run scale_bench.py.')
    unique = set()
    with RAW.open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            m = Chem.MolFromSmiles(row['smiles'])
            if m is not None and m.GetRingInfo().NumRings():
                unique.add(Chem.MolToSmiles(m,canonical=True,isomericSmiles=True))
    order = sorted(unique)
    random.Random(SEED).shuffle(order)
    if len(order)!=119800 or digest(order[:N_BATCH+N])!=setup['smiles_order_sha256']:
        raise ValueError('Inconsistent QM9 selection')
    qs = order[:N_BATCH] + order[N_BATCH+N:N+Q]
    lib = order[N_BATCH:N_BATCH+N]
    if len(set(qs))!=Q or len(set(lib))!=N or set(qs).intersection(lib):
        raise AssertionError('Queries and library must be distinct canonical structures')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    queries = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in qs]
    original, library, groups = load(N)
    if original != queries[:N_BATCH]:
        raise AssertionError('Original queries changed')
    # Fixed length dense file only for these Q public queries.
    QUERY_FILE.write_bytes(b''.join(DataStructs.BitVectToBinaryText(q) for q in queries))
    expected=[]
    for q in queries:
        scores=DataStructs.BulkTanimotoSimilarity(q,library)
        rank=sorted(range(N),key=scores.__getitem__,reverse=True)
        reps={}
        for j in rank:
            reps.setdefault(groups[j],j)
            if len(reps)==K:
                break
        expected.append([[(-scores[j],j,groups[j]) for j in ids]
                         for ids in (rank[:K], reps.values())])
    old=[[[(-s,i) for s,i,_ in lane] for lane in pair] for pair in expected[:N_BATCH]]
    with (OUT/'scale_results.csv').open(encoding='utf8') as f:
        old_digests={r['hits_sha256'] for r in csv.DictReader(f) if int(r['library'])==N}
    if old_digests!={hashlib.sha256(json.dumps(old).encode()).hexdigest()}:
        raise AssertionError('Mismatch against previous full ranking')
    config=dict(queries=Q,library=N,k=K,workers=P,block=MAIN_BLOCK,seed=SEED,
                original_queries=N_BATCH,extra_queries=Q-N_BATCH,distinct_cyclic=len(order),
                query_sha256=digest(qs),library_sha256=digest(lib),
                query_library_overlap=len(set(qs).intersection(lib)),
                hits_sha256=hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
                same_lists=sum(a==b for a,b in expected),
                common_entries=sum(len(set(a)&set(b)) for a,b in expected))
    (OUT/'transport_setup.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf8')
    print('Verified full-sort reference',config,flush=True)
    return expected


def scan(command, offset, first, limit):
    use_a,use_b,_,_=FLAGS[command]
    lanes=tuple(i for i,v in enumerate((use_a,use_b)) if v)
    data=QUERY_FILE.read_bytes()
    if len(data)!=256*Q:
        raise ValueError('Invalid query file')
    queries=[DataStructs.CreateFromBinaryText(data[i:i+256]) for i in range(0,len(data),256)]
    answers=[[[],[]] for _ in queries]
    with CACHE.open('rb') as f:
        f.seek(offset)
        for low in range(first,limit,MAIN_BLOCK):
            rows=[decode(f) for j in range(low,min(low+MAIN_BLOCK,limit))]
            codes,fps=zip(*rows)
            for i,query in enumerate(queries):
                scores=DataStructs.BulkTanimotoSimilarity(query,fps)
                block_update(answers[i],scores,low,codes,lanes)
    return answers


def encode(answers,command):
    _,_,union,compact=FLAGS[command]
    na,nb=map(len,answers[0])
    counts=bytearray()
    entries=[]
    for a,b in answers:
        if len(a)!=na or len(b)!=nb:
            raise ValueError('Inconsistent local lane lengths')
        if union:
            group={hit[1]:hit for hit in a+b}
            counts.append(len(group))
            entries.extend(group.values())
        else:
            entries.extend(a+b)
    data=bytes(counts)+b''.join(pack8(x) if compact else ENTRY.pack(*x) for x in entries)
    return HEADER.pack(Q,na,nb,len(data))+data


def receive(pipe):
    prefix=pipe.read(HEADER.size)
    if len(prefix)!=HEADER.size:
        raise EOFError('Worker header missing')
    q,na,nb,n=HEADER.unpack(prefix)
    if q!=Q or max(na,nb)>K or n>Q*(1+2*K*ENTRY.size):
        raise ValueError('Invalid response header')
    payload=pipe.read(n)
    if len(payload)!=n:
        raise EOFError('Incomplete candidate records')
    return prefix+payload


def unpack(frame,command):
    use_a,use_b,union,compact=FLAGS[command]
    _,na,nb,n=HEADER.unpack_from(frame)
    if (not use_a and na) or (not use_b and nb):
        raise ValueError('Unexpected lane')
    payload=frame[HEADER.size:]
    counts=payload[:Q] if union else [na+nb]*Q
    payload=payload[Q:] if union else payload
    size=8 if compact else ENTRY.size
    if len(counts)!=Q or len(payload)!=sum(counts)*size:
        raise ValueError('Invalid candidate lengths')
    hits=unpack8(payload) if compact else list(ENTRY.iter_unpack(payload))
    answers=[]
    pos=0
    for length in counts:
        entries=hits[pos:pos+length]
        pos+=length
        if union:
            a,b=best(entries,False),best(entries,True)
            if len(a)!=na or len(b)!=nb or len({x[1] for x in entries})!=length:
                raise ValueError('Invalid union candidates')
        else:
            a,b=entries[:na],entries[na:]
        answers.append((a,b))
    return answers


def merge(parts):
    final=[]
    for group in zip(*parts,strict=True):
        final.append([best([x for pair in group for x in pair[k]],bool(k)) for k in (0,1)])
    return final


def worker(offset,first,limit):
    reader,writer=sys.stdin.buffer,sys.stdout.buffer
    samples=[]
    while cmd:=reader.read(1):
        if cmd==b'?':
            writer.write(b''.join(samples))
            writer.flush()
            samples=[]
            continue
        start=now()
        result=scan(cmd,offset,first,limit)
        scanned=now()
        frame=encode(result,cmd)
        encoded=now()
        writer.write(frame)
        writer.flush()
        done=now()
        samples.append(STATS.pack(scanned-start,encoded-scanned,done-encoded))


@contextmanager
def pool():
    offsets=boundaries()
    workers=[]
    try:
        for i in range(P):
            low,high=i*N//P,(i+1)*N//P
            args=[sys.executable,str(Path(__file__).resolve()),'worker',
                  str(offsets[low]),str(low),str(high)]
            workers.append(subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE))
        yield workers
    finally:
        for p in workers:
            p.stdin.close()
        for p in workers:
            p.wait(timeout=60)
            p.stdout.close()


def measure(workers,mode,expected):
    requests=REQUESTS[mode]
    parent_read=decode_time=merge_time=0.
    results=[]
    frame_bytes=0
    t0=now()
    for cmd in requests:
        msg=bytes([cmd])
        for p in workers:
            p.stdin.write(msg)
            p.stdin.flush()
        t1=now()
        frames=[receive(p.stdout) for p in workers]
        t2=now()
        decoded=[unpack(buf,msg) for buf in frames]
        t3=now()
        results.append(merge(decoded))
        t4=now()
        parent_read+=t2-t1
        decode_time+=t3-t2
        merge_time+=t4-t3
        frame_bytes+=sum(map(len,frames))
    answers=results[0] if len(results)==1 else [[a[0],b[1]] for a,b in zip(*results,strict=True)]
    wall=now()-t0
    # Instrumentation is requested only AFTER the measured result is available.
    for p in workers:
        p.stdin.write(b'?')
        p.stdin.flush()
    stats=[]
    for p in workers:
        raw=p.stdout.read(STATS.size*len(requests))
        if len(raw)!=STATS.size*len(requests):
            raise EOFError('Worker measurements missing')
        stats.extend(STATS.iter_unpack(raw))
    if answers!=expected:
        raise AssertionError('Mismatch in scores, IDs, scaffold codes or order')
    return dict(mode=mode,scans=len(requests),comparisons=len(requests)*N*Q,seconds=wall,
                frame_bytes=frame_bytes,worker_scan_ms_mean=1000*sum(x[0] for x in stats)/P,
                worker_encode_ms_mean=1000*sum(x[1] for x in stats)/P,
                worker_write_ms_mean=1000*sum(x[2] for x in stats)/P,
                parent_receive_ms=1000*parent_read,parent_decode_ms=1000*decode_time,
                parent_merge_ms=1000*merge_time,verified=Q)


def schedule():
    base=[0,1,4,2,3]
    grid=[[MODES[(v+i)%5] for v in base] for i in range(5)]
    seq=grid+[list(reversed(z)) for z in grid]
    adjacent=Counter((a,b) for row in seq for a,b in zip(row,row[1:]))
    if len(adjacent)!=20 or set(adjacent.values())!={2}:
        raise AssertionError('Unbalanced adjacent pairs')
    for col in zip(*seq):
        if set(Counter(col).values())!={2}:
            raise AssertionError('Unbalanced positions')
    return seq


def benchmark(expected):
    rows=[]
    with pool() as workers:
        for m in MODES:
            measure(workers,m,expected)
        print('Warmup passed',flush=True)
        for trial,order in enumerate(schedule(),1):
            for position,m in enumerate(order,1):
                rows.append(dict(trial=trial,position=position,**measure(workers,m,expected)))
            print('Verified trial',trial,'of 10',flush=True)
    summaries=[]
    for m in MODES:
        subset=[r for r in rows if r['mode']==m]
        if len({r['frame_bytes'] for r in subset})!=1:
            raise AssertionError('Response size changed between trials')
        summary={s:median(r[s] for r in subset) for s in subset[0] if s.endswith('_ms') or s.endswith('_mean')}
        values=[r['seconds'] for r in subset]
        summaries.append(dict(mode=m,trials=len(values),frame_bytes=subset[0]['frame_bytes'],
                              median_s=median(values),min_s=min(values),max_s=max(values),**summary))
        print(summaries[-1],flush=True)
    save('transport_trials.csv',rows)
    save('transport_summary.csv',summaries)


if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        worker(*map(int,sys.argv[2:]))
    elif len(sys.argv)==1:
        benchmark(prepare())
    else:
        sys.exit('Usage: python transport_bench.py')
