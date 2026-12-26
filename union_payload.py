"""Use one lossless candidate list for both top-k requests.

The block header and item sizes match block_bytes.py. A union packet uses
the length of the set union and a reserved zero in the final two fields.
Ranking always uses global IDs, even when the physical record order changes.
"""
from collections import Counter
from compact_codec import pack8, unpack8
import csv
import hashlib
import json
import struct

from scale_bench import OUT, K, SIZES, N_BATCH, load, DataStructs

HEADER = struct.Struct('<4I')
ENTRY = struct.Struct('<dII')


def select(items):
    ranked = sorted(items)
    a = ranked[:K]
    b, seen = [], set()
    for x in ranked:
        if x[2] not in seen:
            seen.add(x[2])
            b.append(x)
        if len(b) == K:
            break
    return a, b


def union(a, b):
    # One record per distinct global ID, with no branch tags.
    return list({v[1]: v for v in a+b}.values())


def audit_block(items, qid, start, stats):
    a,b = select(items)
    u = union(a,b)
    shared = len({x[2] for x in a})
    assert len(u) == len(a)+len(b)-shared
    orig = HEADER.pack(qid,start,len(a),len(b)) + b''.join(ENTRY.pack(*x) for x in a+b)
    msg = HEADER.pack(qid,start,len(u),0) + b''.join(ENTRY.pack(*x) for x in u)
    q, offset, count, _ = HEADER.unpack_from(msg)
    data = list(ENTRY.iter_unpack(msg[HEADER.size:]))
    assert (q,offset,count)==(qid,start,len(data)) and select(data)==(a,b)
    # Factorial control: toggle entry width and union independently, same 16-byte header.
    compact = orig[:HEADER.size] + b''.join(map(pack8, a+b))
    compact_union = msg[:HEADER.size] + b''.join(map(pack8, u))
    a8 = unpack8(compact[HEADER.size:])
    u8 = unpack8(compact_union[HEADER.size:])
    if a8 != a+b or u8 != u or select(u8) != (a, b):
        raise AssertionError('Lossy compact encoding')
    stats.update(separate8=len(compact), packed8=len(compact_union))
    stats.update(packets=1, separate=len(orig), packed=len(msg), duplicates=shared,
                 entries=len(u), short_b=int(len(b)<K))
    return data


def run(qs,fps,g,size,order,label):
    stats=Counter()
    result=[]
    seen_equal = total_common = 0
    for qid,q in enumerate(qs):
        combined=[]
        for pos in range(0,len(order),size):
            ids=order[pos:pos+size]
            values=DataStructs.BulkTanimotoSimilarity(q,[fps[i] for i in ids])
            block=[(-s,i,g[i]) for i,s in zip(ids,values)]
            data=audit_block(block,qid,pos,stats)
            combined=union(*select(combined+data))
        a,b=select(combined)
        assert len(a)==len(b)==K
        seen_equal+=int(a==b)
        total_common+=len(a)+len(b)-len(combined)
        result.append([[(-s,i) for s,i,_ in lane] for lane in [a,b]])
    assert stats['separate']-stats['packed']==ENTRY.size*stats['duplicates']
    assert stats['separate8']-stats['packed8']==8*stats['duplicates']
    assert stats['packed8']==HEADER.size*stats['packets']+8*stats['entries']
    return dict(layout=label,saved8_pct=100*(1-stats['packed8']/stats['separate8']),block=size,queries=len(qs),library=len(fps),**stats,
                saved_pct=100*(1-stats['packed']/stats['separate']),
                mean_shared=stats['duplicates']/stats['packets'],
                same_final=seen_equal,mean_final_common=total_common/len(qs),
                digest=hashlib.sha256(json.dumps(result).encode()).hexdigest())


def main():
    n=max(SIZES)
    qs,fps,g=load(n)
    with (OUT/'scale_results.csv').open(encoding='utf8') as f:
        signatures={r['hits_sha256'] for r in csv.DictReader(f) if int(r['library'])==n}
    with (OUT/'block_bytes.csv').open(encoding='utf8') as f:
        baseline={int(r['block']):int(r['encoded_bytes']) for r in csv.DictReader(f)}
    seq=list(range(n))
    freq=Counter(g)
    layouts={'shuffled':seq,'grouped':sorted(seq,key=lambda i:(-freq[g[i]],g[i],i))}
    rows=[]
    for label,order in layouts.items():
        for size in sorted(baseline):
            r=run(qs,fps,g,size,order,label)
            if label=='shuffled':
                assert baseline[size]==r['separate']
            if {r['digest']} != signatures:
                raise ValueError('union packet differs from the full-sort benchmark')
            rows.append(r)
            print(label,size,r['packed'],round(r['saved_pct'],2),flush=True)
    with (OUT/'union_packets.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
