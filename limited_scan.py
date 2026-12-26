"""One-million-record, bounded-memory search. Run after large_prepare.py.

For a capped measurement launch this script in a fresh process on Windows.
The second pass checks all winning keys, without loading the full library.
"""
import argparse
import ctypes as ct
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

from large_prepare import N, Q, CACHE, OUT, checksum

MIB=1024**2
ROW=struct.Struct('<I256s')
K=5


class Basic(ct.Structure):
    _fields_=[('process_time',ct.c_int64),('job_time',ct.c_int64),
              ('flags',ct.c_uint32),('min_ws',ct.c_size_t),('max_ws',ct.c_size_t),
              ('active',ct.c_uint32),('affinity',ct.c_size_t),
              ('priority',ct.c_uint32),('scheduling',ct.c_uint32)]


class Extended(ct.Structure):
    _fields_=[('basic',Basic),('io',ct.c_uint64*6),('process_limit',ct.c_size_t),
              ('job_limit',ct.c_size_t),('peak_process',ct.c_size_t),('peak_job',ct.c_size_t)]


def windows_cap(mib):
    # JOB_OBJECT_LIMIT_PROCESS_MEMORY bounds process committed memory.
    kernel=ct.WinDLL('kernel32',use_last_error=True)
    ptr=ct.c_void_p
    def call(name,types,result,*args):
        fn=getattr(kernel,name)
        fn.argtypes=types
        fn.restype=result
        ret=fn(*args)
        if not ret:
            raise ct.WinError(ct.get_last_error())
        return ret
    job=call('CreateJobObjectW',[ptr,ptr],ptr,None,None)
    info=Extended()
    info.basic.flags=0x100
    info.process_limit=mib*MIB
    call('SetInformationJobObject',[ptr,ct.c_int,ptr,ct.c_uint32],ct.c_int,
         job,9,ct.byref(info),ct.sizeof(info))
    proc=call('GetCurrentProcess',[],ptr)
    call('AssignProcessToJobObject',[ptr,ptr],ct.c_int,job,proc)

    def read_peak():
        used=Extended()
        call('QueryInformationJobObject',[ptr,ct.c_int,ptr,ct.c_uint32,ptr],ct.c_int,
             job,9,ct.byref(used),ct.sizeof(used),None)
        if not (used.basic.flags & 0x100) or used.process_limit!=mib*MIB:
            raise ValueError('Process limit not enforced')
        if not 0 < used.peak_process <= used.process_limit:
            raise ValueError('Invalid peak process commit')
        return used.peak_process/MIB
    return read_peak


def blocks(tile):
    with CACHE.open('rb') as f:
        f.seek(Q*ROW.size)
        for low in range(0,N,tile):
            count=min(tile,N-low)
            raw=f.read(count*ROW.size)
            if len(raw)!=count*ROW.size:
                raise ValueError('Short read')
            groups,vec=[],[]
            for g,b in ROW.iter_unpack(raw):
                groups.append(g)
                vec.append(DS.CreateFromBinaryText(b))
            yield low,groups,vec
        if f.read(1):
            raise ValueError('Trailing records')


def search(queries,tile):
    # The global ID tie-break corresponds to traversal order.
    kept=[[] for _ in queries]
    for low,group,vec in blocks(tile):
        for q,query in enumerate(queries):
            scores=DS.BulkTanimotoSimilarity(query,vec)
            order=sorted(range(len(vec)),key=scores.__getitem__,reverse=True)
            reps=set()
            local=[]
            for pos,j in enumerate(order):
                if pos<K or group[j] not in reps:
                    local.append((-scores[j],low+j,group[j]))
                    reps.add(group[j])
                if len(reps)==K:
                    break
            old=sorted(kept[q]+local)
            selected=[]
            reps.clear()
            for pos,hit in enumerate(old):
                if pos<K or hit[2] not in reps:
                    selected.append(hit)
                    reps.add(hit[2])
                if len(reps)==K:
                    break
            kept[q]=selected
    answers=[]
    for rows in kept:
        reps={}
        for hit in rows:
            reps.setdefault(hit[2],hit)
        if len(reps)<K:
            raise ValueError('Too few distinct groups in entire library')
        answers.append([rows[:K],list(reps.values())])
    return answers


def checked_lane(rows, distinct):
    """Validate every key before converting it to an ID-indexed mapping."""
    if len(rows) != K:
        raise AssertionError('Incorrect candidate count')
    lane = {}
    last = None
    for hit in rows:
        if not isinstance(hit, tuple) or len(hit) != 3:
            raise AssertionError('Malformed candidate')
        score, idx, gid = hit
        if (type(score) is not float or not -1.0 <= score <= 0.0 or
                type(idx) is not int or not 0 <= idx < N or
                type(gid) is not int or not 0 <= gid <= 0xffffffff):
            raise AssertionError('Invalid candidate field')
        if idx in lane:
            raise AssertionError('Repeated candidate ID')
        if last is not None and hit <= last:
            raise AssertionError('Incorrect candidate order')
        lane[idx] = last = hit
    if distinct and len({row[2] for row in rows}) != K:
        raise AssertionError('Repeated B scaffold')
    return lane


def verify(queries, hits, tile):
    """Check each returned key against the cache and rule out better omissions."""
    if len(queries) != Q or len(hits) != Q:
        raise AssertionError('Incorrect query count')
    checks = []
    for pair in hits:
        if len(pair) != 2:
            raise AssertionError('Missing or extra result lane')
        a, b = pair
        left = checked_lane(a, False)
        right = checked_lane(b, True)
        if any(left[idx] != right[idx] for idx in left.keys() & right.keys()):
            raise AssertionError('Inconsistent shared candidate')
        # Keep separate references and coverage for both lanes, including shared IDs.
        checks.append((left, right, {h[2]: h for h in b}, set(), set()))
    for low, group, vec in blocks(tile):
        for q, query in enumerate(queries):
            left, right, by_group, seen_a, seen_b = checks[q]
            last_a, last_b = hits[q][0][-1], hits[q][1][-1]
            scores = DS.BulkTanimotoSimilarity(query, vec)
            for j, s in enumerate(scores):
                gid, idx = group[j], low + j
                key = (-s, idx, gid)
                if idx in left:
                    if key != left[idx]:
                        raise AssertionError('Incorrect A fields')
                    seen_a.add(idx)
                elif key < last_a:
                    raise AssertionError('Omitted A candidate')
                if idx in right:
                    if key != right[idx]:
                        raise AssertionError('Incorrect B fields')
                    seen_b.add(idx)
                # Within each selected scaffold, no better representative.
                # Outside those scaffolds, no candidate better than fifth.
                if key < by_group.get(gid, last_b):
                    raise AssertionError('Omitted B candidate')
    for left, right, _, seen_a, seen_b in checks:
        if seen_a != left.keys() or seen_b != right.keys():
            raise AssertionError('Missing candidate ID')


def main():
    global DS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cap-mib',type=int,default=96 if sys.platform=='win32' else 0)
    p.add_argument('--block',type=int,default=4096)
    cfg=p.parse_args()
    if cfg.cap_mib<0 or cfg.block<=0:
        p.error('Invalid sizes')
    if cfg.cap_mib and sys.platform!='win32':
        p.error('Use --cap-mib 0 for an explicitly uncapped run outside Windows')
    peak=windows_cap(cfg.cap_mib) if cfg.cap_mib else lambda:None
    from rdkit import DataStructs as DS
    setup=json.loads((OUT/'large_setup.json').read_text(encoding='utf8'))
    if checksum(CACHE)!=setup['sha256'] or CACHE.stat().st_size!=(N+Q)*ROW.size:
        raise ValueError('Wrong fingerprint file')
    with CACHE.open('rb') as f:
        queries=[DS.CreateFromBinaryText(ROW.unpack(f.read(ROW.size))[1]) for _ in range(Q)]
    start=time.perf_counter()
    hits=search(queries,cfg.block)
    elapsed=time.perf_counter()-start
    peak_search=peak()
    start=time.perf_counter()
    verify(queries,hits,1024)
    verify_elapsed=time.perf_counter()-start
    result=dict(n=N,queries=Q,k=K,pairs_per_scan=N*Q,file_bytes=CACHE.stat().st_size,
                block=cfg.block,cap_mib=cfg.cap_mib,system=sys.platform,
                peak_commit_search_mib=peak_search,peak_commit_through_check_mib=peak(),
                search_seconds=elapsed,check_seconds=verify_elapsed,
                verifier='separate-lanes',verified=Q,shared=sum(len(set(a)&set(b)) for a,b in hits),
                signature=hashlib.sha256(json.dumps(hits).encode()).hexdigest())
    print(result)
    (OUT/'limited_scan.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
