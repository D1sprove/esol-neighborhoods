"""Partitioned file scan over the QM9 benchmark. Run after scale_bench.py.

Every worker reads only its portion of the fingerprint file, in bounded blocks.
No private data, server, Spark, or multiprocessing manager is needed.
"""
import csv
import hashlib
import json
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

from scale_bench import CACHE, RECORD, MAIN_BLOCK, N_BATCH, OUT, SIZES, K, load, DataStructs

N = max(SIZES)
WORKERS = (1, 2, 4)
TRIALS = 3
# Negative score (float64), zero-based library index, scaffold code (uint32 each).
ENTRY = struct.Struct('<dII')
PAYLOAD = N_BATCH * 2 * K * ENTRY.size


def decode(f):
    code, size = RECORD.unpack(f.read(RECORD.size))
    return code, DataStructs.ExplicitBitVect(f.read(size))


def best(rows, distinct):
    ranked = sorted(rows)
    if not distinct:
        return ranked[:K]
    seen, kept = set(), []
    for row in ranked:
        if row[2] in seen:
            continue
        seen.add(row[2])
        kept.append(row)
        if len(kept) == K:
            break
    return kept


def run_partition(offset, first, limit):
    answers = [[[], []] for _ in range(N_BATCH)]
    with CACHE.open('rb') as f:
        queries = [decode(f)[1] for _ in range(N_BATCH)]
        f.seek(offset)
        for low in range(first, limit, MAIN_BLOCK):
            data = [decode(f) for _ in range(low, min(low+MAIN_BLOCK, limit))]
            fp = [item[1] for item in data]
            for q, query in enumerate(queries):
                sims = DataStructs.BulkTanimotoSimilarity(query, fp)
                rows = [(-v, low+j, data[j][0]) for j, v in enumerate(sims)]
                # Only one full sort per block; merge with carried winners.
                rows.sort()
                choices = [rows[:K], []]
                seen = set()
                for item in rows:
                    if item[2] not in seen:
                        choices[1].append(item)
                        seen.add(item[2])
                    if len(choices[1]) == K:
                        break
                for r in range(2):
                    answers[q][r] = best(answers[q][r]+choices[r], bool(r))
    buf = b''.join(ENTRY.pack(*item) for a in answers for lane in a for item in lane)
    if len(buf) != PAYLOAD:
        raise RuntimeError('Partition has fewer than k distinct scaffolds')
    return buf


def combine(buffers):
    answers = [[[], []] for _ in range(N_BATCH)]
    for buf in buffers:
        if len(buf) != PAYLOAD:
            raise RuntimeError('Incomplete worker payload')
        items = iter(ENTRY.iter_unpack(buf))
        for lanes in answers:
            for r in range(2):
                lanes[r] = best(lanes[r]+[next(items) for _ in range(K)], bool(r))
    return answers


def boundaries():
    offsets = {}
    need = {i*N//p for p in WORKERS for i in range(p)}
    with CACHE.open('rb') as f:
        for i in range(-N_BATCH, N):
            if i in need:
                offsets[i] = f.tell()
            _, size = RECORD.unpack(f.read(RECORD.size))
            f.seek(size, 1)
    return offsets


def reference():
    queries, library, gid = load(N)
    result = []
    for query in queries:
        scores = DataStructs.BulkTanimotoSimilarity(query, library)
        ranked = sorted((-v, j, gid[j]) for j, v in enumerate(scores))
        reps = {}
        for hit in ranked:
            reps.setdefault(hit[2], hit)
        result.append([ranked[:K], list(reps.values())[:K]])
    return result


def measure(count, offsets, expected):
    rows, workers = [], []
    started = time.perf_counter()
    try:
        for i in range(count):
            low, high = i*N//count, (i+1)*N//count
            workers.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                'worker', str(offsets[low]), str(low), str(high)], stdin=subprocess.PIPE, stdout=subprocess.PIPE))
        for trial in range(TRIALS+1):
            before = time.perf_counter()
            for proc in workers:
                proc.stdin.write(b'Q')
                proc.stdin.flush()
            buffers = [proc.stdout.read(PAYLOAD) for proc in workers]
            actual = combine(buffers)
            elapsed = time.perf_counter() - (started if trial == 0 else before)
            if actual != expected:
                raise AssertionError('Distributed and full-sort lists differ')
            rows.append(dict(workers=count, phase='startup' if trial == 0 else 'repeat',
                trial=trial, n=N, queries=N_BATCH, comparisons=N*N_BATCH,
                block=MAIN_BLOCK, seconds=elapsed, payload_bytes=sum(map(len,buffers)),
                exact_queries=N_BATCH))
    finally:
        for proc in workers:
            proc.stdin.close()
        for proc in workers:
            proc.wait(timeout=60)
            proc.stdout.close()
    return rows


def main():
    setup = json.loads((OUT/'scale_setup.json').read_text(encoding='utf8'))
    with CACHE.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != setup['cache_sha256']:
            raise ValueError('Regenerate scale_bench.py data first.')
    offsets = boundaries()
    expected = reference()  # separate correctness oracle; excluded from timing
    hits = [[[(-score, idx) for score,idx,code in lane] for lane in lists] for lists in expected]
    with (OUT/'scale_results.csv').open('r', encoding='utf8') as f:
        digests = {r['hits_sha256'] for r in csv.DictReader(f) if int(r['library'])==N}
    if digests != {hashlib.sha256(json.dumps(hits).encode()).hexdigest()}:
        raise AssertionError('Reference signatures do not match')
    rows = []
    for count in WORKERS:
        series = measure(count, offsets, expected)
        print(count, 'workers; first batch', series[0]['seconds'], 'repeat median',
              statistics.median(t['seconds'] for t in series[1:]),flush=True)
        rows.extend(series)
    with (OUT/'parallel_scan.csv').open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    if sys.argv[1:2] == ['worker']:
        while sys.stdin.buffer.read(1) == b'Q':
            sys.stdout.buffer.write(run_partition(*map(int, sys.argv[2:])))
            sys.stdout.buffer.flush()
    else:
        main()

