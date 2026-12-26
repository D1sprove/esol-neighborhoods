"""Exact partitioned Top-K over the QM9 fingerprint file (after scale_bench.py).

Workers read at most one partition in bounded blocks. The driver uses a full
in-memory reference for validation outside the timed section.
"""
from contextlib import contextmanager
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
# Negative score (float64), zero-based library ID and scaffold code (uint32).
ENTRY = struct.Struct('<dII')
# Counts are common to all queries: every candidate is scored, including zeros.
COUNTS = struct.Struct('<II')
PAYLOAD = N_BATCH * 2 * K * ENTRY.size  # maximum candidate bytes per response
KINDS = {'A': (0,), 'B': (1,), 'AB': (0, 1)}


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


def block_update(answers, scores, low, codes, lanes):
    # Stable sort: tied rows already have increasing global IDs.
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    if 0 in lanes:
        local = [(-scores[i], low+i, codes[i]) for i in order[:K]]
        answers[0] = best(answers[0]+local, False)
    if 1 in lanes:
        seen, local = set(), []
        for i in order:
            if codes[i] not in seen:
                seen.add(codes[i])
                local.append((-scores[i], low+i, codes[i]))
                if len(local) == K:
                    break
        answers[1] = best(answers[1]+local, True)


def stream_update(answers, scores, low, codes, lanes):
    # IDs increase within a contiguous partition. An exact score tie cannot
    # displace an earlier hit, even when both share their scaffold.
    a, b = answers
    use_a, use_b = 0 in lanes, 1 in lanes
    for i, value in enumerate(scores):
        if use_a and (len(a) < K or value > -a[-1][0]):
            a.append((-value, low+i, codes[i]))
            a.sort()
            del a[K:]
        if not use_b or (len(b) == K and value <= -b[-1][0]):
            continue
        code = codes[i]
        for pos, (neg, _, group) in enumerate(b):
            if code == group:
                if value > -neg:
                    b[pos] = (-value, low+i, code)
                    b.sort()
                break
        else:
            b.append((-value, low+i, code))
            b.sort()
            del b[K:]


def run_partition(offset, first, limit, method='block', kind='AB'):
    update = {'block': block_update, 'stream': stream_update}[method]
    lanes = KINDS[kind]
    answers = [[[], []] for _ in range(N_BATCH)]
    with CACHE.open('rb') as f:
        queries = [decode(f)[1] for _ in range(N_BATCH)]
        f.seek(offset)
        for low in range(first, limit, MAIN_BLOCK):
            data = [decode(f) for _ in range(low, min(low+MAIN_BLOCK, limit))]
            codes = [item[0] for item in data]
            fps = [item[1] for item in data]
            for q, query in enumerate(queries):
                scores = DataStructs.BulkTanimotoSimilarity(query, fps)
                update(answers[q], scores, low, codes, lanes)
    sizes = tuple(map(len, answers[0]))
    if not all(tuple(map(len, pair)) == sizes for pair in answers):
        raise RuntimeError('Inconsistent lane lengths')
    return COUNTS.pack(*sizes) + b''.join(
        ENTRY.pack(*hit) for pair in answers for lane in pair for hit in lane)


def frame_size(counts):
    if max(counts) > K:
        raise ValueError('Invalid number of local candidates')
    return COUNTS.size + N_BATCH * sum(counts) * ENTRY.size


def read_frame(pipe):
    header = pipe.read(COUNTS.size)
    if len(header) != COUNTS.size:
        raise EOFError('Incomplete worker header')
    n = frame_size(COUNTS.unpack(header)) - COUNTS.size
    body = pipe.read(n)
    if len(body) != n:
        raise EOFError('Incomplete worker payload')
    return header + body


def combine(buffers, kind='AB'):
    lanes = KINDS[kind]
    answers = [[[], []] for _ in range(N_BATCH)]
    for buf in buffers:
        counts = COUNTS.unpack_from(buf)
        if len(buf) != frame_size(counts) or any(counts[r] for r in (0, 1) if r not in lanes):
            raise ValueError('Malformed local result')
        items = iter(ENTRY.iter_unpack(memoryview(buf)[COUNTS.size:]))
        for pair in answers:
            for r in lanes:
                pair[r] = best(pair[r]+[next(items) for _ in range(counts[r])], bool(r))
    if any(len(pair[r]) < K for pair in answers for r in lanes):
        raise ValueError('Global library lacks enough molecules or distinct scaffolds')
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


def checked_reference():
    setup = json.loads((OUT/'scale_setup.json').read_text(encoding='utf8'))
    with CACHE.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != setup['cache_sha256']:
            raise ValueError('Regenerate scale_bench.py data first.')
    expected = reference()
    hits = [[[(-score, idx) for score,idx,code in lane] for lane in lists] for lists in expected]
    with (OUT/'scale_results.csv').open('r', encoding='utf8') as f:
        digests = {r['hits_sha256'] for r in csv.DictReader(f) if int(r['library'])==N}
    if digests != {hashlib.sha256(json.dumps(hits).encode()).hexdigest()}:
        raise AssertionError('Reference signatures do not match')
    return expected


@contextmanager
def pool(count, offsets):
    workers = []
    try:
        for i in range(count):
            low, high = i*N//count, (i+1)*N//count
            workers.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                'worker', str(offsets[low]), str(low), str(high)], stdin=subprocess.PIPE, stdout=subprocess.PIPE))
        yield workers
    finally:
        for proc in workers:
            proc.stdin.close()
        for proc in workers:
            proc.wait(timeout=60)
            proc.stdout.close()


def request(workers, method, kind):
    message = f'{method} {kind}\n'.encode('ascii')
    for proc in workers:
        proc.stdin.write(message)
        proc.stdin.flush()
    buffers = [read_frame(proc.stdout) for proc in workers]
    return combine(buffers, kind), sum(len(buf)-COUNTS.size for buf in buffers)


def measure(count, offsets, expected):
    rows = []
    started = time.perf_counter()
    with pool(count, offsets) as workers:
        for trial in range(TRIALS+1):
            before = time.perf_counter()
            actual, payload = request(workers, 'block', 'AB')
            elapsed = time.perf_counter() - (started if trial == 0 else before)
            if actual != expected:
                raise AssertionError('Distributed and full-sort lists differ')
            rows.append(dict(workers=count, phase='startup' if trial == 0 else 'repeat',
                trial=trial, n=N, queries=N_BATCH, comparisons=N*N_BATCH,
                block=MAIN_BLOCK, seconds=elapsed, payload_bytes=payload,
                exact_queries=N_BATCH, response_bytes=payload+COUNTS.size*count))
    return rows


def save(name, rows):
    with (OUT/name).open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    offsets = boundaries()
    expected = checked_reference()
    rows = []
    for count in WORKERS:
        series = measure(count, offsets, expected)
        print(count, 'workers; first batch', series[0]['seconds'], 'repeat median',
              statistics.median(t['seconds'] for t in series[1:]),flush=True)
        rows.extend(series)
    save('parallel_scan.csv', rows)


if __name__ == '__main__':
    if sys.argv[1:2] == ['worker']:
        for command in sys.stdin.buffer:
            method, kind = command.decode('ascii').split()
            sys.stdout.buffer.write(run_partition(*map(int, sys.argv[2:]), method, kind))
            sys.stdout.buffer.flush()
    else:
        main()
