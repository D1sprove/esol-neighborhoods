"""Measure serialized records separately from the timed QM9 experiments."""
import csv
import math
import struct

from parallel_scan import ENTRY, best
from scale_bench import K, SIZES, N_BATCH, OUT, load, local_rank, full, DataStructs

# Per query and block: query ID, first library index, count A, count B.
HEADER = struct.Struct('<4I')


def main():
    n = max(SIZES)
    qs, fps, groups = load(n)
    expected = [full(q, fps, groups, 0)[:2] for q in qs]
    with (OUT/'scale_results.csv').open(encoding='utf8') as f:
        blocks = {int(r['block']): int(r['local_candidates']) for r in csv.DictReader(f)
                  if int(r['library']) == n and r['method'] == 'block'}
    rows = []
    for size, required in sorted(blocks.items()):
        sent = entries = packets = raw = 0
        for qid, query in enumerate(qs):
            merged = [[], []]
            for start in range(0, n, size):
                values = DataStructs.BulkTanimotoSimilarity(query, fps[start:start+size])
                a, b = local_rank(values, start, groups)
                packet = HEADER.pack(qid, start, len(a), len(b)) + b''.join(
                    ENTRY.pack(-v, j, groups[j]) for v, j in a+b)
                sent += len(packet)
                entries += len(a)+len(b)
                packets += 1
                # Same shape, one unfiltered list holding every score, no duplicate lane.
                all_hits = HEADER.pack(qid, start, len(values), 0) + b''.join(
                    ENTRY.pack(-v, j, groups[j]) for j, v in enumerate(values, start))
                raw += len(all_hits)
                key, offset, na, nb = HEADER.unpack_from(packet)
                decoded = list(ENTRY.iter_unpack(packet[HEADER.size:]))
                assert (key, offset) == (qid, start) and na+nb == len(decoded)
                for lane, items in enumerate([decoded[:na], decoded[na:]]):
                    merged[lane] = best(merged[lane]+items, lane == 1)
            ordered = tuple([(-v,j) for v,j,g in hits] for hits in merged)
            assert ordered == expected[qid]
        assert entries == required and packets == math.ceil(n/size)*N_BATCH
        assert sent == HEADER.size*packets + ENTRY.size*entries
        assert raw == HEADER.size*packets + ENTRY.size*n*N_BATCH
        rows.append(dict(block=size, packets=packets, candidates=entries,
                         encoded_bytes=sent, unfiltered_bytes=raw,
                         percent=100*sent/raw, exact_queries=len(qs)))
    with (OUT/'block_bytes.csv').open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
