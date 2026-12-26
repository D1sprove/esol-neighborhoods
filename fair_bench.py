"""Paired, same-I/O experiments on the QM9 benchmark.

All runs at one worker count reuse a single pool. Probe four modes in each
round, rotating the mode order and alternating the two selection strategies.
"""
import statistics
import time
from parallel_scan import (N, N_BATCH, WORKERS, TRIALS, MAIN_BLOCK, COUNTS,
                           boundaries, checked_reference, pool, request, save)

MODES = ('A', 'B', 'AB', 'separate')
METHODS = ('block', 'stream')


def timed(workers, method, mode):
    start = time.perf_counter()
    if mode == 'separate':
        ra, a = request(workers, method, 'A')
        rb, b = request(workers, method, 'B')
        result = [[row[0], other[1]] for row, other in zip(ra,rb)]
        payload = a+b
    else:
        result, payload = request(workers, method, mode)
    return time.perf_counter()-start, result, payload


def main():
    offsets = boundaries()
    expected = checked_reference()
    targets = dict(A=[[a,[]] for a,b in expected], B=[[[],b] for a,b in expected],
                   AB=expected, separate=expected)
    raw, summary = [], []
    for k, count in enumerate(WORKERS):
        with pool(count, offsets) as workers:
            # Start workers, open the file, and exercise both paths before timing.
            for method in METHODS:
                if request(workers, method, 'AB')[0] != expected:
                    raise AssertionError('Warm-up failed')
            for t in range(TRIALS):
                pivot = (k+t) % len(MODES)
                i = 0
                for mode in MODES[pivot:]+MODES[:pivot]:
                    passes = 2 if mode == 'separate' else 1
                    methods = METHODS[::-1] if (MODES.index(mode)+k+t) % 2 else METHODS
                    for method in methods:
                        i += 1
                        seconds, answers, payload = timed(workers, method, mode)
                        if answers != targets[mode]:
                            raise AssertionError((count, method, mode, t))
                        raw.append(dict(workers=count, trial=t+1, sequence=i,
                            method=method, mode=mode, block=MAIN_BLOCK, library=N,
                            queries=N_BATCH, scans=passes, comparisons=passes*N*N_BATCH,
                            payload_bytes=payload, response_bytes=payload+COUNTS.size*passes*count,
                            exact_queries=N_BATCH, seconds=seconds))
                print(count, 'workers, measured round', t+1, flush=True)
        for method in METHODS:
            medians = {}
            for mode in MODES:
                samples = [row['seconds'] for row in raw if row['workers']==count
                           and row['method']==method and row['mode']==mode]
                assert len(samples)==TRIALS
                medians[mode] = statistics.median(samples)
            summary.append(dict(workers=count, method=method, **medians,
                separate_over_AB=medians['separate']/medians['AB'],
                saved_percent=100*(1-medians['AB']/medians['separate'])))
            print(summary[-1], flush=True)
        save('fair_trials.csv', raw)
        save('fair_summary.csv', summary)


if __name__ == '__main__':
    main()

