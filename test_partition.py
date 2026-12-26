"""Small synthetic edge cases. No QM9 data or network connection required."""
from io import BytesIO
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import parallel_scan as p


def sample(mask):
    fp = p.DataStructs.ExplicitBitVect(32)
    for bit in range(32):
        if mask & (1 << bit):
            fp.SetBit(bit)
    return fp


def write_row(f, code, fp):
    data = fp.ToBinary()
    f.write(p.RECORD.pack(code, len(data)))
    f.write(data)


class PartitionTests(unittest.TestCase):
    def exercise(self, codes, cuts, same_score=False):
        self.assertEqual(cuts[0], 0)
        self.assertEqual(cuts[-1], len(codes))
        gen = random.Random(191)
        queries = [sample(7 if same_score else gen.randrange(1, 1 << 10)) for _ in range(4)]
        library = [sample(7 if same_score else gen.randrange(1, 1 << 10)) for _ in codes]
        # Independent full ranking and first-occurrence representatives.
        full = []
        for q in queries:
            scores = p.DataStructs.BulkTanimotoSimilarity(q, library)
            ranked = sorted((-v,i,codes[i]) for i,v in enumerate(scores))
            reps = {}
            for row in ranked:
                reps.setdefault(row[2], row)
            full.append([ranked[:p.K],list(reps.values())[:p.K]])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'edge.bin'
            with path.open('wb') as f:
                for query in queries:
                    write_row(f, 0, query)
                offsets = [f.tell()]
                for code, fp in zip(codes, library):
                    write_row(f, code, fp)
                    offsets.append(f.tell())
            with patch.multiple(p, CACHE=path, N_BATCH=len(queries), MAIN_BLOCK=3):
                for method in ('block','stream'):
                    for kind, enabled in p.KINDS.items():
                        buffers = []
                        for first, limit in zip(cuts, cuts[1:]):
                            buf = p.run_partition(offsets[first], first, limit, method, kind)
                            a = min(p.K,limit-first) if 0 in enabled else 0
                            b = min(p.K,len(set(codes[first:limit]))) if 1 in enabled else 0
                            self.assertEqual(p.COUNTS.unpack_from(buf), (a,b))
                            self.assertEqual(len(buf),p.COUNTS.size+len(queries)*(a+b)*p.ENTRY.size)
                            self.assertEqual(p.read_frame(BytesIO(buf)),buf)
                            buffers.append(buf)
                        if any(len(full[0][r])<p.K for r in enabled):
                            with self.assertRaisesRegex(ValueError, 'Global library'):
                                p.combine(buffers,kind)
                        else:
                            expected = [[row[r] if r in enabled else [] for r in (0,1)]
                                        for row in full]
                            self.assertEqual(p.combine(buffers,kind),expected)
                            self.assertEqual(p.combine(reversed(buffers),kind),expected)

    def test_one_scaffold_in_first_partition(self):
        self.exercise([7]*5+[9,10,11,12,13], [0,5,10])

    def test_no_partition_has_five_scaffolds(self):
        self.exercise([i//7 for i in range(49)], list(range(0,50,7)))

    def test_empty_partition_and_short_tails(self):
        self.exercise([2,2,3,4,2,5,6,8], [0,0,2,3,3,7,8,8])

    def test_ties_across_blocks_and_partitions(self):
        self.exercise([1]*9+[3,2,2,7,9,10,8], [0,8,11,15,16], same_score=True)

    def test_insufficient_global_scaffolds(self):
        self.exercise([i%4 for i in range(24)], [0,4,9,24])

    def test_insufficient_global_molecules(self):
        self.exercise([1,2,3], [0,2,3])

    def test_truncated_or_malformed_frame(self):
        with self.assertRaises(EOFError):
            p.read_frame(BytesIO(b''))
        with self.assertRaises(EOFError):
            p.read_frame(BytesIO(p.COUNTS.pack(5,1)))
        with self.assertRaises(ValueError):
            p.read_frame(BytesIO(p.COUNTS.pack(p.K+1,1)))


if __name__ == '__main__':
    unittest.main(verbosity=2)

