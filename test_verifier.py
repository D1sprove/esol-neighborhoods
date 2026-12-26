"""Synthetic positive and negative controls for limited_scan.verify. No downloads."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rdkit import DataStructs as ds
import limited_scan as scan


def prefix(bits):
    v = ds.ExplicitBitVect(2048)
    for i in range(bits):
        v.SetBit(i)
    return v


class VerifierTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / "fixture.bin"
        self.queries = [prefix(10)]
        self.make([1, 2, 3, 4, 5, 6], [10, 9, 8, 7, 6, 5])

    def make(self, groups, sizes):
        with self.cache.open("wb") as f:
            f.write(scan.ROW.pack(0, ds.BitVectToBinaryText(self.queries[0])))
            for g, n in zip(groups, sizes, strict=True):
                f.write(scan.ROW.pack(g, ds.BitVectToBinaryText(prefix(n))))
        context = patch.multiple(scan, CACHE=self.cache, N=len(groups), Q=1, DS=ds, create=True)
        context.start()
        self.addCleanup(context.stop)
        # Known answer from the prefix lengths, not from the search under test.
        ranked = sorted((-n / 10, j, groups[j]) for j, n in enumerate(sizes))
        reps = {}
        for hit in ranked:
            reps.setdefault(hit[2], hit)
        self.truth = [[ranked[:5], list(reps.values())[:5]]]

    def partly_shared(self):
        self.make([1, 1, 2, 3, 4, 5, 6, 5], [10, 9, 8, 7, 6, 5, 4, 3])

    def reject(self, lane, rank, hit):
        bad = deepcopy(self.truth)
        bad[0][lane][rank] = hit
        with self.assertRaises(AssertionError):
            scan.verify(self.queries, bad, 3)

    def test_correct_shared(self):
        scan.verify(self.queries, self.truth, 3)

    def test_correct_partial(self):
        self.partly_shared()
        self.assertEqual(self.truth, scan.search(self.queries, 2))
        scan.verify(self.queries, self.truth, 3)

    def test_correct_ties_and_short_tail(self):
        self.make([1, 2, 3, 4, 5, 6], [10, 9, 8, 7, 6, 6])
        self.assertEqual(self.truth, scan.search(self.queries, 5))
        scan.verify(self.queries, self.truth, 4)

    def test_shared_bad_score_in_a(self):
        self.reject(0, 4, (-0.69, 4, 5))

    def test_shared_bad_group_in_a(self):
        self.reject(0, 4, (-0.6, 4, 999))

    def test_shared_bad_score_in_b(self):
        self.reject(1, 4, (-0.69, 4, 5))

    def test_both_lanes_same_wrong_score(self):
        bad = deepcopy(self.truth)
        bad[0][0][4] = bad[0][1][4] = (-0.69, 4, 5)
        with self.assertRaises(AssertionError):
            scan.verify(self.queries, bad, 2)

    def test_duplicate_id_with_different_score(self):
        self.reject(0, 4, (-0.65, 3, 4))

    def test_duplicate_id_with_different_group(self):
        self.reject(0, 4, (-0.7, 3, 999))

    def test_repeated_b_id(self):
        self.reject(1, 4, (-0.65, 3, 5))

    def test_duplicate_b_scaffold(self):
        self.partly_shared()
        self.reject(1, 4, (-0.5, 5, 4))

    def test_a_only_wrong_score(self):
        self.partly_shared()
        self.reject(0, 1, (-0.88, 1, 1))

    def test_b_only_wrong_score(self):
        self.partly_shared()
        self.reject(1, 4, (-0.49, 5, 5))

    def test_omitted_a_hit(self):
        self.partly_shared()
        self.reject(0, 4, (-0.5, 5, 5))

    def test_omitted_scaffold(self):
        self.partly_shared()
        self.reject(1, 4, (-0.4, 6, 6))

    def test_inferior_representative(self):
        self.make([1, 2, 2, 3, 4, 5, 6], [10, 9, 8, 7, 6, 5, 4])
        # ID 2 is a real hit in A, but ID 1 is a better representative of scaffold 2.
        self.reject(1, 1, (-0.8, 2, 2))

    def test_wrong_tie_break(self):
        self.make([1, 2, 3, 4, 5, 6], [10, 9, 8, 7, 6, 6])
        for lane in (0, 1):
            self.reject(lane, 4, (-0.6, 5, 6))

    def test_wrong_order(self):
        bad = deepcopy(self.truth)
        bad[0][0].reverse()
        with self.assertRaises(AssertionError):
            scan.verify(self.queries, bad, 3)

    def test_wrong_number_of_candidates(self):
        for lane in (0, 1):
            bad = deepcopy(self.truth)
            bad[0][lane].pop()
            with self.assertRaises(AssertionError):
                scan.verify(self.queries, bad, 3)

    def test_missing_query_or_lane(self):
        for bad in ([], self.truth * 2, [[self.truth[0][0]]]):
            with self.assertRaises(AssertionError):
                scan.verify(self.queries, bad, 3)

    def test_invalid_field_or_id(self):
        for hit in [(float("nan"), 4, 5), (-0.6, 6, 5), (-0.6, 4.0, 5), (-0.6, 4)]:
            self.reject(0, 4, hit)


if __name__ == "__main__":
    unittest.main(verbosity=2)
