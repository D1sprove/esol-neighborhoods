"""Boundary and failure tests for the 64-bit binary Tanimoto representation."""
import unittest

from compact_codec import MAX_ID, U64, pack8, unpack8


class CompactTests(unittest.TestCase):
    def test_exact(self):
        hits = [(0.0, 0, 0), (-1., MAX_ID, MAX_ID), (-1/2048, 1, 42),
                (-2047/2048, 42, 1), (-7/33, 110, 12), (-1023/2047, 6, 5)]
        buf = b''.join(map(pack8, hits))
        self.assertEqual(len(buf), 8*len(hits))
        self.assertEqual(unpack8(buf), hits)
        self.assertEqual(unpack8(b''), [])

    def test_bad_id(self):
        for idx, group in [(-1, 0), (0, -1), (MAX_ID+1, 1), (2, MAX_ID+1)]:
            with self.assertRaises(ValueError):
                pack8((-.5, idx, group))

    def test_invalid_score(self):
        for score in [-.1, 1.1, float('nan'), 1/2049, 0.123456789]:
            with self.assertRaises(ValueError):
                pack8((-score, 0, 1))

    def test_bad_frame(self):
        for buf in [b'\0', U64.pack(0), U64.pack((2 << 52) | (1 << 40)), U64.pack(2049 << 40)]:
            with self.assertRaises(ValueError):
                unpack8(buf)


if __name__ == '__main__':
    unittest.main(verbosity=2)
