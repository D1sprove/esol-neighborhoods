"""Unit checks for response formats and run order. No external datasets needed."""
from collections import Counter
from io import BytesIO
import unittest

from transport_bench import Q, MODES, HEADER, encode, receive, unpack, merge, schedule


class PipeTests(unittest.TestCase):
    def round_trip(self, a, b):
        for cmd in (b'C',b'D',b'E',b'F'):
            original=[(a,b) for _ in range(Q)]
            frame=encode(original,cmd)
            decoded=unpack(receive(BytesIO(frame)),cmd)
            self.assertEqual(decoded,original)
            self.assertEqual(merge([decoded]),[[a,b] for _ in range(Q)])
            for i in (0,HEADER.size-1,len(frame)-1):
                with self.assertRaises(EOFError):
                    receive(BytesIO(frame[:i]))

    def test_empty_and_one_scaffold(self):
        self.round_trip([],[])
        a=[(-0.75,i,3) for i in range(5)]
        self.round_trip(a,a[:1])

    def test_union_and_ties(self):
        a=[(-1.0,0,2),(-0.75,1,2),(-0.75,2,7),(-0.75,3,8),(-2/3,4,8)]
        b=[a[0],a[2],a[3],(-2/3,5,9),(-0.5,6,10)]
        self.round_trip(a,b)

    def test_bad_union_lengths(self):
        pair=[(-0.5,0,7)]
        frame=bytearray(encode([(pair,pair) for _ in range(Q)],b'F'))
        frame[HEADER.size]=0
        with self.assertRaises(ValueError):
            unpack(frame,b'F')

    def test_run_order(self):
        design=schedule()
        self.assertEqual(len(design),10)
        for row in design:
            self.assertCountEqual(row,MODES)
        for a in MODES:
            for b in MODES:
                if a!=b:
                    self.assertEqual(sum(row.index(a)<row.index(b) for row in design),5)
        for col in zip(*design):
            self.assertEqual(Counter(col),Counter({m:2 for m in MODES}))


if __name__=='__main__':
    unittest.main(verbosity=2)
