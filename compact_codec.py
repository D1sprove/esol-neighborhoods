"""Exact 8-byte candidates for 2048-bit binary Tanimoto scores and 20-bit IDs."""
from fractions import Fraction
from functools import lru_cache
from struct import Struct

U64 = Struct('<Q')
MAX_ID = (1 << 20) - 1


@lru_cache(maxsize=65536)
def ratio(score):
    if not 0 <= score <= 1:
        raise ValueError('Score outside [0,1]')
    # A binary Tanimoto is a ratio of bit counts. Reject non-exact round trips.
    pair = Fraction(score).limit_denominator(2048)
    if float(pair) != score:
        raise ValueError('Not a recoverable 2048-bit Tanimoto score')
    return (pair.numerator << 12) | pair.denominator


def pack8(hit):
    negative, idx, group = hit
    if not (0 <= idx <= MAX_ID and 0 <= group <= MAX_ID):
        raise ValueError('20-bit ID limit exceeded')
    return U64.pack((ratio(-negative) << 40) | (idx << 20) | group)


def unpack8(data):
    if len(data) % U64.size:
        raise ValueError('Partial record')
    hits = []
    for (word,) in U64.iter_unpack(data):
        a, b = word >> 52, (word >> 40) & 4095
        if not (0 < b <= 2048 and a <= b):
            raise ValueError('Invalid count ratio')
        hits.append((-(a / b), (word >> 20) & MAX_ID, word & MAX_ID))
    return hits
