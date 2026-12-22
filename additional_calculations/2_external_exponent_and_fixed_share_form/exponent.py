"""Exponent of power-law scaling from the XJTU and Oxford datasets (article, table S19, "Source of the external exponent").

Usage: python exponent.py
Each cell gives one pair (u, v) between its fresh state and the end of its ageing test; the two datasets have equal weight.
"""
import os

import numpy as np
import pandas as pd

KAYNAK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'source_tables')


def ciftler(ad):
    T = pd.read_csv(os.path.join(KAYNAK, ad)).set_index('hucre')
    t, s = T[T.tur == 'taze'], T[T.tur == 'son']
    return np.log(s.L10 / t.L10), np.log(s.H10 / t.H10)


def us(setler):
    return sum(np.mean(u * v) for u, v in setler) / sum(np.mean(u * u) for u, _ in setler)


if __name__ == '__main__':
    X, O = ciftler('xjtu.csv'), ciftler('oxford.csv')
    print('cells: XJTU %d, Oxford %d; u from %.2f to %.2f' % (len(X[0]), len(O[0]), min(X[0].min(), O[0].min()), max(X[0].max(), O[0].max())))
    print('exponent: both %.4f, XJTU %.4f, Oxford %.4f' % (us([X, O]), us([X]), us([O])))
