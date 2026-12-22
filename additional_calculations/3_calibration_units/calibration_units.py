"""Number and timing of the records used to learn the exponent of power-law scaling (article, section 3.8 and table S20).

Usage: python calibration_units.py <folder with the S_*.csv tables> <folder with the pulse tables> <output folder>
Shallow band, primary cases, fresh value from the first check-up. The target unit is always held out.
subsets.csv: exponent learned from every possible subset of k of the other units.
single_unit.csv: exponent learned from one unit and applied to all the other units.
earlier_records.csv: exponent learned, for every pair, only from records of the other units made at a lower cycle number.
one_exponent.csv: fewest pairs above 5% that any single exponent can reach for the Kokam, 30T and A123 sets together.
"""
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

LIMIT = 5.0


def pairs(path, pulses):
    """Aged measurement pairs with the cycle number of the check-up; the rows of one uncalibrated rule are used because they contain every pair."""
    S = pd.read_csv(path, low_memory=False)
    P = S[S.model == 'K1'][['birim', 'hucre', 'kontrol', 'u', 'v', 'H', 'H0']].reset_index(drop=True)
    P['cycle'] = P.kontrol
    if os.path.basename(path) == 'S_rpcwby.csv':        # this table holds the check-up number; the cycle number is in the pulse table
        W = pd.read_csv(os.path.join(pulses, 'rpcwby_darbeler.csv'), usecols=['hucre', 'kontrol', 'tur_d', 'cyc_ad'], low_memory=False)
        W = W[W.tur_d == 'Charac'].drop_duplicates(['hucre', 'kontrol']).set_index(['hucre', 'kontrol']).cyc_ad
        P['cycle'] = [W[(h, k)] for h, k in zip(P.hucre, P.kontrol)]
    return P


def exponent(x):
    s = x[(x.u > 0) & (x.u < 0.6)]
    return float((s.u * s.v).sum() / (s.u ** 2).sum()), len(s)


def error(x, b):
    return 100 * (x.H0 * np.exp(b * x.u) / x.H - 1)


def main():
    source, pulses, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    A, B = [], []
    for name, file in (('Kokam', 'S_kokam.csv'), ('30T', 'S_otuzt.csv')):
        P = pairs(os.path.join(source, file), pulses)
        T = P[(P.u >= 0.2) & (P.u < 0.6)]
        units = sorted(P.birim.unique())
        for k in range(1, len(units)):
            med, bs, n, above, worst = {u: [] for u in units}, [], 0, 0, 0.0
            for u in units:
                for c in combinations([x for x in units if x != u], k):
                    b, _ = exponent(P[P.birim.isin(c)])
                    e = error(T[T.birim == u], b).abs()
                    med[u].append(float(e.median())); bs.append(b)
                    n += len(e); above += int((e > LIMIT).sum()); worst = max(worst, float(e.max()))
            A.append(dict(set=name, calibration_units=k, combinations=len(bs), beta_min=min(bs), beta_max=max(bs),
                          E=float(np.mean([np.mean(m) for m in med.values()])), largest_unit_median=max(max(m) for m in med.values()),
                          predictions=n, above_5=above, largest_abs_error=worst))
        for c in units:
            b, records = exponent(P[P.birim == c])
            x = T[T.birim != c]
            m = error(x, b).abs().groupby(x.birim).median()
            p = error(x, 1.0).abs().groupby(x.birim).median()
            B.append(dict(set=name, calibration_unit=c, records=records, beta=b, E=float(m.mean()), largest_unit_median=float(m.max()),
                          pairs=len(x), above_5=int((error(x, b).abs() > LIMIT).sum()), E_proportional=float(p.mean())))
    C, low, high = [], [], []
    for name, file in (('Kokam', 'S_kokam.csv'), ('30T', 'S_otuzt.csv'), ('A123', 'S_a123.csv'), ('second 30T', 'S_rpcwby.csv')):
        P = pairs(os.path.join(source, file), pulses)
        T = P[(P.u >= 0.2) & (P.u < 0.6)].copy()
        if name != 'second 30T':        # range of exponents that keeps each pair within the limit
            low.append((T.v + np.log(1 - LIMIT / 100)) / T.u)
            high.append((T.v + np.log(1 + LIMIT / 100)) / T.u)
        earlier = [P[(P.birim != r.birim) & (P.cycle < r.cycle) & (P.u > 0) & (P.u < 0.6)] for r in T.itertuples()]
        T['e'] = [error(r, exponent(x)[0]) for r, x in zip(T.itertuples(), earlier)]
        covered = np.array([x.u.max() >= r.u for r, x in zip(T.itertuples(), earlier)])      # records reach the u of the predicted pair
        above = (T.e.abs() > LIMIT).to_numpy()
        C.append(dict(set=name, pairs=len(T), E=float(T.e.abs().groupby(T.birim).median().mean()), above_5=int(above.sum()),
                      largest_abs_error=float(T.e.abs().max()), pairs_covered=int(covered.sum()), above_5_covered=int((above & covered).sum()),
                      pairs_not_covered=int((~covered).sum()), above_5_not_covered=int((above & ~covered).sum())))
    low, high = np.concatenate(low), np.concatenate(high)
    ends = np.sort(np.concatenate([low, high]))
    b = (ends[1:] + ends[:-1]) / 2                       # one value in every interval between two limits
    above = np.array([int(((x < low) | (x > high)).sum()) for x in b])
    best = np.flatnonzero(above == above.min())
    pd.DataFrame([dict(sets='Kokam, 30T, A123', pairs=len(low), fewest_above_5=int(above.min()), beta_min=ends[best[0]], beta_max=ends[best[-1] + 1])]
                 ).round(4).to_csv(os.path.join(out, 'one_exponent.csv'), index=False)
    pd.DataFrame(C).round(4).to_csv(os.path.join(out, 'earlier_records.csv'), index=False)
    pd.DataFrame(A).round(4).to_csv(os.path.join(out, 'subsets.csv'), index=False)
    pd.DataFrame(B).round(4).to_csv(os.path.join(out, 'single_unit.csv'), index=False)


if __name__ == '__main__':
    main()
