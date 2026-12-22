"""30T set: the result of the main calculation (80 check-ups) tested on the other check-ups and on all 287 (article, sections 3.3, 3.4 and 3.6, section S8).

Usage: python all_check_ups.py <output folder>
Input: pulses.csv.gz (pulse table of all check-ups, same columns as tables/pulses/otuzt_sarj_darbeler.csv) and raw_files.csv in this folder.
main:  check-ups of the main calculation, exponents learned from their shallow records.
other: check-ups that the main calculation does not use, with the exponents of main; nothing is learned from them.
all:   all check-ups, exponents learned anew.
pairs.csv: one row per aged pair; bands.csv: errors per band and rule; groups.csv: errors per ageing group; onsets.csv: sustained exceedance
per cell; cases.csv: primary and secondary cases, bcnp_cases.csv: group BCNP in three of them; noise.csv: noise level of a single prediction;
one_exponent.csv: fewest pairs above 5% that any single exponent can reach for the Kokam, 30T and A123 sets together.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import cases as PC
import rules as M

RULES = {'T1-sig': 'power-law scaling', 'K1': 'proportional scaling', 'TOPLAM': 'additive correction', 'L': 'direct use', 'T2-tum': 'curved scaling, all ages',
         'F1-O-sig': 'R_L-only Butler-Volmer form, shallow records', 'F1-O-tum': 'R_L-only Butler-Volmer form, all ages'}
BANDS = {'sig': 'shallow', 'orta': 'middle', 'derin': 'deep'}
CASES = {'birincil': 'primary', 'L_0.5C_sarj': 'same direction, constant baseline', 'L_0.5C_sarj_egim': 'same direction, sloped baseline', 'egim': 'sloped baseline',
         'BCNP1s_haric': 'BCNP1s removed', 'soc5': '5% SOC', 'soc10': '10% SOC', 'soc30': '30% SOC', 'soc40': '40% SOC', 'soc50': '50% SOC'}
GROUPS = PC.BIRIMLER['otuzt']
LIMIT = 5.0


def predictions(D, case, rules):
    """Pairs of one case and the predictions for the group held out."""
    dil = PC.dilim_al('otuzt', case)
    W, FZ, _ = PC.W_kur('otuzt', D, dil)
    pairs, excluded = PC.disla(W, T_kural=dil.get('T_kural', 'L'))
    Wt = PC.ozel_suzgec(PC.tabanla(pairs, 'B1'), dil)
    S, _ = M.birim_disi(Wt, FZ=M.taze_hepsi(FZ, float(Wt.vL.iloc[0])), modeller=rules)
    return S, Wt, excluded


def error(x):
    """Mean unit error and number of pairs above 5%."""
    return x.e.abs().groupby(x.birim).median().mean(), int((x.e.abs() > LIMIT).sum())


def joint(S):
    """Per group: medians in the shallow and deep band and the joint condition (section 2.6)."""
    out = []
    for g in [g for g in GROUPS if (S.birim == g).any()]:
        a, b = (S[(S.birim == g) & (S.bant == k)].e for k in ('sig', 'derin'))
        m, d = b.median(), b.abs().median() - a.abs().median()
        u = [S[(S.birim == g) & (S.bant == k)].u.median() for k in ('sig', 'derin')]
        out.append(dict(group=g, shallow_pairs=len(a), deep_pairs=len(b), shallow_median_u=u[0], deep_median_u=u[1], shallow_median_abs_e=a.abs().median(), deep_median_abs_e=b.abs().median(), m_g=m, d_g=d,
                        increase=bool(d > 0), joint_condition=bool(m > LIMIT and d > 0)))
    return pd.DataFrame(out)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    D = pd.read_csv(os.path.join(HERE, 'pulses.csv.gz'), low_memory=False)
    used = pd.read_csv(os.path.join(HERE, 'raw_files.csv'))
    used = set(used[used.main_calculation == 1].file)
    F = {'main': D[D.dosya.isin(used)], 'all': D}
    S, W = {}, {}
    for k, d in F.items():
        S[k], W[k], excluded = predictions(d, 'birincil', list(RULES))
        print(k, 'check-ups', len(d[['hucre', 'kontrol']].drop_duplicates()), 'aged pairs', int((~W[k].ref).sum()), 'excluded', excluded[['hucre', 'kontrol']].values.tolist())
    beta = {}
    for g in GROUPS:                                         # exponents of the main calculation
        t = W['main'][(W['main'].birim != g) & ~W['main'].ref]
        t = t[(t.u > 0) & (t.u < 0.6)]
        beta[g] = float((t.u * t.v).sum() / (t.u ** 2).sum())
    key = set(map(tuple, W['main'][['hucre', 'kontrol']].values.tolist()))
    other = S['all'][[(h, c) not in key for h, c in zip(S['all'].hucre, S['all'].kontrol)]].copy()
    p = other.model == 'T1-sig'
    other.loc[p, 'e'] = 100 * (other[p].H0 * np.exp(other[p].birim.map(beta) * other[p].u) / other[p].H - 1)
    S['other'] = other
    B = []
    for k in ('main', 'other', 'all'):
        for m, name in RULES.items():
            if k == 'other' and m in ('T2-tum', 'F1-O-sig', 'F1-O-tum'):
                continue                                     # only the main rule is applied with frozen coefficients
            for b, band in BANDS.items():
                x = S[k][(S[k].model == m) & (S[k].bant == b)]
                E, n = error(x)
                B.append(dict(check_ups=k, rule=name, band=band, pairs=len(x), E=E, pairs_above_5=n, smallest_e=x.e.min(), largest_e=x.e.max()))
    pd.DataFrame(B).to_csv(os.path.join(out, 'bands.csv'), index=False)
    T = []
    for k in ('main', 'other', 'all'):
        t = joint(S[k][S[k].model == 'T1-sig']).assign(check_ups=k)
        x = S[k][(S[k].model == 'K1') & (S[k].bant == 'sig')]
        t['proportional_minus_power_law_shallow'] = t.group.map(x.e.abs().groupby(x.birim).median()) - t.shallow_median_abs_e
        T.append(t)
    pd.concat(T).to_csv(os.path.join(out, 'groups.csv'), index=False)
    e = {m: x.set_index(['hucre', 'kontrol']).e for m, x in S['all'].groupby('model')}
    P = []
    for r in S['all'][S['all'].model == 'T1-sig'].sort_values(['hucre', 'kontrol']).itertuples():
        c = (r.hucre, r.kontrol)
        P.append(dict(cell=r.hucre, group=r.birim, cycle=r.kontrol, main_calculation=int(c in key), u=r.u, v=r.v, R_L_mohm=1000 * r.L, R_H_mohm=1000 * r.H,
                      e_main_exponents=100 * (np.exp(beta[r.birim] * r.u - r.v) - 1), e_power_law=e['T1-sig'][c], e_proportional=e['K1'][c],
                      e_additive=e['TOPLAM'][c], e_direct=e['L'][c]))
    pd.DataFrame(P).to_csv(os.path.join(out, 'pairs.csv'), index=False)
    O = []
    for k in ('main', 'all'):
        for h, x in S[k][S[k].model == 'T1-sig'].sort_values('kontrol').groupby('hucre'):
            a = (x.e.abs() > LIMIT).to_numpy()
            i = next((j for j in range(len(a) - 1) if a[j] and a[j + 1]), None)
            r = np.exp(x.u.to_numpy())
            O.append(dict(check_ups=k, cell=h, last_pass=r[i - 1] if i else np.nan, onset=r[i] if i is not None else np.nan, onset_cycle=x.kontrol.iloc[i] if i is not None else np.nan,
                          e_at_onset=x.e.iloc[i] if i is not None else np.nan, end_of_tracking=r[-1]))
    pd.DataFrame(O).to_csv(os.path.join(out, 'onsets.csv'), index=False)
    C, Q = [], []
    for case, name in CASES.items():
        for k, d in F.items():
            s, _, _ = predictions(d, case, ['T1-sig', 'K1'])
            x, q = s[s.model == 'T1-sig'], s[s.model == 'K1']
            j = joint(x)
            sh, de = error(x[x.bant == 'sig'])[0], error(x[x.bant == 'derin'])[0]
            n = int(j.joint_condition.sum())
            if k == 'all' and case in ('L_0.5C_sarj', 'L_0.5C_sarj_egim', 'soc30'):
                Q.append(dict(case=name, check_ups=k, **j[j.group == 'BCNP'].iloc[0]))
            C.append(dict(case=name, check_ups=k, shallow_pairs=int((x.bant == 'sig').sum()), deep_pairs=int((x.bant == 'derin').sum()), shallow_E=sh, deep_E=de, groups=n,
                          joint_expectation=bool(sh <= LIMIT < de and n >= np.ceil(0.8 * len(j))), proportional_shallow_E=error(q[q.bant == 'sig'])[0]))
    pd.DataFrame(C).to_csv(os.path.join(out, 'cases.csv'), index=False)
    pd.DataFrame(Q).to_csv(os.path.join(out, 'bcnp_cases.csv'), index=False)
    N = []
    for k in F:
        sL, sH = (M.O.gurultu({h: g[c].values for h, g in W[k].groupby('hucre')})[0] for c in ('L', 'H'))
        N.append(dict(check_ups=k, sigma_L=sL, sigma_H=sH, G=M.O.gurultu_tabani(sL, sH)))
    pd.DataFrame(N).to_csv(os.path.join(out, 'noise.csv'), index=False)
    # fewest shallow pairs above 5% that a single exponent for the Kokam, 30T and A123 sets can reach
    x = [W['all'][~W['all'].ref]] + [pd.read_csv(os.path.join(ROOT, 'tables', 'results', 'cift_ayrinti_%s.csv' % p)) for p in ('kokam', 'a123')]
    x = pd.concat([t[~t.ref.astype(bool)][['u', 'v']] for t in x])
    x = x[(x.u >= 0.2) & (x.u < 0.6)]
    low, high = (x.v + np.log(1 - LIMIT / 100)) / x.u, (x.v + np.log(1 + LIMIT / 100)) / x.u
    above = [(int(((low > b) | (high < b)).sum()), b) for b in np.sort(np.concatenate([low, high]))]
    pd.DataFrame([dict(sets='Kokam, 30T, A123', pairs=len(x), fewest_above_5=min(above)[0], beta=min(above)[1])]).to_csv(os.path.join(out, 'one_exponent.csv'), index=False)


if __name__ == '__main__':
    main()
