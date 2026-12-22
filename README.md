# Code and derived tables for "Predicting the high-current pulse resistance of ageing lithium-ion cells from low-current check-ups: accuracy and limits"

The code calculates pulse resistances from the raw check-up records of four open datasets, pairs low- and high-current resistances, evaluates the prediction rules on units held out from the calibration, and writes the tables and figures of the article. Numbers with S refer to the supplement.

| Folder | Content |
|---|---|
| `code/` | `download.py`; extraction of the pulse tables (`extract_*.py`, `pulse.py`); datasets and cases (`cases.py`); rules and measures (`rules.py`, `bv.py`); `transfer.py` (table S5); `evaluate.py`; `summary_tables.py`; `simulation.py` (section S7) |
| `tables/` | `pulses/` (one row per pulse), `transferred_coefficients/`, `results/` (pairs, predictions, errors, decisions), `summary/`, `simulation.csv`, `raw_files.csv` (raw files used, with size and SHA-256) |
| `additional_calculations/` | Common pairs of the 30T cases (table S10c), external exponent and fixed-share form (tables 9 and S19), number and timing of the calibration records (table S20), 30T check-ups outside the main calculation (table S21) |
| `figures/` | Scripts for figures 1 to 6 and S1 |

## Environment

Python 3.12 with pandas 3.1.2, numpy 2.5.5, scipy 1.18.1 and, for the raw files, inflate64 1.0.4; matplotlib and the Arial font for the figures. With [uv](https://docs.astral.sh/uv/), `python` below can be replaced by

```
uv run --no-project --python 3.12 --with pandas==3.1.2 --with numpy==2.5.5 --with scipy==1.18.1 --with inflate64==1.0.4 python
```

All commands are run from the root of the repository.

## Reproduce the results

From the pulse tables, without raw data (about 4 minutes):

```
python code/transfer.py tables/pulses/30T_discharge_pulses.csv out/coefficients
python code/evaluate.py tables/pulses out/coefficients/aktarim.csv out/results
python code/summary_tables.py out/results out/summary
python additional_calculations/1_30T_common_pairs/common_pairs.py out/common_pairs
python additional_calculations/2_external_exponent_and_fixed_share_form/exponent.py
python additional_calculations/2_external_exponent_and_fixed_share_form/external_rules.py out/external_rules.csv
python additional_calculations/3_calibration_units/calibration_units.py out/results tables/pulses out/calibration_units
python additional_calculations/4_30T_all_check_ups/all_check_ups.py out/30T_all_check_ups
bash figures/make_figures.sh out/figures
```

Main values, column `E` in `results/puan_ozet.csv` (`dilim` birincil, `taban` B1): Kokam shallow band 1.46% with power-law scaling (`T1-sig`) and 7.52% with proportional scaling (`K1`); 30T 2.51% in the shallow and 18.56% in the deep band (`T1-sig`).

The simulation takes a few minutes more: `python code/simulation.py tables/pulses tables/transferred_coefficients/aktarim.csv out/simulation.csv`

From the raw data (about 2 minutes once the files are in place):

```
python code/download.py kokam raw/kokam
python code/download.py a123 raw/a123
python code/extract_kokam.py raw/kokam out/pulses/kokam_darbeler.csv
python code/extract_a123.py raw/a123 out/pulses/a123_darbeler.csv
python code/extract_30T.py raw/30T out/pulses/otuzt_sarj_darbeler.csv
python code/extract_second_30T.py raw/second_30T out/pulses/rpcwby_darbeler.csv
python code/extract_30T_discharge.py raw/30T out/pulses
```

The output folder `out/pulses` must exist. The 30T files are placed by hand in `raw/30T/hppc-cc`, `hppc-cc2`, `hppc-boost`, `hppc-bcnp`, `hppc-bcnp1s` and `hppc-bcr`, the files of the second 30T set in `raw/second_30T/test1/1_Test#1` and `test2/2_Test#2` (see `tables/raw_files.csv`).

The 30T dataset contains 287 pulse-test files; the main calculation uses the 80 listed in `tables/raw_files.csv`. `additional_calculations/4_30T_all_check_ups/raw_files.csv` lists all of them, and `pulses.csv.gz` in the same folder is the output of `extract_30T.py` for all of them.

## Source data

Raw data are not redistributed. The tables here are changed material: quantities calculated from the records.

| Set | Source | Licence |
|---|---|---|
| Kokam (`kokam`) | Naylor Marlow, M., Wu, B. (2023), Zenodo, https://doi.org/10.5281/zenodo.10207731 | CC BY 4.0 |
| 30T (`otuzt`) | Duque, J., Kollmeyer, P. J., Naguib, M. (2023), Borealis, V2, https://doi.org/10.5683/SP3/UYPYDJ | CC BY-SA 4.0 |
| A123 (`a123`) | Anselma, P. G., Kollmeyer, P., Lempert, J., Zhao, Z. (2023), Borealis, V1, https://doi.org/10.5683/SP3/23MFNE | CC BY-SA 4.0 |
| Second 30T (`rpcwby`) | Chen, J., Emadi, A., Kollmeyer, P. (2026), Borealis, V2, https://doi.org/10.5683/SP3/RPCWBY | CC BY 4.0 |
| XJTU (`source_tables/xjtu.csv`) | Wang, F. (2024), Zenodo, version 1, https://doi.org/10.5281/zenodo.10963339 | CC BY 4.0 |
| Oxford (`source_tables/oxford.csv`) | Raj, T. (2020), University of Oxford, https://doi.org/10.5287/bodleian:v0ervbv6p | ODbL |

## Tables and figures of the article

`R/` is `tables/results/`, `S/` is `tables/summary/`, `C/` is `additional_calculations/`. The primary case is `dilim` birincil with `taban` B1.

| Article | File |
|---|---|
| Table 1 (counts, currents, rests), table S2 | `R/eslesme.csv`, `R/cift_ayrinti_*.csv` |
| Tables 4a, 4b | `R/birim_I1.csv`, `R/parametreler.csv`; `R/karsilastirma.csv` (`birim_fark`) |
| Tables 5, S12, figure 3 | `S/rules_kokam_shallow.csv` |
| Table 6 | `S/groups_30T.csv`, `R/parametreler.csv`, `R/S_otuzt.csv` |
| Tables 7, S9, S10a, S10b, S11 | `R/kararlar.csv`; last columns of tables S10a, S10b and S11: `R/puan_ozet.csv` |
| Tables 8, S13a, S13b, figure 5 | `S/rules_30T_deep.csv`, `S/rules_30T_shallow.csv` |
| Tables 9, S19 | `C/2_external_exponent_and_fixed_share_form/external_rules.csv`, `S/rules_*_shallow.csv` |
| Figures 2 and 4 | `R/S_kokam.csv`, `R/S_otuzt.csv`, `R/parametreler.csv` |
| Table S5 | `tables/transferred_coefficients/aktarim.csv` |
| Section S7 | `tables/transferred_coefficients/30T_discharge_expectations.csv`, `tables/simulation.csv` |
| Table S10c | `C/1_30T_common_pairs/groups.csv` |
| Table S14, figures 6 and S1 | `R/gecis_hucre.csv`, `S/sustained_exceedance.csv`, `R/S_otuzt.csv`, `R/S_rpcwby.csv`; cell T1, for which a check-up is missing before the onset, is listed as indeterminate in the files and as continuity unknown in the table |
| Table S15 | `R/birim_birakmali.csv` |
| Table S18 | `R/kararlar.csv`, `S/rules_a123_*.csv`, `S/rules_second_30T_*.csv` |
| Table S20 | `C/3_calibration_units/subsets.csv`, `single_unit.csv`, `earlier_records.csv`, `one_exponent.csv` |
| Table S21, sections 3.3, 3.4 and 3.6 (all 30T check-ups) | `C/4_30T_all_check_ups/bands.csv`, `groups.csv`, `onsets.csv`, `cases.csv`, `bcnp_cases.csv`, `noise.csv`, `one_exponent.csv`; every pair in `pairs.csv` |
| Not shown in the article | `R/puan_ozet.csv` (all rules, bands and cases), `R/I6_ornek_ici_fark.csv` (curved scaling fitted to the own records of a unit), `R/bv_sinir.csv` (Butler–Volmer bound check), `R/sabit_amper_otuzt.csv` and `S/same_ampere_coverage.csv` (same-ampere description) |

## Short names

File, column and rule names are abbreviated, many of them from Turkish.

| Rule name in the files | Name in the article |
|---|---|
| `T1-sig`, `T1-tum` | power-law scaling (shallow records, the main rule; all ages) |
| `T2-tum`, `T2-sig` | curved scaling (all ages, the pre-selected candidate for the deep band; shallow records) |
| `K1`, `TOPLAM`, `L`, `H0` | proportional scaling; additive correction; direct use; fresh value without update |
| `HaL-sig`, `HaL-tum` | linear relation (shallow records; all ages) |
| `DOG-sig`, `DOG-tum` | sloped additive correction (shallow records; all ages) |
| `F1-O-sig`, `F1-O-tum`, `F1-O-neg` | R_L-only Butler–Volmer form (shallow records; all ages; unconstrained series resistance, all ages) |
| `F1-0` | fresh-curve Butler–Volmer form |
| `F1-aL-0-sig`, `F1-aL-0-tum` | shared-scale Butler–Volmer form (shallow records; all ages) |
| `F1-g-sig`, `F1-g-tum` | Butler–Volmer form with age-dependent series resistance (shallow records; all ages) |
| `PAT-SOH-*`, `PAT-u-*`, `PAT-ortuk` | patent form: capacity-based; u-based; implicit variant |
| `IKI-sig`, `IKI-tum` | two-contribution rule (shallow records; all ages) |
| `TAFEL-D-*`, `USTEL-D-*` | Tafel and exponential forms, from other units |
| `TAFEL-T`, `USTEL-T` | Tafel and exponential forms, from the fresh curve |
| `T1-akt`, `T2-akt` | power-law and curved scaling with the exponent or coefficients from the 30T discharge pulses |
| `LNI2` | extrapolation from a second aged current |

- Columns: `parca` dataset, `birim` unit, `hucre` cell, `kontrol` check-up (cycle number; in the second 30T set the check-up number), `kontrol_sira` check-up number, `dilim` case, `taban` fresh-value definition (B1 first check-up, B2 geometric mean of the first two), `bant` band (`sig` shallow, `orta` middle, `derin` deep, `son` last check-up), `L`, `H` low- and high-current resistance (ohm), `IL`, `IH` currents, `tahmin` prediction, `cozuldu` prediction available, `e` error in %, `E` and `s` unit-level summaries, `kapsam` coverage, `pay_asim` share above 5%, `hukum` decision (`karsilandi` met, `karsilanmadi` not met, `sinanamaz` not testable, `hesaplanamadi` not computable), `duyarli` sensitive.
- Pulse tables: `yon` direction (`bosalma` discharge, `sarj` charge), `R_off` recovery resistance, `I_istek_A` programmed current, `I_pl` plateau current, `R_10s_V0` and `R_10s_egim` resistance in mohm with constant and sloped baseline, `tam` complete, `bayrak` flags, `dinlenme` rest, `onceki_adim` preceding step.
- Cases: `birincil` primary; `1s`, `10s` pulse duration; `egim` sloped baseline; `T_iki` both temperatures; `rampasiz` no ramp; `socNN` SOC; `L_0.2C`, `L_0.5C_sarj` low current; `sarj_3C` charge pulses; `H_10C_...` high current 10C; `ikinci_akim` second aged current; `soc_tol5` ±5-point SOC; `SOP10` 10 °C sweep; `BCNP1s_haric` without BCNP1s.
- `kararlar.csv`: `I1` shallow-band adequacy; `I2` adequate when shallow, inadequate when deep; `I3` curved scaling in the deep band (`I3_hukum` 6% limit, `I3_hukum_5` 5% limit); `I4` fresh-curve Butler–Volmer form underpredicts; `I5` proportional scaling overpredicts; `I7` patent form worse than curved scaling; `K1_I1` proportional scaling judged by the shallow-band criterion; `Z2` group rule for sustained exceedance; `G1`, `tau_eski` noise scale and noise-based threshold; `_6` and `_tau` decisions with the 6% and the noise-based threshold.
- Sustained exceedance: `bantta` in band, `erken` early, `gec` late, `belirsiz` indeterminate, `sagdan_sansurlu` no exceedance by end of tracking, `teyitsiz` single exceedances followed by a pass; `desteklenir`, `reddedilir`, `kararsiz` supported, rejected, inconclusive.

## Citation and licence

Please cite the article (M. Çetintaş, H. Ercan, M. Uzun, "Predicting the high-current pulse resistance of ageing lithium-ion cells from low-current check-ups: accuracy and limits", manuscript, 2026) and the source datasets. Repository: https://github.com/noktaven/pulse-resistance-scaling. Code: MIT License (`LICENSE`). Derived tables: CC BY-SA 4.0, and ODbL 1.0 for the table derived from the Oxford dataset (`LICENSE-DATA.md`).
