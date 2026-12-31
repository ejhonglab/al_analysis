Responses of the 8 GH146>8m flies (2022-10-18 to 2022-11-30), as sent to Remy on 2023-01-06, and recalculated on
2026-12-31 with corrected odor timing. All three tables have the same rows (trials) and columns (fly ROIs).

| File | Odor timing | Response (of the first 2 volumes from odor onset) | Baseline | Made with |
|---|---|---|---|---|
| `GH146_ij_roi_stats.csv` (and `.p`) | original | maximum | without the last volume before the odor | code from January 2023 |
| `GH146_ij_roi_stats_fixed-timing_mean.csv` | fixed | mean | all volumes before the odor | al_analysis 424b2bc with `response_stat_fn = np.mean`, hong2p 56d1161 |
| `GH146_ij_roi_stats_fixed-timing_maxabs.csv` | fixed | value furthest from 0, keeping its sign (`sign_preserving_maxabs`, the current default) | all volumes before the odor | al_analysis 424b2bc, hong2p 56d1161 |

Recalculating the original with the settings in the table, and the original timing, gives
exactly the same values (other than for va and aa, below).

### Which to use
- `..._maxabs.csv` to compare with current al-analysis outputs.
- `..._mean.csv` to compare with outputs that used the mean (`-R/--repro-remy-paper`; see `response_calc_params.json`
  beside an output).
- The original only to reproduce what was made from it.

These flies are marked "Exclude" in the Google Sheet. The later GH146>6f flies (see `../2023-10-29`) replaced them.

### Timing
The first odor volume was off by one in these trials, which had timing copied from another recording. Fixing it changes
250 of 28890 values:

| Fly | Panel, odor, repeat (from 0) | Median (largest) change in dF/F: mean | Same: maxabs |
|---|---|---|---|
| 2022-10-18/4 | megamat, 1-5ol @ -3, 2 | 0.064 (0.45) | 0.013 (0.30) |
| 2022-11-19/1 | megamat, pa @ -3, 0 | 0.056 (0.57) | 0.031 (0.43) |
| 2022-11-19/1 | glomeruli_diagnostics, ecrot @ -6, 2 | 0.034 (0.35) | 0.019 (0.63) |
| 2022-11-19/3 | glomeruli_diagnostics, ecrot @ -6, 2 | 0.033 (0.33) | 0.018 (0.39) |

2022-11-30/1 `megamat` had the same problem in one trial, but has no ROIs, so its megamat rows are empty in all three.

### Calculation
This matters more than the timing, as it changes every value. Compared to the original, with the original timing:

| | Median (largest) change in dF/F | Correlation |
|---|---|---|
| mean | 0.029 (0.81) | 0.955 |
| maxabs | 0.010 (0.71) | 0.979 |

### Other differences
- `va @ -3` and `aa @ -3` are empty in the new tables (2076 values), as al-analysis now drops them for flies where their
  solvent was water.
- al-analysis no longer writes `odor2`. It was added back to the new tables, to match the original.

`pebbled_ij_roi_stats.csv` (and `.p`) has none of the recordings with wrong timing, so was not remade.
