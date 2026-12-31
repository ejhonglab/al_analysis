# Late responses: what happens after the odor pulse

Which glomeruli still respond, dip or rebound after the 3 s odor pulse, in the pebbled (ORN)
data. The usual responses (largest of the first two volumes after odor onset) leave all of
this out. Written 2026-12-31. Numbers are from `scripts/late_responses.py`.

**Data:** 29 flies of `2p_data/analysis_intermediates` (2023-04-22/2 to 2024-10-01/2), from
the diagnostics, megamat, validation2, kiwi and control recordings. Only ROIs named as a
glomerulus, each on its best plane in that recording. "Late" is from the end of the pulse
to the start of the next trial's baseline (roughly 15 to 20 s after onset).

**Test:** each fly's mean late dF/F, over the repeats of an odor, against zero across flies.
Of the 2993 odor-glomerulus pairs in at least 6 flies, 166 pass (5% false discovery rate): 56
above zero and 110 below.

Values below are dF/F, averaged over flies. "During pulse" is the mean of the 2 or 3 volumes
that cover it. "Same sign" is how many flies agree with the sign of the mean late dF/F. Times
are after onset, and approximate, as volumes take 1.3 to 3 s.

## Long responses

The response fades slowly, or hardly at all, before the next trial.

| Glomerulus | Odor (panel) | During pulse | 6 s | 12 s | 18 s | Same sign |
|---|---|---|---|---|---|---|
| DL1 | ms -3 (megamat) | 0.53 | 0.53 | 0.50 | 0.45 | 13 of 13 |
| DL1 | ms -3 (control) | 0.36 | 0.60 | 0.47 | 0.52 | 9 of 9 |
| DA2 | geos -4 (validation2) | 1.20 | 1.23 | 1.03 | 0.84 | 6 of 6 |
| DA2 | geos -5 (diagnostics) | 0.96 | 0.73 | 0.32 | 0.17 | 14 of 14 |
| DC3 | farn -2 (diagnostics) | 0.74 | 0.66 | 0.49 | 0.37 | 14 of 14 |
| DL5 | t2h -3 (megamat) | 0.37 | 0.41 | 0.34 | 0.33 | 13 of 13 |
| VC2 | p-cre -3 (diagnostics) | 0.95 | 0.75 | 0.48 | 0.19 | 13 of 13 |
| VM5v | Lin -3 (megamat) | 0.79 | 0.66 | 0.38 | 0.18 | 9 of 9 |

Possible causes: receptor neurons that keep firing, or odor that lingers (in the tubing, or on
the antenna).

## Dips after a strong response

Falls below baseline within about 6 s of onset, and recovers over the next 10 to 15 s.

| Glomerulus | Odor (panel) | During pulse | 6 s | 12 s | 18 s | Same sign |
|---|---|---|---|---|---|---|
| VM7d | eb -3.5 (kiwi) | 1.11 | -0.32 | -0.25 | -0.05 | 9 of 9 |
| VM5d | pa -3 (megamat) | 0.98 | -0.32 | -0.21 | -0.14 | 9 of 9 |
| VM5v | IaA -3 (megamat) | 0.77 | -0.29 | -0.17 | -0.03 | 9 of 9 |
| VC1 | guai -3 (validation2) | 1.50 | -0.28 | -0.11 | -0.06 | 6 of 6 |

Most often in VM5v, VM7d, DL2d, DM1 and VM5d. Possible causes: receptor neurons firing less
after a strong response, or presynaptic inhibition that outlasts it.

## Small rebounds after inhibition

| Glomerulus | Odor (panel) | During pulse | 6 s | 12 s | 18 s | Same sign |
|---|---|---|---|---|---|---|
| VA7m | 1o3ol -3 (control) | -0.08 | 0.17 | 0.12 | 0.09 | 8 of 8 |
| DM4 | Lin -3 (megamat) | -0.02 | 0.18 | 0.05 | 0.02 | 12 of 12 |
| DC1 | va -4 (diagnostics) | -0.08 | 0.07 | 0.03 | 0.02 | 13 of 13 |

Possible cause: receptor neurons released from inhibition by the odor.

## Not evidence of broad late inhibition

Glomeruli that did not respond in a trial show no late change, however strongly the others
responded (mean late dF/F -0.002 in the fifth of trials with the strongest total response,
-0.001 in the weakest). This does not rule out inhibition within, or between particular,
glomeruli.

## Single late peaks are mostly noise

These are separate from the effects above. In single trials, a peak over 0.3 after the pulse
(and larger than anything during it) is mostly a fluctuation of a noisy glomerulus:

- **Not tied to the odor:** given a late event in one trial, the chance of one in another is
  34% for the same odor and 30% for a different one (3% overall).
- **Not tied to its timing:** about equally common from 3 to 20 s after onset.
- **They follow baseline noise:** in 12% of trials for the noisiest fifth of glomeruli, and
  under 2% in each other fifth.

It is not known whether they are spontaneous activity or remaining movement.

## Implications

- Late effects could matter for anything about odor offset, or for carryover: each trial's F0
  is from just before its odor, so a long response or dip can shift the next trial's baseline.
  That shift has not been measured for these pairs.
- The causes above are guesses. This data can not separate them.
