# Odor timing fix, and making `reproducing.md` work (2026-12-31, on atlas)

"Existing" tables are the ones in this repo's `GH146_6f/` and `pebbled_6f/`. None of those were changed.

## Result

Every response table made by a command in `reproducing.md` has the same values as the existing one.

| Command (run as written, on `/mnt/d1/2p_data`) | Compared with | Values changed |
|---|---|---|
| megamat | `pebbled_6f/megamat_signed-max` | 0 of 45993 |
| validation2 | `pebbled_6f/validation2_signed-max` | 0 of 32298 |
| validation2, from 2023-10-15 | same | 0 of 32298 |
| megamat + validation2 | both of the above | 0 of 45993, 0 of 32298 |
| kiwi/control | `pebbled_6f/kiwi_control_signed-max` | 0 of 68724 |
| GH146 6f | `GH146_6f` | all: the existing table used the mean, the command uses the current default |
| GH146 6f with `-R` (mean) | `GH146_6f` | none, file is identical |

The `-R` one used a copy of the data, with registration and raw-to-TIFF conversion turned off. The model step was not run
(skipped by default), so the dF/F-to-spiking fit and model outputs were not checked.

## Timing

The first odor volume was off by one in 9 recordings (the 5 GH146 ones had timing copied from another recording). All
455 timing files on atlas had matched the copies on the NAS. Only the GH146>8m flies' table (sent to Remy 2023-01-06) uses any
of them:

| Recording, trial (from 1) | ROIs | Median (largest) change in dF/F: mean | Same: current default |
|---|---|---|---|
| 2022-10-18/4 `megamat0`, 9 | 87 | 0.064 (0.45) | 0.013 (0.30) |
| 2022-11-19/1 `megamat0`, 19 | 56 | 0.056 (0.57) | 0.031 (0.43) |
| 2022-11-19/1 `glomeruli_diagnostics_redo`, 18 | 56 | 0.034 (0.35) | 0.019 (0.63) |
| 2022-11-19/3 `glomeruli_diagnostics_redo`, 18 | 51 | 0.033 (0.33) | 0.018 (0.39) |
| 2022-11-30/1 `megamat`, 19 | 0 | | |

The response calculation is a separate, larger difference. The table sent to Remy used the maximum, with the last volume before
the odor left out of the baseline (not the mean). Recalculating it that way, with the old timing, gives the same values, other
than `va` and `aa`, which are now dropped for these flies (solvent was water).

| Compared with the table sent to Remy (old timing in both) | Median (largest) change in dF/F | Correlation |
|---|---|---|
| mean | 0.029 (0.81) | 0.955 |
| current default | 0.010 (0.71) | 0.979 |

New tables and a README are in `al_analysis/data/sent_to_remy/2023-01-06/` (committed).

When reading any of these, see `BUGS.md`: each ROI's best plane is chosen separately per recording, so new timing can also change
the plane; the default statistic is biased away from 0; and only the first two volumes count.

## Code

| Repo | Before | After |
|---|---|---|
| al_analysis | d891fe7 | a29bfb1 |
| hong2p | 484da09 | 56d1161 |
| olfsysm | bc32182 | b23cde4 |
| natmix | 66748bb | 2a9d57e |
| imagej_macros | 5524b8e | feff22d |
| drosolf | 2ff3591 | same |

Fixed, all pushed. These stopped `al-analysis` in the Python 3.14 environment:

- multiprocessing default changed in Python 3.14 (al_analysis#10)
- ROI plane selection with newer xarray, and blank lines in ThorImage notes (both in hong2p)
- suite2p was needed even if all flies were already registered
- `full_rois.p` files from the old environment can't be loaded. Those ROIs are now recalculated
- pixels with a baseline of 0; plots with only a few ROIs; no GH146 outputs in the current folder
- the check of odor metadata when running on megamat + validation2

Also: `-R` now switches to the mean itself; README says the right name for the Google Sheet link file, which is now found from any
folder. Closed al_analysis#2-15, hong2p#1 and #8, olfsysm#3. Open: hong2p#3 (one frame missing from the ThorImage data, and no way
to tell which).

## Data changed in `/mnt/d1/2p_data/analysis_intermediates`

- Deleted `trial_bounding_frames.yaml` of the 5 recordings in the first table. Those flies were not rerun.
- Runs of `reproducing.md` rewrote ROI and response caches, processed TIFFs and plots for the flies they cover.
- 2022-03-31/2: `al-analysis -t 2022-02-01 2022-03-31/2` corrected the odors and frames after `kiwi_ramps` in the combined movie's
  `trial_frames_and_odors.json` (they were 1796 frames too early).

Backup: `/mnt/tensor/Tom/backups/al_analysis_outputs/2026-12-31_0905_before_timing_fix/`, with checksums. It has output tables,
timing files, response caches, and `full_rois.p` / `best_plane_rois.p` for the pebbled flies. The latter two were not backed up for
the GH146 6f flies before being remade.

## Left

- The 4 wrong timing files from 2022-02 and 2022-03 are still there: 2022-02-07/1 `glomeruli_diagnostics`, 2022-02-08/2
  `kiwi_ea_eb_only`, 2022-03-01/1 and 2022-03-15/2 `glomeruli_diagnostics`. No table found uses them.
- 2022-11-30/1 `megamat` still has `FAILING_assign_frames`, so needs `-r` if ever rerun. `trial_frames_and_odors.json` beside the 5
  deleted files has the old timing until rerun with `-i json`.
- 2022-02-04/1: its combined dF/F was not remade, as the fly is excluded in the Google Sheet.
- Not copied to tensor. Remy does not need the new GH146 table, as she does
  not use that data.
- Six two-channel recordings have no timing file, but could now get one: 2021-06-24/2 (3), 2021-07-21/2 `but_and_ace` and
  `eh_and_1h`, 2023-04-26/1 `diagnostics1`.
- Flies that are not registered yet need suite2p, which is not in the Python 3.14 requirements.
