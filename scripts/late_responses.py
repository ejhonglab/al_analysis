#!/usr/bin/env python3
"""
Measures what happens after the odor pulse, for `late_responses.md`.

Needs a checkout of ejhonglab/hong-data (and its requirements), as traces are extracted with
its `app/extract.py`, which matches al_analysis. On hal, both steps can be run in its Docker
image. First save the traces of each fly (this reads the movies, so is slow. flies can be
split across several processes):

    late_responses.py traces <hong-data> <trace-dir> <2p_data> 2023-04-22/2 [...]

Then print the numbers in the note, from all the flies in <trace-dir>:

    late_responses.py analyze <hong-data> <trace-dir>

The note used the 29 flies in `FLIES` (the default for `traces`).
"""

import argparse
from collections import defaultdict
import pickle
from pathlib import Path
import re
import sys

import numpy as np
from scipy import stats


FLIES = (
    '2023-04-22/2 2023-04-22/3 2023-04-26/2 2023-04-26/3 2023-05-08/1 2023-05-08/3 '
    '2023-05-09/1 2023-05-10/1 2023-06-22/1 2023-06-22/2 2023-06-23/1 2023-06-23/2 '
    '2023-06-24/1 2023-11-19/1 2023-11-21/1 2023-11-21/2 2023-11-21/3 2023-11-29/3 '
    '2024-01-05/1 2024-01-05/4 2024-09-03/1 2024-09-04/1 2024-09-11/1 2024-09-12/1 '
    '2024-09-12/2 2024-09-25/1 2024-09-29/1 2024-10-01/1 2024-10-01/2'
).split()

# Names of single glomeruli (rather than e.g. '?' or 'DM2+DM5')
GLOMERULUS = re.compile(r'^(D|V|DA|DC|DL|DM|DP|VA|VC|VL|VM)\d*[a-z]?(\d)?[a-z]*$')

# A late event is a dF/F of at least this size after the pulse. "Quiet" is having none
# during it, and "silent" is staying under SILENT during it.
EVENT = 0.3
SILENT = 0.15

MIN_FLIES = 6
FDR = 0.05


def save_traces(extract, movies, data_dir, trace_dir, flies):
    """Saves trace of each ROI (in each plane) for all recordings of each fly."""
    for fly in flies:
        analysis_dir = data_dir / 'analysis_intermediates' / fly
        recordings = []
        for r in extract.recordings(analysis_dir):
            roiset = extract.own_roiset(r['dir'], analysis_dir)
            if roiset is None:
                continue

            try:
                movie = movies.open_movie(r['movie'])
                s = movie.shape
                rois = extract.read_rois(roiset, (s['z'], s['y'], s['x']), lambda x: None)
                window = extract.window(data_dir / 'raw_data' / fly / r['name'],
                    extract.WINDOW, [data_dir / 'stimulus_data_files']
                )
                recordings.append(dict(name=r['name'], names=[x['name'] for x in rois],
                    trials=extract.read_trials(r['trials']), w=window,
                    tr=extract.plane_traces(movie, rois)
                ))
            except Exception as err:
                print(f'{fly}/{r["name"]}: skipped. {type(err).__name__}: {err}')

        path = trace_dir / f'{fly.replace("/", "_")}.pkl'
        path.write_bytes(pickle.dumps(recordings))
        print(f'{fly}: {len(recordings)} recordings', flush=True)


def load_recordings(extract, trace_dir):
    """Yields (fly, panel, glomeruli, odors, dff, pre_noise, n_during, volume_s).

    `dff` is of shape (trials, volumes from odor onset, glomeruli), with each glomerulus
    from its best plane in the recording. The first `n_during` volumes cover the pulse.
    `pre_noise` is the SD of each glomerulus' dF/F before odors.
    """
    for path in sorted(trace_dir.glob('*.pkl')):
        for r in pickle.loads(path.read_bytes()):
            trials = r['trials']
            names = r['names']
            n_during = r['w']['volumes']

            quality = extract.quality(extract.responses(r['tr'], trials))
            best = [
                i for i in extract.best_planes(names, quality) if GLOMERULUS.match(names[i])
            ]
            traces = r['tr'][:, best]

            n = min(t['end'] + 1 - t['onset'] for t in trials)
            if n <= n_during + 2:
                continue

            dff = []
            pre_vars = []
            for t in trials:
                pre = traces[t['start']:t['onset']]
                f0 = pre.mean(axis=0)
                dff.append((traces[t['onset']:(t['onset'] + n)] - f0) / f0)
                if len(pre) > 1:
                    pre_vars.append(((pre - f0) / f0).var(axis=0, ddof=1))

            odors = np.array([
                ' + '.join(
                    extract.odor_str(o) if isinstance(o, dict) else str(o)
                    for o in t['odors']
                ) for t in trials
            ])
            panel = re.sub(r'[_\d]*(_redo)?$', '', r['name'])
            yield (path.stem, panel, [names[i] for i in best], odors, np.array(dff),
                np.sqrt(np.mean(pre_vars, axis=0)), n_during, r['w']['volume_s']
            )


def analyze(extract, trace_dir):
    noise = []
    event_rate = []
    # [n both trials have a late event, n either (counting both twice), n compared]
    pairs = {'same odor': np.zeros(3), 'different odors': np.zeros(3)}
    n_by_time = defaultdict(int)
    n_events_by_time = defaultdict(int)
    # of each trial: summed response of all glomeruli, and mean late dF/F of silent ones
    total_response = []
    silent_late = []
    # (panel, odor, glomerulus) -> fly -> (mean during, mean late, dF/F every 2s)
    means = defaultdict(dict)

    for fly, panel, gloms, odors, dff, pre_noise, n_during, volume_s in load_recordings(
        extract, trace_dir):

        late = dff[:, n_during:]
        max_during = np.abs(dff[:, :n_during]).max(axis=1)
        max_late = np.abs(late).max(axis=1)
        event = max_late > EVENT

        noise.extend(pre_noise)
        event_rate.extend((event & (max_during < 0.8 * max_late)).mean(axis=0))

        silent = max_during < SILENT
        for i in range(1, dff.shape[1]):
            time_bin = int(i * volume_s // 3) * 3
            n_by_time[time_bin] += silent.sum()
            n_events_by_time[time_bin] += (np.abs(dff[:, i]) > EVENT)[silent].sum()

        # Only where neither has a response during the pulse, to not select for noisy
        # glomeruli by that.
        quiet = max_during < EVENT
        for i in range(len(odors)):
            for j in range(i + 1, len(odors)):
                w = quiet[i] & quiet[j]
                a, b = event[i][w], event[j][w]
                pairs['same odor' if odors[i] == odors[j] else 'different odors'] += [
                    (a & b).sum(), a.sum() + b.sum(), w.sum()
                ]

        total = np.maximum(dff[:, :n_during].max(axis=1), 0).sum(axis=1) / len(gloms)
        for i in range(len(odors)):
            if silent[i].sum() > 3:
                total_response.append(total[i])
                silent_late.append(late[i][:, silent[i]].mean())

        n = dff.shape[1]
        for odor in dict.fromkeys(odors):
            m = odors == odor
            for i, glom in enumerate(gloms):
                trace = None
                if n * volume_s > 20:
                    trace = [
                        dff[m][:, min(n - 1, int(s / volume_s)), i].mean()
                        for s in range(0, 20, 2)
                    ]
                means[(panel, odor, glom)][fly] = (
                    dff[m][:, :n_during, i].mean(), late[m][:, :, i].mean(), trace
                )

    print('Single late peaks')
    noise, event_rate = np.array(noise), np.array(event_rate)
    edges = np.quantile(noise, np.linspace(0, 1, 6))
    rates = [
        event_rate[(noise >= lo) & (noise <= hi)].mean() for lo, hi in zip(edges, edges[1:])
    ]
    print('  % of trials, by fifth of noise before odors:', np.round(100 * np.array(rates), 1))
    for name, (n_both, n_events, n) in pairs.items():
        rate = n_events / 2 / n
        print(f'  {name}: {n_both / n / rate:.1%} if in the other trial ({rate:.1%} overall)')

    print('  % of volumes, by s after onset, if silent during pulse:', {
        s: round(float(100 * n_events_by_time[s] / n), 2) for s, n in sorted(n_by_time.items())
        if n > 5000
    })

    total_response, silent_late = np.array(total_response), np.array(silent_late)
    lo, hi = np.quantile(total_response, [0.2, 0.8])
    print('Mean late dF/F of silent glomeruli, in fifth of trials with strongest / weakest '
        f'total response: {silent_late[total_response > hi].mean():.3f} / '
        f'{silent_late[total_response < lo].mean():.3f}'
    )

    rows = []
    for key, by_fly in means.items():
        if len(by_fly) < MIN_FLIES:
            continue

        during, late = np.array([x[:2] for x in by_fly.values()]).T
        n_same_sign = (np.sign(late) == np.sign(late.mean())).sum()
        traces = [x[2] for x in by_fly.values() if x[2] is not None]
        rows.append((stats.ttest_1samp(late, 0).pvalue, key, during.mean(), late.mean(),
            n_same_sign, len(by_fly), np.mean(traces, axis=0) if traces else None
        ))

    # Benjamini-Hochberg
    p = np.sort([x[0] for x in rows])
    below = p <= FDR * np.arange(1, len(p) + 1) / len(p)
    cutoff = p[below].max() if below.any() else -1
    rows = [x for x in rows if x[0] <= cutoff]
    print(f'{len(rows)} of {len(p)} odor-glomerulus pairs have a late mean different from 0: '
        f'{sum(x[3] > 0 for x in rows)} above and {sum(x[3] < 0 for x in rows)} below'
    )
    print('panel, odor, glomerulus: mean during pulse, mean late, flies with same sign, and '
        'dF/F at 0, 2, ... 18 s'
    )
    for _, key, during, late, n_same, n, trace in sorted(rows, key=lambda x: -x[3]):
        trace = '' if trace is None else ' '.join(f'{x:.2f}' for x in trace)
        print(f'  {", ".join(key)}: {during:.2f}, {late:.3f}, {n_same} of {n}, {trace}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('step', choices=('traces', 'analyze'))
    parser.add_argument('hong_data', type=Path, help='checkout of ejhonglab/hong-data')
    parser.add_argument('trace_dir', type=Path)
    parser.add_argument('data_dir', type=Path, nargs='?',
        help='2p_data directory (only for traces)'
    )
    parser.add_argument('flies', nargs='*', default=FLIES, help='as <date>/<fly_num>')
    args = parser.parse_args()

    sys.path.insert(0, str(args.hong_data))
    from app import extract, movies

    if args.step == 'traces':
        if args.data_dir is None:
            parser.error('traces needs data_dir')

        save_traces(extract, movies, args.data_dir, args.trace_dir, args.flies or FLIES)
    else:
        analyze(extract, args.trace_dir)


if __name__ == '__main__':
    main()
