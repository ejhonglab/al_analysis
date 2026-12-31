"""Runs `al-analysis` (`al_analysis.al_analysis.main`) for `test_characterize_al.py`.

Run in a subprocess (one per `al-analysis` run), since `main` keeps state in module
globals (lists of per-recording outputs, the driver/indicator combination, ...), so
two runs in one process would not be independent.

Usage (the environment must already point hong2p at the test data tree, via
HONG2P_DATA / HONG2P_FAST_DATA, and XDG_DATA_HOME at a temp dir, so hong2p's odor
abbreviation cache is not read from / written to the user's):
```
python test/al_cli_driver.py <gsheet-json> [al-analysis CLI args...]
```
`<gsheet-json>` is a JSON list of dicts with the metadata Google Sheet columns for each
fly (date, fly, driver, indicator, side, ...), used in place of the Google Sheet (which
needs network access and a link file).

The current directory should be the output directory (`al-analysis` writes outputs
under `<driver>_<indicator>/` relative to it).

Patches applied, for a host without some inputs (none of which change outputs of a working
run):
- `do_register_all_fly_recordings_together` and `do_convert_raw_to_tiff` are set False
  (module-level switches), so suite2p registration and the raw -> TIFF conversion are
  not run. The test provides motion corrected TIFFs from the NAS instead.

If AL_ANALYSIS_DATA_AUDIT is set, the data audit from `test/conftest.py` is installed
here too, with the test ID from `AL_ANALYSIS_DATA_AUDIT_TEST`.
"""

import json
import os
from pathlib import Path
import sys


def main():
    gsheet_json = Path(sys.argv[1])
    cli_args = sys.argv[2:]

    if os.environ.get('AL_ANALYSIS_DATA_AUDIT'):
        # (this file's directory is sys.path[0] when run as a script)
        import conftest
        conftest.pytest_configure(None)
        conftest._audit_state['current'] = os.environ.get(
            'AL_ANALYSIS_DATA_AUDIT_TEST', '<al_cli_driver>'
        )

    import matplotlib
    matplotlib.use('agg')

    import pandas as pd

    import al_analysis.al_analysis as ala
    from al_analysis import al_util

    rows = json.loads(gsheet_json.read_text())

    def get_gsheet_metadata() -> pd.DataFrame:
        df = pd.DataFrame(rows)
        df['date'] = pd.to_datetime(df['date'])
        return df.set_index(['date', 'fly'], verify_integrity=True)

    ala.get_gsheet_metadata = get_gsheet_metadata
    al_util.get_gsheet_metadata = get_gsheet_metadata

    ala.do_register_all_fly_recordings_together = False
    ala.do_convert_raw_to_tiff = False

    sys.argv = ['al-analysis'] + cli_args
    ala.main()


if __name__ == '__main__':
    main()
