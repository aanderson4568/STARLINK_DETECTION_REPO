"""Full decoder output (cell ID, SSS, MIB, subframes, SIB1 fields, RSRP/SNR) for one moment of a recording.

Cuts a 70 ms slice out of a long .cs8 recording at the time you give, runs decode.py on it,
prints everything, and deletes the slice.

Run:  python decode_at.py <recording.cs8> 20:15:13      a UTC time on the recording's day
      python decode_at.py <recording.cs8> 30            seconds after the recording started

Example (Tuesday 10 Nov 2026, STARLINK-11609):
      python decode_at.py C:\\Users\\avala\\OneDrive\\Desktop\\d2c_20261110_201513.cs8 20:15:13

The recording's .json must sit next to it, or in out/starlink/ with the same name.
"""

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SLICE_MS = 70.0           # what decode.py needs: 4 LTE frames + margin


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cs8 = Path(sys.argv[1])
    meta_path = next((p for p in (cs8.with_suffix(".json"), HERE / "out" / "starlink" / (cs8.stem + ".json"))
                      if p.exists()), None)
    if meta_path is None:
        sys.exit("Can't find %s.json next to the recording or in out/starlink/" % cs8.stem)
    meta = json.loads(meta_path.read_text())
    fs = meta["sample_rate_hz"]
    start = dt.datetime.fromisoformat(meta["start_utc"])
    raw = np.memmap(cs8, dtype=np.int8, mode="r")
    total_s = len(raw) / 2 / fs

    when = sys.argv[2]
    if ":" in when:            # a clock time (UTC) on the recording's day
        h, m, s = (when.split(":") + ["0"])[:3]
        target = start.replace(hour=int(h), minute=int(m), second=0, microsecond=0) + dt.timedelta(seconds=float(s))
        t = (target - start).total_seconds()
    else:                      # seconds after the start
        t = float(when)
    if -1 < t < 0:             # the recording starts part-way through a second (e.g. 20:15:13.29)
        t = 0.0
    if not 0 <= t <= total_s - SLICE_MS / 1000:
        sys.exit("That time is outside the recording: it covers %s to %s UTC (0 to %.0f s)"
                 % (start.strftime("%H:%M:%S"), (start + dt.timedelta(seconds=total_s)).strftime("%H:%M:%S"), total_s))

    n = int(SLICE_MS / 1000 * fs)
    i = int(t * fs) * 2
    iq = raw[i:i + 2 * n].astype(np.float32) / 128.0
    tmp = HERE / "out" / "_decode_at_slice.cf32"
    tmp.parent.mkdir(exist_ok=True)
    (iq[0::2] + 1j * iq[1::2]).astype(np.complex64).tofile(tmp)
    slice_utc = start + dt.timedelta(seconds=t)
    tmp.with_suffix(".json").write_text(json.dumps({**meta, "n_samples": n, "start_utc": slice_utc.isoformat()}))
    print("Recording %s, %.1f s in = %s UTC\n" % (cs8.name, t, slice_utc.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
    try:
        subprocess.run([sys.executable, str(HERE / "decode.py"), str(tmp)], cwd=HERE)
    finally:
        tmp.unlink(missing_ok=True)
        tmp.with_suffix(".json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
