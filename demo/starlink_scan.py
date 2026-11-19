"""Decode a long recording from starlink_capture.py, one slice at a time.

Every STEP_S seconds it cuts a short slice (enough for decode.py: 5 LTE frames + margin),
runs the decoder on it, and logs what it found with the slice's UTC time. Detections are
the slices where the MIB passed its CRC.

Run:  python starlink_scan.py out/starlink/d2c_20261108_190000.cs8
      python starlink_scan.py <file> 5      (scan every 5 s instead of every STEP_S)
      python starlink_scan.py <file> 5 --no-plot

When the scan is done it opens lte_plot.py (waterfall + spectrum, with a slider) on the
recording, at the first slice where a cell was found (or at the start if none was).

Each slice takes ~10-20 s to decode, so an hour of recording at STEP_S = 10 is ~360 slices,
roughly 1-2 hours. Results go to <file>_scan.csv as they come in.
"""

import csv
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from starlink_record import check, report

STEP_S = 10.0             # look at one slice every this many seconds of recording
SLICE_MS = 70.0           # slice length (decode.py needs 50 ms)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cs8 = Path(args[0])
    step = float(args[1]) if len(args) > 1 else STEP_S
    meta = json.loads(cs8.with_suffix(".json").read_text())
    fs = meta["sample_rate_hz"]
    start = dt.datetime.fromisoformat(meta["start_utc"])
    raw = np.memmap(cs8, dtype=np.int8, mode="r")
    total_s = len(raw) / 2 / fs
    n_slice = int(SLICE_MS / 1000 * fs)
    tmp = cs8.parent / "_scan_slice.cf32"
    out_csv = cs8.with_name(cs8.stem + "_scan.csv")
    times = np.arange(0, total_s - SLICE_MS / 1000, step)
    print("%s: %.1f min recorded, scanning %d slices (every %g s) -> %s"
          % (cs8.name, total_s / 60, len(times), step, out_csv.name))
    found = 0
    first_hit = None
    with open(out_csv, "w", newline="") as f:
        fields = ["t_s", "utc", "biggest_sample", "power_dbfs", "mib_decoded", "pci", "offset_khz",
                  "sss_match", "sfn", "sib1_crc", "enb", "tac", "plmn"]
        log = csv.DictWriter(f, fields)
        log.writeheader()
        for t in times:
            i = int(t * fs) * 2
            iq = raw[i:i + 2 * n_slice].astype(np.float32) / 128.0
            (iq[0::2] + 1j * iq[1::2]).astype(np.complex64).tofile(tmp)
            slice_utc = (start + dt.timedelta(seconds=float(t))).isoformat()
            tmp.with_suffix(".json").write_text(json.dumps({**meta, "n_samples": n_slice, "start_utc": slice_utc}))
            r = check(tmp)
            utc = start + dt.timedelta(seconds=float(t))
            print("%7.1f s  %s UTC  %s" % (t, utc.strftime("%H:%M:%S"), report(r)), flush=True)
            if "error" not in r:
                log.writerow({"t_s": round(float(t), 2), "utc": utc.isoformat(), **r})
                f.flush()
                found += bool(r["mib_decoded"])
                if r["mib_decoded"] and first_hit is None:
                    first_hit = float(t)
    tmp.unlink(missing_ok=True)
    tmp.with_suffix(".json").unlink(missing_ok=True)
    print("Done: LTE cell (MIB) found in %d of %d slices. Results: %s" % (found, len(times), out_csv))

    if "--no-plot" not in sys.argv:
        at = first_hit if first_hit is not None else 0.0
        print("Opening the plot at %.1f s (%s) -- close the window to finish."
              % (at, "first cell found" if first_hit is not None else "no cell found, showing the start"))
        subprocess.run([sys.executable, str(Path(__file__).parent / "lte_plot.py"), str(cs8), str(at)])


if __name__ == "__main__":
    main()
