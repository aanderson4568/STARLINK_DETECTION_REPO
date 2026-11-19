"""RECEIVE ONLY: record with the HackRF, decode it, and plot it in dBm.

Nothing transmits; the Pluto is never used.

1. Records RECORD_S seconds (hackrf_rx.py, same recording steps as main.py's capture
   functions) at the CALIBRATED gains, saved as out/record_view.cf32 + .json
2. Runs decode.py on it (cell search, MIB, SIB1, RSRP in dBm)
3. Opens lte_plot.py: waterfall (time vs frequency) on top, spectrum below, with a slider,
   in dBm per 15 kHz

dBm only works at gains that were calibrated at this frequency (out/hackrf_check_*.json):
  amp on  / LNA 40 / VGA 30   "weak"   -- for weak signals; clips above about -70 dBm
  amp off / LNA 16 / VGA 16   "strong" -- for strong signals (about -30 to -70 dBm)
Any other gains, or an external LNA in front of the HackRF, and it falls back to dBFS.

Keep RECORD_S at 30 s or less: the whole recording is held in memory as .cf32
(61 MB per second). For longer recordings use starlink_capture.py + starlink_scan.py.

Run:  python record_view.py
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import hackrf_rx

# ---------------------------------------------------------------- SETTINGS: edit these
FREQ_HZ = 1992.5e6         # Starlink D2C channel centre
RECORD_S = 30.0            # seconds to record (30 s = 1.8 GB file)
HACKRF_AMP, HACKRF_LNA, HACKRF_VGA = True, 40, 30     # "weak" calibration (see above)
# ---------------------------------------------------------------------------------------

HERE = Path(__file__).parent
OUT = HERE / "out" / "record_view"


def main():
    OUT.parent.mkdir(exist_ok=True)
    print("RECEIVE ONLY. Recording %.0f s at %.3f MHz, HackRF amp %s / LNA %d / VGA %d..."
          % (RECORD_S, FREQ_HZ / 1e6, "on" if HACKRF_AMP else "off", HACKRF_LNA, HACKRF_VGA))
    t0 = time.time()
    cap = hackrf_rx.start_capture(OUT, FREQ_HZ, RECORD_S * 1000, amp=HACKRF_AMP, lna=HACKRF_LNA, vga=HACKRF_VGA)
    path = hackrf_rx.finish_capture(cap, timeout_s=RECORD_S + 30)
    # Save the gains with the recording, so decode.py and lte_plot.py find the matching calibration
    meta_path = Path(path).with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    meta.update(hackrf_amp=HACKRF_AMP, hackrf_lna=HACKRF_LNA, hackrf_vga=HACKRF_VGA)
    meta_path.write_text(json.dumps(meta, indent=2))
    print("Saved %s (took %.0f s)" % (path, time.time() - t0))

    print("\nDecoding (decode.py)...")
    subprocess.run([sys.executable, str(HERE / "decode.py"), str(path)], cwd=HERE)

    print("\nOpening the plot (waterfall + spectrum) -- close the window to finish.")
    subprocess.run([sys.executable, str(HERE / "lte_plot.py"), str(path)], cwd=HERE)


if __name__ == "__main__":
    main()
