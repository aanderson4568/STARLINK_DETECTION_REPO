"""RECEIVE ONLY: one long, continuous HackRF recording of the Starlink D2C channel.

Nothing here transmits; the Pluto is never used. (Never run lte_send.py with an antenna:
it transmits.)

1. A 1 s level check: warns if the HackRF is clipping or if the recording is empty.
2. One continuous recording for DURATION_MIN minutes, or until Ctrl+C, saved as raw 8-bit
   I/Q (.cs8, about 15 MB per second) plus a .json with the start time (UTC) and settings.
3. Decode it afterwards with starlink_scan.py.

Run:  python starlink_capture.py        record for DURATION_MIN minutes
      python starlink_capture.py 1      record for 1 minute (a quick test)
"""

import datetime as dt
import sys
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

import hackrf_rx

# ---------------------------------------------------------------- SETTINGS: edit these
DURATION_MIN = 3.0        # how long to record (minutes); Ctrl+C stops early and keeps the file
FREQ_HZ = 1992.5e6        # centre of the Starlink D2C channel (1990-1995 MHz)
SAMPLE_RATE_HZ = 7.68e6   # 5 MHz LTE
HACKRF_AMP = True         # Tuesday 10 Nov setting (best result). Turn off if the level check says CLIPPING
HACKRF_LNA = 40           # 0-40 in steps of 8
HACKRF_VGA = 30           # 0-62 in steps of 2
ANTENNA_POWER = False     # True = 3.3 V up the coax. ONLY if your LNA is powered that way
NOTE = ""                 # anything worth remembering: place, antenna, LNA model...
# ---------------------------------------------------------------------------------------

OUT_DIR = Path(__file__).parent / "out" / "starlink"
BYTES_PER_S = 2 * SAMPLE_RATE_HZ


def level_check():
    """1 s test recording: is anything arriving, and is it clipping?"""
    path = hackrf_rx.capture(OUT_DIR / "level_check", FREQ_HZ, 1000.0, sample_rate_hz=SAMPLE_RATE_HZ,
                             lna=HACKRF_LNA, vga=HACKRF_VGA, amp=HACKRF_AMP, antenna_power=ANTENNA_POWER)
    x = np.fromfile(path, dtype=np.complex64)
    if len(x) == 0:
        raise SystemExit("Level check recorded nothing -- is the HackRF plugged in and not used by another program?")
    biggest = float(max(np.abs(x.real).max(), np.abs(x.imag).max()))
    power = 10 * np.log10(float(np.mean(np.abs(x - x.mean()) ** 2)) + 1e-20)
    print("Level check: biggest sample %.2f of 1.0, power %.1f dBFS" % (biggest, power))
    if biggest > 0.9:
        print("  CLIPPING -- lower HACKRF_LNA (try 24, then 16) and run again.")
        return False
    if biggest < 0.02:
        print("  Very low level -- check the antenna/LNA connections and LNA power.")
    else:
        print("  OK.")
    return True


def main():
    global DURATION_MIN
    if len(sys.argv) > 1:
        DURATION_MIN = float(sys.argv[1])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    need_gb = DURATION_MIN * 60 * BYTES_PER_S / 1e9
    free_gb = shutil.disk_usage(OUT_DIR).free / 1e9
    print("RECEIVE ONLY. %.3f MHz, %g min, HackRF amp %s / LNA %d / VGA %d, antenna power %s"
          % (FREQ_HZ / 1e6, DURATION_MIN, "on" if HACKRF_AMP else "off", HACKRF_LNA, HACKRF_VGA,
             "ON" if ANTENNA_POWER else "off"))
    print("Needs %.0f GB, %.0f GB free." % (need_gb, free_gb))
    if need_gb > free_gb - 5:
        raise SystemExit("Not enough disk space -- shorten DURATION_MIN.")
    if not level_check():
        return

    start = dt.datetime.now(dt.timezone.utc)
    stem = OUT_DIR / start.strftime("d2c_%Y%m%d_%H%M%S")
    cs8 = stem.with_suffix(".cs8")
    meta = {"format": "cs8 (interleaved int8 I, Q; divide by 128)", "sample_rate_hz": SAMPLE_RATE_HZ,
            "center_frequency_hz": FREQ_HZ, "start_utc": start.isoformat(), "hackrf_amp": HACKRF_AMP,
            "hackrf_lna": HACKRF_LNA, "hackrf_vga": HACKRF_VGA, "antenna_power": ANTENNA_POWER,
            "external_lna": True, "note": NOTE}
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    n = int(DURATION_MIN * 60 * SAMPLE_RATE_HZ)
    cmd = ["hackrf_transfer", "-r", str(cs8), "-f", str(int(FREQ_HZ)), "-s", str(int(SAMPLE_RATE_HZ)),
           "-a", "1" if HACKRF_AMP else "0", "-l", str(HACKRF_LNA // 8 * 8), "-g", str(HACKRF_VGA // 2 * 2),
           "-p", "1" if ANTENNA_POWER else "0", "-n", str(n)]
    print("Recording to %s  (started %s UTC). Ctrl+C to stop early." % (cs8.name, start.strftime("%H:%M:%S")))
    # hackrf_transfer prints a status line every second. Send it to a log file: a pipe that
    # nobody reads fills up and freezes the recording. The log also shows any dropped samples.
    log = open(stem.with_suffix(".log"), "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    last_size = 0
    try:
        while proc.poll() is None:
            time.sleep(10)
            size = cs8.stat().st_size if cs8.exists() else 0
            rate = (size - last_size) / 10 / 1e6
            last_size = size
            print("  %5.1f min  %6.2f GB  (%.1f MB/s%s)" % ((time.time() - t0) / 60, size / 1e9, rate,
                  "" if rate > 0.9 * BYTES_PER_S / 1e6 or proc.poll() is not None else "  -- SLOWER THAN EXPECTED, samples may be dropping"),
                  flush=True)
    except KeyboardInterrupt:
        print("\nStopping...")
        proc.terminate()
    proc.wait()
    log.close()
    seconds = cs8.stat().st_size / BYTES_PER_S if cs8.exists() else 0
    meta["duration_s"] = round(seconds, 1)
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("Saved %.1f minutes of recording: %s" % (seconds / 60, cs8))
    print("Decode it later with:  python starlink_scan.py %s" % cs8.relative_to(Path(__file__).parent))


if __name__ == "__main__":
    main()
