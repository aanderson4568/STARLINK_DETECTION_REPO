"""RECEIVE ONLY: record the Starlink D2C channel with the HackRF and check each recording.

Nothing here transmits; the Pluto is never used. Do NOT use lte_send.py with an antenna
attached: it transmits.

Records short chunks over and over, time-stamps each one, runs decode.py on it and prints
one line. Stop with Ctrl+C. Everything is kept in out/starlink/ with a log.csv.

What counts as a detection: the MIB passing its CRC. A cell ID on its own means nothing,
because the search always reports its best match, even on pure noise.

Run:  python starlink_record.py            keep recording until Ctrl+C
      python starlink_record.py --once     one recording, to check the setup
      python starlink_record.py --check f  run the check on an existing .cf32 file
"""

import csv
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import hackrf_rx

# ---------------------------------------------------------------- SETTINGS: edit these
FREQ_HZ = 1992.5e6        # centre of the Starlink D2C channel (1990-1995 MHz)
CHUNK_MS = 1000.0         # length of each recording: 61 MB per second of recording
HACKRF_AMP = False        #   14db with an external LNA, keep the HackRF's own amp off at first
HACKRF_LNA = 32           # 0-40 in steps of 8    // IF GAIN
HACKRF_VGA = 30           # 0-62 in steps of 2       //default 16     
ANTENNA_POWER = False     # True = 3.3 V up the coax. ONLY if your LNA is powered that way
MIN_FREE_GB = 5.0         # stop recording before the disk fills up
# ---------------------------------------------------------------------------------------

HERE = Path(__file__).parent
OUT_DIR = HERE / "out" / "starlink"
LOG_FIELDS = ["utc", "file", "biggest_sample", "power_dbfs", "mib_decoded", "pci", "offset_khz",
              "sss_match", "sfn", "sib1_crc", "enb", "tac", "plmn"]


def grab(pattern, text, default=""):
    m = re.search(pattern, text, re.M)
    return m.group(1) if m else default


def check(path):
    """Level check + decode.py on one recording. Returns a dict of what was found."""
    x = np.fromfile(path, dtype=np.complex64)
    if len(x) == 0:
        return {"error": "empty recording -- is the HackRF connected, or busy with another program?"}
    biggest = float(max(np.abs(x.real).max(), np.abs(x.imag).max()))
    power = 10 * np.log10(float(np.mean(np.abs(x - x.mean()) ** 2)) + 1e-20)
    out = subprocess.run([sys.executable, str(HERE / "decode.py"), str(path)], capture_output=True,
                         text=True, cwd=HERE).stdout
    mib = "bandwidth" in out
    return {"biggest_sample": round(biggest, 3), "power_dbfs": round(power, 1), "mib_decoded": mib,
            "pci": grab(r"cell ID \(PCI\)\s+(\d+)", out) if mib else "",
            "offset_khz": grab(r"frequency offset\s+([+-][\d.]+) kHz", out) if mib else "",
            "sss_match": grab(r"SSS match\s+([\d.]+)", out) if mib else "",
            "sfn": grab(r"frame number \(SFN\)\s+(.+)$", out) if mib else "",
            "sib1_crc": ("PASS" if re.search(r"65535.*PASS", out) else
                         "fail" if re.search(r"65535", out) else "") if mib else "",
            "enb": grab(r"SIB1 fields:.*= eNB (\d+)", out) if mib else "",
            "tac": grab(r"SIB1 fields:.*\| TAC (\d+)", out) if mib else "",
            "plmn": grab(r"SIB1 fields: network IDs (.+?) \|", out) if mib else ""}


def report(r):
    if "error" in r:
        return "ERROR: " + r["error"]
    line = "biggest %.2f, power %.1f dBFS" % (r["biggest_sample"], r["power_dbfs"])
    if r["biggest_sample"] > 0.9:
        line += "  [CLIPPING: lower the gain]"
    if r["mib_decoded"]:
        line += "\n   *** LTE CELL FOUND: PCI %s, offset %s kHz, SSS %s, SFN %s%s" % (
            r["pci"], r["offset_khz"], r["sss_match"], r["sfn"],
            ", SIB1 " + r["sib1_crc"] if r["sib1_crc"] else "")
        if r.get("enb"):
            line += "\n       network %s, TAC %s, eNB %s" % (r.get("plmn", ""), r["tac"], r["enb"])
            if "310-830" in r.get("plmn", ""):     # T-Mobile: for Starlink D2C, eNB ID = satellite number
                line += " -> check STARLINK-%s was overhead" % r["enb"]
    else:
        line += "  | no cell"
    return line


def main():
    if "--check" in sys.argv:
        print(report(check(sys.argv[sys.argv.index("--check") + 1])))
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "log.csv"
    new_log = not log_path.exists()
    print("RECEIVE ONLY. %.3f MHz, HackRF amp %s / LNA %d / VGA %d, antenna power %s. Ctrl+C to stop."
          % (FREQ_HZ / 1e6, "on" if HACKRF_AMP else "off", HACKRF_LNA, HACKRF_VGA,
             "ON" if ANTENNA_POWER else "off"))
    with open(log_path, "a", newline="") as f:
        log = csv.DictWriter(f, LOG_FIELDS)
        if new_log:
            log.writeheader()
        while True:
            if shutil.disk_usage(OUT_DIR).free / 1e9 < MIN_FREE_GB:
                print("Stopping: less than %.0f GB free on the disk." % MIN_FREE_GB)
                return
            now = dt.datetime.now(dt.timezone.utc)
            path = OUT_DIR / now.strftime("d2c_%Y%m%d_%H%M%S")
            rx = hackrf_rx.capture(path, FREQ_HZ, CHUNK_MS, lna=HACKRF_LNA, vga=HACKRF_VGA, amp=HACKRF_AMP,
                                   antenna_power=ANTENNA_POWER)
            meta_path = rx.with_suffix(".json")
            meta = json.loads(meta_path.read_text())
            meta.update(utc=now.isoformat(), hackrf_amp=HACKRF_AMP, hackrf_lna=HACKRF_LNA, hackrf_vga=HACKRF_VGA,
                        antenna_power=ANTENNA_POWER, external_lna=True)
            meta_path.write_text(json.dumps(meta, indent=2))
            r = check(rx)
            print(now.strftime("%H:%M:%S UTC  ") + report(r), flush=True)
            if "error" not in r:
                log.writerow({"utc": now.isoformat(), "file": rx.name, **r})
                f.flush()
            if "--once" in sys.argv:
                return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Recordings and log.csv are in out/starlink/")
