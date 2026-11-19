"""Check the Pluto's dBm against a FieldFox: send the LTE waveform at known powers and compare.

source.pluto_atten_for() claims a power in dBm (see PLUTO_CAL_POINTS_DB in source.py). This sends
the same LTE file lte_send.py uses, at each power in LEVELS_DBM, and holds it until you have read
the FieldFox. Type in what it shows; at the end it prints the error and the calibration point to
add to PLUTO_CAL_POINTS_DB for this frequency.

Setup:
  1. Cable from the Pluto's TX port to the FieldFox's RF IN (the same cable you'll use later,
     so its loss is included, like the 2950 MHz point).
  2. FieldFox in SA mode: center FREQ_HZ, span 10 MHz, Measure -> Channel Power,
     integration bandwidth 4.5 MHz (the LTE signal is 25 RB x 180 kHz = 4.5 MHz wide),
     averaging on (10 or more) -- the waveform has quiet and busy parts within each 10 ms frame.
  3. Run:  python pluto/check_pluto_power.py

One step at a time instead (e.g. driven from another terminal):
  python pluto/check_pluto_power.py start -30   sends LTE at -30 dBm and keeps sending until stopped
  python pluto/check_pluto_power.py level -50   changes the power of the running transmission
  python pluto/check_pluto_power.py off         switches the Pluto off
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # the main project folder (this file is in pluto/)
sys.path.insert(0, str(ROOT))                    # so source.py, hackrf_rx.py ... are found there

import numpy as np

import source

# ---------------------------------------------------------------- SETTINGS: edit these
PLUTO_URI = "auto"
FREQ_HZ = 1992.5e6                       # CABLE ONLY (licensed band)
LTE_FILE = ROOT / "out" / "lte_matlab.cf32"
LEVELS_DBM = [-30.0, -50.0, -70.0]       # powers to check (this waveform: about -106 to -16 dBm here)
# ---------------------------------------------------------------------------------------


def main():
    pluto_uri = source.resolve_pluto_uri(PLUTO_URI)
    print("Pluto: %s" % pluto_uri)
    print("Current correction at %.1f MHz: %+.2f dB (from PLUTO_CAL_POINTS_DB)"
          % (FREQ_HZ / 1e6, source.pluto_cal_offset_db(FREQ_HZ)))

    results = []   # (asked dBm, measured dBm)
    tx = None
    try:
        for i, dbm in enumerate(LEVELS_DBM):
            atten = source.pluto_atten_for(dbm, FREQ_HZ, LTE_FILE)
            claimed = source.pluto_tx_dbm(FREQ_HZ, atten, LTE_FILE)   # after 0.25 dB rounding
            if tx is None:
                source.configure_pluto_tx(pluto_uri, FREQ_HZ, atten_db=atten)
                tx = source.start_pluto_tx_stream(LTE_FILE, pluto_uri)
            else:
                source.set_pluto_atten(pluto_uri, atten)
            print("\n[%d/%d] Sending LTE at %.2f dBm (attenuation %g dB)" % (i + 1, len(LEVELS_DBM), claimed, atten))
            text = input("  FieldFox channel power in dBm (blank = skip): ").strip().lower().replace("dbm", "")
            if text:
                results.append((claimed, float(text)))
    finally:
        if tx is not None:
            source.stop_pluto_tx(tx)    # always switch the Pluto off
    print("\nPluto off.")

    if not results:
        return
    print("\n  claimed    measured   error")
    for claimed, measured in results:
        print("  %7.2f    %7.2f    %+5.2f dB" % (claimed, measured, measured - claimed))
    errors = [m - c for c, m in results]
    mean_err = float(np.mean(errors))
    print("Mean error %+.2f dB, spread %.2f dB across levels%s"
          % (mean_err, max(errors) - min(errors),
             " (attenuator linear)" if max(errors) - min(errors) <= 1.0 else " -- larger than expected"))
    if abs(mean_err) <= 1.0:
        print("Within 1 dB: the claimed dBm is good at %.1f MHz." % (FREQ_HZ / 1e6))
    print("To pin it down, add this to PLUTO_CAL_POINTS_DB in source.py:")
    print("    (%.1f, %.1f),     # LTE 4.5 MHz channel power, claimed -> measured: %s"
          % (FREQ_HZ / 1e6, source.pluto_cal_offset_db(FREQ_HZ) + mean_err,
             ", ".join("%.1f -> %.1f" % r for r in results)))


def step(command, dbm=None):
    """One step of the check, for driving it from outside (see the module docstring)."""
    try:
        pluto_uri = source.resolve_pluto_uri(PLUTO_URI)
    except RuntimeError:
        # While "start" is streaming over USB the Pluto drops out of the USB scan,
        # but its network address still reaches the same radio.
        pluto_uri = "ip:192.168.2.3"
    if command == "off":
        subprocess.run(["taskkill", "/F", "/IM", "iio_writedev.exe"], capture_output=True)
        source._iio_attr(pluto_uri, 30000, "-o", "-c", "ad9361-phy", "altvoltage1", "powerdown", "1")
        print("Pluto off.", flush=True)
        return
    atten = source.pluto_atten_for(dbm, FREQ_HZ, LTE_FILE)
    claimed = source.pluto_tx_dbm(FREQ_HZ, atten, LTE_FILE)
    if command == "level":
        source.set_pluto_atten(pluto_uri, atten)
        print("Sending LTE at %.2f dBm (attenuation %g dB)" % (claimed, atten), flush=True)
        return
    source.configure_pluto_tx(pluto_uri, FREQ_HZ, atten_db=atten)
    tx = source.start_pluto_tx_stream(LTE_FILE, pluto_uri)
    print("Sending LTE at %.2f dBm (attenuation %g dB) at %.1f MHz -- running until stopped"
          % (claimed, atten, FREQ_HZ / 1e6), flush=True)
    try:
        while tx.poll() is None:
            time.sleep(1)
    finally:
        source.stop_pluto_tx(tx)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        step(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        main()
