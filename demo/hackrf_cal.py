"""Find the HackRF calibration that matches a recording, so its readings can be shown in dBm.

    dBm = 10*log10(power as a fraction of the HackRF's full scale) + offset_db

An offset is only valid for the HackRF gains (RF amp, LNA, VGA) and frequency it was made at.
Calibrations are the out/hackrf_check_<setup>.json files from check_hackrf_power.py (Pluto
reference, FieldFox-checked) and the older out/hackrf_cal.json from calibrate_hackrf.py.
"""

import json
from pathlib import Path

OUT_DIR = Path(__file__).parent / "out"
FREQ_TOL_HZ = 5e6        # the HackRF's gain barely changes over a few MHz (1990-1995 MHz is one band)


def gains(d):
    """(RF amp, LNA, VGA) as the HackRF applies them. Older files without them used amp off, LNA 24, VGA 20."""
    return (bool(d.get("hackrf_amp", False)), int(d.get("hackrf_lna", 24)) // 8 * 8,
            int(d.get("hackrf_vga", 20)) // 2 * 2)


def find(meta, out_dir=OUT_DIR):
    """The calibration for a recording's .json metadata. Returns (cal, None), or (None, why not)."""
    cals = []
    # Look next to the recording and in out/ (field recordings live in out/starlink/)
    for p in sorted({*Path(out_dir).glob("hackrf_c*.json"), *OUT_DIR.glob("hackrf_c*.json")}):
        d = json.loads(p.read_text())
        if "offset_db" in d:                   # skip the recordings' own .json files
            cals.append(d)
    if not cals:
        return None, "no calibration yet -- run check_hackrf_power.py"
    fc = meta.get("center_frequency_hz")
    same_gains = [c for c in cals if gains(c) == gains(meta)]
    near = [c for c in same_gains if fc is None or abs(c["rx_freq_hz"] - fc) <= FREQ_TOL_HZ]
    if near:
        return max(near, key=lambda c: c["made"]), None          # newest
    amp, lna, vga = gains(meta)
    setting = "amp %s / LNA %d / VGA %d" % ("on" if amp else "off", lna, vga)
    if same_gains:
        return None, "calibrated with %s, but not near %.1f MHz" % (setting, fc / 1e6)
    return None, "no calibration for HackRF %s -- add it to SETUPS in check_hackrf_power.py" % setting
