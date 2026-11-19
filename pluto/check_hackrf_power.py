"""Check the HackRF's dBm readings against the Pluto, the same three levels as check_pluto_power.py.

The Pluto's output in dBm is checked on a FieldFox (PLUTO_CAL_POINTS_DB in source.py), so it can
stand in for the signal generator. This sends the LTE waveform at each power in LEVELS_DBM, records
it with the HackRF, and measures channel power over the same 4.5 MHz the FieldFox used:

  1. a recording with the Pluto off -> the HackRF's own noise, subtracted from every reading
  2. CAL_DBM (the middle level)      -> the HackRF offset: dBm = reading (dB full scale) + offset
  3. the other levels                -> independent checks of that offset (is the HackRF linear?)

Setup: cable from the Pluto's TX port to the HackRF's ANTENNA port (no antennas -- licensed band).
Run:  python pluto/check_hackrf_power.py          (strong-signal gains, -30 / -50 / -70 dBm)
      python pluto/check_hackrf_power.py weak     (lte_send.py's weak-signal gains, -75 / -90 / -105 dBm)
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # the main project folder (this file is in pluto/)
sys.path.insert(0, str(ROOT))                    # so source.py, hackrf_rx.py ... are found there

import numpy as np

import hackrf_rx
import source

# ---------------------------------------------------------------- SETTINGS: edit these
PLUTO_URI = "auto"
PLUTO_IP_URI = "ip:192.168.2.3"          # used to change power mid-stream (the USB one is busy then)
FREQ_HZ = 1992.5e6                       # CABLE ONLY (licensed band)
LTE_FILE = ROOT / "out" / "lte_matlab.cf32"
# Each HackRF gain setting needs its own offset. (amp, LNA, VGA), levels in dBm, level that sets the offset.
SETUPS = {
    # moderate gain: -30 dBm LTE must not clip (peaks ~11 dB above average)
    "strong": ((False, 16, 16), [-30.0, -50.0, -70.0], -50.0),
    # lte_send.py's weak-signal gains: clips above about -70 dBm, the Pluto reaches down to about -106
    "weak": ((True, 40, 30), [-75.0, -90.0, -105.0], -90.0),
}
SETUP = "strong"                         # or pass it: python pluto/check_hackrf_power.py weak
SAMPLE_RATE_HZ = 7.68e6
CHANNEL_HZ = 4.5e6                       # 25 RB x 180 kHz, the FieldFox's integration bandwidth
RECORD_MS = 1000.0
# ---------------------------------------------------------------------------------------

OUT_DIR = ROOT / "out"
SETUP = sys.argv[1] if len(sys.argv) > 1 else SETUP
(HACKRF_AMP, HACKRF_LNA, HACKRF_VGA), LEVELS_DBM, CAL_DBM = SETUPS[SETUP]


def psd(x, fs, n=4096):
    """Power per FFT bin as a fraction of full scale (bins sum to the mean power), and bin frequencies."""
    x = x - x.mean()                                       # remove the HackRF's DC offset
    segs = x[:len(x) // n * n].reshape(-1, n)
    w = np.hanning(n)
    p = np.mean(np.abs(np.fft.fft(segs * w, axis=1)) ** 2, axis=0) / (n * np.sum(w ** 2))
    return p, np.fft.fftfreq(n, 1 / fs)


def record(name):
    path = hackrf_rx.capture(OUT_DIR / name, FREQ_HZ, RECORD_MS, sample_rate_hz=SAMPLE_RATE_HZ,
                             lna=HACKRF_LNA, vga=HACKRF_VGA, amp=HACKRF_AMP)
    x = np.fromfile(path, dtype=np.complex64).astype(complex)
    biggest = max(np.abs(x.real).max(), np.abs(x.imag).max())
    p, f = psd(x, SAMPLE_RATE_HZ)
    return p, f, biggest


def main():
    OUT_DIR.mkdir(exist_ok=True)
    pluto_uri = source.resolve_pluto_uri(PLUTO_URI)
    print("Pluto: %s   HackRF: amp %s / LNA %d / VGA %d" % (pluto_uri, "on" if HACKRF_AMP else "off",
                                                          HACKRF_LNA, HACKRF_VGA))

    print("Recording the HackRF's own noise (Pluto off)...")
    noise_p, f, _ = record("hackrf_check_noise")
    band = np.abs(f) <= CHANNEL_HZ / 2
    noise_band = noise_p[band].sum()

    readings = {}   # claimed dBm -> (reading dB full scale, SNR dB, biggest sample)
    tx = None
    try:
        for dbm in [CAL_DBM] + [d for d in LEVELS_DBM if d != CAL_DBM]:
            atten = source.pluto_atten_for(dbm, FREQ_HZ, LTE_FILE)
            claimed = source.pluto_tx_dbm(FREQ_HZ, atten, LTE_FILE)
            if tx is None:
                source.configure_pluto_tx(pluto_uri, FREQ_HZ, atten_db=atten)
                tx = source.start_pluto_tx_stream(LTE_FILE, pluto_uri)
            else:
                source.set_pluto_atten(PLUTO_IP_URI, atten)
            print("Pluto at %.2f dBm (attenuation %g dB), recording..." % (claimed, atten))
            p, _, biggest = record("hackrf_check")
            signal = p[band].sum() - noise_band
            if signal <= 0:
                raise SystemExit("No LTE above the noise at %.1f dBm -- is the Pluto cabled to the HackRF?" % claimed)
            readings[claimed] = (10 * np.log10(signal), 10 * np.log10(signal / noise_band), biggest)
            if biggest > 0.95:
                print("  !! HackRF clipping (biggest sample %.2f) -- this reading will be low" % biggest)
    finally:
        if tx is not None:
            source.stop_pluto_tx(tx)    # always switch the Pluto off
    print("Pluto off.")

    cal_claimed = min(readings, key=lambda c: abs(c - CAL_DBM))
    offset = cal_claimed - readings[cal_claimed][0]
    noise_dbm_hz = 10 * np.log10(noise_band / CHANNEL_HZ) + offset
    print("\nHackRF offset %+.2f dB (set at %.2f dBm)   noise floor %.1f dBm/Hz -> noise figure about %.0f dB"
          % (offset, cal_claimed, noise_dbm_hz, noise_dbm_hz + 174))
    print("\n  Pluto sent   HackRF read   error      SNR    biggest sample")
    for claimed in sorted(readings, reverse=True):
        reading, snr, biggest = readings[claimed]
        measured = reading + offset
        role = "(sets the offset)" if claimed == cal_claimed else ("GOOD" if abs(measured - claimed) <= 1.0
                                                                    else "-- larger than expected")
        print("  %8.2f     %8.2f     %+5.2f dB  %5.1f dB   %.2f   %s"
              % (claimed, measured, measured - claimed, snr, biggest, role))

    result = {"offset_db": round(float(offset), 2), "rx_freq_hz": FREQ_HZ, "hackrf_amp": HACKRF_AMP,
              "hackrf_lna": HACKRF_LNA, "hackrf_vga": HACKRF_VGA, "sample_rate_hz": SAMPLE_RATE_HZ,
              "reference": "Pluto LTE at %.2f dBm (FieldFox-checked)" % cal_claimed,
              "noise_dbm_hz": round(float(noise_dbm_hz), 1),
              "checks": {"%.2f" % c: round(float(r[0] + offset), 2) for c, r in readings.items()},
              "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    (OUT_DIR / ("hackrf_check_%s.json" % SETUP)).write_text(json.dumps(result, indent=2))
    print("\nSaved out/hackrf_check_%s.json (out/hackrf_cal.json is left as it was)." % SETUP)


if __name__ == "__main__":
    main()
