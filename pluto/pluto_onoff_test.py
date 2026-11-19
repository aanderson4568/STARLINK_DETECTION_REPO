"""End-to-end check of the field-recording pipeline with a Starlink-like signal from the Pluto.

CABLE ONLY: Pluto TX -> coax -> HackRF. 1990-1995 MHz is licensed; no antennas, no LNA.

1. Starts ONE continuous HackRF recording (same format and gains as starlink_capture.py).
2. While it records, switches the Pluto OFF / ON on SCHEDULE, sending out/starlink_like.cf32
   (5 MHz LTE, cell ID 150, SIB1 broadcast, no user traffic -- made with lte-broadcast-sim).
3. Runs starlink_scan.py on the recording, then compares every slice with the schedule:
   a cell should be found while the Pluto is ON and never while it is OFF.

Run:  python pluto/pluto_onoff_test.py
"""

import csv
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # the main project folder (this file is in pluto/)
sys.path.insert(0, str(ROOT))                    # so source.py, hackrf_rx.py ... are found there

import hackrf_rx  # noqa: F401  (puts hackrf_transfer on PATH)
import source
import starlink_capture as cap

# ---------------------------------------------------------------- SETTINGS: edit these
FREQ_HZ = 1992.5e6          # Starlink D2C channel centre -- CABLE ONLY
PLUTO_TX_DBM = -76.0        # Pluto average output power (dBm at its TX port) while ON
SCHEDULE = [("off", 20), ("on", 20), ("off", 20)]   # (state, seconds)
SCAN_STEP_S = 5.0           # starlink_scan.py slice spacing (12 slices for 60 s, about 2 min of scanning)
EDGE_S = 4.0                # ignore slices this close to a switch (switching takes ~2-4 s)
WAVEFORM = ROOT / "out" / "starlink_like.cf32"
# ---------------------------------------------------------------------------------------


def main():
    out_dir = cap.OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    pluto_uri = source.resolve_pluto_uri("auto")
    atten = source.pluto_atten_for(PLUTO_TX_DBM, FREQ_HZ, WAVEFORM)
    total_s = sum(s for _, s in SCHEDULE)
    print("CABLE ONLY test at %.3f MHz. Pluto %s, %.1f dBm (attenuation %g dB) while ON. %d s total."
          % (FREQ_HZ / 1e6, pluto_uri, PLUTO_TX_DBM, atten, total_s))

    start = dt.datetime.now(dt.timezone.utc)
    stem = out_dir / start.strftime("onoff_%Y%m%d_%H%M%S")
    cs8 = stem.with_suffix(".cs8")
    cmd = ["hackrf_transfer", "-r", str(cs8), "-f", str(int(FREQ_HZ)), "-s", str(int(cap.SAMPLE_RATE_HZ)),
           "-a", "1" if cap.HACKRF_AMP else "0", "-l", str(cap.HACKRF_LNA // 8 * 8), "-g", str(cap.HACKRF_VGA // 2 * 2),
           "-p", "0", "-n", str(int(total_s * cap.SAMPLE_RATE_HZ))]
    log = open(stem.with_suffix(".log"), "w")    # never an unread pipe: it fills up and freezes hackrf_transfer
    rec = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    events, tx = [], None
    try:
        for state, seconds in SCHEDULE:
            if state == "on" and tx is None:
                source.configure_pluto_tx(pluto_uri, FREQ_HZ, atten_db=atten)
                tx = source.start_pluto_tx_stream(WAVEFORM, pluto_uri)
            elif state == "off" and tx is not None:
                source.stop_pluto_tx(tx)
                tx = None
            t = time.time() - t0
            events.append({"t_s": round(t, 2), "state": state})
            print("  %6.1f s  Pluto %s" % (t, state.upper()), flush=True)
            end = sum(s for _, s in SCHEDULE[:len(events)])
            while time.time() - t0 < end and rec.poll() is None:
                time.sleep(0.2)
    finally:
        if tx is not None:
            source.stop_pluto_tx(tx)       # always switch the Pluto off, even after an error
    rec.wait()
    log.close()
    seconds = cs8.stat().st_size / cap.BYTES_PER_S if cs8.exists() else 0
    meta = {"format": "cs8 (interleaved int8 I, Q; divide by 128)", "sample_rate_hz": cap.SAMPLE_RATE_HZ,
            "center_frequency_hz": FREQ_HZ, "start_utc": start.isoformat(), "duration_s": round(seconds, 1),
            "hackrf_amp": cap.HACKRF_AMP, "hackrf_lna": cap.HACKRF_LNA, "hackrf_vga": cap.HACKRF_VGA,
            "note": "pluto_onoff_test: Pluto %s dBm, cable" % PLUTO_TX_DBM, "pluto_events": events}
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("Recorded %.1f s -> %s\n\nScanning (every %g s)..." % (seconds, cs8.name, SCAN_STEP_S))

    subprocess.run([sys.executable, str(ROOT / "starlink_scan.py"), str(cs8), str(SCAN_STEP_S)])

    # ---- compare each slice with what the Pluto was doing
    def state_at(t):
        cur = "off"
        for e in events:
            if e["t_s"] <= t:
                cur = e["state"]
        return cur
    near_switch = lambda t: any(abs(t - e["t_s"]) < EDGE_S for e in events[1:])
    rows = list(csv.DictReader(open(cs8.with_name(cs8.stem + "_scan.csv"))))
    on_hit = on_n = off_hit = off_n = 0
    for r in rows:
        t = float(r["t_s"])
        if near_switch(t):
            continue
        found = r["mib_decoded"] == "True"
        if state_at(t) == "on":
            on_n += 1; on_hit += found
        else:
            off_n += 1; off_hit += found
    print("\nRESULT (slices within %g s of a switch left out)" % EDGE_S)
    print("  Pluto ON : cell found in %d of %d slices" % (on_hit, on_n))
    print("  Pluto OFF: cell found in %d of %d slices (should be 0)" % (off_hit, off_n))
    ok = on_n and off_n and on_hit / on_n > 0.9 and off_hit == 0
    print("  %s" % ("PASS: detections follow the Pluto exactly" if ok else "CHECK: detections don't match the schedule"))


if __name__ == "__main__":
    main()
