"""Predict which Starlink Direct-to-Cell satellites pass over a spot, and when.

Downloads the latest public orbits (CelesTrak, Starlink group, names tagged [DTC]), runs SGP4
for every Direct-to-Cell satellite, and lists each pass above MIN_ELEV_DEG: rise, peak and set
times in local time and UTC, peak elevation and direction.

If you record during a pass, the SIB1 eNB ID decoded by decode.py / decode_at.py should match
the satellite number (eNB 11328 = STARLINK-11328).

Run:  python predict_passes.py 13:30                passes within 30 min of 1:30 PM today (local time)
      python predict_passes.py 13:30 60             within 60 min
      python predict_passes.py 2026-11-13 09:00     another day
Needs:  python -m pip install sgp4
"""

import datetime as dt
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
from sgp4.api import Satrec, jday

# ---------------------------------------------------------------- SETTINGS: edit these
LAT_DEG, LON_DEG, ALT_KM = 41.699, -86.237, 0.22   # between Fitzpatrick Hall and the Duncan Student Center
MIN_ELEV_DEG = 25.0       # passes lower than this are unlikely to be heard
WINDOW_MIN = 30.0         # default: look this far either side of the time asked for
# ---------------------------------------------------------------------------------------

TLE_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle"
TLE_FILE = Path(__file__).parent / "out" / "starlink_latest.tle"
DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def get_tles():
    """Download the Starlink orbits (at most every 2 hours; CelesTrak asks users not to over-poll)."""
    TLE_FILE.parent.mkdir(exist_ok=True)
    age_h = (dt.datetime.now().timestamp() - TLE_FILE.stat().st_mtime) / 3600 if TLE_FILE.exists() else 1e9
    if age_h > 2:
        try:
            req = urllib.request.Request(TLE_URL, headers={"User-Agent": "d2c-pass-predictor"})
            data = urllib.request.urlopen(req, timeout=60).read()
            if b"[DTC]" in data:                 # only replace the file with real orbit data
                TLE_FILE.write_bytes(data)
            else:
                print("CelesTrak sent no orbit data (%s) -- using the saved file" % data[:60].decode(errors="replace"))
        except Exception as e:                   # refused (rate limit), offline, server error...
            print("Could not download new orbits (%s) -- using the saved file" % e)
    if not TLE_FILE.exists() or "[DTC]" not in TLE_FILE.read_text():
        sys.exit("No saved orbit file at %s yet. Try again later (CelesTrak allows one download per 2 hours)." % TLE_FILE)
    lines = TLE_FILE.read_text().splitlines()
    epochs = [float(lines[i + 1][18:32]) for i in range(0, len(lines) - 2, 3) if "[DTC]" in lines[i]]
    newest = dt.datetime(2000 + int(max(epochs) // 1000), 1, 1) + dt.timedelta(days=max(epochs) % 1000 - 1)
    print("Orbit data measured up to %s UTC (%.1f days old)"
          % (newest.strftime("%Y-%m-%d %H:%M"), (dt.datetime.utcnow() - newest).total_seconds() / 86400))
    return {lines[i].split()[0]: Satrec.twoline2rv(lines[i + 1], lines[i + 2])
            for i in range(0, len(lines) - 2, 3) if "[DTC]" in lines[i]}


def observer():
    lat, lon = math.radians(LAT_DEG), math.radians(LON_DEG)
    a, f = 6378.137, 1 / 298.257223563
    e2 = f * (2 - f)
    n = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    pos = np.array([(n + ALT_KM) * math.cos(lat) * math.cos(lon), (n + ALT_KM) * math.cos(lat) * math.sin(lon),
                    (n * (1 - e2) + ALT_KM) * math.sin(lat)])
    up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    return pos, up, east, np.cross(up, east)


def look_angles(sat, times_utc, obs):
    """Elevation and azimuth (deg) of one satellite at each UTC time."""
    pos, up, east, north = obs
    out = []
    for t in times_utc:
        jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
        err, r, _ = sat.sgp4(jd, fr)
        if err:
            out.append((-90, 0)); continue
        tc = ((jd - 2451545.0) + fr) / 36525.0           # Earth rotation angle (GMST)
        th = math.radians(((67310.54841 + (876600 * 3600 + 8640184.812866) * tc + 0.093104 * tc * tc
                            - 6.2e-6 * tc ** 3) % 86400) / 240.0)
        c, s = math.cos(th), math.sin(th)
        d = np.array([c * r[0] + s * r[1], -s * r[0] + c * r[1], r[2]]) - pos
        rng = np.linalg.norm(d)
        out.append((math.degrees(math.asin(d @ up / rng)), math.degrees(math.atan2(d @ east, d @ north)) % 360))
    return out


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    day = dt.date.today()
    if "-" in args[0]:
        day = dt.date.fromisoformat(args.pop(0))
    hh, mm = (int(x) for x in args[0].split(":")[:2])
    window = float(args[1]) if len(args) > 1 else WINDOW_MIN
    local_tz = dt.datetime.now().astimezone().tzinfo
    center = dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=local_tz)
    t0 = center - dt.timedelta(minutes=window)
    times = [t0 + dt.timedelta(seconds=10 * k) for k in range(int(2 * window * 6) + 1)]
    times_utc = [t.astimezone(dt.timezone.utc) for t in times]

    sats = get_tles()
    obs = observer()
    fmt = lambda t: "%s (%s UTC)" % (t.strftime("%I:%M:%S %p").lstrip("0"), t.astimezone(dt.timezone.utc).strftime("%H:%M:%S"))
    print("Direct-to-Cell passes over %.3f N, %.3f W, %s to %s, peak above %g deg"
          % (LAT_DEG, -LON_DEG, fmt(times[0]), fmt(times[-1]), MIN_ELEV_DEG))
    print("Orbits: %s (%d [DTC] satellites)\n" % (TLE_FILE.name, len(sats)))
    passes = []
    for name, sat in sats.items():
        la = look_angles(sat, times_utc, obs)
        el = np.array([x[0] for x in la])
        above = el > 10
        k = 0
        while k < len(el):                               # split into separate passes
            if not above[k]:
                k += 1; continue
            j = k
            while j < len(el) and above[j]:
                j += 1
            p = k + int(np.argmax(el[k:j]))
            if el[p] >= MIN_ELEV_DEG:
                passes.append((times[p], name, el[p], la[p][1], times[k], times[j - 1], la[k][1], la[j - 1][1]))
            k = j
    passes.sort()
    if not passes:
        print("No Direct-to-Cell satellite rises above %g deg in this window." % MIN_ELEV_DEG)
    for tp, name, elp, azp, tr, ts, azr, azs in passes:
        print("%-16s peak %4.1f deg %-3s at %s" % (name, elp, DIRS[int((azp + 11.25) // 22.5) % 16], fmt(tp)))
        print("                 above 10 deg from %s (%s) to %s (%s)   expect eNB %s"
              % (tr.strftime("%I:%M:%S %p").lstrip("0"), DIRS[int((azr + 11.25) // 22.5) % 16],
                 ts.strftime("%I:%M:%S %p").lstrip("0"), DIRS[int((azs + 11.25) // 22.5) % 16], name.split("-")[1]))


if __name__ == "__main__":
    main()
