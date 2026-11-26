#!/usr/bin/env python3
"""Sample the KR260 SOM INA260 (5 V input of the whole SOM: PS + PL + DDR) via hwmon.
usage: power_sample.py <label> <seconds> [hz]  -> prints one JSON line with medians / quartiles."""
import glob, json, statistics, sys, time

def find_hwmon(name="ina260_u14"):
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        if open(h + "/name").read().strip() == name:
            return h
    sys.exit("no hwmon named " + name)

def rd(h, f):
    return int(open(h + "/" + f).read())

label, secs = sys.argv[1], float(sys.argv[2])
hz = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
h = find_hwmon()
p, i, v = [], [], []
t_end = time.monotonic() + secs
while time.monotonic() < t_end:
    p.append(rd(h, "power1_input") / 1e6)   # uW -> W
    i.append(rd(h, "curr1_input") / 1e3)    # mA -> A
    v.append(rd(h, "in1_input") / 1e3)      # mV -> V
    time.sleep(1.0 / hz)

def q(x):
    s = statistics.quantiles(x, n=4)
    return {"median": round(statistics.median(x), 4), "q1": round(s[0], 4), "q3": round(s[2], 4),
            "min": round(min(x), 4), "max": round(max(x), 4)}

upd = None
try:
    upd = rd(h, "update_interval")
except OSError:
    pass
print(json.dumps({"label": label, "seconds": secs, "hz": hz, "n": len(p), "hwmon": h,
                  "update_interval_ms": upd, "P_W": q(p), "I_A": q(i), "V_V": q(v),
                  "unique_P": len(set(p)), "t": time.strftime("%Y-%m-%dT%H:%M:%S")}))
