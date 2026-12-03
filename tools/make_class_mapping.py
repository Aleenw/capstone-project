"""Builds the class mapping file for the P&ID Symbols R2 dataset:
- fixes duplicate names and spelling mistakes
- merges sub-classes under a general name
- drops connection types (they are not equipment)
- drops classes that are not relevant to P&ID drawings
- with --counts, also drops classes with fewer than MIN_BOXES boxes

Usage:
  python tools\\make_class_mapping.py data\\raw\\pid-symbols-r2            (no counting, prints the table only)
  python tools\\make_class_mapping.py data\\raw\\pid-symbols-r2 --counts   (counts boxes and applies the minimum rule)
"""
import os, re, sys, csv, collections

MIN_BOXES = 20

# 1) Name fixes (spelling mistakes or duplicate names written differently)
RENAME = {
    "Level Trasmitter": "Level Transmitter",
    "temp trasmitter": "Temp Transmitter",
    "Temp Ind": "Temp Indicator",
    "Axical COMP": "Axial Compressor",
    "Vaccum Pump": "Vacuum Pump",
    "bolier": "Boiler",
    "Reciprocation  Compressor": "Reciprocating Compressor",
    "Fluidzed Recactor": "Fluidized Reactor",
    "pressure safety Valve": "PSV",
    "Mangnetic": "Magnetic",
    "Fluid Cooking": "Fluid Cooking",
}

# 2) Merge sub-classes under a general name
MERGE = {
    "Level Alarm High": "Level Alarm",
    "Level Alarm Low": "Level Alarm",
    "Motor closed Gate Valve": "Motor Operated Gate Valve",
    "Pressure Gauge": "Gauge",
    "Fail Closed Safe Position": "Fail Safe Position",
    "Fail Open Safe Position": "Fail Safe Position",
    "Fail Lock Safe Position": "Fail Safe Position",
    "Fail Indeterminate Safe Position": "Fail Safe Position",
    "Temp Indicator": "Temp Indicator",
}

# 3) Connection types, not equipment: removed from symbol detection
NON_EQUIPMENT = {"Flanged", "Flanged Ends", "Socket Ends", "Socket Weld", "Treaded", "Welded"}

# 4) Classes relevant to P&ID drawings: kept only if the name contains one of these keywords
KEEP_KEYWORDS = [
    "valve", "pump", "tank", "vessel", "drum", "level", "flow", "pressure",
    "temp", "gauge", "heat exchanger", "compressor", "psv", "prv", "relief",
    "motor", "boiler", "furnace", "reactor", "tower", "orifice", "rotameter",
    "sampler", "fail", "meter", "controller", "transmitter", "recorder",
    "indicator", "alarm", "magnetic", "mixer",
]

# 5) Not needed for now (team decision): pumps and tanks are dropped even though they match a keyword
EXCLUDE_KEYWORDS = ["pump", "tank"]

def is_key_class(name):
    n = name.lower()
    if any(k in n for k in EXCLUDE_KEYWORDS):
        return False
    return any(k in n for k in KEEP_KEYWORDS)

def load_names(root):
    txt = open(os.path.join(root, "data.yaml"), encoding="utf-8").read()
    m = re.search(r"^names:\s*\[(.*?)\]", txt, re.M | re.S)
    return [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]

def count_boxes(root):
    c = collections.Counter()
    for s in ["train", "valid", "test"]:
        d = os.path.join(root, s, "labels")
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            if not f.endswith(".txt"): continue
            with open(os.path.join(d, f), encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    p = line.split()
                    if p: c[int(p[0])] += 1
    return c

if __name__ == "__main__":
    root = sys.argv[1]
    use_counts = "--counts" in sys.argv
    names = load_names(root)
    counts = count_boxes(root) if use_counts else collections.Counter()

    rows = []
    for old_id, old in enumerate(names):
        new = RENAME.get(old, old)
        new = MERGE.get(new, new)
        if old in NON_EQUIPMENT:
            action, new = "drop_non_equipment", ""
        elif not is_key_class(new):
            action, new = "drop_not_in_pid", ""
        elif old in RENAME or old in MERGE:
            action = "rename_or_merge"
        else:
            action = "keep"
        rows.append([old_id, old, new, action, counts.get(old_id, 0)])

    # The minimum-count rule is applied to the final names, after merging
    if use_counts:
        total = collections.Counter()
        for r in rows:
            if r[2]: total[r[2]] += r[4]
        for r in rows:
            if r[3] == "keep" and r[2] and total[r[2]] < MIN_BOXES:
                r[3] = "drop_rare"
            elif r[3] == "rename_or_merge" and r[2] and total[r[2]] < MIN_BOXES:
                r[3] = "drop_rare"

    out = os.path.join("tools", "class_mapping.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["old_id", "old_name", "new_name", "action", "boxes"])
        w.writerows(rows)
    kept = {r[2] for r in rows if not r[3].startswith("drop") and r[2]}
    print(f"Written: {out}")
    print(f"Original classes: {len(rows)} | classes after merging: {len(kept)}")
    print("Actions:", collections.Counter(r[3] for r in rows))
