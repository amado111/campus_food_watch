"""
prepare_data.py - Campus Food Watch (CFW)

Turns the raw Google Form export into the anonymized file the map reads.

    python prepare_data.py path/to/raw_export.tsv
    python prepare_data.py path/to/raw_export.xlsx -o cfw_public.csv

What it does
  * keeps ONLY the columns the map needs, so "Name of Volunteer" (and any
    other column, such as the photo link) never reaches the output file
  * trims stray spaces and removes line breaks inside cells
  * merges known spelling variants of a food source (see SOURCE_ALIASES)
  * splits the "Coordinates" cell ("lat, lon") into two numbers and checks them
  * writes one tidy CSV: one row per food item

Keep the raw export on your own computer. Only deploy cfw_public.csv.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from datetime import datetime, time
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# Settings you may want to edit
# --------------------------------------------------------------------------

# Spelling variants of the same food source -> the name to show on the map.
# Keys are lower-case. "Castilio" and "Castillo" have identical coordinates,
# so they are treated as one stall. Delete this line if they are different.
SOURCE_ALIASES = {
    "castilio": "Castillo",
}

# Rough centre of the UP Mindanao campus. Only used to warn about typos such as
# swapped or mistyped coordinates; it does not move anything.
CAMPUS_CENTER = (7.0850, 125.4850)
MAX_DISTANCE_FROM_CAMPUS_KM = 3.0

# Rows of one food source whose coordinates differ by more than this are flagged.
MAX_COORD_SPREAD_M = 20.0

# --------------------------------------------------------------------------

# Raw header (trimmed + lower-case) -> clean name. Anything not listed here is
# dropped, which is how volunteer names are kept out.
COLUMN_MAP = {
    "campus area / college building": "campus_area",
    "name of food source / store": "source_name",
    "frequency of operation per week": "frequency",
    "date of observation": "observed_date",
    "time of observation": "observed_time",
    "name of food item": "item_name",
    "food category": "category",
    "price of food item (₱)": "price_php",
    "coordinates": "coordinates",
}

OUTPUT_COLUMNS = [
    "source_name", "campus_area", "frequency",
    "observed_date", "observed_time",
    "item_name", "category", "price_php",
    "latitude", "longitude",
]

COORD_RE = re.compile(r"^\s*\(?\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*\)?\s*$")


def norm_header(h: object) -> str:
    return re.sub(r"\s+", " ", str(h)).strip().lower()


def clean_text(v: object):
    if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v):
        return pd.NA
    out = re.sub(r"\s+", " ", str(v)).strip()
    return out or pd.NA


def read_raw(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path, dtype=object)
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t", dtype=str, encoding="utf-8-sig")
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig")


def parse_date(v: object):
    if pd.isna(v):
        return pd.NaT
    if isinstance(v, datetime):  # also covers pandas.Timestamp
        return pd.Timestamp(v.date())
    s = str(v).strip()
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m-%d-%y", "%m-%d-%Y"):
        try:
            return pd.Timestamp(datetime.strptime(s, fmt).date())
        except ValueError:
            continue
    return pd.NaT


def parse_time(v: object):
    if pd.isna(v):
        return None
    if isinstance(v, datetime):
        return v.time()
    if isinstance(v, time):
        return v
    s = re.sub(r"\s+", " ", str(v)).strip()
    for fmt in ("%I:%M:%S %p", "%I:%M %p", "%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(s, fmt).time()
        except ValueError:
            continue
    return None


def parse_coords(v: object):
    """'7.0858, 125.4848' -> (7.0858, 125.4848), or None if it is not usable."""
    if pd.isna(v):
        return None
    m = COORD_RE.match(str(v))
    if not m:
        return None
    lat, lon = float(m.group(1)), float(m.group(2))
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def main() -> int:
    ap = argparse.ArgumentParser(description="Create the anonymized CFW map data file.")
    ap.add_argument("raw_file", type=Path, help="raw form export (.xlsx, .csv or .tsv)")
    ap.add_argument("-o", "--output", type=Path,
                    default=Path(__file__).parent / "cfw_public.csv",
                    help="where to write the anonymized file (default: cfw_public.csv next to this script)")
    args = ap.parse_args()

    raw = read_raw(args.raw_file)
    raw.columns = [norm_header(c) for c in raw.columns]

    missing = [c for c in COLUMN_MAP if c not in raw.columns]
    if missing:
        print("ERROR: these expected columns were not found in the raw file:")
        for c in missing:
            print("  -", c)
        print("Columns found:", list(raw.columns))
        return 1

    dropped = [c for c in raw.columns if c not in COLUMN_MAP]
    df = raw[list(COLUMN_MAP)].rename(columns=COLUMN_MAP).copy()
    df.insert(0, "sheet_row", range(2, len(df) + 2))  # row number in the sheet, for warnings only
    print(f"Read {len(df)} rows from {args.raw_file.name}")
    print("Columns left out of the public file:", ", ".join(dropped) or "(none)")

    # ---- text cleanup -----------------------------------------------------
    for col in ("campus_area", "source_name", "frequency", "item_name", "category"):
        df[col] = df[col].map(clean_text)
    df["source_name"] = df["source_name"].map(
        lambda s: SOURCE_ALIASES.get(str(s).lower(), s) if pd.notna(s) else s)

    # ---- dates, times, prices, coordinates --------------------------------
    df["_date"] = df["observed_date"].map(parse_date)
    df["_time"] = df["observed_time"].map(parse_time)
    df["price_php"] = pd.to_numeric(df["price_php"], errors="coerce")
    coords = df["coordinates"].map(parse_coords)
    df["latitude"] = coords.map(lambda c: c[0] if c else float("nan"))
    df["longitude"] = coords.map(lambda c: c[1] if c else float("nan"))

    problems = {
        "missing source name, area or item": df[["source_name", "campus_area", "item_name"]].isna().any(axis=1),
        "unreadable date or time": df["_date"].isna() | df["_time"].isna(),
        "missing or non-numeric price": df["price_php"].isna(),
        "missing or unreadable coordinates (expected 'lat, lon')": df["latitude"].isna(),
    }
    bad = pd.Series(False, index=df.index)
    for label, mask in problems.items():
        if mask.any():
            print(f"WARNING: {int(mask.sum())} row(s) with {label}; sheet rows: "
                  f"{', '.join(map(str, df.loc[mask, 'sheet_row']))}")
        bad |= mask
    if bad.any():
        print(f"  -> skipping {int(bad.sum())} row(s). Fix them in the sheet and run this again.")
    df = df[~bad].copy()
    if df.empty:
        print("ERROR: no usable rows left.")
        return 1

    # ---- one location per food source -------------------------------------
    # Pins are grouped by (area, source name). A row's coordinates can differ in
    # the last decimals (e.g. from drag-filling cells in Sheets), so each source
    # gets the average of its rows, rounded to 6 decimals (about 0.1 m).
    grp = df.groupby(["campus_area", "source_name"])
    lat_mean = grp["latitude"].transform("mean")
    lon_mean = grp["longitude"].transform("mean")
    spread_m = (
        (grp["latitude"].transform("max") - grp["latitude"].transform("min")) * 111_000
    ).combine(
        (grp["longitude"].transform("max") - grp["longitude"].transform("min")) * 111_000
        * math.cos(math.radians(CAMPUS_CENTER[0])),
        max,
    )
    for (area, name), idx in grp.groups.items():
        if spread_m.loc[idx].max() > MAX_COORD_SPREAD_M:
            print(f"WARNING: rows for '{name}' ({area}) have coordinates up to "
                  f"{spread_m.loc[idx].max():.0f} m apart; check sheet rows "
                  f"{', '.join(map(str, df.loc[idx, 'sheet_row']))}.")
    df["latitude"] = lat_mean.round(6)
    df["longitude"] = lon_mean.round(6)

    for (area, name), g in df.groupby(["campus_area", "source_name"]):
        d = haversine_km(g["latitude"].iloc[0], g["longitude"].iloc[0], *CAMPUS_CENTER)
        if d > MAX_DISTANCE_FROM_CAMPUS_KM:
            print(f"WARNING: '{name}' is {d:.1f} km from the campus centre. "
                  "Swapped or mistyped coordinates?")
        freqs = list(dict.fromkeys(g["frequency"].dropna()))
        if len(freqs) > 1:
            print(f"NOTE: '{name}' has different frequency answers: {' / '.join(freqs)}. "
                  "The map will show all of them and mark them as differing.")

    # ---- write ------------------------------------------------------------
    df["observed_date"] = df["_date"].dt.strftime("%Y-%m-%d")
    df["observed_time"] = df["_time"].map(lambda t: t.strftime("%H:%M:%S"))
    out = df[OUTPUT_COLUMNS].sort_values(
        ["source_name", "observed_date", "observed_time", "item_name"]).reset_index(drop=True)

    assert not any("volunteer" in c.lower() for c in out.columns), "volunteer column leaked"
    out.to_csv(args.output, index=False, encoding="utf-8-sig")

    n_src = out.groupby(["campus_area", "source_name"]).ngroups
    print(f"\nWrote {len(out)} items from {n_src} food source(s) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
