"""
app.py - Campus Food Watch (CFW) map for UP Mindanao

    pip install -r requirements.txt
    python prepare_data.py path/to/raw_export.tsv     # makes cfw_public.csv
    streamlit run app.py

The app only reads cfw_public.csv, the anonymized file made by prepare_data.py.
It keeps just the columns listed in REQUIRED_COLUMNS and refuses to start if
it finds a volunteer-identifying column, so names cannot reach the page.
"""
from __future__ import annotations

import hashlib
import html
import math
import re
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

DATA_FILE = Path(__file__).parent / "cfw_public.csv"

REQUIRED_COLUMNS = [
    "source_name", "campus_area", "frequency",
    "observed_date", "observed_time",
    "item_name", "category", "price_php",
    "latitude", "longitude",
]
# If any column header contains one of these, the app stops instead of loading it.
BLOCKED_COLUMN_HINTS = ("volunteer", "email", "phone", "contact")

# Order of the category tabs in a popup and of the category filter.
CATEGORY_ORDER = ["Full Meals", "Viand / Ulam", "Snacks", "Bread and Pastries",
                  "Beverages", "Desserts", "Fruits", "Others"]

DEFAULT_CENTER = (7.0850, 125.4850)  # UP Mindanao, used only if there are no pins
PIN_COLOR = "darkred"  # UP maroon, closest Folium pin colour
ESRI_SATELLITE = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                  "World_Imagery/MapServer/tile/{z}/{y}/{x}")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def _category_key(text: object) -> str:
    t = str(text).lower().replace("&", " and ")
    t = re.sub(r"\s*/\s*", "/", t)
    return re.sub(r"\s+", " ", t).strip()


# Maps a typed or selected category to one of CATEGORY_ORDER. Anything that is
# not recognised (for example an "Other:" write-in from the form) becomes "Others".
CATEGORY_LOOKUP = {_category_key(c): c for c in CATEGORY_ORDER}
CATEGORY_LOOKUP.update({
    _category_key(alias): canon for alias, canon in {
        "Full Meal": "Full Meals", "Viand or Ulam": "Viand / Ulam", "Viand": "Viand / Ulam",
        "Ulam": "Viand / Ulam", "Snack": "Snacks", "Bread and Pastry": "Bread and Pastries",
        "Bread / Pastries": "Bread and Pastries", "Beverage": "Beverages", "Drinks": "Beverages",
        "Dessert": "Desserts", "Fruit": "Fruits", "Other": "Others",
    }.items()
})


def category_group(raw: object) -> str:
    if pd.isna(raw):
        return "Others"
    return CATEGORY_LOOKUP.get(_category_key(raw), "Others")


def category_note(raw: object, group: str) -> str:
    """For write-in categories filed under Others, keep what the volunteer typed."""
    if group == "Others" and pd.notna(raw) and _category_key(raw) not in ("other", "others"):
        return str(raw).strip()
    return ""


@st.cache_data(show_spinner=False)
def load_data(path: str, modified: float) -> pd.DataFrame:
    """Read the anonymized CSV. `modified` is only here so the cache refreshes
    whenever the file changes."""
    df = pd.read_csv(path, encoding="utf-8-sig")

    leaked = [c for c in df.columns if any(h in c.lower() for h in BLOCKED_COLUMN_HINTS)]
    if leaked:
        raise ValueError(
            f"{Path(path).name} has identifying column(s): {', '.join(leaked)}. "
            "Run prepare_data.py on the raw export and use the file it creates."
        )
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{Path(path).name} is missing column(s): {', '.join(missing)}.")

    df = df[REQUIRED_COLUMNS].copy()  # whitelist: nothing else is ever used
    df["observed_at"] = pd.to_datetime(
        df["observed_date"].astype(str) + " " + df["observed_time"].astype(str),
        format="%Y-%m-%d %H:%M:%S",
    )
    df["price_php"] = pd.to_numeric(df["price_php"])
    df["category_group"] = df["category"].map(category_group)
    return df


def group_sources(df: pd.DataFrame) -> list[dict]:
    """One dict per food source, i.e. one pin per source."""
    sources = []
    for (name, area), g in df.groupby(["source_name", "campus_area"], sort=True):
        g = g.sort_values(["price_php", "item_name"])
        sources.append({
            "name": name,
            "area": area,
            "lat": float(g["latitude"].mean()),
            "lon": float(g["longitude"].mean()),
            "frequencies": list(dict.fromkeys(g["frequency"].dropna())),
            "items": g,
            # only the categories this food source actually has, in tab order
            "groups": [(c, g[g["category_group"] == c])
                       for c in CATEGORY_ORDER if (g["category_group"] == c).any()],
        })
    return sources


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------

def fmt_date(ts: pd.Timestamp) -> str:
    return f"{ts.strftime('%b')} {ts.day}, {ts.year}"


def fmt_dt(ts: pd.Timestamp) -> str:
    hour12 = ts.hour % 12 or 12
    ampm = "AM" if ts.hour < 12 else "PM"
    return f"{fmt_date(ts)}, {hour12}:{ts.minute:02d} {ampm}"


def peso(x: float) -> str:
    x = float(x)
    return f"₱{x:,.0f}" if x.is_integer() else f"₱{x:,.2f}"


def safe(text: object) -> str:
    """Escape text for a map popup or tooltip.

    Folium puts popup HTML inside a JavaScript template literal, so besides the
    usual HTML escaping, backticks, backslashes and '$' are turned into HTML
    entities. Anything a volunteer typed in the form is therefore shown as plain
    text and can never run as code.
    """
    out = html.escape(str(text), quote=True)
    return out.replace("\\", "&#92;").replace("`", "&#96;").replace("$", "&#36;")


# --------------------------------------------------------------------------
# Map
# --------------------------------------------------------------------------

# Styles for the popup. The category tabs are pure CSS (hidden radio buttons plus
# labels), because scripts placed inside a popup do not run.
POPUP_CSS = (
    ".cfwp{font-family:system-ui,'Segoe UI',Arial,sans-serif;font-size:13px;"
    "line-height:1.4;color:#222;width:320px;max-width:100%}"
    ".cfwp input{display:none}"
    ".cfw-name{font-size:16px;font-weight:700;color:#7b1113}"
    ".cfw-sub{color:#555}"
    ".cfw-tabs{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 8px}"
    ".cfw-tabs label{padding:3px 10px;border-radius:999px;background:#ececec;color:#333;"
    "cursor:pointer;font-size:12px;font-weight:600;white-space:nowrap}"
    ".cfw-panel{display:none;overflow-y:auto}"
    ".cfw-meta{color:#666;font-size:12px;margin-bottom:2px}"
    ".cfw-item{padding:5px 0;border-bottom:1px solid #eee}"
    ".cfw-row{display:flex;justify-content:space-between;gap:12px}"
    ".cfw-price{font-weight:700;white-space:nowrap}"
    ".cfw-time{color:#777;font-size:11px}"
    ".cfw-note{margin-top:6px;font-size:11px;color:#777}"
)
ITEM_ROW_PX = 46   # rough height of one item row, used to size the tab panels
PANEL_MAX_PX = 230


def popup_html(src: dict, pid: str) -> str:
    """Popup for one food source: name, operating days, then one tab per food
    category that the source has. `pid` makes the tab ids unique per popup."""
    groups = src["groups"]
    freqs = src["frequencies"]

    if not freqs:
        operates = "Not reported"
    elif len(freqs) == 1:
        operates = safe(freqs[0])
    else:
        operates = (safe(" / ".join(freqs))
                    + ' <span style="color:#b45309">(reports differ)</span>')

    # Every panel gets the same height so the popup does not jump when switching tabs.
    tallest = max(len(g) for _, g in groups)
    panel_h = min(PANEL_MAX_PX, max(96, tallest * ITEM_ROW_PX + 24))

    css = [POPUP_CSS]
    radios, labels, panels = [], [], []
    for i, (cat, g) in enumerate(groups):
        rid = f"{pid}-{i}"
        css.append(f"#{rid}:checked~.cfw-tabs label[for='{rid}']{{background:#7b1113;color:#fff}}")
        css.append(f"#{rid}:checked~.cfw-p{i}{{display:block}}")
        radios.append(f"<input type='radio' name='{pid}' id='{rid}'{' checked' if i == 0 else ''}>")
        labels.append(f"<label for='{rid}'>{safe(cat)} ({len(g)})</label>")

        lo, hi = g["price_php"].min(), g["price_php"].max()
        price_text = peso(lo) if lo == hi else f"{peso(lo)} to {peso(hi)}"
        rows = []
        for r in g.itertuples():
            note = category_note(r.category, cat)
            note_html = f" <span class='cfw-time'>({safe(note)})</span>" if note else ""
            rows.append(
                "<div class='cfw-item'><div class='cfw-row'>"
                f"<span>{safe(r.item_name)}{note_html}</span>"
                f"<span class='cfw-price'>{safe(peso(r.price_php))}</span></div>"
                f"<div class='cfw-time'>Observed {safe(fmt_dt(r.observed_at))}</div></div>"
            )
        panels.append(
            f"<div class='cfw-panel cfw-p{i}' style='height:{panel_h}px'>"
            f"<div class='cfw-meta'>{len(g)} item{'s' if len(g) != 1 else ''}, {safe(price_text)}</div>"
            + "".join(rows) + "</div>"
        )

    return (
        f"<div class='cfwp'><style>{''.join(css)}</style>"
        f"<div class='cfw-name'>{safe(src['name'])}</div>"
        f"<div class='cfw-sub'>{safe(src['area'])}</div>"
        f"<div class='cfw-sub'>Operates: {operates}</div>"
        + "".join(radios)
        + f"<div class='cfw-tabs'>{''.join(labels)}</div>"
        + "".join(panels)
        + "<div class='cfw-note'>Items are listed as available at the time observed.</div></div>"
    )


def build_map(sources: list[dict]) -> folium.Map:
    points = [[s["lat"], s["lon"]] for s in sources]
    center, zoom = (points[0], 18) if len(points) == 1 else (DEFAULT_CENTER, 17)
    m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap",
                   control_scale=True, max_zoom=19)
    folium.TileLayer(
        tiles=ESRI_SATELLITE, name="Satellite", max_zoom=19, max_native_zoom=18,
        attr="Tiles &copy; Esri, Maxar, Earthstar Geographics",
    ).add_to(m)

    for i, s in enumerate(sources):
        n = len(s["items"])
        folium.Marker(
            location=[s["lat"], s["lon"]],
            tooltip=safe(f"{s['name']} ({n} item{'s' if n != 1 else ''})"),
            popup=folium.Popup(popup_html(s, f"cfw{i}"), max_width=360),
            icon=folium.Icon(color=PIN_COLOR, icon="cutlery", prefix="glyphicon"),
        ).add_to(m)

    if len(points) > 1:
        m.fit_bounds(points, padding=(60, 60), max_zoom=18)

    folium.LayerControl(collapsed=True).add_to(m)
    return m


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def main() -> None:
    st.set_page_config(page_title="Campus Food Watch | UP Mindanao",
                       page_icon="🍚", layout="wide", initial_sidebar_state="collapsed")

    st.title("Wala ba kayong kanin bossing?")
    st.markdown("**Campus Food Watch** at UP Mindanao. Use the filters to narrow things down, "
                "then click a pin and pick a food category to see what volunteers recorded, "
                "what it costs, and when it was observed.")

    try:
        df = load_data(str(DATA_FILE), DATA_FILE.stat().st_mtime)
    except FileNotFoundError:
        st.error(f"Could not find {DATA_FILE.name}. Run prepare_data.py first to create it.")
        st.stop()
    except ValueError as err:
        st.error(str(err))
        st.stop()

    # ---- filters (above the map) ----------------------------------------
    present = set(df["category_group"])
    pmin, pmax = math.floor(df["price_php"].min()), math.ceil(df["price_php"].max())

    with st.expander("Filters", expanded=True):
        f1, f2, f3, f4 = st.columns([1.4, 1.3, 1.3, 1.1])
        areas = f1.multiselect("Campus area", sorted(df["campus_area"].unique()),
                               placeholder="All areas")
        cats = f2.multiselect("Food category", [c for c in CATEGORY_ORDER if c in present],
                              placeholder="All categories")
        query = f3.text_input("Search item or food source", placeholder="pastil, vending machine")
        max_price = f4.slider("Maximum price (₱)", pmin, pmax, pmax) if pmin < pmax else pmax

    mask = df["price_php"] <= max_price
    if areas:
        mask &= df["campus_area"].isin(areas)
    if cats:
        mask &= df["category_group"].isin(cats)
    q = query.strip()
    if q:
        mask &= (df["item_name"].str.contains(q, case=False, regex=False)
                 | df["source_name"].str.contains(q, case=False, regex=False))
    shown = df[mask]

    if shown.empty:
        st.info("No items match these filters. Try raising the maximum price or clearing a filter.")
        st.stop()

    # ---- one-line summary -------------------------------------------------
    sources = group_sources(shown)
    lo, hi = shown["price_php"].min(), shown["price_php"].max()
    price_text = peso(lo) if lo == hi else f"{peso(lo)} to {peso(hi)}"
    first, last = shown["observed_at"].min().normalize(), shown["observed_at"].max().normalize()
    observed = (f"observed on {fmt_date(first)}" if first == last
                else f"observed between {fmt_date(first)} and {fmt_date(last)}")
    st.markdown(f"Showing **{plural(len(sources), 'food source')}** and "
                f"**{plural(len(shown), 'item')}**, priced {price_text}, {observed}.")

    # ---- map -------------------------------------------------------------
    # The key changes when the pins change, so the map re-centres after filtering.
    sig = hashlib.md5("|".join(f"{s['name']}:{len(s['items'])}" for s in sources).encode(),
                      usedforsecurity=False).hexdigest()[:8]
    st_folium(build_map(sources), key=f"cfw_map_{sig}", height=540,
              use_container_width=True, returned_objects=[])

    # ---- table -----------------------------------------------------------
    with st.expander("Browse all entries"):
        table = shown.assign(_rank=shown["category_group"].map(CATEGORY_ORDER.index)).sort_values(
            ["source_name", "_rank", "price_php", "item_name"])
        st.dataframe(
            pd.DataFrame({
                "Food source": table["source_name"],
                "Campus area": table["campus_area"],
                "Category": [f"{g} ({n})" if (n := category_note(raw, g)) else g
                             for raw, g in zip(table["category"], table["category_group"])],
                "Item": table["item_name"],
                "Price (₱)": table["price_php"],
                "Observed": table["observed_at"].map(fmt_dt),
            }),
            hide_index=True, width="stretch",
        )

    with st.expander("About this data"):
        st.markdown(
            "- Student volunteers collected these entries as part of a citizen science project.\n"
            "- Each item shows the date and time a volunteer observed it. An item counts as "
            "available at that moment, based on what volunteers recorded or purchased during the visit.\n"
            "- Operating hours and serving sizes were not collected. \"Operates\" is the number of "
            "days per week that volunteers reported.\n"
            "- Prices can change, so check the observation date.\n"
            "- Volunteer names are not part of the data behind this map."
        )


if __name__ == "__main__":
    main()
