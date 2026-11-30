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

DEFAULT_CENTER = (7.0850, 125.4850)  # UP Mindanao, used only if there are no pins
PIN_COLOR = "darkred"  # UP maroon, closest Folium pin colour
ESRI_SATELLITE = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                  "World_Imagery/MapServer/tile/{z}/{y}/{x}")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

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
    return df


def group_sources(df: pd.DataFrame) -> list[dict]:
    """One dict per food source, i.e. one pin per source."""
    sources = []
    for (name, area), g in df.groupby(["source_name", "campus_area"], sort=True):
        sources.append({
            "name": name,
            "area": area,
            "lat": float(g["latitude"].mean()),
            "lon": float(g["longitude"].mean()),
            "frequencies": list(dict.fromkeys(g["frequency"].dropna())),
            "items": g.sort_values(["price_php", "item_name"]),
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

def popup_html(src: dict) -> str:
    items: pd.DataFrame = src["items"]
    freqs = src["frequencies"]

    if not freqs:
        operates = "Not reported"
    elif len(freqs) == 1:
        operates = safe(freqs[0])
    else:
        operates = (safe(" / ".join(freqs))
                    + ' <span style="color:#b45309">(reports differ)</span>')

    lo, hi = items["price_php"].min(), items["price_php"].max()
    prices = peso(lo) if lo == hi else f"{peso(lo)} to {peso(hi)}"
    n = len(items)

    rows = "".join(
        "<tr style='border-bottom:1px solid #eee'>"
        f"<td style='padding:3px 6px'>{safe(r.item_name)}</td>"
        f"<td style='padding:3px 6px'>{safe(r.category)}</td>"
        f"<td style='padding:3px 6px;text-align:right'>{safe(peso(r.price_php))}</td>"
        f"<td style='padding:3px 6px;white-space:nowrap'>{safe(fmt_dt(r.observed_at))}</td>"
        "</tr>"
        for r in items.itertuples()
    )

    return (
        "<div style=\"font-family:system-ui,'Segoe UI',Arial,sans-serif;font-size:13px;"
        "line-height:1.45;color:#222;width:440px;max-width:100%\">"
        f"<div style='font-size:16px;font-weight:700;color:#7b1113'>{safe(src['name'])}</div>"
        f"<div style='color:#555;margin-bottom:6px'>{safe(src['area'])}</div>"
        f"<div><b>Operates:</b> {operates}</div>"
        f"<div><b>Items recorded:</b> {n}</div>"
        f"<div><b>Prices:</b> {safe(prices)}</div>"
        f"<div><b>Last observed:</b> {safe(fmt_dt(items['observed_at'].max()))}</div>"
        "<div style='max-height:230px;overflow-y:auto;margin-top:8px;border-top:1px solid #ccc'>"
        "<table style='border-collapse:collapse;width:100%'>"
        "<thead><tr style='text-align:left;background:#f6f6f6'>"
        "<th style='padding:4px 6px'>Item</th><th style='padding:4px 6px'>Category</th>"
        "<th style='padding:4px 6px;text-align:right'>Price</th>"
        "<th style='padding:4px 6px'>Observed</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
        "<div style='margin-top:6px;font-size:11px;color:#666'>"
        "An item is listed as available at the time shown. Entries are anonymous.</div>"
        "</div>"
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

    for s in sources:
        n = len(s["items"])
        folium.Marker(
            location=[s["lat"], s["lon"]],
            tooltip=safe(f"{s['name']} ({n} item{'s' if n != 1 else ''})"),
            popup=folium.Popup(popup_html(s), max_width=480),
            icon=folium.Icon(color=PIN_COLOR, icon="cutlery", prefix="glyphicon"),
        ).add_to(m)

    if len(points) > 1:
        m.fit_bounds(points, padding=(60, 60), max_zoom=18)

    folium.LayerControl(collapsed=True).add_to(m)
    return m


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Campus Food Watch | UP Mindanao",
                       page_icon="🍚", layout="wide")

    st.title("Wala ba kayong kanin bossing?")
    st.markdown("**Campus Food Watch** at UP Mindanao. Click a pin to see what volunteers "
                "recorded at that food source, what it costs, and when each item was observed.")

    try:
        df = load_data(str(DATA_FILE), DATA_FILE.stat().st_mtime)
    except FileNotFoundError:
        st.error(f"Could not find {DATA_FILE.name}. Run prepare_data.py first to create it.")
        st.stop()
    except ValueError as err:
        st.error(str(err))
        st.stop()

    # ---- filters ---------------------------------------------------------
    with st.sidebar:
        st.header("Filters")
        areas = st.multiselect("Campus area", sorted(df["campus_area"].unique()),
                               help="Leave empty to show every area.")
        cats = st.multiselect("Food category", sorted(df["category"].unique()),
                              help="Leave empty to show every category.")
        query = st.text_input("Search item or food source", placeholder="pastil, vending machine")

        pmin, pmax = math.floor(df["price_php"].min()), math.ceil(df["price_php"].max())
        max_price = st.slider("Maximum price (₱)", pmin, pmax, pmax) if pmin < pmax else pmax

    mask = df["price_php"] <= max_price
    if areas:
        mask &= df["campus_area"].isin(areas)
    if cats:
        mask &= df["category"].isin(cats)
    q = query.strip()
    if q:
        mask &= (df["item_name"].str.contains(q, case=False, regex=False)
                 | df["source_name"].str.contains(q, case=False, regex=False))
    shown = df[mask]

    if shown.empty:
        st.info("No items match these filters. Try raising the maximum price or clearing a filter.")
        st.stop()

    # ---- summary ---------------------------------------------------------
    sources = group_sources(shown)
    c1, c2, c3 = st.columns(3)
    c1.metric("Food sources", len(sources))
    c2.metric("Items recorded", len(shown))
    lo, hi = shown["price_php"].min(), shown["price_php"].max()
    c3.metric("Price range", peso(lo) if lo == hi else f"{peso(lo)} to {peso(hi)}")

    first, last = shown["observed_at"].min().normalize(), shown["observed_at"].max().normalize()
    st.caption(f"Observed on {fmt_date(first)}." if first == last
               else f"Observed between {fmt_date(first)} and {fmt_date(last)}.")

    # ---- map -------------------------------------------------------------
    # The key changes when the pins change, so the map re-centres after filtering.
    sig = hashlib.md5("|".join(f"{s['name']}:{len(s['items'])}" for s in sources).encode(),
                      usedforsecurity=False).hexdigest()[:8]
    st_folium(build_map(sources), key=f"cfw_map_{sig}", height=560,
              use_container_width=True, returned_objects=[])

    # ---- table -----------------------------------------------------------
    with st.expander("Browse all entries"):
        table = shown.sort_values(["source_name", "price_php", "item_name"])
        st.dataframe(
            pd.DataFrame({
                "Food source": table["source_name"],
                "Campus area": table["campus_area"],
                "Item": table["item_name"],
                "Category": table["category"],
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
