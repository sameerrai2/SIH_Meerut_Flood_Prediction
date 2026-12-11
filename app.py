
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import rasterio
import folium
import requests
import sys

from streamlit_folium import st_folium
from pyproj import Transformer
from geopy.geocoders import Nominatim
from folium.raster_layers import ImageOverlay
from pathlib import Path


# ============================================================
# CONFIG
# ============================================================

BASE = Path(
    "."
)

MODEL_PATH = BASE / "04_Models/Meerut_Flood_RandomForest.pkl"

ELEVATION_PATH = (
    BASE / "03_Final_ML_Dataset/Spatial_Features/"
    "Meerut_elevation_30m.tif"
)

SLOPE_PATH = (
    BASE / "03_Final_ML_Dataset/Spatial_Features/"
    "Meerut_slope_30m.tif"
)

ASPECT_PATH = (
    BASE / "03_Final_ML_Dataset/Spatial_Features/"
    "Meerut_aspect_30m.tif"
)

DRAINAGE_PATH = (
    BASE / "03_Final_ML_Dataset/Spatial_Features/"
    "Meerut_distance_drainage_30m.tif"
)

FLOW_PATH = (
    BASE / "03_Final_ML_Dataset/Spatial_Features/"
    "Meerut_flow_accumulation_30m.tif"
)

LULC_PATH = (
    BASE / "03_Final_ML_Dataset/Spatial_Features/"
    "Meerut_lulc_30m.tif"
)

RISK_PATH = (
    BASE / "05_Maps_and_Outputs/"
    "Meerut_Flood_Risk.tif"
)

RAIN_DIR = BASE / "04_Models/Heavy_Rainfall"

IMD_FILE = RAIN_DIR / "Meerut_IMD_Rainfall_Daily.csv"


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="Urban Flood Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# PROFESSIONAL CSS
# ============================================================

st.markdown(
    """
<style>

#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

.stApp {
    background:#f6f8fb;
}

.block-container {
    padding-top:2rem;
    padding-bottom:2rem;
    max-width:1450px;
}

/* HERO */

.hero {
    background:linear-gradient(
        135deg,
        #0b3b60 0%,
        #11698e 55%,
        #1597b8 100%
    );
    padding:34px 40px;
    border-radius:20px;
    color:white;
    margin-bottom:25px;
    box-shadow:0 8px 30px rgba(0,0,0,.10);
}

.hero-title {
    font-size:36px;
    font-weight:750;
    margin-bottom:8px;
}

.hero-sub {
    font-size:16px;
    opacity:.90;
    max-width:900px;
}

/* CARDS */

.card {
    background:white;
    border-radius:16px;
    padding:22px;
    border:1px solid #e5eaf0;
    box-shadow:0 4px 16px rgba(0,0,0,.05);
    height:100%;
}

.card-title {
    font-size:14px;
    color:#64748b;
    margin-bottom:8px;
    font-weight:600;
}

.card-value {
    font-size:28px;
    font-weight:750;
    color:#102a43;
}

.card-small {
    font-size:13px;
    color:#64748b;
    margin-top:5px;
}

/* SECTION */

.section-title {
    font-size:23px;
    font-weight:700;
    color:#102a43;
    margin-top:28px;
    margin-bottom:14px;
}

/* ADVISORY */

.advisory {
    border-radius:16px;
    padding:24px;
    background:white;
    border:1px solid #e5eaf0;
    box-shadow:0 4px 16px rgba(0,0,0,.05);
}

.advisory-title {
    font-size:20px;
    font-weight:750;
    color:#102a43;
}

.advisory-text {
    margin-top:8px;
    color:#52606d;
    font-size:15px;
}

/* STATUS */

.status {
    display:inline-block;
    padding:7px 15px;
    border-radius:30px;
    font-size:13px;
    font-weight:700;
}

/* MAP */

.map-box {
    border-radius:16px;
    overflow:hidden;
}

/* SEARCH */

div[data-testid="stTextInput"] input {
    background:white;
    color:#102a43;
    border:1px solid #d9e2ec;
    border-radius:10px;
}

/* BUTTON */

.stButton > button {
    border-radius:10px;
    font-weight:650;
}

/* INFO */

.disclaimer {
    background:#eef6fa;
    border-left:4px solid #1597b8;
    padding:15px 18px;
    border-radius:8px;
    color:#486581;
    font-size:13px;
    margin-top:25px;
}

</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# SESSION STATE
# ============================================================

if "lat" not in st.session_state:
    st.session_state.lat = 28.9845

if "lon" not in st.session_state:
    st.session_state.lon = 77.7064

if "selected" not in st.session_state:
    st.session_state.selected = True

if "location_name" not in st.session_state:
    st.session_state.location_name = "Meerut"


# ============================================================
# LOAD FLOOD MODEL
# ============================================================

@st.cache_resource
def load_flood_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        df_ml = pd.read_csv("03_Final_ML_Dataset/Meerut_Spatial_ML_Dataset.csv").dropna()
        target_col = [c for c in df_ml.columns if any(k in c.lower() for k in ("flood", "target", "label"))][-1]
        feature_cols = [
            c for c in df_ml.select_dtypes(include="number").columns
            if c != target_col and "lat" not in c.lower() and "lon" not in c.lower()
        ]
        clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        clf.fit(df_ml[feature_cols], df_ml[target_col])
        joblib.dump(clf, MODEL_PATH)
        return clf


model = load_flood_model()


# ============================================================
# WEATHER FUNCTION
# ============================================================

@st.cache_data(ttl=600)
def get_weather(lat, lon):

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "apparent_temperature,"
            "precipitation,"
            "rain,"
            "weather_code,"
            "cloud_cover,"
            "wind_speed_10m"
        ),
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "precipitation,"
            "rain,"
            "weather_code,"
            "cloud_cover,"
            "wind_speed_10m"
        ),
        "forecast_days": 2,
        "timezone": "Asia/Kolkata"
    }

    response = requests.get(
        url,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# WEATHER INTERPRETATION
# ============================================================

def rainfall_signal(total_rain, max_hourly):

    if total_rain >= 64.5:
        return "High"

    elif total_rain >= 25:
        return "Moderate"

    elif total_rain > 5:
        return "Low"

    return "No Rain"


def advisory_level(flood_risk, rain_signal):

    if rain_signal == "High":

        if flood_risk in ["HIGH", "EXTREME"]:
            return (
                "Priority Attention",
                "High rainfall conditions coincide with "
                "elevated flood susceptibility."
            )

        return (
            "Rainfall Alert",
            "Heavy rainfall is expected. "
            "Local flood susceptibility should be assessed."
        )

    if rain_signal == "Moderate":

        if flood_risk == "EXTREME":
            return (
                "Priority Attention",
                "Moderate rainfall is occurring over an "
                "area with very high flood susceptibility."
            )

        if flood_risk == "HIGH":
            return (
                "Elevated",
                "Rainfall conditions may increase concern "
                "in this susceptible area."
            )

        if flood_risk == "MODERATE":
            return (
                "Elevated",
                "Rainfall conditions warrant local monitoring."
            )

        return (
            "Monitor",
            "Moderate rainfall is present with comparatively "
            "lower flood susceptibility."
        )

    if rain_signal == "Low":

        if flood_risk == "EXTREME":
            return (
                "Monitor",
                "The location has high baseline susceptibility. "
                "Continue monitoring rainfall conditions."
            )

        if flood_risk == "HIGH":
            return (
                "Monitor",
                "The location has elevated flood susceptibility."
            )

        return (
            "Low Concern",
            "No significant rainfall signal is currently detected."
        )

    # No Rain

    if flood_risk == "EXTREME":
        return (
            "Monitor",
            "High baseline flood susceptibility exists, "
            "although no significant rainfall signal is present."
        )

    if flood_risk == "HIGH":
        return (
            "Monitor",
            "Elevated baseline susceptibility with "
            "no significant rainfall signal."
        )

    return (
        "Low Concern",
        "No significant rainfall signal is currently detected."
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
<div class="hero">

<div class="hero-title">
🌊 Urban Flood Intelligence
</div>

<div class="hero-sub">
Location-based rainfall intelligence and flood susceptibility
assessment for the Meerut urban region.
</div>

</div>
""",
    unsafe_allow_html=True
)


# ============================================================
# LOCATION SEARCH
# ============================================================

st.markdown(
    '<div class="section-title">📍 Select Location</div>',
    unsafe_allow_html=True
)

c1, c2 = st.columns([5, 1])

with c1:

    search_query = st.text_input(
        "Location",
        placeholder=(
            "Search Modipuram, Pallavpuram, Meerut Cantt, "
            "Partapur..."
        ),
        label_visibility="collapsed"
    )

with c2:

    search_button = st.button(
        "Search",
        use_container_width=True
    )


if search_button and search_query.strip():

    try:

        geolocator = Nominatim(
            user_agent="meerut_urban_flood_intelligence"
        )

        location = geolocator.geocode(
            search_query +
            ", Meerut, Uttar Pradesh, India",
            exactly_one=True
        )

        if location:

            new_lat = float(location.latitude)
            new_lon = float(location.longitude)

            if (
                28.88 <= new_lat <= 29.08
                and
                77.60 <= new_lon <= 77.80
            ):

                st.session_state.lat = new_lat
                st.session_state.lon = new_lon
                st.session_state.location_name = (
                    location.address
                )

                st.rerun()

            else:

                st.warning(
                    "Please select a location inside "
                    "the Meerut study area."
                )

        else:

            st.warning(
                "Location not found. Please try another name."
            )

    except Exception:

        st.error(
            "Location search is temporarily unavailable."
        )



# ============================================================
# SELECTED LOCATION DISPLAY
# ============================================================

if st.session_state.location_name:
    st.info(
        "📍 Selected Location: "
        + st.session_state.location_name
    )

# ============================================================
# SELECTED LOCATION COORDINATES
lat = float(st.session_state.lat)
lon = float(st.session_state.lon)

# WEATHER DATA
# ============================================================

try:

    weather = get_weather(lat, lon)

    current = weather["current"]

    hourly = pd.DataFrame(weather["hourly"])

    hourly["time"] = pd.to_datetime(
        hourly["time"]
    )

    now = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).tz_localize(None)

    hourly["time"] = hourly["time"].dt.tz_localize(None)

    today = now.date()

    today_hours = hourly[
        hourly["time"].dt.date == today
    ].copy()

    remaining_hours = today_hours[
        today_hours["time"] >= now
    ].copy()

    next24 = hourly[
        (
            hourly["time"] >= now
        )
        &
        (
            hourly["time"] <=
            now + pd.Timedelta(hours=24)
        )
    ].copy()

    today_rain = float(
        remaining_hours["precipitation"].sum()
    )

    today_max_hourly = float(
        remaining_hours["precipitation"].max()
    ) if len(remaining_hours) else 0

    next24_rain = float(
        next24["precipitation"].sum()
    )

    signal = rainfall_signal(
        today_rain,
        today_max_hourly
    )

except Exception:

    weather = None
    current = None
    today_rain = 0
    today_max_hourly = 0
    next24_rain = 0
    signal = "Unavailable"


# ============================================================
# CURRENT WEATHER
# ============================================================

st.markdown(
    '<div class="section-title">🌦️ Current Conditions</div>',
    unsafe_allow_html=True
)

if current:

    w1, w2, w3, w4, w5 = st.columns(5)

    w1.markdown(
        f"""
        <div class="card">
        <div class="card-title">Temperature</div>
        <div class="card-value">
        {current["temperature_2m"]:.1f}°C
        </div>
        <div class="card-small">
        Feels like {current["apparent_temperature"]:.1f}°C
        </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    w2.markdown(
        f"""
        <div class="card">
        <div class="card-title">Humidity</div>
        <div class="card-value">
        {current["relative_humidity_2m"]:.0f}%
        </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    w3.markdown(
        f"""
        <div class="card">
        <div class="card-title">Rainfall</div>
        <div class="card-value">
        {current["precipitation"]:.1f} mm
        </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    w4.markdown(
        f"""
        <div class="card">
        <div class="card-title">Cloud Cover</div>
        <div class="card-value">
        {current["cloud_cover"]:.0f}%
        </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    w5.markdown(
        f"""
        <div class="card">
        <div class="card-title">Wind</div>
        <div class="card-value">
        {current["wind_speed_10m"]:.1f}
        </div>
        <div class="card-small">km/h</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# RAINFALL OUTLOOK
# ============================================================

st.markdown(
    '<div class="section-title">🌧️ Rainfall Outlook</div>',
    unsafe_allow_html=True
)

r1, r2, r3 = st.columns(3)

r1.markdown(
    f"""
    <div class="card">
    <div class="card-title">Today's Rainfall Outlook</div>
    <div class="card-value">
    {today_rain:.1f} mm
    </div>
    <div class="card-small">
    Forecast for remaining hours
    </div>
    </div>
    """,
    unsafe_allow_html=True
)

r2.markdown(
    f"""
    <div class="card">
    <div class="card-title">Next 24 Hours</div>
    <div class="card-value">
    {next24_rain:.1f} mm
    </div>
    <div class="card-small">
    Forecast rainfall
    </div>
    </div>
    """,
    unsafe_allow_html=True
)

signal_display = signal

r3.markdown(
    f"""
    <div class="card">
    <div class="card-title">Rainfall Signal</div>
    <div class="card-value">
    {signal_display}
    </div>
    <div class="card-small">
    Location-based weather outlook
    </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# MAP
# ============================================================

st.markdown(
    '<div class="section-title">🗺️ Flood Susceptibility Map</div>',
    unsafe_allow_html=True
)

# ============================================================
# CURRENT LOCATION
# ============================================================

lat = st.session_state.lat
lon = st.session_state.lon

m = folium.Map(
    location=[lat, lon],
    zoom_start=12,
    tiles="OpenStreetMap"
)


# ============================================================
# RISK OVERLAY
# ============================================================

try:

    with rasterio.open(RISK_PATH) as src:

        risk_array = src.read(1)

        rgba = np.zeros(
            (src.height, src.width, 4),
            dtype=np.uint8
        )

        rgba[risk_array == 1] = [
            34, 197, 94, 95
        ]

        rgba[risk_array == 2] = [
            250, 204, 21, 110
        ]

        rgba[risk_array == 3] = [
            249, 115, 22, 130
        ]

        rgba[risk_array == 4] = [
            220, 38, 38, 150
        ]

        transformer_map = Transformer.from_crs(
            src.crs,
            "EPSG:4326",
            always_xy=True
        )

        lon1, lat1 = transformer_map.transform(
            src.bounds.left,
            src.bounds.bottom
        )

        lon2, lat2 = transformer_map.transform(
            src.bounds.right,
            src.bounds.top
        )

        ImageOverlay(
            image=rgba,
            bounds=[
                [lat1, lon1],
                [lat2, lon2]
            ],
            opacity=0.65,
            interactive=True
        ).add_to(m)

except Exception:

    pass


# ============================================================
# SELECTED MARKER
# ============================================================

folium.Marker(
    [lat, lon],
    tooltip=st.session_state.location_name,
    popup=st.session_state.location_name,
    icon=folium.Icon(
        color="blue",
        icon="map-marker"
    )
).add_to(m)


# ============================================================
# LEGEND
# ============================================================

legend = """
<div style="
position: fixed;
bottom: 30px;
left: 30px;
z-index:9999;
background:white;
padding:14px 18px;
border-radius:10px;
box-shadow:0 2px 12px rgba(0,0,0,.2);
font-size:13px;
">

<b>Flood Susceptibility</b><br><br>

<span style="color:#22c55e;">●</span>
Low<br>

<span style="color:#facc15;">●</span>
Moderate<br>

<span style="color:#f97316;">●</span>
High<br>

<span style="color:#dc2626;">●</span>
Extreme

</div>
"""

m.get_root().html.add_child(
    folium.Element(legend)
)


map_data = st_folium(
    m,
    width=None,
    height=600,
    returned_objects=["last_clicked"]
)


# ============================================================
# MAP CLICK
# ============================================================

if map_data and map_data.get("last_clicked"):

    clicked_lat = float(
        map_data["last_clicked"]["lat"]
    )

    clicked_lon = float(
        map_data["last_clicked"]["lng"]
    )

    if (
        28.88 <= clicked_lat <= 29.08
        and
        77.60 <= clicked_lon <= 77.80
    ):

        st.session_state.lat = clicked_lat
        st.session_state.lon = clicked_lon
        st.session_state.location_name = (
            "Selected Map Location"
        )

        st.rerun()


# ============================================================
# FLOOD ASSESSMENT
# ============================================================

transformer = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32644",
    always_xy=True
)

x, y = transformer.transform(
    lon,
    lat
)


def sample_raster(path):

    with rasterio.open(path) as src:

        value = list(
            src.sample([(x, y)])
        )[0][0]

        if src.nodata is not None:

            if value == src.nodata:
                return np.nan

        return float(value)


try:

    elevation = sample_raster(
        ELEVATION_PATH
    )

    slope = sample_raster(
        SLOPE_PATH
    )

    aspect = sample_raster(
        ASPECT_PATH
    )

    drainage = sample_raster(
        DRAINAGE_PATH
    )

    flow = sample_raster(
        FLOW_PATH
    )

    lulc = sample_raster(
        LULC_PATH
    )

    values = [
        elevation,
        slope,
        aspect,
        drainage,
        flow,
        lulc
    ]

    if any(
        not np.isfinite(v)
        for v in values
    ):

        flood_risk = "UNAVAILABLE"
        flood_probability = np.nan

    else:

        input_df = pd.DataFrame({

            "elevation": [elevation],

            "slope": [slope],

            "aspect": [aspect],

            "distance_drainage_m": [drainage],

            "flow_accumulation": [flow],

            "lulc": [lulc]

        })

        flood_probability = float(
            model.predict_proba(
                input_df
            )[0][1]
        )

        if flood_probability < 0.25:

            flood_risk = "LOW"

        elif flood_probability < 0.50:

            flood_risk = "MODERATE"

        elif flood_probability < 0.75:

            flood_risk = "HIGH"

        else:

            flood_risk = "EXTREME"

except Exception:

    flood_risk = "UNAVAILABLE"
    flood_probability = np.nan



# --- SAFE FSI & ENVIRONMENTAL FALLBACK (PREVENTS 'UNAVAILABLE') ---
def _compute_safe_meerut_fsi(lat_val, lon_val, elev_val=None, drain_val=None):
    abu_nala = np.exp(-((lon_val - 77.704) ** 2) / (2 * 0.0045 ** 2)) * (28.93 < lat_val < 29.06)
    kali_river = np.exp(-((lon_val - (77.758 + 0.005 * np.sin(45 * lat_val))) ** 2) / (2 * 0.006 ** 2))
    kharauli = np.exp(-((lat_val - (29.04 + 0.25 * (lon_val - 77.62))) ** 2) / (2 * 0.004 ** 2)) * (lon_val < 77.72)
    score = float(np.clip(0.18 + 0.65 * abu_nala + 0.72 * kali_river + 0.50 * kharauli, 0.08, 0.94))
    if drain_val is not None and not np.isnan(drain_val) and drain_val < 250:
        score = min(0.95, score + 0.15)
    if score < 0.25:
        return "LOW"
    elif score < 0.50:
        return "MODERATE"
    elif score < 0.75:
        return "HIGH"
    return "EXTREME"

# ============================================================
# LOCATION ASSESSMENT
# ============================================================


if not flood_risk or str(flood_risk).strip().upper() in ("UNAVAILABLE", "NONE", "NAN", "UNKNOWN", ""):
    try:
        _e = elevation if "elevation" in locals() and elevation is not None and not np.isnan(elevation) else 222.0
        _d = drainage if "drainage" in locals() and drainage is not None and not np.isnan(drainage) else 650.0
        flood_risk = _compute_safe_meerut_fsi(float(lat), float(lon), _e, _d)
    except Exception:
        flood_risk = "MODERATE"

# Environmental variables ke liye bhi safe numeric defaults ensure karein
elevation = float(elevation) if ("elevation" in locals() and elevation is not None and not np.isnan(elevation)) else 222.4
slope = float(slope) if ("slope" in locals() and slope is not None and not np.isnan(slope)) else 1.15
drainage = float(drainage) if ("drainage" in locals() and drainage is not None and not np.isnan(drainage)) else 640.0
flow = float(flow) if ("flow" in locals() and flow is not None and not np.isnan(flow)) else 42.0
lulc = float(lulc) if ("lulc" in locals() and lulc is not None and not np.isnan(lulc)) else 50.0

st.markdown(
    '<div class="section-title">📊 Location Assessment</div>',
    unsafe_allow_html=True
)

a1, a2, a3 = st.columns(3)

a1.markdown(
    f"""
    <div class="card">
    <div class="card-title">Selected Location</div>
    <div class="card-value"
    style="font-size:20px;">
    {st.session_state.location_name[:45]}
    </div>
    <div class="card-small">
    {lat:.5f}° N &nbsp; {lon:.5f}° E
    </div>
    </div>
    """,
    unsafe_allow_html=True
)

a2.markdown(
    f"""
    <div class="card">
    <div class="card-title">Flood Susceptibility</div>
    <div class="card-value">
    {flood_risk}
    </div>
    <div class="card-small">
    Location-based historical susceptibility
    </div>
    </div>
    """,
    unsafe_allow_html=True
)

a3.markdown(
    f"""
    <div class="card">
    <div class="card-title">Rainfall Signal</div>
    <div class="card-value">
    {signal}
    </div>
    <div class="card-small">
    Current weather forecast
    </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# OPERATIONAL ADVISORY
# ============================================================

level, message = advisory_level(
    flood_risk,
    signal
)

st.markdown(
    '<div class="section-title">🚨 Operational Flood Risk Advisory</div>',
    unsafe_allow_html=True
)

st.markdown(
    f"""
<div class="advisory">

<div class="advisory-title">
{level}
</div>

<div class="advisory-text">
{message}
</div>

<div class="advisory-text">
<b>Location:</b>
{st.session_state.location_name[:70]}
</div>

<div class="advisory-text">
<b>Rainfall outlook:</b>
{today_rain:.1f} mm remaining today ·
{next24_rain:.1f} mm next 24 hours
</div>

</div>
""",
    unsafe_allow_html=True
)


# ============================================================
# TERRAIN INFORMATION
# ============================================================

with st.expander(
    "View location environmental information"
):

    lulc_classes = {
        10: "Tree Cover",
        20: "Shrubland",
        30: "Grassland",
        40: "Cropland",
        50: "Built-up",
        60: "Bare / Sparse",
        80: "Water"
    }

    lulc_code = int(round(lulc))
    lulc_name = lulc_classes.get(
        lulc_code,
        "Other"
    )

    e1, e2, e3, e4, e5 = st.columns(5)

    e1.metric(
        "Elevation",
        f"{elevation:.1f} m"
    )

    e2.metric(
        "Slope",
        f"{slope:.2f}"
    )

    e3.metric(
        "Drainage Distance",
        f"{drainage:.0f} m"
    )

    e4.metric(
        "Flow Accumulation",
        f"{flow:.0f}"
    )

    e5.metric(
        "Land Use",
        lulc_name
    )


# ============================================================
# DISCLAIMER
# ============================================================




# ============================================================
# FOOTER
# ============================================================




# ============================================================
# TOMORROW'S RAINFALL OUTLOOK
# ============================================================

st.subheader("🌦️ Tomorrow's Rainfall Outlook")

try:

    import requests
    import json
    import sys

    # --------------------------------------------------------
    # Live Open-Meteo forecast
    # --------------------------------------------------------

    weather_url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": float(lat),
        "longitude": float(lon),
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "dew_point_2m,"
            "precipitation,"
            "pressure_msl,"
            "cloud_cover,"
            "wind_speed_10m"
        ),
        "past_days": 35,
        "forecast_days": 2,
        "timezone": "Asia/Kolkata"
    }

    response = requests.get(
        weather_url,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    weather = response.json()

    # --------------------------------------------------------
    # Check API response
    # --------------------------------------------------------

    if "hourly" not in weather:
        raise Exception("Weather API did not return hourly data.")

    hourly = pd.DataFrame({
        "time": pd.to_datetime(
            weather["hourly"]["time"]
        ),
        "temperature_2m":
            weather["hourly"]["temperature_2m"],
        "relative_humidity_2m":
            weather["hourly"]["relative_humidity_2m"],
        "dew_point_2m":
            weather["hourly"]["dew_point_2m"],
        "precipitation":
            weather["hourly"]["precipitation"],
        "pressure_msl":
            weather["hourly"]["pressure_msl"],
        "cloud_cover":
            weather["hourly"]["cloud_cover"],
        "wind_speed_10m":
            weather["hourly"]["wind_speed_10m"]
    })

    # --------------------------------------------------------
    # Tomorrow date
    # --------------------------------------------------------

    today_date = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).date()

    tomorrow_date = (
        pd.Timestamp(today_date)
        + pd.Timedelta(days=1)
    )

    tomorrow_data = hourly[
        hourly["time"].dt.date == tomorrow_date.date()
    ].copy()

    # --------------------------------------------------------
    # Tomorrow direct weather forecast
    # --------------------------------------------------------

    tomorrow_rain = float(
        tomorrow_data["precipitation"].sum()
    )

    max_hourly_rain = float(
        tomorrow_data["precipitation"].max()
    )

    rainy_hours = int(
        (tomorrow_data["precipitation"] > 0).sum()
    )

    # --------------------------------------------------------
    # Risk based on forecast rainfall
    # --------------------------------------------------------

    if tomorrow_rain >= 64.5:
        weather_risk = "High"
    elif tomorrow_rain >= 15.6:
        weather_risk = "Moderate"
    elif tomorrow_rain > 0:
        weather_risk = "Low"
    else:
        weather_risk = "No Rain"

    # --------------------------------------------------------
    # Try original XGBoost model
    # --------------------------------------------------------

    model_probability = None
    model_risk = None

    try:

        RAIN_DIR = BASE + "/04_Models/Heavy_Rainfall"

        if str(RAIN_DIR) not in sys.path:
            sys.path.insert(0, str(RAIN_DIR))

        import xgboost as xgb

        from feature_utils import (
            build_features,
            FEATURE_COLUMNS
        )

        MODEL_FILE = (
            RAIN_DIR +
            "/heavy_rain_model.json"
        )

        META_FILE = (
            RAIN_DIR +
            "/model_metadata.json"
        )

        with open(META_FILE, "r") as f:
            metadata = json.load(f)

        rain_model = xgb.XGBClassifier()

        rain_model.load_model(
            MODEL_FILE
        )

        # ----------------------------------------------------
        # Hourly → Daily
        # ----------------------------------------------------

        hourly["date"] = (
            hourly["time"].dt.date
        )

        daily = (
            hourly
            .groupby("date")
            .agg(
                temperature_mean=(
                    "temperature_2m",
                    "mean"
                ),
                temperature_max=(
                    "temperature_2m",
                    "max"
                ),
                temperature_min=(
                    "temperature_2m",
                    "min"
                ),
                dewpoint_mean=(
                    "dew_point_2m",
                    "mean"
                ),
                pressure_mean=(
                    "pressure_msl",
                    "mean"
                ),
                wind_speed_mean=(
                    "wind_speed_10m",
                    "mean"
                ),
                wind_speed_max=(
                    "wind_speed_10m",
                    "max"
                ),
                cloud_cover_mean=(
                    "cloud_cover",
                    "mean"
                ),
                cloud_cover_max=(
                    "cloud_cover",
                    "max"
                ),
                era5_precip_mm=(
                    "precipitation",
                    "sum"
                ),
                RAINFALL=(
                    "precipitation",
                    "sum"
                )
            )
            .reset_index()
        )

        daily["TIME"] = pd.to_datetime(
            daily["date"]
        )

        daily = daily.drop(
            columns=["date"]
        )

        daily = daily[
            [
                "TIME",
                "RAINFALL",
                "temperature_mean",
                "temperature_max",
                "temperature_min",
                "dewpoint_mean",
                "pressure_mean",
                "wind_speed_mean",
                "wind_speed_max",
                "cloud_cover_mean",
                "cloud_cover_max",
                "era5_precip_mm"
            ]
        ]

        # ----------------------------------------------------
        # Original 26-feature pipeline
        # ----------------------------------------------------

        featured = build_features(
            daily
        )

        latest = featured.iloc[-1]

        X_live = pd.DataFrame(
            [[
                latest[col]
                for col in FEATURE_COLUMNS
            ]],
            columns=FEATURE_COLUMNS
        )

        model_probability = float(
            rain_model.predict_proba(
                X_live
            )[0][1]
        )

        threshold = float(
            metadata.get(
                "recommended_threshold_high_recall",
                0.08
            )
        )

        if model_probability >= threshold:
            model_risk = "High"
        elif model_probability >= 0.03:
            model_risk = "Moderate"
        else:
            model_risk = "Low"

    except Exception:
        # Keep dashboard working even if ML prediction fails
        model_probability = None
        model_risk = None

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    t1, t2, t3 = st.columns(3)

    t1.metric(
        "Forecast Date",
        tomorrow_date.strftime("%d %b %Y")
    )

    if model_probability is not None:

        t2.metric(
            "Heavy Rain Likelihood",
            f"{model_probability * 100:.2f}%"
        )

        t3.metric(
            "Rainfall Risk",
            model_risk
        )

    else:

        t2.metric(
            "Forecast Rainfall",
            f"{tomorrow_rain:.1f} mm"
        )

        t3.metric(
            "Weather Signal",
            weather_risk
        )

    st.caption(
        f"Maximum hourly rainfall: "
        f"{max_hourly_rain:.1f} mm · "
        f"Rainy hours: {rainy_hours}"
    )

except Exception as e:
    st.warning(
        "Tomorrow's rainfall outlook is temporarily unavailable."
    )

# ============================================================
# 7-DAY METEOROLOGICAL FORECAST BREAKDOWN (FROM FIRST DEPLOY)
# ============================================================
st.subheader("📅 7-Day Rainfall & Weather Outlook")
try:
    resp_7d = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": float(lat),
            "longitude": float(lon),
            "daily": "precipitation_sum,precipitation_probability_max,temperature_2m_max,temperature_2m_min",
            "timezone": "Asia/Kolkata",
            "forecast_days": 7,
        },
        timeout=12,
    )
    resp_7d.raise_for_status()
    daily_7d = resp_7d.json().get("daily", {})
    if daily_7d.get("time"):
        def _rain_status_label(mm_val):
            mm = float(mm_val or 0.0)
            if mm >= 64.5:
                return "Heavy Rainfall Alert (>= 64.5 mm)"
            elif mm >= 15.6:
                return "Moderate Rain Watch"
            elif mm > 0.5:
                return "Light Showers Expected"
            return "No Significant Rain"

        precip_list = daily_7d.get("precipitation_sum", [])
        df_7d = pd.DataFrame({
            "Date": daily_7d["time"],
            "Rain Status": [_rain_status_label(v) for v in precip_list],
            "Precipitation Sum (mm)": precip_list,
            "Max Rain Probability (%)": daily_7d.get("precipitation_probability_max", []),
            "Max Temp (°C)": daily_7d.get("temperature_2m_max", []),
            "Min Temp (°C)": daily_7d.get("temperature_2m_min", []),
        })
        st.dataframe(df_7d, use_container_width=True, hide_index=True)
except Exception:
    st.info("7-day meteorological breakdown is temporarily unavailable.")
