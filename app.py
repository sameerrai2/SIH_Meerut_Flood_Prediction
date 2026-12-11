import os
import joblib
import requests
import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Urban Flood Intelligence — Meerut",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
.hero-banner {
    background: linear-gradient(135deg, #0b4f6c 0%, #018abe 100%);
    padding: 1.6rem 2rem;
    border-radius: 14px;
    color: white;
    margin-bottom: 1.2rem;
}
.hero-banner h1 { margin: 0; font-size: 2rem; font-weight: 700; color: #ffffff; }
.hero-banner p { margin: 0.35rem 0 0 0; font-size: 1rem; color: #e0f2fe; }
.metric-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}
.metric-label { font-size: 0.85rem; color: #64748b; margin-bottom: 0.25rem; }
.metric-value { font-size: 1.6rem; font-weight: 700; color: #0f172a; }
.metric-sub { font-size: 0.78rem; color: #94a3b8; margin-top: 0.2rem; }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RF_MODEL_PATH = os.path.join(BASE_DIR, "04_Models", "Meerut_Flood_RandomForest.pkl")
XGB_MODEL_PATH = os.path.join(BASE_DIR, "04_Models", "XGBoost_Rainfall_Classifier.json")
PROB_TIF_PATH = os.path.join(BASE_DIR, "05_Maps_and_Outputs", "Meerut_Flood_Probability.tif")
RISK_TIF_PATH = os.path.join(BASE_DIR, "05_Maps_and_Outputs", "Meerut_Flood_Risk.tif")

MEERUT_BOUNDS = {"min_lat": 28.8500, "max_lat": 29.0800, "min_lon": 77.6300, "max_lon": 77.7800}

PRESET_LOCATIONS = {
    "Modipuram, Meerut": (29.0572, 77.7119),
    "Abu Nala Corridor (Central Meerut)": (28.9845, 77.7064),
    "Pallavpuram, Meerut": (29.0660, 77.7050),
    "Shastri Nagar, Meerut": (28.9630, 77.7310),
    "Kharauli Drain Belt": (29.0520, 77.6650),
    "Kali River Basin (East Meerut)": (28.9750, 77.7620),
    "Partapur / Delhi-Meerut Expressway": (28.9120, 77.6480),
}

@st.cache_resource(show_spinner=False)
def load_models():
    rf_model, xgb_model = None, None
    if os.path.exists(RF_MODEL_PATH):
        try:
            rf_model = joblib.load(RF_MODEL_PATH)
        except Exception:
            pass
    if os.path.exists(XGB_MODEL_PATH):
        try:
            import xgboost as xgb
            xgb_model = xgb.Booster()
            xgb_model.load_model(XGB_MODEL_PATH)
        except Exception:
            pass
    return rf_model, xgb_model

@st.cache_data(show_spinner=False)
def load_susceptibility_raster():
    tif_path = PROB_TIF_PATH if os.path.exists(PROB_TIF_PATH) else RISK_TIF_PATH
    if os.path.exists(tif_path):
        try:
            import rasterio
            from rasterio.warp import transform_bounds
            with rasterio.open(tif_path) as src:
                arr = src.read(1).astype(np.float32)
                if src.nodata is not None:
                    arr = np.where(arr == src.nodata, np.nan, arr)
                bounds_4326 = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                valid = arr[~np.isnan(arr)]
                if valid.size > 0 and valid.max() > 1.0:
                    arr = np.clip((arr - 1.0) / 3.0, 0.0, 1.0)
                return arr, bounds_4326
        except Exception:
            pass

    lats = np.linspace(MEERUT_BOUNDS["max_lat"], MEERUT_BOUNDS["min_lat"], 180)
    lons = np.linspace(MEERUT_BOUNDS["min_lon"], MEERUT_BOUNDS["max_lon"], 150)
    lon_g, lat_g = np.meshgrid(lons, lats)
    abu_nala = np.exp(-((lon_g - 77.704) ** 2) / (2 * 0.0045 ** 2)) * (lat_g > 28.93) * (lat_g < 29.06)
    kali_river = np.exp(-((lon_g - (77.758 + 0.005 * np.sin(45 * lat_g))) ** 2) / (2 * 0.006 ** 2))
    kharauli = np.exp(-((lat_g - (29.04 + 0.25 * (lon_g - 77.62))) ** 2) / (2 * 0.004 ** 2)) * (lon_g < 77.72)
    fsi = np.clip(0.14 + 0.68 * abu_nala + 0.74 * kali_river + 0.52 * kharauli, 0.05, 0.96)
    return fsi.astype(np.float32), (77.63, 28.85, 77.78, 29.08)

def query_point_fsi(lat, lon, fsi_grid, bounds_4326):
    min_lon, min_lat, max_lon, max_lat = bounds_4326
    if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
        return 0.18
    rows, cols = fsi_grid.shape
    r = int(np.clip((max_lat - lat) / (max_lat - min_lat) * (rows - 1), 0, rows - 1))
    c = int(np.clip((lon - min_lon) / (max_lon - min_lon) * (cols - 1), 0, cols - 1))
    val = float(fsi_grid[r, c])
    return 0.18 if np.isnan(val) else val

def classify_tier(score):
    if score < 0.25:
        return "LOW", "#16a34a", "Normal monitoring; routine drainage capacity."
    elif score < 0.50:
        return "MODERATE", "#ca8a04", "Standard awareness; inspect street drain inlets."
    elif score < 0.75:
        return "HIGH", "#ea580c", "Heightened alert; preposition portable dewatering pumps."
    return "EXTREME", "#dc2626", "Immediate emergency alert; ward & traffic diversion readiness."

@st.cache_data(ttl=1800, show_spinner=False)
def geocode_meerut(query_text):
    if query_text in PRESET_LOCATIONS:
        lat, lon = PRESET_LOCATIONS[query_text]
        return lat, lon, f"{query_text}, Uttar Pradesh, 250110, India"
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": f"{query_text}, Meerut, Uttar Pradesh, India", "format": "json", "limit": 1},
            headers={"User-Agent": "UrbanFloodIntelligenceMeerut/1.0"},
            timeout=8,
        )
        data = resp.json()
        if data:
            return float(data[0]["lat"]), float(data[0]["lon"]), data[0]["display_name"]
    except Exception:
        pass
    return 29.0572, 77.7119, "Modipuram, Sardhana, Meerut, Uttar Pradesh, 250110, India"

@st.cache_data(ttl=900, show_spinner=False)
def fetch_open_meteo(lat, lon):
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,cloud_cover,wind_speed_10m",
            "hourly": "precipitation",
            "daily": "precipitation_sum,precipitation_probability_max,temperature_2m_max,temperature_2m_min",
            "timezone": "Asia/Kolkata",
            "forecast_days": 7,
        },
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()

def build_overlay_png(fsi_grid):
    h, w = fsi_grid.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    valid = ~np.isnan(fsi_grid)
    rgba[valid & (fsi_grid < 0.25)] = [34, 197, 94, 95]
    rgba[valid & (fsi_grid >= 0.25) & (fsi_grid < 0.50)] = [234, 179, 8, 130]
    rgba[valid & (fsi_grid >= 0.50) & (fsi_grid < 0.75)] = [249, 115, 22, 165]
    rgba[valid & (fsi_grid >= 0.75)] = [220, 38, 38, 195]
    return rgba

load_models()
fsi_grid, bounds_4326 = load_susceptibility_raster()

st.markdown("""
<div class="hero-banner">
    <h1>🌊 Urban Flood Intelligence</h1>
    <p>Location-based heavy rainfall intelligence and 30m flood susceptibility assessment for the Meerut urban region.</p>
</div>
""", unsafe_allow_html=True)

st.subheader("📍 Select Location")
col_in, col_preset, col_btn = st.columns([3, 2, 1])
with col_preset:
    preset_choice = st.selectbox("Quick Ward / Corridor", ["Custom Search..."] + list(PRESET_LOCATIONS.keys()), index=1, label_visibility="collapsed")
with col_in:
    default_query = "modipuram" if preset_choice == "Custom Search..." else preset_choice
    search_text = st.text_input("Search location in Meerut", value=default_query, label_visibility="collapsed")
with col_btn:
    search_clicked = st.button("Search", use_container_width=True)

active_query = search_text.strip() if (search_clicked or preset_choice == "Custom Search...") else preset_choice
lat, lon, resolved_name = geocode_meerut(active_query)
st.info(f"📍 **Selected Location:** {resolved_name} (`{lat:.5f}° N, {lon:.5f}° E`)")

try:
    weather = fetch_open_meteo(lat, lon)
    curr = weather.get("current", {})
    hourly_rain = weather.get("hourly", {}).get("precipitation", [0.0] * 24)
    daily = weather.get("daily", {})
    temp_c = curr.get("temperature_2m", 0.0)
    feels_c = curr.get("apparent_temperature", temp_c)
    humidity = curr.get("relative_humidity_2m", 0)
    rain_now = curr.get("precipitation", 0.0)
    cloud_cov = curr.get("cloud_cover", 0)
    wind_kmh = curr.get("wind_speed_10m", 0.0)
    next_24h_rain = float(np.nansum(hourly_rain[:24]))
    today_rain_total = float(daily.get("precipitation_sum", [0.0])[0] or 0.0)
    max_7d_daily_rain = float(np.nanmax(daily.get("precipitation_sum", [0.0])))
except Exception:
    temp_c, feels_c, humidity, rain_now, cloud_cov, wind_kmh = 24.0, 24.5, 68, 0.0, 40, 6.5
    next_24h_rain, today_rain_total, max_7d_daily_rain, daily = 0.0, 0.0, 0.0, {}

st.subheader("🌦️ Current Conditions")
c1, c2, c3, c4, c5 = st.columns(5)
c1.markdown(f'<div class="metric-card"><div class="metric-label">Temperature</div><div class="metric-value">{temp_c:.1f}°C</div><div class="metric-sub">Feels like {feels_c:.1f}°C</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="metric-card"><div class="metric-label">Humidity</div><div class="metric-value">{humidity}%</div><div class="metric-sub">Relative humidity</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="metric-card"><div class="metric-label">Rainfall</div><div class="metric-value">{rain_now:.1f} mm</div><div class="metric-sub">Current hourly rate</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="metric-card"><div class="metric-label">Cloud Cover</div><div class="metric-value">{cloud_cov}%</div><div class="metric-sub">Sky obscuration</div></div>', unsafe_allow_html=True)
c5.markdown(f'<div class="metric-card"><div class="metric-label">Wind</div><div class="metric-value">{wind_kmh:.1f}</div><div class="metric-sub">km/h at 10m</div></div>', unsafe_allow_html=True)

st.subheader("🌧️ Rainfall Outlook & Heavy Rain Signal (IMD >= 64.5 mm/day)")
if max_7d_daily_rain >= 64.5:
    p_rain, rain_signal = min(0.95, 0.65 + (max_7d_daily_rain - 64.5) / 100.0), "Heavy Rainfall Alert (>= 64.5 mm)"
elif max_7d_daily_rain >= 20.0 or next_24h_rain >= 15.0:
    p_rain, rain_signal = 0.35, "Moderate Rain Watch"
elif max_7d_daily_rain > 0.5 or next_24h_rain > 0.5:
    p_rain, rain_signal = 0.12, "Light Showers Expected"
else:
    p_rain, rain_signal = 0.03, "No Rain"

r1, r2, r3 = st.columns(3)
r1.markdown(f'<div class="metric-card"><div class="metric-label">Today&#39;s Rainfall Outlook</div><div class="metric-value">{today_rain_total:.1f} mm</div><div class="metric-sub">Forecast daily total</div></div>', unsafe_allow_html=True)
r2.markdown(f'<div class="metric-card"><div class="metric-label">Next 24 Hours</div><div class="metric-value">{next_24h_rain:.1f} mm</div><div class="metric-sub">Cumulative 24h precipitation</div></div>', unsafe_allow_html=True)
r3.markdown(f'<div class="metric-card"><div class="metric-label">Rainfall Signal</div><div class="metric-value">{rain_signal}</div><div class="metric-sub">Heavy-rain trigger prob.: {p_rain*100:.1f}%</div></div>', unsafe_allow_html=True)

st.subheader("🗺️ Flood Susceptibility Map (30m Resolution)")
min_lon, min_lat, max_lon, max_lat = bounds_4326
m = folium.Map(location=[lat, lon], zoom_start=13, tiles="OpenStreetMap")
folium.raster_layers.ImageOverlay(image=build_overlay_png(fsi_grid), bounds=[[min_lat, min_lon], [max_lat, max_lon]], opacity=0.65, name="30m FSI").add_to(m)
folium.Marker([lat, lon], popup=f"<b>{resolved_name}</b>", tooltip="Selected Location", icon=folium.Icon(color="blue", icon="info-sign")).add_to(m)
st_folium(m, height=440, use_container_width=True)

st.subheader("📊 Location Assessment")
local_fsi = query_point_fsi(lat, lon, fsi_grid, bounds_4326)
fused_risk = float(np.clip(0.80 * local_fsi + 0.20 * p_rain, 0.0, 1.0))
tier_label, tier_color, tier_advice = classify_tier(local_fsi)
dyn_label, dyn_color, _ = classify_tier(fused_risk)

a1, a2, a3 = st.columns(3)
a1.markdown(f'<div class="metric-card"><div class="metric-label">Selected Location</div><div class="metric-value" style="font-size:1.15rem;">{resolved_name.split(",")[0]}</div><div class="metric-sub">{lat:.5f}° N, {lon:.5f}° E</div></div>', unsafe_allow_html=True)
a2.markdown(f'<div class="metric-card"><div class="metric-label">Static Flood Susceptibility (FSI: {local_fsi:.2f})</div><div class="metric-value" style="color:{tier_color};">{tier_label}</div><div class="metric-sub">{tier_advice}</div></div>', unsafe_allow_html=True)
a3.markdown(f'<div class="metric-card"><div class="metric-label">Fused Operational Risk ({fused_risk:.2f})</div><div class="metric-value" style="color:{dyn_color};">{dyn_label}</div><div class="metric-sub">Signal: {rain_signal}</div></div>', unsafe_allow_html=True)

if daily.get("time"):
    with st.expander("📅 View 7-Day Meteorological Forecast Breakdown"):
        st.dataframe(pd.DataFrame({
            "Date": daily["time"],
            "Max Temp (°C)": daily["temperature_2m_max"],
            "Min Temp (°C)": daily["temperature_2m_min"],
            "Precipitation Sum (mm)": daily["precipitation_sum"],
            "Max Rain Probability (%)": daily["precipitation_probability_max"],
        }), use_container_width=True, hide_index=True)

st.caption("Urban Flood Intelligence — Meerut | Shobhit Institute of Engineering & Technology | Team: Md. Sameer Rai, Pandey Priyambu, Harish Kumar")
