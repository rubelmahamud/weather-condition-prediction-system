"""
7-Day Forecast page: runs the trained Decision Tree on live weather data
from Open-Meteo (free, no API key) for the next 7 days.
"""

import json
import os
import urllib.parse
import urllib.request
from datetime import date

import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="7-Day Rain Forecast", page_icon="📅", layout="wide")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "models", "weather_dt_model.joblib")
RAIN_C, DRY_C = "#2F6DB5", "#F2A541"

CITIES = {
    "Dhaka": (23.81, 90.41), "Chattogram": (22.36, 91.78), "Sylhet": (24.89, 91.87),
    "Rajshahi": (24.37, 88.60), "Khulna": (22.85, 89.54), "Barishal": (22.70, 90.37),
    "Rangpur": (25.74, 89.28), "Mymensingh": (24.75, 90.41),
}

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, p, li, label, input, button, h1, h2, h3, .stMarkdown { font-family: 'Poppins', sans-serif; }
[data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded' !important; }
.block-container { padding-top: 1.6rem; max-width: 1250px; }
header[data-testid="stHeader"] { background: transparent; }
.hero { border-radius: 22px; padding: 28px 36px; color: #fff; margin-bottom: 8px;
  background: linear-gradient(120deg, #0F2C59 0%, #1F5AA6 55%, #4FA3E0 100%);
  box-shadow: 0 14px 40px rgba(15, 44, 89, .25); }
.hero .title { font-size: 32px; font-weight: 700; margin-bottom: 6px; }
.hero .sub { font-size: 15px; opacity: .9; margin: 0; }
.day { border-radius: 18px; padding: 16px 8px; text-align: center; color: #fff;
  box-shadow: 0 8px 22px rgba(0,0,0,.12); }
.day.rain { background: linear-gradient(160deg, #0F2C59, #2F6DB5 60%, #5FB0E8); }
.day.dry  { background: linear-gradient(160deg, #E8772E, #F2A541 60%, #FFD36E); }
.day .n { font-weight: 600; font-size: 15px; }
.day .d { font-size: 12px; opacity: .9; }
.day .e { font-size: 42px; line-height: 1.3; }
.day .p { font-size: 24px; font-weight: 700; }
.day .l { font-size: 12.5px; opacity: .95; }
.day .t { font-size: 12px; opacity: .9; margin-top: 4px; }
</style>
""")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=1800, show_spinner="Fetching live weather…")
def fetch_forecast(lat, lon):
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "timezone": "Asia/Dhaka", "forecast_days": 7,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,pressure_msl",
        "daily": "temperature_2m_min,temperature_2m_max,wind_gusts_10m_max",
    })
    with urllib.request.urlopen(f"https://api.open-meteo.com/v1/forecast?{q}", timeout=15) as r:
        data = json.load(r)
    h, d = data["hourly"], data["daily"]
    rows = []
    for i, day in enumerate(d["time"]):
        at9, at3 = i * 24 + 9, i * 24 + 15
        rows.append({
            "Date": day,
            "MinTemp": d["temperature_2m_min"][i], "MaxTemp": d["temperature_2m_max"][i],
            "Temp9am": h["temperature_2m"][at9], "Temp3pm": h["temperature_2m"][at3],
            "Humidity9am": h["relative_humidity_2m"][at9], "Humidity3pm": h["relative_humidity_2m"][at3],
            "WindGustSpeed": d["wind_gusts_10m_max"][i],
            "WindSpeed9am": h["wind_speed_10m"][at9], "WindSpeed3pm": h["wind_speed_10m"][at3],
            "Pressure9am": h["pressure_msl"][at9], "Pressure3pm": h["pressure_msl"][at3],
        })
    return pd.DataFrame(rows)


def day_name(d, i):
    return "Today" if i == 0 else "Tomorrow" if i == 1 else d.strftime("%A")


bundle = load_model()
model, FEATURES = bundle["model"], bundle["features"]

st.html("""
<div class="hero">
  <div class="title">📅 7-Day Rain Forecast</div>
  <p class="sub">Live weather for the next 7 days from <b>Open-Meteo</b>, fed into the same
    trained <b>Decision Tree</b> model to predict <b>Rain / No Rain</b> for each day.</p>
</div>
""")

city = st.selectbox("City", list(CITIES), index=0)

try:
    df = fetch_forecast(*CITIES[city])
except Exception:
    st.error("Could not load live weather right now. Please check the connection and try again.")
    st.stop()

df["Chance"] = model.predict_proba(df[FEATURES])[:, 1]
df["Rain"] = df["Chance"] >= 0.5
df["Day"] = [day_name(date.fromisoformat(d), i) for i, d in enumerate(df["Date"])]

cols = st.columns(7)
for col, r in zip(cols, df.itertuples()):
    d = date.fromisoformat(r.Date)
    kind, emoji, label = ("rain", "🌧️", "Rain likely") if r.Rain else ("dry", "☀️", "No rain")
    col.html(f"""
    <div class="day {kind}">
      <div class="n">{r.Day}</div><div class="d">{d.strftime('%d %b')}</div>
      <div class="e">{emoji}</div>
      <div class="p">{r.Chance:.1%}</div><div class="l">{label}</div>
      <div class="t">{r.MinTemp:.0f}° / {r.MaxTemp:.0f}°C</div>
    </div>""")

st.subheader("Chance of rain by day")
chart = (alt.Chart(df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
    x=alt.X("Day:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
    y=alt.Y("Chance:Q", title="Chance of rain", axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, 1])),
    color=alt.condition("datum.Chance >= 0.5", alt.value(RAIN_C), alt.value(DRY_C)),
    tooltip=["Day", "Date", alt.Tooltip("Chance:Q", format=".1%")],
) + alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[5, 4], color="#7A8AA3")
    .encode(y="y:Q")).properties(height=300)
st.altair_chart(chart, use_container_width=True)

with st.expander("Weather values used for each day"):
    show = df[["Day", "Date"] + FEATURES].set_index("Day")
    st.dataframe(show.style.format({f: "{:.1f}" for f in FEATURES}), use_container_width=True)

st.caption("Weather data: Open-Meteo (updated every 30 minutes). Morning values are taken at "
           "9 am and afternoon values at 3 pm, Bangladesh time. This is a learning-project "
           "prediction from a Decision Tree model, not an official weather forecast.")
