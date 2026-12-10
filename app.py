"""
Streamlit user interface for the Weather Condition Prediction System.

Run locally:
    streamlit run app.py
"""

import json
import os
import urllib.parse
import urllib.request
from datetime import date, timedelta

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Weather Condition Prediction", page_icon="🌦️", layout="wide",
                   initial_sidebar_state="collapsed")

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "models", "weather_dt_model.joblib")
DATA_PATH = os.path.join(BASE, "data_raw", "Weather_Data.csv")
METRICS_PATH = os.path.join(BASE, "results", "metrics.json")
FIG_DIR = os.path.join(BASE, "figures")
REPO = "https://github.com/rubelmahamud/weather-condition-prediction-system"
COLAB = ("https://colab.research.google.com/github/rubelmahamud/"
         "weather-condition-prediction-system/blob/main/Weather_Condition_Prediction.ipynb")

RAIN_C, DRY_C, INK = "#2F6DB5", "#F2A541", "#1B2B44"

LABELS = {
    "MinTemp": "Minimum temperature (°C)",
    "MaxTemp": "Maximum temperature (°C)",
    "Temp9am": "Temperature at 9 am (°C)",
    "Temp3pm": "Temperature at 3 pm (°C)",
    "Humidity9am": "Humidity at 9 am (%)",
    "Humidity3pm": "Humidity at 3 pm (%)",
    "WindGustSpeed": "Strongest wind gust (km/h)",
    "WindSpeed9am": "Wind speed at 9 am (km/h)",
    "WindSpeed3pm": "Wind speed at 3 pm (km/h)",
    "Pressure9am": "Pressure at 9 am (hPa)",
    "Pressure3pm": "Pressure at 3 pm (hPa)",
}
GROUPS = [
    ("🌡️", "Temperature", "°C", ["MinTemp", "MaxTemp", "Temp9am", "Temp3pm"]),
    ("💧", "Humidity", "%", ["Humidity9am", "Humidity3pm"]),
    ("🌬️", "Wind speed", "km/h", ["WindGustSpeed", "WindSpeed9am", "WindSpeed3pm"]),
    ("🧭", "Atmospheric pressure", "hPa", ["Pressure9am", "Pressure3pm"]),
]
SHORT = {f: LABELS[f].replace("Temperature", "Temp.").replace(" (°C)", " °C")
         .replace(" (%)", " %").replace(" (km/h)", "").replace(" (hPa)", "") for f in LABELS}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, p, li, label, input, textarea, button, h1, h2, h3, h4, .stMarkdown {
  font-family: 'Poppins', sans-serif; }
[data-testid="stIconMaterial"], .material-symbols-rounded {
  font-family: 'Material Symbols Rounded' !important; }
.block-container { padding-top: 1.6rem; max-width: 1250px; }
header[data-testid="stHeader"] { background: transparent; }

.hero {
  position: relative; overflow: hidden; border-radius: 22px; padding: 34px 40px;
  background: linear-gradient(120deg, #0F2C59 0%, #1F5AA6 55%, #4FA3E0 100%);
  color: #fff; display: flex; align-items: center; justify-content: space-between; gap: 24px;
  box-shadow: 0 14px 40px rgba(15, 44, 89, .25); margin-bottom: 8px;
}
.hero::after { content: ""; position: absolute; right: -80px; top: -80px; width: 300px;
  height: 300px; border-radius: 50%; background: rgba(255,255,255,.08); }
.hero .tag { display: inline-block; font-size: 12px; letter-spacing: .08em; text-transform: uppercase;
  background: rgba(255,255,255,.16); padding: 5px 12px; border-radius: 999px; }
.hero .title { font-size: 38px; font-weight: 700; line-height: 1.15; margin: 12px 0 8px; }
.hero .sub { font-size: 15.5px; opacity: .9; max-width: 640px; margin: 0; }
.hero .chips { margin-top: 18px; display: flex; flex-wrap: wrap; gap: 10px; }
.hero .chip { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
  padding: 7px 14px; border-radius: 12px; font-size: 13.5px; }
.hero .chip b { font-weight: 600; }
.hero .icon { font-size: 110px; line-height: 1; filter: drop-shadow(0 10px 20px rgba(0,0,0,.25));
  animation: float 4s ease-in-out infinite; z-index: 1; }
@keyframes float { 0%,100% { transform: translateY(0) } 50% { transform: translateY(-10px) } }

.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 500; padding: 10px 18px;
  border-radius: 12px 12px 0 0; }

div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; }
.group-h { font-weight: 600; font-size: 16px; color: #1B2B44; margin-bottom: 2px; }
.group-h span { color: #7A8AA3; font-weight: 400; font-size: 13px; }

.result { border-radius: 20px; padding: 26px 24px; color: #fff; text-align: center;
  box-shadow: 0 12px 30px rgba(0,0,0,.15); animation: pop .35s ease-out; }
.result.rain { background: linear-gradient(150deg, #0F2C59, #2F6DB5 60%, #5FB0E8); }
.result.dry  { background: linear-gradient(150deg, #E8772E, #F2A541 60%, #FFD36E); }
@keyframes pop { from { transform: scale(.96); opacity: .4 } to { transform: scale(1); opacity: 1 } }
.result .emoji { font-size: 70px; line-height: 1.1; }
.result .label { font-size: 30px; font-weight: 700; margin-top: 4px; }
.result .conf { font-size: 14px; opacity: .92; }
.gauge { width: 150px; height: 150px; border-radius: 50%; margin: 18px auto 6px;
  display: grid; place-items: center;
  background: conic-gradient(#fff calc(var(--p) * 1%), rgba(255,255,255,.25) 0); }
.gauge .in { width: 118px; height: 118px; border-radius: 50%; display: grid; place-items: center; }
.result.rain .gauge .in { background: #24548F; }
.result.dry .gauge .in { background: #EE8F3A; }
.gauge .pct { font-size: 30px; font-weight: 700; line-height: 1; }
.gauge small { display: block; font-size: 11.5px; opacity: .9; margin-top: 2px; }

.rule { display: flex; align-items: center; gap: 10px; background: #F3F7FC;
  border-left: 4px solid #2F6DB5; border-radius: 10px; padding: 8px 12px; margin: 6px 0;
  font-size: 13.5px; color: #1B2B44; }
.rule .n { background: #2F6DB5; color: #fff; border-radius: 50%; width: 22px; height: 22px;
  min-width: 22px; display: grid; place-items: center; font-size: 12px; font-weight: 600; }
.rule.leaf { border-left-color: #1B9E77; background: #EEF8F4; }
.rule.leaf .n { background: #1B9E77; }

.kpi { background: #fff; border: 1px solid #E4EAF3; border-radius: 16px; padding: 16px 18px;
  box-shadow: 0 4px 14px rgba(27,43,68,.05); height: 100%; }
.kpi .k { font-size: 13px; color: #6B7A90; }
.kpi .v { font-size: 28px; font-weight: 700; color: #1B2B44; line-height: 1.25; }
.kpi .d { font-size: 12.5px; color: #1B9E77; font-weight: 500; }
.kpi .d.neg { color: #C0392B; }

.step { background: #fff; border: 1px solid #E4EAF3; border-radius: 16px; padding: 16px;
  min-height: 150px; box-shadow: 0 4px 14px rgba(27,43,68,.05); }
.step .num { font-size: 12px; font-weight: 600; color: #2F6DB5; letter-spacing: .06em; }
.step .t { font-weight: 600; color: #1B2B44; margin: 4px 0; }
.step .x { font-size: 13px; color: #55657D; }

.footer { text-align: center; color: #7A8AA3; font-size: 13px; padding: 26px 0 6px; }
.footer a { color: #2F6DB5; text-decoration: none; font-weight: 500; }
</style>
""")


# ----------------------------------------------------------------------------
# Loading (cached so the app stays fast)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%y", errors="coerce")
    df["Month"] = df["Date"].dt.month
    df["Rain"] = df["RainToday"].astype(str).str.strip()
    df["Condition"] = df["Rain"].map({"Yes": "Rain", "No": "No Rain"})
    return df


@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)


bundle = load_model()
model = bundle["model"]
FEATURES = bundle["features"]
df = load_data()
metrics = load_metrics()
TUNED, BASELINE = metrics["tuned"], metrics["baseline"]

# Slider limits come from the dataset (min / max of each feature)
LIMITS = {f: (float(np.floor(df[f].min())), float(np.ceil(df[f].max()))) for f in FEATURES}


@st.cache_data
def example_days():
    """Real days from the dataset: the clearest rainy and dry examples, plus the median."""
    prob = model.predict_proba(df[FEATURES])[:, 1]
    rain_mask, dry_mask = (df["Rain"] == "Yes").to_numpy(), (df["Rain"] == "No").to_numpy()
    rainy = df[rain_mask].assign(p=prob[rain_mask]).sort_values("p").iloc[-1]
    dry = df[dry_mask].assign(p=prob[dry_mask]).sort_values("p").iloc[0]
    return {
        "📊 Average day": df[FEATURES].median().to_dict(),
        f"🌧️ Rainy day · {rainy['Date']:%d %b %Y}": rainy[FEATURES].to_dict(),
        f"☀️ Dry day · {dry['Date']:%d %b %Y}": dry[FEATURES].to_dict(),
    }


PRESETS = example_days()


LIVE = "📅 Live · next 7 days"
CITIES = {
    "Dhaka": (23.81, 90.41), "Chattogram": (22.36, 91.78), "Sylhet": (24.89, 91.87),
    "Rajshahi": (24.37, 88.60), "Khulna": (22.85, 89.54), "Barishal": (22.70, 90.37),
    "Rangpur": (25.74, 89.28), "Mymensingh": (24.75, 90.41),
}


def clamp(values):
    """Round each value and keep it inside the slider range."""
    return {f: float(min(max(round(values[f], 1), LIMITS[f][0]), LIMITS[f][1])) for f in FEATURES}


@st.cache_data(ttl=1800, show_spinner="Fetching live weather…")
def live_forecast(city):
    """Next 7 days of weather from Open-Meteo (free, no API key), in the dataset's units."""
    lat, lon = CITIES[city]
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "timezone": "Asia/Dhaka", "forecast_days": 7,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,pressure_msl",
        "daily": "temperature_2m_min,temperature_2m_max,wind_gusts_10m_max",
    })
    with urllib.request.urlopen(f"https://api.open-meteo.com/v1/forecast?{q}", timeout=15) as r:
        data = json.load(r)
    h, d = data["hourly"], data["daily"]
    days = []
    for i, day in enumerate(d["time"]):
        at9, at3 = i * 24 + 9, i * 24 + 15
        days.append((day, {
            "MinTemp": d["temperature_2m_min"][i], "MaxTemp": d["temperature_2m_max"][i],
            "Temp9am": h["temperature_2m"][at9], "Temp3pm": h["temperature_2m"][at3],
            "Humidity9am": h["relative_humidity_2m"][at9],
            "Humidity3pm": h["relative_humidity_2m"][at3],
            "WindGustSpeed": d["wind_gusts_10m_max"][i],
            "WindSpeed9am": h["wind_speed_10m"][at9], "WindSpeed3pm": h["wind_speed_10m"][at3],
            "Pressure9am": h["pressure_msl"][at9], "Pressure3pm": h["pressure_msl"][at3],
        }))
    return days


def live_days(city):
    """Label → slider values for each forecast day, e.g. '🌧️ Sun 13 Dec · 93%'."""
    days = live_forecast(city)
    values = [clamp(v) for _, v in days]
    probs = model.predict_proba(pd.DataFrame(values)[FEATURES])[:, 1]
    today = date.fromisoformat(days[0][0])
    out = {}
    for (day, _), v, p in zip(days, values, probs):
        dt = date.fromisoformat(day)
        name = ("Today" if dt == today else "Tomorrow" if dt == today + timedelta(days=1)
                else dt.strftime("%a %d"))
        out[f"{'🌧️' if p >= .5 else '☀️'} {name} · {p:.0%}"] = v
    return out


def apply_live():
    try:
        days = live_days(st.session_state.get("live_city", "Dhaka"))
    except Exception:
        return
    label = st.session_state.get("live_day")
    if label not in days:
        label = st.session_state["live_day"] = next(iter(days))
    st.session_state.update(days[label])


def apply_preset():
    choice = st.session_state.get("preset")
    if choice == LIVE:
        apply_live()
    elif choice:
        st.session_state.update(clamp(PRESETS[choice]))


if "MinTemp" not in st.session_state:
    st.session_state["preset"] = next(iter(PRESETS))
    apply_preset()


def kpi(label, value, delta=None):
    d = ""
    if delta is not None:
        d = f'<div class="d{" neg" if delta < 0 else ""}">{delta:+.3f} vs baseline</div>'
    return f'<div class="kpi"><div class="k">{label}</div><div class="v">{value}</div>{d}</div>'


def chart(c, height=300):
    return (c.properties(height=height)
            .configure_axis(labelFont="Poppins", titleFont="Poppins", labelColor="#55657D",
                            titleColor="#1B2B44", gridColor="#EEF2F7", domainColor="#D5DDE8")
            .configure_legend(labelFont="Poppins", titleFont="Poppins", orient="top")
            .configure_view(stroke=None))


COLOR = alt.Scale(domain=["No Rain", "Rain"], range=[DRY_C, RAIN_C])

# ----------------------------------------------------------------------------
# Hero header
# ----------------------------------------------------------------------------
st.html(f"""
<div class="hero">
  <div style="z-index:1">
    <span class="tag">Artificial Intelligence &amp; Neural Network Lab Project</span>
    <div class="title">Weather Condition Prediction</div>
    <p class="sub">Will it rain today? A <b>Decision Tree</b> model trained on
      <b>{len(df):,} days</b> of Bangladesh weather data predicts <b>Rain / No Rain</b> from
      temperature, humidity, wind speed and atmospheric pressure.</p>
    <div class="chips">
      <span class="chip">🌳 <b>Decision Tree</b> ({model.criterion})</span>
      <span class="chip">🎯 Accuracy <b>{TUNED['accuracy']:.1%}</b></span>
      <span class="chip">📈 ROC-AUC <b>{TUNED['roc_auc']:.3f}</b></span>
      <span class="chip">🗂️ <b>11</b> weather features</span>
    </div>
  </div>
  <div class="icon">🌦️</div>
</div>
""")

tab_pred, tab_how, tab_data, tab_perf = st.tabs(
    ["🔮 Predict", "🧠 How it works", "📊 Dataset insights", "📈 Model performance"])

# ----------------------------------------------------------------------------
# Tab 1: Prediction
# ----------------------------------------------------------------------------
with tab_pred:
    st.segmented_control("Load an example day, then adjust the sliders",
                         list(PRESETS) + [LIVE], key="preset", on_change=apply_preset)

    if st.session_state.get("preset") == LIVE:
        with st.container(border=True):
            c_city, _ = st.columns([1, 3])
            city = c_city.selectbox("City", list(CITIES), key="live_city", on_change=apply_live)
            c_day = st.container()
            try:
                days = live_days(city)
            except Exception:
                c_day.warning("Could not load live weather right now. Please try again later.")
            else:
                if st.session_state.get("live_day") not in days:
                    apply_live()
                c_day.segmented_control("Pick a day: its live weather is loaded into the sliders",
                                        list(days), key="live_day", on_change=apply_live)
            st.caption("Live weather from Open-Meteo (9 am and 3 pm values, Bangladesh time). "
                       "A learning-project prediction, not an official weather forecast.")

    left, right = st.columns([1.75, 1], gap="large")

    with left:
        rows = [[GROUPS[0], GROUPS[2]], [GROUPS[1], GROUPS[3]]]  # balance card heights
        for row in rows:
            cols = st.columns(2)
            for col, (icon, name, unit, feats) in zip(cols, row):
                with col.container(border=True):
                    st.html(f'<div class="group-h">{icon} {name} <span>({unit})</span></div>')
                    for f in feats:
                        lo, hi = LIMITS[f]
                        st.slider(LABELS[f], lo, hi, step=0.1 if unit in ("°C", "hPa") else 1.0,
                                  format="%.1f" if unit in ("°C", "hPa") else "%.0f", key=f)

    x = pd.DataFrame([{f: st.session_state[f] for f in FEATURES}])[FEATURES]
    pred = int(model.predict(x)[0])
    prob = float(model.predict_proba(x)[0, 1])
    sure = max(prob, 1 - prob)
    conf = "High confidence" if sure >= .8 else "Moderate confidence" if sure >= .6 else "Low confidence"

    with right:
        kind, emoji, label = ("rain", "🌧️", "Rain expected") if pred else ("dry", "☀️", "No Rain")
        pct_txt = f"{prob:.0%}" if prob in (0.0, 1.0) else f"{prob:.1%}"
        st.html(f"""
        <div class="result {kind}">
          <div class="emoji">{emoji}</div>
          <div class="label">{label}</div>
          <div class="conf">{conf} · updates live as you move the sliders</div>
          <div class="gauge" style="--p:{prob * 100:.1f}">
            <div class="in"><div><div class="pct">{pct_txt}</div><small>chance of rain</small></div></div>
          </div>
        </div>
        """)

        # Rules the tree followed for this input
        tree = model.tree_
        steps = []
        for node in model.decision_path(x).indices:
            if tree.children_left[node] == tree.children_right[node]:
                continue
            feat = FEATURES[tree.feature[node]]
            thr, val = tree.threshold[node], x.iloc[0][feat]
            sign = "≤" if val <= thr else "&gt;"
            steps.append(f'<div class="rule"><span class="n">{len(steps) + 1}</span>'
                         f'<span>{LABELS[feat]} is <b>{val:.1f}</b> {sign} {thr:.1f}</span></div>')
        steps.append(f'<div class="rule leaf"><span class="n">✓</span>'
                     f'<span>Leaf reached → <b>{label}</b></span></div>')
        with st.container(border=True):
            st.html('<div class="group-h">🌳 Why? The path through the decision tree</div>'
                    + "".join(steps))

# ----------------------------------------------------------------------------
# Tab 2: How it works
# ----------------------------------------------------------------------------
with tab_how:
    st.subheader("Project workflow")
    steps_info = [
        ("01", "Data collection", f"Weather Data Bangladesh (Kaggle), {len(df):,} daily records, "
                                  f"{df.shape[1] - 3} columns."),
        ("02", "Preprocessing", "Missing values and duplicates checked, RainToday encoded "
                                "(Yes = 1, No = 0), 11 numeric features selected."),
        ("03", "EDA", "Class balance, correlations, distributions and monthly patterns explored."),
        ("04", "Training", f"80 / 20 stratified split ({metrics['train_size']} train / "
                           f"{metrics['test_size']} test days). Baseline tree trained."),
        ("05", "Tuning", f"GridSearchCV tested {metrics['grid_size']} combinations with "
                         "5-fold cross-validation, optimising F1-score."),
        ("06", "Evaluation", "Accuracy, precision, recall, F1, ROC-AUC and confusion matrix "
                             "on unseen test days."),
    ]
    for row in (steps_info[:3], steps_info[3:]):
        cols = st.columns(3)
        for col, (n, t, x_) in zip(cols, row):
            col.html(f'<div class="step"><div class="num">STEP {n}</div>'
                     f'<div class="t">{t}</div><div class="x">{x_}</div></div>')

    st.write("")
    a, b = st.columns([1.1, 1], gap="large")
    with a:
        st.subheader("What is a Decision Tree?")
        st.markdown(
            "A decision tree asks a series of **yes / no questions** about the input, "
            "for example *“Is the 3 pm humidity above 71.5 %?”*. Each answer leads to the "
            "next question until a **leaf** gives the final answer (Rain or No Rain).\n\n"
            "The questions and thresholds are learned from the training data: at each step "
            "the tree picks the split that best separates rainy days from dry days "
            f"(measured by **{model.criterion}**).")
        st.markdown(
            f"**Our tuned tree:** depth **{model.get_depth()}**, **{model.get_n_leaves()}** leaves, "
            + ", ".join(f"`{k}={v}`" for k, v in metrics["best_params"].items()))
    with b:
        st.subheader("Why these features?")
        st.markdown(
            "- 💧 **Humidity**: moist air is the main ingredient of rain\n"
            "- 🧭 **Pressure**: falling pressure often comes before storms\n"
            "- 🌡️ **Temperature**: warm air holds more moisture\n"
            "- 🌬️ **Wind speed**: strong gusts come with rain systems\n\n"
            "Feature scaling is not needed: tree splits do not depend on units, so the rules "
            "stay readable in °C, %, km/h and hPa.")
    path = os.path.join(FIG_DIR, "fig11_decision_tree.png")
    if os.path.exists(path):
        with st.expander("🌳 See the trained decision tree (first 3 levels)"):
            st.image(path, width="stretch")

# ----------------------------------------------------------------------------
# Tab 3: Dataset insights
# ----------------------------------------------------------------------------
with tab_data:
    n_rain = int((df["Rain"] == "Yes").sum())
    k = st.columns(4)
    k[0].html(kpi("Total days", f"{len(df):,}"))
    k[1].html(kpi("Rainy days", f"{n_rain:,}"))
    k[2].html(kpi("Dry days", f"{len(df) - n_rain:,}"))
    k[3].html(kpi("Years covered", f"{df['Date'].dt.year.min()}–{df['Date'].dt.year.max()}"))
    st.write("")

    a, b = st.columns(2, gap="large")
    with a:
        with st.container(border=True):
            st.markdown("**Rainy days by month (%)**")
            monthly = (df.groupby("Month")["Rain"].apply(lambda s: (s == "Yes").mean() * 100)
                       .reset_index(name="Rain %"))
            monthly["Month name"] = monthly["Month"].map(lambda m: MONTHS[int(m) - 1])
            c = alt.Chart(monthly).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6,
                                            color=RAIN_C).encode(
                x=alt.X("Month name:N", sort=MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Rain %:Q", title="Rainy days (%)"),
                tooltip=["Month name", alt.Tooltip("Rain %:Q", format=".1f")])
            st.altair_chart(chart(c), width="stretch")
    with b:
        with st.container(border=True):
            st.markdown("**Class balance**")
            counts = df["Condition"].value_counts().reset_index()
            c = alt.Chart(counts).mark_arc(innerRadius=70, cornerRadius=6).encode(
                theta="count:Q", color=alt.Color("Condition:N", scale=COLOR, title=None),
                tooltip=["Condition", "count"])
            st.altair_chart(chart(c), width="stretch")

    with st.container(border=True):
        st.markdown("**Explore a feature: rainy vs dry days**")
        feat = st.selectbox("Feature", FEATURES, index=FEATURES.index("Humidity3pm"),
                            format_func=lambda f: LABELS[f], label_visibility="collapsed")
        c = alt.Chart(df).mark_bar(opacity=.65, binSpacing=1).encode(
            x=alt.X(f"{feat}:Q", bin=alt.Bin(maxbins=30), title=LABELS[feat]),
            y=alt.Y("count():Q", stack=None, title="Number of days"),
            color=alt.Color("Condition:N", scale=COLOR, title=None),
            tooltip=["Condition", "count()"])
        st.altair_chart(chart(c, 280), width="stretch")

    with st.container(border=True):
        st.markdown("**Average values: dry vs rainy days**")
        comp = df.groupby("Condition")[FEATURES].mean().T.round(1)
        comp["Difference"] = (comp["Rain"] - comp["No Rain"]).round(1)
        comp.index = [LABELS[f] for f in comp.index]
        st.dataframe(comp, width="stretch")

    with st.expander("🔎 Browse the raw data"):
        st.dataframe(df[["Date"] + FEATURES + ["RainToday"]], width="stretch", hide_index=True,
                     height=320)

# ----------------------------------------------------------------------------
# Tab 4: Model performance
# ----------------------------------------------------------------------------
with tab_perf:
    k = st.columns(5)
    for col, (name, key) in zip(k, [("Accuracy", "accuracy"), ("Precision", "precision"),
                                    ("Recall", "recall"), ("F1-score", "f1"),
                                    ("ROC-AUC", "roc_auc")]):
        col.html(kpi(name, f"{TUNED[key]:.3f}", TUNED[key] - BASELINE[key]))
    st.caption("Scores on the unseen test set (Rain = positive class). "
               "Green numbers show the improvement over the untuned baseline tree.")

    a, b = st.columns(2, gap="large")
    with a:
        with st.container(border=True):
            st.markdown("**Confusion matrix**")
            cm = metrics["confusion_matrix"]
            cmd = pd.DataFrame([{"Actual": ac, "Predicted": pr, "Days": cm[i][j]}
                                for i, ac in enumerate(["No Rain", "Rain"])
                                for j, pr in enumerate(["No Rain", "Rain"])])
            base = alt.Chart(cmd).encode(x=alt.X("Predicted:N", title="Predicted",
                                                 axis=alt.Axis(labelAngle=0)),
                                         y=alt.Y("Actual:N", title="Actual"))
            c = (base.mark_rect(cornerRadius=8).encode(
                     color=alt.Color("Days:Q", scale=alt.Scale(scheme="blues"), legend=None))
                 + base.mark_text(fontSize=22, fontWeight="bold", font="Poppins").encode(
                     text="Days:Q",
                     color=alt.condition("datum.Days > 200", alt.value("white"), alt.value(INK))))
            st.altair_chart(chart(c, 290), width="stretch")
    with b:
        with st.container(border=True):
            st.markdown("**Feature importance**")
            imp = (pd.Series(metrics["feature_importance"]).rename("Importance")
                   .rename_axis("Feature").reset_index())
            imp["Feature"] = imp["Feature"].map(SHORT)
            c = alt.Chart(imp).mark_bar(cornerRadiusEnd=6, color=RAIN_C).encode(
                x=alt.X("Importance:Q", axis=alt.Axis(format="%")),
                y=alt.Y("Feature:N", sort="-x", title=None,
                        axis=alt.Axis(labelOverlap=False, labelLimit=200)),
                tooltip=["Feature", alt.Tooltip("Importance:Q", format=".1%")])
            st.altair_chart(chart(c, 290), width="stretch")

    a, b = st.columns(2, gap="large")
    with a:
        with st.container(border=True):
            st.markdown("**Baseline vs tuned model**")
            cmp_df = pd.DataFrame([
                {"Metric": m, "Model": name, "Score": src[key]}
                for m, key in [("Accuracy", "accuracy"), ("Precision", "precision"),
                               ("Recall", "recall"), ("F1", "f1"), ("ROC-AUC", "roc_auc")]
                for name, src in [("Baseline", BASELINE), ("Tuned", TUNED)]])
            c = alt.Chart(cmp_df).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                x=alt.X("Metric:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="Model:N",
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Model:N", scale=alt.Scale(range=["#BAC5D6", RAIN_C]), title=None),
                tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".3f")])
            st.altair_chart(chart(c, 280), width="stretch")
    with b:
        with st.container(border=True):
            st.markdown("**Tree depth vs score (overfitting check)**")
            dc = metrics["depth_curve"]
            dd = pd.DataFrame({"Depth": dc["depth"], "Train accuracy": dc["train_acc"],
                               "Test accuracy": dc["test_acc"], "Test F1": dc["test_f1"]}
                              ).melt("Depth", var_name="Score type", value_name="Score")
            c = alt.Chart(dd).mark_line(point=True, strokeWidth=2.5).encode(
                x="Depth:Q", y=alt.Y("Score:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("Score type:N", title=None,
                                scale=alt.Scale(range=["#E8772E", RAIN_C, "#1B9E77"])),
                tooltip=["Depth", "Score type", alt.Tooltip("Score:Q", format=".3f")])
            st.altair_chart(chart(c, 280), width="stretch")
    st.caption(f"The unlimited baseline tree (depth {BASELINE['depth']}, {BASELINE['leaves']} leaves) "
               f"scores 100 % on training data but overfits. The tuned tree (depth "
               f"{TUNED['depth']}, {TUNED['leaves']} leaves) generalises better.")

    path = os.path.join(FIG_DIR, "fig09_roc_curve.png")
    if os.path.exists(path):
        with st.expander("📉 ROC curve"):
            st.image(path, width=520)

st.html(f"""
<div class="footer">
  Built with Python · scikit-learn · Streamlit &nbsp;|&nbsp;
  <a href="{REPO}" target="_blank">GitHub repository</a> &nbsp;|&nbsp;
  <a href="{COLAB}" target="_blank">Open notebook in Colab</a>
</div>
""")
