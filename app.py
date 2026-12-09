"""
Streamlit user interface for the Weather Condition Prediction System.

Run locally:
    streamlit run app.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Weather Condition Prediction", page_icon="🌦️", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "models", "weather_dt_model.joblib")
DATA_PATH = os.path.join(BASE, "data_raw", "Weather_Data.csv")
METRICS_PATH = os.path.join(BASE, "results", "metrics.json")
FIG_DIR = os.path.join(BASE, "figures")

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
GROUPS = {
    "🌡️ Temperature": ["MinTemp", "MaxTemp", "Temp9am", "Temp3pm"],
    "💧 Humidity": ["Humidity9am", "Humidity3pm"],
    "🌬️ Wind speed": ["WindGustSpeed", "WindSpeed9am", "WindSpeed3pm"],
    "🧭 Pressure": ["Pressure9am", "Pressure3pm"],
}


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
    return df


@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)


bundle = load_model()
model = bundle["model"]
FEATURES = bundle["features"]
ranges = bundle["feature_ranges"]
df = load_data()
metrics = load_metrics()

@st.cache_data
def example_days():
    """Pick real days from the dataset: the clearest rainy and dry examples."""
    prob = model.predict_proba(df[FEATURES])[:, 1]
    rainy = df[df["Rain"] == "Yes"].assign(p=prob[df["Rain"] == "Yes"]).sort_values("p").iloc[-1]
    dry = df[df["Rain"] == "No"].assign(p=prob[df["Rain"] == "No"]).sort_values("p").iloc[0]
    return {
        "Typical day (median of all days)": {f: ranges[f]["50%"] for f in FEATURES},
        f"Real rainy day ({rainy['Date']:%d %b %Y})": rainy[FEATURES].to_dict(),
        f"Real dry day ({dry['Date']:%d %b %Y})": dry[FEATURES].to_dict(),
    }


PRESETS = example_days()


def apply_preset():
    for f, v in PRESETS[st.session_state["preset"]].items():
        st.session_state[f] = float(round(v, 1))


# Initialise input values once per browser session
if "MinTemp" not in st.session_state:
    st.session_state["preset"] = next(iter(PRESETS))
    apply_preset()

# ----------------------------------------------------------------------------
# Header and sidebar
# ----------------------------------------------------------------------------
st.title("🌦️ Weather Condition Prediction System")
st.caption("Decision Tree classifier that predicts **Rain / No Rain** from temperature, "
           "humidity, wind speed and atmospheric pressure · "
           "Dataset: Weather Data Bangladesh (Kaggle)")

with st.sidebar:
    st.header("ℹ️ About")
    st.write("**Artificial Intelligence and Neural Network Lab Project**")
    st.write(f"Algorithm: Decision Tree (`{model.criterion}`, depth {model.get_depth()}, "
             f"{model.get_n_leaves()} leaves)")
    t = metrics["tuned"]
    st.metric("Test accuracy", f"{t['accuracy']:.1%}")
    st.metric("ROC-AUC", f"{t['roc_auc']:.3f}")
    st.caption(f"Trained on {metrics['train_size']} days, tested on {metrics['test_size']} days.")

tab_pred, tab_data, tab_perf = st.tabs(["🔮 Predict", "📊 Dataset", "📈 Model performance"])

# ----------------------------------------------------------------------------
# Tab 1: Prediction
# ----------------------------------------------------------------------------
with tab_pred:
    st.selectbox("Start from an example day (you can change any value afterwards)",
                 list(PRESETS), key="preset", on_change=apply_preset)

    cols = st.columns(len(GROUPS))
    for col, (group, feats) in zip(cols, GROUPS.items()):
        with col:
            st.subheader(group)
            for f in feats:
                r = ranges[f]
                st.number_input(LABELS[f], min_value=float(r["min"]) - 10,
                                max_value=float(r["max"]) + 10, step=0.1,
                                format="%.1f", key=f)

    st.divider()
    if st.button("Predict weather condition", type="primary", width="stretch"):
        x = pd.DataFrame([{f: st.session_state[f] for f in FEATURES}])[FEATURES]
        pred = int(model.predict(x)[0])
        prob = float(model.predict_proba(x)[0, 1])

        left, right = st.columns(2)
        with left:
            if pred == 1:
                st.success(f"## 🌧️ Rain expected\nProbability of rain: **{prob:.1%}**")
            else:
                st.info(f"## ☀️ No Rain\nProbability of rain: **{prob:.1%}**")
            st.progress(prob, text=f"Rain probability {prob:.1%}")

        # Show the path of rules the tree followed for this input
        with right:
            st.markdown("**Why? Rules the decision tree followed:**")
            tree = model.tree_
            steps = []
            for node in model.decision_path(x).indices:
                if tree.children_left[node] == tree.children_right[node]:
                    continue  # leaf node, no rule
                feat = FEATURES[tree.feature[node]]
                thr = tree.threshold[node]
                val = x.iloc[0][feat]
                sign = "≤" if val <= thr else ">"
                steps.append(f"{len(steps) + 1}. {LABELS[feat]} = **{val:.1f}** {sign} {thr:.1f}")
            st.markdown("\n".join(steps))

        with st.expander("Input values used for this prediction"):
            st.dataframe(x.T.rename(columns={0: "value"}), width="stretch")

# ----------------------------------------------------------------------------
# Tab 2: Dataset
# ----------------------------------------------------------------------------
with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total days", f"{len(df):,}")
    c2.metric("Rainy days", f"{(df['Rain'] == 'Yes').sum():,}")
    c3.metric("Dry days", f"{(df['Rain'] == 'No').sum():,}")

    st.subheader("Sample of the data")
    st.dataframe(df[["Date"] + FEATURES + ["RainToday"]].head(20), width="stretch",
                 hide_index=True)

    a, b = st.columns(2)
    with a:
        st.subheader("Rainy days by month (%)")
        monthly = (df.groupby("Month")["Rain"]
                   .apply(lambda s: round((s == "Yes").mean() * 100, 1))
                   .rename("Rain %"))
        st.bar_chart(monthly)
    with b:
        st.subheader("Average values: dry vs rainy days")
        comp = df.groupby("Rain")[FEATURES].mean().T.round(1)
        comp.columns = ["Dry (No)", "Rainy (Yes)"]
        comp.index = [LABELS[f] for f in comp.index]
        st.dataframe(comp, width="stretch")

    st.subheader("Explore one feature")
    feat = st.selectbox("Feature", FEATURES, format_func=lambda f: LABELS[f])
    bins = np.histogram_bin_edges(df[feat], bins=25)
    hist = pd.DataFrame({
        "Dry days": np.histogram(df[df["Rain"] == "No"][feat], bins=bins)[0],
        "Rainy days": np.histogram(df[df["Rain"] == "Yes"][feat], bins=bins)[0],
    }, index=np.round((bins[:-1] + bins[1:]) / 2, 1))
    st.bar_chart(hist, x_label=LABELS[feat], y_label="Number of days")

# ----------------------------------------------------------------------------
# Tab 3: Model performance
# ----------------------------------------------------------------------------
with tab_perf:
    t, b = metrics["tuned"], metrics["baseline"]
    cols = st.columns(5)
    for col, (name, key) in zip(cols, [("Accuracy", "accuracy"), ("Precision", "precision"),
                                       ("Recall", "recall"), ("F1-score", "f1"),
                                       ("ROC-AUC", "roc_auc")]):
        col.metric(name, f"{t[key]:.3f}", delta=f"{t[key] - b[key]:+.3f} vs baseline")

    st.caption("Best hyper-parameters (GridSearchCV): " +
               ", ".join(f"`{k}={v}`" for k, v in metrics["best_params"].items()))

    p1, p2 = st.columns(2)
    with p1:
        st.subheader("Confusion matrix (test set)")
        st.dataframe(pd.DataFrame(metrics["confusion_matrix"],
                                  index=["Actual: No Rain", "Actual: Rain"],
                                  columns=["Predicted: No Rain", "Predicted: Rain"]),
                     width="stretch")
        st.subheader("Feature importance")
        st.bar_chart(pd.Series(metrics["feature_importance"]).rename("importance"),
                     horizontal=True)
    with p2:
        st.subheader("Baseline vs tuned model")
        st.dataframe(pd.DataFrame({"Baseline (default)": b, "Tuned": t}).T
                     [["accuracy", "precision", "recall", "f1", "roc_auc", "depth", "leaves"]],
                     width="stretch")
        st.subheader("Tree depth vs score")
        dc = metrics["depth_curve"]
        st.line_chart(pd.DataFrame({"Train accuracy": dc["train_acc"],
                                    "Test accuracy": dc["test_acc"],
                                    "Test F1": dc["test_f1"]}, index=dc["depth"]),
                      x_label="Max depth", y_label="Score")

    st.subheader("Report figures")
    for fname, caption in [("fig09_roc_curve.png", "ROC curve"),
                           ("fig11_decision_tree.png", "Trained decision tree (first 3 levels)")]:
        path = os.path.join(FIG_DIR, fname)
        if os.path.exists(path):
            st.image(path, caption=caption, width="stretch")
