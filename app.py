"""Streamlit dashboard: simulate live monitoring of a test engine.
Run: streamlit run app.py   (after run_experiments has created models/best_model.joblib)"""
import sys

sys.path.insert(0, "src")
import joblib
import matplotlib.pyplot as plt
import streamlit as st

from predictive_maintenance.data import RUL_CAP, load_raw, make_features

st.set_page_config(page_title="Engine RUL Monitor", layout="wide")
st.title("✈️ Predictive Maintenance: Engine RUL Monitor")


@st.cache_resource
def load_all():
    bundle = joblib.load("models/best_model.joblib")
    _, test, rul = load_raw("data/raw", bundle["subset"])
    test_f, _ = make_features(test)
    test_f["pred"] = bundle["model"].predict(test_f[bundle["features"]]).clip(0, RUL_CAP)
    return bundle, test_f, rul["rul"].to_numpy()


try:
    bundle, test_f, true_rul = load_all()
except Exception as e:
    st.error(f"Run the experiments first (models/best_model.joblib + data/raw needed): {e}")
    st.stop()

units = sorted(test_f["unit"].unique())
unit = st.sidebar.selectbox("Engine", units)
eng = test_f[test_f["unit"] == unit].reset_index(drop=True)
t = st.sidebar.slider("Current cycle", int(eng["cycle"].min()), int(eng["cycle"].max()), int(eng["cycle"].max()))
st.sidebar.caption(f"Model: {bundle['name']}")
now = eng[eng["cycle"] <= t]
pred = float(now["pred"].iloc[-1])
actual = eng["cycle"].max() - eng["cycle"] + true_rul[unit - 1]
actual = actual.clip(upper=RUL_CAP)

status = "🟢 Healthy" if pred > 60 else ("🟡 Warning: schedule maintenance" if pred > 30 else "🔴 Critical: maintain now")
c1, c2, c3 = st.columns(3)
c1.metric("Predicted RUL (cycles)", f"{pred:.0f}")
c2.metric("Actual RUL (cycles)", f"{actual[eng['cycle'] == t].iloc[0]:.0f}")
c3.metric("Status", status)

left, right = st.columns(2)
fig, ax = plt.subplots()
ax.plot(eng["cycle"], actual, "k--", label="Actual"); ax.plot(now["cycle"], now["pred"], label="Predicted")
ax.axhline(30, color="r", ls=":"); ax.set_xlabel("Cycle"); ax.set_ylabel("RUL"); ax.legend()
left.pyplot(fig)
sensor = right.selectbox("Sensor", [c for c in eng.columns if c.startswith("s") and c[1:].isdigit() and eng[c].std() > 0])
right.line_chart(now.set_index("cycle")[sensor])
