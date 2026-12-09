import os

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="AquaCheck — Water Potability",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: linear-gradient(180deg, #ECF6F9 0%, #F7FBFC 100%);
    }
    h1, h2, h3 {
        font-family: 'Fraunces', serif !important;
        color: #0B3C4D;
    }
    .block-container {
        max-width: 980px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Hero Banner */
    .hero {
        background: linear-gradient(135deg, #083344 0%, #0E5A70 100%);
        color: #E8F6F8;
        padding: 1.8rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(8, 51, 68, 0.14);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        color: #CBEBF2;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .hero h1 {
        color: #FFFFFF !important;
        margin: 0 0 0.35rem 0;
        font-size: 2.25rem;
        line-height: 1.15;
    }
    .hero p {
        margin: 0;
        color: #C5E4EC;
        font-size: 0.98rem;
    }

    /* Input Card */
    .section-card {
        background: #FFFFFF;
        border: 1px solid #DCECEF;
        border-radius: 14px;
        padding: 1.25rem 1.4rem 0.6rem 1.4rem;
        box-shadow: 0 4px 14px rgba(11, 60, 77, 0.04);
        margin-bottom: 1.2rem;
    }

    /* Result Banners */
    .result {
        padding: 1.5rem 1.7rem;
        border-radius: 14px;
        margin-top: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.05);
    }
    .result.safe {
        background: #E3F6EC;
        border-left: 8px solid #159957;
        color: #0B4F2E;
    }
    .result.unsafe {
        background: #FDE8E6;
        border-left: 8px solid #D6453B;
        color: #7A1F18;
    }
    .result h2 {
        margin: 0 0 0.3rem 0;
        font-size: 1.65rem;
        color: inherit !important;
    }
    .result p {
        margin: 0;
        font-size: 0.98rem;
    }

    /* Primary Button */
    div.stButton > button {
        background: linear-gradient(135deg, #0B3C4D 0%, #12617A 100%);
        color: #FFFFFF;
        border: 0;
        padding: 0.78rem 1.6rem;
        border-radius: 10px;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: transform 0.12s ease, box-shadow 0.12s ease;
        box-shadow: 0 4px 12px rgba(11, 60, 77, 0.18);
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #105168 0%, #167694 100%);
        color: #FFFFFF;
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Model ----------
@st.cache_resource(show_spinner="Training water quality model…")
def load_model():
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "water_potability.csv")
    data = pd.read_csv(data_path)
    data = data.fillna(data.median(numeric_only=True))

    features = data.drop(columns=["Potability"])
    target = data["Potability"]

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    potable_medians = data[data["Potability"] == 1].drop(columns=["Potability"]).median()
    return model, accuracy, list(features.columns), len(data), potable_medians


model, accuracy, columns, dataset_size, potable_medians = load_model()

# ---------- Input definitions: label, min, max, default, step, unit ----------
FIELDS = {
    "ph": ("pH", 0.0, 14.0, 7.0, 0.1, ""),
    "Hardness": ("Hardness", 40.0, 330.0, 200.0, 1.0, "mg/L"),
    "Solids": ("Total Dissolved Solids", 300.0, 62000.0, 20000.0, 100.0, "ppm"),
    "Chloramines": ("Chloramines", 0.0, 14.0, 7.0, 0.1, "ppm"),
    "Sulfate": ("Sulfate", 120.0, 490.0, 330.0, 1.0, "mg/L"),
    "Conductivity": ("Conductivity", 180.0, 760.0, 420.0, 1.0, "µS/cm"),
    "Organic_carbon": ("Organic Carbon", 2.0, 29.0, 14.0, 0.1, "ppm"),
    "Trihalomethanes": ("Trihalomethanes", 0.0, 125.0, 66.0, 0.5, "µg/L"),
    "Turbidity": ("Turbidity", 1.0, 7.0, 3.5, 0.1, "NTU"),
}

PRESETS = {
    "Typical sample": {k: v[3] for k, v in FIELDS.items()},
    "Very acidic": {**{k: v[3] for k, v in FIELDS.items()}, "ph": 3.5, "Turbidity": 6.0},
    "Very hard, high solids": {
        **{k: v[3] for k, v in FIELDS.items()},
        "Hardness": 320.0,
        "Solids": 55000.0,
    },
}

# ---------- Sidebar ----------
with st.sidebar:
    st.header("💧 AquaCheck")
    st.caption("ML-powered water potability estimator")

    preset = st.selectbox("Load a preset sample", ["Custom"] + list(PRESETS.keys()))
    values = PRESETS.get(preset, {k: v[3] for k, v in FIELDS.items()})

    st.divider()
    st.subheader("Model Overview")
    st.metric("Test Accuracy", f"{accuracy:.1%}")
    st.caption(f"Algorithm: Random Forest (100 trees)\nDataset: {dataset_size:,} water samples")

    st.divider()
    st.subheader("Quick Reference")
    st.markdown(
        """
        - **pH:** 6.5 – 8.5 (ideal drinking range)
        - **Turbidity:** < 5.0 NTU
        - **Chloramines:** < 4.0 ppm (typical)
        """
    )

# ---------- Hero ----------
st.markdown(
    f"""
    <div class="hero">
      <div class="hero-badge">Water Quality Analysis</div>
      <h1>💧 AquaCheck</h1>
      <p>Enter your water test readings below to estimate whether the sample is safe to drink.
         Held-out test accuracy: <b>{accuracy:.1%}</b></p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Inputs ----------
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("Water Test Readings")

inputs = {}
cols = st.columns(3)
for i, key in enumerate(columns):
    label, lo, hi, _, step, unit = FIELDS[key]
    with cols[i % 3]:
        inputs[key] = st.number_input(
            f"{label} ({unit})" if unit else label,
            min_value=0.0,
            max_value=float(hi * 2),
            value=float(values[key]),
            step=step,
            key=f"{preset}-{key}",
            help=f"Typical dataset range: {lo:g} to {hi:g}",
        )

st.markdown("</div>", unsafe_allow_html=True)

# ---------- Prediction ----------
if st.button("Check Water Quality"):
    sample = pd.DataFrame([inputs])[columns]
    pred = int(model.predict(sample)[0])
    prob_safe = float(model.predict_proba(sample)[0][1])
    prob_unsafe = 1.0 - prob_safe

    if pred == 1:
        st.markdown(
            f"""
            <div class="result safe">
              <h2>✅ Potable (Safe to Drink)</h2>
              <p>The model classifies this sample as <b>potable</b> with <b>{prob_safe:.1%}</b> confidence.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result unsafe">
              <h2>⚠️ Not Potable (Unsafe)</h2>
              <p>The model classifies this sample as <b>not potable</b>, with only a <b>{prob_safe:.1%}</b> chance of being safe.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    m1, m2, m3 = st.columns(3)
    m1.metric("Safe Probability", f"{prob_safe:.1%}")
    m2.metric("Risk Probability", f"{prob_unsafe:.1%}")
    m3.metric("Model Accuracy", f"{accuracy:.1%}")

    st.progress(prob_safe, text=f"Potability confidence: {prob_safe:.1%}")

    tab1, tab2 = st.tabs(["Feature Importance", "Compare vs. Potable Median"])
    with tab1:
        importance = (
            pd.Series(model.feature_importances_, index=columns)
            .rename(index=lambda k: FIELDS[k][0])
            .sort_values(ascending=False)
        )
        st.bar_chart(importance)
        st.caption("Overall importance of each reading across the trained Random Forest model.")

    with tab2:
        comparison = pd.DataFrame(
            {
                "Parameter": [FIELDS[k][0] for k in columns],
                "Your Sample": [round(inputs[k], 2) for k in columns],
                "Potable Median": [round(float(potable_medians[k]), 2) for k in columns],
                "Unit": [FIELDS[k][5] or "-" for k in columns],
            }
        )
        st.dataframe(comparison, use_container_width=True, hide_index=True)

    st.caption(
        "Disclaimer: This is a machine-learning estimate, not a certified laboratory test. "
        "Do not rely solely on it to determine drinking water safety."
    )
