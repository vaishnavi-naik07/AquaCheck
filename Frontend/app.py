"""
AquaCheck — Water Potability Prediction App
Loads the pre-trained Scikit-learn pipeline (model/water_model.joblib) and
evaluation metrics (model/metrics.json) to provide an interactive dashboard,
prediction form, model comparison, data visualizations, and dataset sample testing.
"""

import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="AquaCheck — Water Potability",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "water_potability.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "water_model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")
HERO_IMAGE_PATH = os.path.join(BASE_DIR, "Frontend", "assets", "hero_water.jpg")

st.markdown(
    """
    <style>
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes floatSlow {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-6px); }
    }
    .stApp {
        background-color: #F4F9FB;
    }
    .hero {
        background: linear-gradient(135deg, #083344 0%, #0E5A70 100%);
        color: #FFFFFF;
        padding: 2rem 2.2rem;
        border-radius: 14px;
        margin: 0;
        min-height: 230px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        animation: fadeSlideUp 0.6s ease-out;
        box-shadow: 0 10px 24px rgba(8, 51, 68, 0.14);
    }
    .hero h1 {
        color: #FFFFFF !important;
        margin: 0 0 0.4rem 0;
        font-size: 2.1rem;
    }
    .hero p {
        margin: 0;
        color: #CBEBF2;
        font-size: 0.98rem;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.15);
        color: #E0F7FA;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    [data-testid="stImage"] img {
        border-radius: 14px;
        box-shadow: 0 10px 24px rgba(8, 51, 68, 0.16);
        max-height: 230px;
        object-fit: cover;
        animation: floatSlow 4s ease-in-out infinite;
    }
    .result-box {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-top: 1rem;
        margin-bottom: 0.75rem;
        animation: fadeSlideUp 0.4s ease-out;
    }
    .result-safe {
        background-color: #E3F6EC;
        border-left: 6px solid #159957;
        color: #0B4F2E;
    }
    .result-unsafe {
        background-color: #FDE8E6;
        border-left: 6px solid #D6453B;
        color: #7A1F18;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FIELDS = {
    "ph": ("pH", 0.0, 14.0, 8.85, 0.1, ""),
    "Hardness": ("Hardness", 0.0, 500.0, 188.92, 1.0, "mg/L"),
    "Solids": ("Total Dissolved Solids", 0.0, 100000.0, 32033.33, 100.0, "ppm"),
    "Chloramines": ("Chloramines", 0.0, 20.0, 13.13, 0.1, "ppm"),
    "Sulfate": ("Sulfate", 0.0, 800.0, 182.4, 1.0, "mg/L"),
    "Conductivity": ("Conductivity", 0.0, 1200.0, 479.79, 1.0, "µS/cm"),
    "Organic_carbon": ("Organic Carbon", 0.0, 50.0, 12.07, 0.1, "ppm"),
    "Trihalomethanes": ("Trihalomethanes", 0.0, 200.0, 77.67, 0.5, "µg/L"),
    "Turbidity": ("Turbidity", 0.0, 15.0, 4.01, 0.1, "NTU"),
}


@st.cache_resource
def load_artifacts():
    """Load the saved ML pipeline, metrics JSON, and dataset."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(METRICS_PATH):
        return None, None, None
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    data = pd.read_csv(DATA_PATH)
    return model, metrics, data


def reset_inputs():
    """Reset all water-quality input fields to their default values."""
    for key, (_, _, _, default, _, _) in FIELDS.items():
        st.session_state[f"input_{key}"] = float(default)


def render_confusion_matrix(cm, title):
    """Render a compact confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Not Potable (0)", "Potable (1)"],
        yticklabels=["Not Potable (0)", "Potable (1)"],
        ax=ax,
    )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    return fig


model, metrics, data = load_artifacts()

hero_left, hero_right = st.columns([1.35, 1], vertical_alignment="center")
with hero_left:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-badge">Water Quality ML</div>
          <h1>AquaCheck — Water Potability Prediction</h1>
          <p>Machine Learning portfolio project for water potability classification using Scikit-learn Pipelines.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hero_right:
    if os.path.exists(HERO_IMAGE_PATH):
        st.image(HERO_IMAGE_PATH, width="stretch")

if model is None or metrics is None or data is None:
    st.error(
        "Saved model or metrics not found. Please run `python model/train.py` first "
        "to train the models and generate `model/water_model.joblib`."
    )
    st.stop()

tab_predict, tab_overview, tab_perf, tab_viz, tab_sample = st.tabs([
    "Water Quality Prediction",
    "Dashboard Overview",
    "Model Performance",
    "Data Visualization",
    "Sample Testing",
])

with tab_overview:
    st.subheader("Dataset & Selected Model Overview")
    selected_name = metrics["selected_model"]
    selected_metrics = metrics["models"][selected_name]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Samples", f"{metrics['dataset_total_samples']:,}")
    c2.metric("Potable (1)", f"{metrics['potable_samples']:,}")
    c3.metric("Not Potable (0)", f"{metrics['non_potable_samples']:,}")
    c4.metric("Selected Model", selected_name)

    st.divider()
    st.markdown(f"**{selected_name} — Test Set Performance**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{selected_metrics['accuracy']:.2%}")
    m2.metric("Precision", f"{selected_metrics['precision']:.2%}")
    m3.metric("Recall", f"{selected_metrics['recall']:.2%}")
    m4.metric("F1-Score", f"{selected_metrics['f1_score']:.2%}")

    st.info(
        "**Educational Disclaimer:** AquaCheck is an educational ML prediction project, "
        "not a certified water-safety testing system. Do not rely on model predictions to "
        "determine drinking-water safety; actual safety requires laboratory testing and "
        "regulatory compliance."
    )

with tab_predict:
    st.subheader("Predict Water Potability from New Readings")
    st.caption("Enter all 9 water-quality parameters below and click **Predict**.")

    for key, (_, _, _, default, _, _) in FIELDS.items():
        if f"input_{key}" not in st.session_state:
            st.session_state[f"input_{key}"] = float(default)

    cols = st.columns(3)
    user_inputs = {}
    for idx, (key, (label, lo, hi, _, step, unit)) in enumerate(FIELDS.items()):
        with cols[idx % 3]:
            display_label = f"{label} ({unit})" if unit else label
            user_inputs[key] = st.number_input(
                display_label,
                min_value=float(lo),
                max_value=float(hi),
                step=float(step),
                key=f"input_{key}",
                help=f"Valid range: {lo:g} to {hi:g}",
            )

    btn_col1, btn_col2, _ = st.columns([1, 1, 3])
    predict_clicked = btn_col1.button("Predict", type="primary", width="stretch")
    btn_col2.button("Reset Inputs", on_click=reset_inputs, width="stretch")

    if predict_clicked:
        sample_df = pd.DataFrame([user_inputs])[metrics["features"]]
        pred = int(model.predict(sample_df)[0])
        prob_safe = float(model.predict_proba(sample_df)[0][1])

        if pred == 1:
            st.markdown(
                f"""
                <div class="result-box result-safe">
                  <h3>Predicted: Potable (1)</h3>
                  <p>Estimated probability of being potable: <b>{prob_safe:.1%}</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-box result-unsafe">
                  <h3>Predicted: Not Potable (0)</h3>
                  <p>Estimated probability of being potable: <b>{prob_safe:.1%}</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.caption(
            "Note: This is an ML estimate for educational purposes only, not a certified lab test."
        )

with tab_perf:
    st.subheader("Algorithm Comparison (Test Set)")

    perf_df = pd.DataFrame(metrics["models"]).T[
        ["accuracy", "precision", "recall", "f1_score"]
    ]
    perf_df.index.name = "Algorithm"
    st.dataframe(perf_df, width="stretch")

    st.markdown(
        f"**Why `{metrics['selected_model']}` was selected:** "
        "Because the dataset is imbalanced (~61% Not Potable vs. ~39% Potable), accuracy alone "
        "can be misleading (for example, Logistic Regression predicts only the majority class and "
        "achieves 0.00 F1-score). Selection is based on **F1-score**, which balances precision "
        "and recall for identifying potable samples."
    )

    st.subheader("Confusion Matrices")
    cm_cols = st.columns(3)
    for idx, (model_name, model_res) in enumerate(metrics["models"].items()):
        with cm_cols[idx]:
            fig = render_confusion_matrix(model_res["confusion_matrix"], model_name)
            st.pyplot(fig)
            plt.close(fig)

with tab_viz:
    st.subheader("Exploratory Data Visualizations")

    v1, v2 = st.columns(2)
    with v1:
        st.markdown("**Potability Distribution**")
        fig_pot, ax_pot = plt.subplots(figsize=(5, 3.5))
        counts = data["Potability"].value_counts().sort_index()
        ax_pot.bar(["Not Potable (0)", "Potable (1)"], counts.values, color=["#D6453B", "#159957"])
        ax_pot.set_ylabel("Count")
        plt.tight_layout()
        st.pyplot(fig_pot)
        plt.close(fig_pot)

    with v2:
        st.markdown("**pH Distribution**")
        fig_ph, ax_ph = plt.subplots(figsize=(5, 3.5))
        sns.histplot(data["ph"].dropna(), bins=30, kde=True, color="#0E5A70", ax=ax_ph)
        ax_ph.set_xlabel("pH")
        ax_ph.set_ylabel("Frequency")
        plt.tight_layout()
        st.pyplot(fig_ph)
        plt.close(fig_ph)

    v3, v4 = st.columns(2)
    with v3:
        st.markdown("**Feature Correlation Heatmap**")
        fig_corr, ax_corr = plt.subplots(figsize=(6, 4.8))
        corr = data.corr(numeric_only=True)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax_corr, annot_kws={"size": 7})
        plt.tight_layout()
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    with v4:
        st.markdown("**Random Forest Feature Importance**")
        imp_series = pd.Series(metrics["rf_feature_importance"]).sort_values(ascending=True)
        fig_imp, ax_imp = plt.subplots(figsize=(6, 4.8))
        ax_imp.barh(imp_series.index, imp_series.values, color="#0E5A70")
        ax_imp.set_xlabel("Importance")
        plt.tight_layout()
        st.pyplot(fig_imp)
        plt.close(fig_imp)

with tab_sample:
    st.subheader("Test on an Existing Dataset Sample")
    st.caption(
        "Select a row index from `data/water_potability.csv` to compare the model's "
        "prediction against the actual recorded Potability value."
    )

    row_idx = st.number_input(
        "Dataset Row Index",
        min_value=0,
        max_value=len(data) - 1,
        value=0,
        step=1,
    )

    row = data.iloc[int(row_idx)]
    features_row = row[metrics["features"]].to_frame().T
    actual_val = int(row["Potability"])
    pred_val = int(model.predict(features_row)[0])
    prob_val = float(model.predict_proba(features_row)[0][1])

    s1, s2, s3 = st.columns(3)
    s1.metric("Actual Potability", "Potable (1)" if actual_val == 1 else "Not Potable (0)")
    s2.metric("Predicted Potability", "Potable (1)" if pred_val == 1 else "Not Potable (0)")
    s3.metric("Predicted Safe Probability", f"{prob_val:.1%}")

    st.markdown("**Sample Feature Values**")
    st.dataframe(features_row, width="stretch", hide_index=True)
