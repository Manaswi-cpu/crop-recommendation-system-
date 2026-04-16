import pathlib

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="crop recommendation system",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


DATA_PATH = pathlib.Path(__file__).parent / "Crop Recommendation dataset.csv"
FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model(df: pd.DataFrame):
    x = df[FEATURE_COLUMNS].copy()
    y = df["label"].copy()

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Multi-layer perceptron acts as a compact deep learning model.
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.0005,
        learning_rate_init=0.001,
        max_iter=500,
        random_state=42,
    )
    model.fit(x_train_scaled, y_train)
    return scaler, model


def build_slider(col, label: str, col_name: str, df: pd.DataFrame):
    min_val = float(df[col_name].min())
    max_val = float(df[col_name].max())
    default_val = float(df[col_name].median())
    step = 0.1 if any(x in col_name for x in ["temperature", "humidity", "ph", "rainfall"]) else 1.0
    return col.slider(
        label=label,
        min_value=min_val,
        max_value=max_val,
        value=default_val,
        step=step,
    )


def rank_recommendations(
    probabilities: np.ndarray,
    classes: np.ndarray,
    cultivated_crop: str,
    top_n: int = 3,
):
    ranked_indices = np.argsort(probabilities)[::-1]
    ranked_items = [(str(classes[idx]), float(probabilities[idx])) for idx in ranked_indices]

    if cultivated_crop and cultivated_crop != "None":
        ranked_items = [item for item in ranked_items if item[0] != cultivated_crop]

    return ranked_items[:top_n]


def app():
    df = load_dataset()
    scaler, model = train_model(df)
    crop_options = sorted(df["label"].unique().tolist())

    st.markdown(
        """
        <style>
            .stApp {
                background: #f7f8f7;
            }
            .block-container {
                max-width: 980px;
                padding-top: 1.5rem;
                padding-bottom: 2rem;
            }
            .hero-wrap {
                background: linear-gradient(135deg, #2b7a4a 0%, #3fa163 100%);
                border-radius: 14px;
                padding: 20px 22px;
                margin-bottom: 12px;
                box-shadow: 0 8px 20px rgba(21, 71, 43, 0.14);
                color: #ffffff;
            }
            .hero-title {
                margin: 0;
                font-size: 1.55rem;
                font-weight: 700;
                line-height: 1.2;
            }
            .hero-sub {
                margin-top: 6px;
                margin-bottom: 0;
                font-size: 0.95rem;
                opacity: 0.95;
            }
            .metric-tile {
                background: #ffffff;
                border: 1px solid #d8e5dc;
                border-radius: 12px;
                padding: 10px 12px;
                box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
            }
            .metric-label {
                color: #5f6b63;
                font-size: 0.82rem;
                margin-bottom: 3px;
            }
            .metric-value {
                color: #16261d;
                font-size: 1.1rem;
                font-weight: 700;
                line-height: 1;
            }
            .section-card {
                background: #ffffff;
                border: 1px solid #d8e5dc;
                border-radius: 12px;
                padding: 14px 14px 10px 14px;
                margin-top: 10px;
                box-shadow: 0 4px 14px rgba(0, 0, 0, 0.04);
            }
            .result-main {
                background: #edf8f1;
                border: 1px solid #b8e2c8;
                border-radius: 12px;
                padding: 13px 14px;
                margin-bottom: 12px;
            }
            .result-main-label {
                font-size: 0.86rem;
                color: #4d6a58;
                margin-bottom: 4px;
            }
            .result-main-crop {
                font-size: 1.45rem;
                font-weight: 700;
                color: #10361f;
                margin: 0;
            }
            .result-alt {
                background: #ffffff;
                border: 1px solid #d8e5dc;
                border-radius: 10px;
                padding: 10px 12px;
                color: #000000;
            }
            .alt-crop-name {
                color: #000000;
                font-size: 1rem;
                font-weight: 700;
                margin: 0;
            }
            .alt-crop-confidence {
                color: #000000;
                font-size: 0.92rem;
            }
            .panel-title {
                margin-top: 0;
                margin-bottom: 4px;
                font-size: 1.05rem;
                color: #1b2c23;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero-wrap">
            <h1 class="hero-title">crop recommendation system</h1>
            <p class="hero-sub">Enter your field values and get one best crop with two alternatives.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("## Enter Field Values")
    st.sidebar.caption("Move the sliders and press the button.")
    n = st.sidebar.slider("Nitrogen (N)", int(df["N"].min()), int(df["N"].max()), int(df["N"].median()), 1)
    p = st.sidebar.slider("Phosphorus (P)", int(df["P"].min()), int(df["P"].max()), int(df["P"].median()), 1)
    k = st.sidebar.slider("Potassium (K)", int(df["K"].min()), int(df["K"].max()), int(df["K"].median()), 1)
    temperature = st.sidebar.slider(
        "Temperature (°C)",
        float(df["temperature"].min()),
        float(df["temperature"].max()),
        float(df["temperature"].median()),
        0.1,
    )
    humidity = st.sidebar.slider(
        "Humidity (%)",
        float(df["humidity"].min()),
        float(df["humidity"].max()),
        float(df["humidity"].median()),
        0.1,
    )
    ph = st.sidebar.slider("Soil pH", float(df["ph"].min()), float(df["ph"].max()), float(df["ph"].median()), 0.1)
    rainfall = st.sidebar.slider(
        "Rainfall (mm)",
        float(df["rainfall"].min()),
        float(df["rainfall"].max()),
        float(df["rainfall"].median()),
        0.1,
    )
    cultivated_crop = st.sidebar.selectbox(
        "Crop already grown (optional)",
        options=["None"] + crop_options,
        index=0,
        help="If selected, this crop will be removed from suggestions.",
    )
    recommend_clicked = st.sidebar.button("Show Best Crop", use_container_width=True, type="primary")

    left, right = st.columns([1, 1], gap="medium")
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="panel-title">Your Inputs</h3>', unsafe_allow_html=True)
        snapshot_df = pd.DataFrame(
            {
                "Parameter": ["N", "P", "K", "Temperature", "Humidity", "pH", "Rainfall", "Current Crop"],
                "Value": [
                    int(n),
                    int(p),
                    int(k),
                    f"{temperature:.1f} °C",
                    f"{humidity:.1f} %",
                    f"{ph:.2f}",
                    f"{rainfall:.1f} mm",
                    cultivated_crop if cultivated_crop != "None" else "Not selected",
                ],
            }
        )
        st.dataframe(snapshot_df, use_container_width=True, hide_index=True)
        st.caption("Use real field values for better results.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="panel-title">Suggested Crops</h3>', unsafe_allow_html=True)
        st.caption("Click 'Show Best Crop' to see recommendations.")

        if recommend_clicked:
            sample = np.array([[n, p, k, temperature, humidity, ph, rainfall]])
            sample_scaled = scaler.transform(sample)
            probabilities = model.predict_proba(sample_scaled)[0]

            top_3 = rank_recommendations(
                probabilities=probabilities,
                classes=model.classes_,
                cultivated_crop=cultivated_crop,
                top_n=3,
            )

            if len(top_3) < 3:
                st.warning("Not enough alternatives available after filtering. Please clear cultivated crop filter.")
                st.markdown("</div>", unsafe_allow_html=True)
                return

            best = top_3[0]
            alternatives = top_3[1:]

            st.markdown(
                f"""
                <div class="result-main">
                    <div class="result-main-label">Best Recommended Crop</div>
                    <p class="result-main-crop">{best[0].title()}</p>
                    <div>Confidence: <b>{best[1] * 100:.2f}%</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(best[1], 0.0), 1.0), text=f"{best[0].title()} confidence score")

            alt1, alt2 = st.columns(2)
            with alt1:
                st.markdown(
                    f"""
                    <div class="result-alt">
                        <div class="result-main-label">Alternative 1</div>
                        <p class="alt-crop-name">{alternatives[0][0].title()}</p>
                        <div class="alt-crop-confidence">Confidence: {alternatives[0][1] * 100:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(min(max(alternatives[0][1], 0.0), 1.0))
            with alt2:
                st.markdown(
                    f"""
                    <div class="result-alt">
                        <div class="result-main-label">Alternative 2</div>
                        <p class="alt-crop-name">{alternatives[1][0].title()}</p>
                        <div class="alt-crop-confidence">Confidence: {alternatives[1][1] * 100:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(min(max(alternatives[1][1], 0.0), 1.0))

        else:
            st.info(
                "Set your field values in the sidebar and click 'Show Best Crop'."
            )
        st.markdown("</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    app()
