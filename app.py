import streamlit as st
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime, timedelta

# ============================================================
# Air Quality Forecasting | PM2.5 Prediction
# Predicts the actual PM2.5 concentration for the next hour.
# ============================================================

st.set_page_config(
    page_title="Air Quality Forecasting | PM2.5",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"
PCA_PATH = BASE_DIR / "pca.pkl"

SEQUENCE_LENGTH = 24
RAW_FEATURES = ["pm2.5", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
WEATHER_FEATURES = ["DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
MODEL_FEATURE_COUNT = 11

# ------------------------------------------------------------
# Styling
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f4f7f9;
    }
    [data-testid="stSidebar"] {
        background-color: #17324d;
    }
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    .hero {
        padding: 26px 30px;
        border-radius: 18px;
        background: linear-gradient(115deg, #17324d, #247b83);
        color: #ffffff;
        margin-bottom: 22px;
    }
    .hero h1 {
        color: #ffffff;
        margin: 0;
        font-size: 2.15rem;
    }
    .hero p {
        color: #e4f1f2;
        margin: 8px 0 0 0;
        font-size: 1.02rem;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        padding: 14px;
        border-radius: 12px;
        border: 1px solid #e3eaee;
    }
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {
        background: #247b83;
        border: 1px solid #247b83;
        color: #ffffff;
        border-radius: 9px;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primary"]:hover {
        background: #17324d;
        border-color: #17324d;
        color: #ffffff;
    }
    h2, h3 {
        color: #17324d;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def show_hero(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------
# Model loading is lazy: Home/About can render without importing
# TensorFlow or loading large model files.
# ------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the prediction model...")
def load_artifacts():
    # Import TensorFlow only when the user opens the prediction page.
    from tensorflow.keras.models import load_model

    required_files = [MODEL_PATH, SCALER_PATH, PCA_PATH]
    missing_files = [file.name for file in required_files if not file.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Missing file(s): "
            + ", ".join(missing_files)
            + ". Upload these files beside app.py in the GitHub repository."
        )

    scaler = joblib.load(SCALER_PATH)
    pca = joblib.load(PCA_PATH)
    model = load_model(MODEL_PATH, compile=False)

    # Check the model input dimensions.
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        raise ValueError("This app expects a single-input model.")

    if len(input_shape) != 3:
        raise ValueError(
            f"Expected a 3D RNN input (batch, time, features), got {input_shape}."
        )

    if input_shape[1] not in (None, SEQUENCE_LENGTH):
        raise ValueError(
            f"Model expects {input_shape[1]} time steps, but the app provides "
            f"{SEQUENCE_LENGTH}."
        )

    if input_shape[2] not in (None, MODEL_FEATURE_COUNT):
        raise ValueError(
            f"Model expects {input_shape[2]} features, but the app constructs "
            f"{MODEL_FEATURE_COUNT}."
        )

    if not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
        raise ValueError("scaler.pkl does not contain a fitted StandardScaler.")

    if len(scaler.mean_) != len(RAW_FEATURES):
        raise ValueError(
            f"Expected scaler fitted on {len(RAW_FEATURES)} columns "
            f"{RAW_FEATURES}; found {len(scaler.mean_)}."
        )

    if not hasattr(pca, "transform"):
        raise ValueError("pca.pkl is not a fitted PCA transformer.")

    return model, scaler, pca


def build_model_input(history, scaler, pca):
    """
    Current assumed training feature construction:
      1. Standardize the seven raw columns using scaler.pkl.
      2. Take the six standardized weather columns (exclude PM2.5).
      3. Apply pca.pkl to those six columns (expected five components).
      4. Concatenate six weather columns + five PCA components.

    This must match the feature construction used when model.keras was trained.
    """
    if len(history) != SEQUENCE_LENGTH:
        raise ValueError("Exactly 24 hourly rows are required.")

    scaled = scaler.transform(history[RAW_FEATURES])
    scaled_df = pd.DataFrame(scaled, columns=RAW_FEATURES)

    weather_scaled = scaled_df[WEATHER_FEATURES].to_numpy(dtype=np.float32)
    pca_features = pca.transform(weather_scaled)

    if pca_features.ndim != 2 or pca_features.shape[1] != 5:
        raise ValueError(
            "PCA output does not contain five components. "
            f"Actual PCA output shape: {pca_features.shape}."
        )

    sequence = np.concatenate([weather_scaled, pca_features], axis=1)

    expected_shape = (SEQUENCE_LENGTH, MODEL_FEATURE_COUNT)
    if sequence.shape != expected_shape:
        raise ValueError(
            f"Prepared input shape is {sequence.shape}; expected {expected_shape}."
        )

    return sequence.astype(np.float32).reshape(
        1, SEQUENCE_LENGTH, MODEL_FEATURE_COUNT
    )


def inverse_pm25_target(prediction_scaled, scaler):
    """
    Assumes the training target was:
        y = StandardScaler(log1p(pm2.5))
    and that the PM2.5 scaler statistics are at column 0 of scaler.pkl.

    If the notebook used a separate target scaler or a different transform,
    this function must be changed to match it exactly.
    """
    pm25_mean = float(scaler.mean_[0])
    pm25_std = float(scaler.scale_[0])
    prediction_log = float(prediction_scaled) * pm25_std + pm25_mean
    return float(np.expm1(prediction_log))


# ------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("# 🌫️ Air Quality")
    st.caption("PM2.5 Forecasting")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["Home", "PM2.5 Prediction", "About"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption("Deep Learning · SimpleRNN · PCA")


# ------------------------------------------------------------
# Home page
# ------------------------------------------------------------
if page == "Home":
    show_hero(
        "Air Quality Forecasting",
        "Forecasting PM2.5 concentration from recent air-quality and weather observations.",
    )

    st.subheader("Project overview")
    st.write(
        "This application uses a SimpleRNN model to predict the actual PM2.5 "
        "concentration for the next hour based on the previous 24 hourly observations."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Forecast target", "PM2.5")
    col2.metric("Input history", "24 hours")
    col3.metric("Deep learning model", "SimpleRNN")

    st.info(
        "Open the PM2.5 Prediction page and enter 24 consecutive hourly observations, "
        "ordered from oldest to newest."
    )

    st.subheader("Input features")
    st.write(
        "PM2.5, dew point, temperature, pressure, wind speed, snow indicator, "
        "and rain indicator."
    )

    st.caption(
        "The model and preprocessing files are loaded only when the prediction page is opened."
    )


# ------------------------------------------------------------
# Prediction page
# ------------------------------------------------------------
elif page == "PM2.5 Prediction":
    show_hero(
        "PM2.5 Prediction",
        "Enter the latest 24 hourly observations to forecast the next-hour PM2.5 concentration.",
    )

    st.markdown("### Model status")
    try:
        model, scaler, pca = load_artifacts()
        st.success("Model and preprocessing files loaded successfully.")
    except Exception as exc:
        st.error("The prediction model could not be loaded.")
        st.exception(exc)
        st.info(
            "Check that model.keras, scaler.pkl and pca.pkl are committed to the "
            "same GitHub directory as app.py. Also check requirements.txt."
        )
        st.stop()

    st.markdown("### Enter the previous 24 hourly observations")
    st.caption(
        "Each row represents one hour. Keep the rows in chronological order: "
        "oldest first and newest last. The values below are examples, not live measurements."
    )

    example_values = {
        "pm2.5": 50.0,
        "DEWP": 10.0,
        "TEMP": 15.0,
        "PRES": 1016.0,
        "Iws": 1.0,
        "Is": 0.0,
        "Ir": 0.0,
    }

    first_hour = (
        datetime.now().replace(minute=0, second=0, microsecond=0)
        - timedelta(hours=SEQUENCE_LENGTH - 1)
    )

    initial_rows = []
    for index in range(SEQUENCE_LENGTH):
        row = {
            "Hour": (first_hour + timedelta(hours=index)).strftime("%Y-%m-%d %H:%M")
        }
        row.update(example_values)
        initial_rows.append(row)

    edited_data = st.data_editor(
        pd.DataFrame(initial_rows),
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        disabled=["Hour"],
        key="pm25_hourly_input",
        column_config={
            "Hour": st.column_config.TextColumn("Hour"),
            "pm2.5": st.column_config.NumberColumn(
                "PM2.5 (µg/m³)", min_value=0.0, step=1.0, format="%.2f"
            ),
            "DEWP": st.column_config.NumberColumn(
                "Dew point (°C)", step=0.5, format="%.2f"
            ),
            "TEMP": st.column_config.NumberColumn(
                "Temperature (°C)", step=0.5, format="%.2f"
            ),
            "PRES": st.column_config.NumberColumn(
                "Pressure (hPa)", step=0.1, format="%.2f"
            ),
            "Iws": st.column_config.NumberColumn(
                "Wind speed", min_value=0.0, step=0.1, format="%.2f"
            ),
            "Is": st.column_config.NumberColumn(
                "Snow indicator", min_value=0.0, step=1.0, format="%.2f"
            ),
            "Ir": st.column_config.NumberColumn(
                "Rain indicator", min_value=0.0, step=1.0, format="%.2f"
            ),
        },
    )

    if st.button(
        "Predict next-hour PM2.5",
        type="primary",
        use_container_width=True,
    ):
        try:
            history = edited_data[RAW_FEATURES].astype(float)

            if history.isna().any().any():
                st.error("Please fill in every input value.")
            elif not np.isfinite(history.to_numpy()).all():
                st.error("All input values must be finite numbers.")
            elif (history["pm2.5"] < 0).any():
                st.error("PM2.5 measurements cannot be negative.")
            elif (history[["Iws", "Is", "Ir"]] < 0).any().any():
                st.error("Wind speed, snow and rain values cannot be negative.")
            else:
                model_input = build_model_input(history, scaler, pca)
                model_output = np.asarray(
                    model.predict(model_input, verbose=0)
                ).reshape(-1)

                if model_output.size != 1:
                    raise ValueError(
                        "The model should return exactly one next-hour prediction; "
                        f"received output shape {model_output.shape}."
                    )

                predicted_pm25 = inverse_pm25_target(model_output[0], scaler)

                st.markdown("---")
                st.subheader("Forecast result")

                if not np.isfinite(predicted_pm25):
                    st.error("The model returned a non-finite prediction.")
                elif predicted_pm25 < 0:
                    st.warning(
                        f"The reconstructed prediction is {predicted_pm25:.3f} µg/m³, "
                        "which is physically invalid. Do not silently clip it. "
                        "Verify the target transformation and inverse scaling against "
                        "the training notebook."
                    )
                else:
                    st.metric(
                        "Predicted PM2.5 for the next hour",
                        f"{predicted_pm25:.2f} µg/m³",
                    )
                    st.success("Prediction completed.")

                st.caption(
                    "This app treats the model output as the scaled log1p of the "
                    "actual next-hour PM2.5 concentration. It does not add the "
                    "previous hour's PM2.5 value."
                )

        except Exception as exc:
            st.error("Prediction failed.")
            st.exception(exc)


# ------------------------------------------------------------
# About page
# ------------------------------------------------------------
elif page == "About":
    show_hero(
        "About the Project",
        "A deep-learning approach to next-hour particulate air-pollution forecasting.",
    )

    st.subheader("Model overview")
    st.markdown(
        """
        - **Prediction target:** Actual next-hour PM2.5 concentration.
        - **Model:** SimpleRNN.
        - **Input sequence:** 24 hourly time steps.
        - **Expected model input:** 24 × 11 features.
        - **Preprocessing artifacts:** StandardScaler and PCA.
        """
    )

    st.subheader("Input variables")
    st.write(
        "PM2.5, DEWP, TEMP, PRES, Iws, Is and Ir."
    )

    st.subheader("How prediction works")
    st.write(
        "The app prepares the previous 24 hourly observations, applies the saved "
        "preprocessing objects, sends the sequence to the trained RNN, and converts "
        "the output back to PM2.5 concentration units."
    )

st.markdown("---")
st.caption("Air Quality Forecasting | PM2.5 Prediction")
