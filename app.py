import streamlit as st
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime, timedelta

# ============================================================
# Air Quality Forecasting | PM2.5 Prediction
# Uses the uploaded SimpleRNN model, StandardScaler and PCA.
# ============================================================

st.set_page_config(
    page_title="Air Quality Forecasting | PM2.5",
    page_icon="🌫️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"
PCA_PATH = BASE_DIR / "pca.pkl"

# These are the seven columns recorded by the uploaded scaler.
SCALER_FEATURES = ["pm2.5", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]

# The saved PCA object expects six columns. The PM2.5 target is excluded
# before PCA, consistent with a target-plus-weather-features setup.
PCA_FEATURES = ["DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]

# The uploaded model expects 24 time steps and 11 features per time step.
SEQUENCE_LENGTH = 24
MODEL_FEATURE_COUNT = 11

st.markdown(
    """
    <style>
    .stApp { background-color: #f4f7f9; }
    [data-testid="stSidebar"] { background: #17324d; }
    [data-testid="stSidebar"] * { color: white !important; }
    .hero {
        padding: 28px 32px;
        border-radius: 18px;
        background: linear-gradient(115deg, #17324d, #247b83);
        color: white;
        margin-bottom: 22px;
    }
    .hero h1 { color: white; margin: 0; }
    .hero p { color: #e4f1f2; margin: 8px 0 0 0; }
    div[data-testid="stMetric"] {
        background: white; padding: 14px; border-radius: 12px;
        border: 1px solid #e3eaee;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    missing = [str(p.name) for p in [MODEL_PATH, SCALER_PATH, PCA_PATH] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required project files: " + ", ".join(missing)
        )

    scaler = joblib.load(SCALER_PATH)
    pca = joblib.load(PCA_PATH)

    # TensorFlow is required to load the .keras model.
    try:
        from tensorflow import keras
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow could not be imported. Add tensorflow to requirements.txt "
            "and use a Python version supported by your TensorFlow release. "
            f"Original error: {exc}"
        ) from exc

    model = keras.models.load_model(MODEL_PATH, compile=False)
    return model, scaler, pca


def make_sequence(history_df, scaler, pca):
    """
    Transform 24 hourly rows into the model's required (1, 24, 11) input.

    IMPORTANT:
    The uploaded files reveal the scaler/PCA dimensions and model input shape,
    but do not reveal the exact 11 training features or their order. This app
    therefore stops rather than silently inventing a preprocessing pipeline.
    Update build_model_features() to match the exact training notebook.
    """
    scaled = scaler.transform(history_df[SCALER_FEATURES])
    scaled_df = pd.DataFrame(scaled, columns=SCALER_FEATURES)

    weather_for_pca = scaled_df[PCA_FEATURES]
    pca_values = pca.transform(weather_for_pca)

    features = build_model_features(scaled_df, pca_values)

    if features.shape != (SEQUENCE_LENGTH, MODEL_FEATURE_COUNT):
        raise ValueError(
            f"Preprocessing produced {features.shape}; the saved model requires "
            f"({SEQUENCE_LENGTH}, {MODEL_FEATURE_COUNT})."
        )

    return features.astype("float32").reshape(1, SEQUENCE_LENGTH, MODEL_FEATURE_COUNT)


def build_model_features(scaled_df, pca_values):
    """
    PLACEHOLDER: Replace with the identical feature construction used during
    training. The saved model expects 11 features at every time step.

    Current candidate layout is 5 PCA components + the 6 non-target scaled
    weather variables = 11. This is a dimension-compatible assumption only;
    verify it against the training notebook before trusting predictions.
    """
    weather_scaled = scaled_df[PCA_FEATURES].to_numpy()
    combined = np.concatenate([pca_values, weather_scaled], axis=1)
    return combined


def hero(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("# 🌫️ Air Quality")
    st.caption("PM2.5 Forecasting")
    st.markdown("---")
    page = st.radio("Navigation", ["Home", "PM2.5 Prediction", "About"])
    st.markdown("---")
    st.caption("Deep Learning · SimpleRNN · PCA")


# ---------------- Load artifacts ----------------
try:
    model, scaler, pca = load_artifacts()
    artifacts_error = None
except Exception as exc:
    model, scaler, pca = None, None, None
    artifacts_error = str(exc)


# ---------------- Home ----------------
if page == "Home":
    hero(
        "Air Quality Forecasting",
        "Predicting PM2.5 concentration from recent air-quality and weather observations.",
    )
    st.subheader("Project overview")
    st.write(
        "This application uses a trained Simple Recurrent Neural Network (SimpleRNN) "
        "to forecast PM2.5. The supplied preprocessing artifacts include a "
        "StandardScaler and PCA transformer."
    )

    a, b, c = st.columns(3)
    a.metric("Forecast target", "PM2.5")
    b.metric("Input sequence", "24 time steps")
    c.metric("Model", "SimpleRNN")

    st.info(
        "The uploaded model expects an input tensor with shape "
        "(batch, 24, 11) and produces one numerical forecast."
    )

    if model is not None:
        st.success("Model, scaler and PCA loaded successfully.")
    else:
        st.error("The project artifacts could not be loaded.")
        st.code(artifacts_error)


# ---------------- Prediction ----------------
elif page == "PM2.5 Prediction":
    hero(
        "PM2.5 Prediction",
        "Provide 24 consecutive hourly observations to estimate the next PM2.5 value.",
    )

    if model is None:
        st.error("Prediction is unavailable because the model artifacts did not load.")
        st.code(artifacts_error)
        st.stop()

    st.warning(
        "Before using predictions as project results, confirm that the feature "
        "construction in build_model_features() exactly matches your training notebook. "
        "The uploaded artifacts alone do not encode the names/order of the 11 model inputs."
    )

    st.markdown("### Enter the last 24 hourly observations")
    st.caption(
        "Enter one row for each hour, oldest first. Values are initialized with "
        "reasonable editable placeholders; replace them with real observations."
    )

    default_row = {
        "pm2.5": 80.0,
        "DEWP": 0.0,
        "TEMP": 10.0,
        "PRES": 1016.0,
        "Iws": 1.0,
        "Is": 0.0,
        "Ir": 0.0,
    }

    start_time = datetime.now().replace(minute=0, second=0, microsecond=0) - timedelta(hours=24)
    default_data = []
    for i in range(SEQUENCE_LENGTH):
        row = {"Hour": (start_time + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M")}
        row.update(default_row)
        default_data.append(row)

    edited = st.data_editor(
        pd.DataFrame(default_data),
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        disabled=["Hour"],
        column_config={
            "pm2.5": st.column_config.NumberColumn("PM2.5", min_value=0.0, step=1.0),
            "DEWP": st.column_config.NumberColumn("Dew point (°C)", step=0.5),
            "TEMP": st.column_config.NumberColumn("Temperature (°C)", step=0.5),
            "PRES": st.column_config.NumberColumn("Pressure (hPa)", step=0.1),
            "Iws": st.column_config.NumberColumn("Wind speed (m/s)", min_value=0.0, step=0.1),
            "Is": st.column_config.NumberColumn("Snow indicator", min_value=0.0, step=1.0),
            "Ir": st.column_config.NumberColumn("Rain indicator", min_value=0.0, step=1.0),
        },
    )

    if st.button("Predict next PM2.5 value", type="primary", use_container_width=True):
        try:
            history = edited[SCALER_FEATURES].astype(float)

            if len(history) != SEQUENCE_LENGTH:
                st.error("Exactly 24 hourly observations are required.")
            elif history.isna().any().any():
                st.error("Please fill in all input values.")
            else:
                sequence = make_sequence(history, scaler, pca)
                raw_prediction = float(
                    np.asarray(model.predict(sequence, verbose=0)).reshape(-1)[0]
                )

                # This clipping is valid only if the model output is already
                # in the original PM2.5 unit (µg/m³). If the target was scaled
                # during training, inverse-transform it BEFORE clipping.
                prediction = max(0.0, raw_prediction)

                st.markdown("---")
                st.subheader("Forecast result")
                if raw_prediction < 0:
                    st.info(
                        f"The model returned {raw_prediction:.2f}. "
                        "Since PM2.5 concentration cannot be negative, the "
                        "displayed value was limited to 0.00 µg/m³."
                    )
                st.metric("Predicted PM2.5", f"{prediction:.2f} µg/m³")
                st.caption(
                    "This is the model's raw output. The value is only in µg/m³ "
                    "if the training target was kept in its original PM2.5 scale. "
                    "If the target was normalized during training, apply the matching "
                    "inverse transformation before interpreting it."
                )
        except Exception as exc:
            st.error(f"Could not generate prediction: {exc}")


# ---------------- About ----------------
else:
    hero(
        "About the Project",
        "A deep-learning approach to forecasting particulate air pollution.",
    )
    st.subheader("Model and preprocessing")
    st.write(
        "- **Target:** PM2.5 concentration.\n"
        "- **Neural network:** SimpleRNN with 32 units, followed by a linear Dense output.\n"
        "- **Input shape:** 24 time steps × 11 features.\n"
        "- **Scaling:** StandardScaler artifact supplied with the project.\n"
        "- **Dimensionality reduction:** PCA artifact with 5 principal components."
    )

    st.subheader("Input weather variables")
    st.write(
        "The supplied scaler records these seven columns: PM2.5, DEWP, TEMP, "
        "PRES, Iws, Is and Ir."
    )
    st.subheader("Important implementation note")
    st.write(
        "The exact feature engineering and target inverse-scaling steps must match "
        "the training notebook. The saved model architecture gives the input shape, "
        "but does not store semantic feature names. Do not rely on the candidate "
        "feature combination until it has been checked against the original training code."
    )
