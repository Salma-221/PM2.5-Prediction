import streamlit as st
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from pathlib import Path

# ---------------------------------------------------------
# Air Quality Forecasting - PM2.5 Prediction
# Predicts the actual PM2.5 concentration for the next hour.
# ---------------------------------------------------------

st.set_page_config(
    page_title="PM2.5 Air Quality Forecast",
    page_icon="🌫️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"
PCA_PATH = BASE_DIR / "pca.pkl"

SEQUENCE_LENGTH = 24
RAW_FEATURES = ["pm2.5", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
WEATHER_FEATURES = ["DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]


@st.cache_resource
def load_artifacts():
    missing = [p.name for p in [MODEL_PATH, SCALER_PATH, PCA_PATH] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model artifact(s): " + ", ".join(missing) +
            ". Place model.keras, scaler.pkl, and pca.pkl beside app.py."
        )

    model = load_model(MODEL_PATH, compile=False)
    scaler = joblib.load(SCALER_PATH)
    pca = joblib.load(PCA_PATH)
    return model, scaler, pca


def build_model_input(input_df, scaler, pca):
    """Build the 24 x 11 input sequence using the saved preprocessing objects."""
    if len(input_df) != SEQUENCE_LENGTH:
        raise ValueError(f"Exactly {SEQUENCE_LENGTH} hourly rows are required.")

    if list(getattr(scaler, "feature_names_in_", RAW_FEATURES)) != RAW_FEATURES:
        raise ValueError(
            "The scaler feature order does not match the expected order: "
            + ", ".join(RAW_FEATURES)
        )

    # The saved StandardScaler was fitted on the seven columns in RAW_FEATURES.
    scaled = scaler.transform(input_df[RAW_FEATURES])

    # PCA was fitted on the six weather columns, excluding PM2.5.
    weather_scaled = scaled[:, 1:]
    pca_features = pca.transform(weather_scaled)

    # 6 scaled weather variables + 5 PCA components = 11 model features.
    sequence = np.concatenate([weather_scaled, pca_features], axis=1)

    if sequence.shape != (SEQUENCE_LENGTH, 11):
        raise ValueError(
            f"Preprocessing produced shape {sequence.shape}; expected (24, 11). "
            "Check the training notebook's feature construction."
        )

    return sequence.reshape(1, SEQUENCE_LENGTH, 11)


def inverse_pm25_scale(pred_scaled, scaler):
    """Undo StandardScaler and log1p for the PM2.5 target."""
    pm25_mean = float(scaler.mean_[0])
    pm25_scale = float(scaler.scale_[0])
    pred_log = float(pred_scaled) * pm25_scale + pm25_mean
    return float(np.expm1(pred_log))


# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "PM2.5 Prediction", "About"])

if page == "Home":
    st.title("🌫️ Air Quality Forecasting")
    st.subheader("PM2.5 Prediction using SimpleRNN")
    st.write(
        "Forecast the next-hour PM2.5 concentration from the previous "
        "24 hours of air-quality and weather observations."
    )
    st.info(
        "Enter 24 consecutive hourly observations on the Prediction page. "
        "The model predicts the actual PM2.5 concentration for the next hour."
    )
    st.markdown("### Model inputs")
    st.write("PM2.5, dew point, temperature, pressure, wind speed, cumulative snow, and cumulative rain.")

elif page == "PM2.5 Prediction":
    st.title("PM2.5 Prediction")
    st.write(
        "Provide the latest 24 consecutive hourly observations. "
        "Use the same units and column definitions as the training dataset."
    )

    try:
        model, scaler, pca = load_artifacts()
    except Exception as e:
        st.error(f"Could not load the model artifacts: {e}")
        st.stop()

    st.caption("Required columns: pm2.5, DEWP, TEMP, PRES, Iws, Is, Ir")

    # Starter values are examples only. Replace them with actual consecutive observations.
    defaults = {
        "pm2.5": 50.0,
        "DEWP": 10.0,
        "TEMP": 15.0,
        "PRES": 1016.0,
        "Iws": 1.0,
        "Is": 0.0,
        "Ir": 0.0,
    }

    with st.form("pm25_input_form"):
        st.markdown("#### Enter 24 hourly observations")
        st.caption("Each row represents one hour, from oldest to newest.")
        rows = []
        for i in range(SEQUENCE_LENGTH):
            values = st.columns(7)
            row = {}
            for j, feature in enumerate(RAW_FEATURES):
                row[feature] = values[j].number_input(
                    feature,
                    value=float(defaults[feature]),
                    step=0.1,
                    key=f"{feature}_{i}",
                    format="%.3f"
                )
            rows.append(row)

        submitted = st.form_submit_button("Predict next-hour PM2.5", type="primary")

    if submitted:
        input_df = pd.DataFrame(rows, columns=RAW_FEATURES)

        if not np.isfinite(input_df.to_numpy(dtype=float)).all():
            st.error("Please enter valid numeric values in all fields.")
        elif (input_df["pm2.5"] < 0).any():
            st.error("PM2.5 measurements cannot be negative.")
        elif (input_df["Is"] < 0).any() or (input_df["Ir"] < 0).any():
            st.error("Snow and rain values cannot be negative.")
        else:
            try:
                model_input = build_model_input(input_df, scaler, pca)
                output = np.asarray(model.predict(model_input, verbose=0)).reshape(-1)

                if output.size != 1:
                    raise ValueError(f"Expected one prediction, received output shape {np.asarray(model.predict(model_input, verbose=0)).shape}.")

                prediction = inverse_pm25_scale(output[0], scaler)

                if not np.isfinite(prediction):
                    raise ValueError("The model returned a non-finite prediction.")

                # A negative physical concentration is not meaningful. Do not silently
                # clip it; show a warning so the model/preprocessing can be investigated.
                if prediction < 0:
                    st.warning(
                        f"The reconstructed prediction is {prediction:.3f} µg/m³, "
                        "which is physically invalid. Check that the app preprocessing "
                        "matches the training notebook and that the model was retrained "
                        "with the direct PM2.5 target."
                    )
                else:
                    st.success("Prediction completed.")
                    st.metric(
                        label="Predicted PM2.5 for the next hour",
                        value=f"{prediction:.2f} µg/m³"
                    )

                st.caption(
                    "The output is interpreted as the scaled log1p(PM2.5) target, "
                    "then inverse-transformed using the PM2.5 statistics in scaler.pkl."
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")

elif page == "About":
    st.title("About the Project")
    st.write(
        "This project uses a SimpleRNN model to forecast the next-hour PM2.5 "
        "concentration from a 24-hour sequence of air-quality and weather data."
    )
    st.markdown(
        """
        **Model:** SimpleRNN

        **Sequence length:** 24 hours

        **Prediction target:** Actual next-hour PM2.5 concentration

        **Preprocessing artifacts:** StandardScaler and PCA
        """
    )

st.markdown("---")
st.caption("Air Quality Forecasting | PM2.5 Prediction")
