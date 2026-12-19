import streamlit as st
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from pathlib import Path
from datetime import datetime, timedelta

# ============================================================
# Air Quality Forecasting | PM2.5 Prediction
# Directly predicts the next-hour PM2.5 concentration.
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

SEQUENCE_LENGTH = 24
RAW_FEATURES = ["pm2.5", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
WEATHER_FEATURES = ["DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
MODEL_FEATURE_COUNT = 11

# Original app color palette: navy + teal + light background.
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f4f7f9;
    }

    [data-testid="stSidebar"] {
        background: #17324d;
    }
