import streamlit as st
import numpy as np
import pandas as pd
import joblib
#from tensorflow.keras.models import load_model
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

    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    .hero {
        padding: 28px 32px;
        border-radius: 18px;
        background: linear-gradient(115deg, #17324d, #247b83);
        color: white;
        margin-bottom: 22px;
    }

    .hero h1 {
        color: white;
        margin: 0;
        font-size: 2.25rem;
    }

    .hero p {
        color: #e4f1f2;
        margin: 8px 0 0 0;
        font-size: 1.05rem;
    }

    div[data-testid="stMetric"] {
        background: white;
        padding: 14px;
        border-radius: 12px;
        border: 1px solid #e3eaee;
    }

    div.stButton > button[kind="primary"] {
        background: #247b83;
        border: 1px solid #247b83;
        color: white;
        border-radius: 9px;
        font-weight: 600;
    }

    div.stButton > button[kind="primary"]:hover {
        background: #17324d;
        border-color: #17324d;
        color: white;
    }

    h2, h3 {
        color: #17324d;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
