import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ---------------------------------------------------------
# MobileSense | Smart Mobile Price Prediction
# ---------------------------------------------------------
st.set_page_config(
    page_title="MobileSense | Smart Mobile Price Prediction",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    BASE_DIR / "models" / "best_svc_model.pkl",
    BASE_DIR / "best_svc_model.pkl",
]

# The order used by the common Mobile Price Classification dataset.
DEFAULT_FEATURE_ORDER = [
    "battery_power", "blue", "clock_speed", "dual_sim", "fc",
    "four_g", "int_memory", "m_dep", "mobile_wt", "n_cores",
    "pc", "px_height", "px_width", "ram", "sc_h", "sc_w",
    "talk_time", "three_g", "touch_screen", "wifi",
]

FEATURE_LABELS = {
    "battery_power": "Battery power (mAh)",
    "blue": "Bluetooth",
    "clock_speed": "Clock speed (GHz)",
    "dual_sim": "Dual SIM",
    "fc": "Front camera (MP)",
    "four_g": "4G support",
    "int_memory": "Internal memory (GB)",
    "m_dep": "Mobile depth (cm)",
    "mobile_wt": "Mobile weight (g)",
    "n_cores": "Number of cores",
    "pc": "Primary camera (MP)",
    "px_height": "Pixel resolution height",
    "px_width": "Pixel resolution width",
    "ram": "RAM (MB)",
    "sc_h": "Screen height (cm)",
    "sc_w": "Screen width (cm)",
    "talk_time": "Talk time (hours)",
    "three_g": "3G support",
    "touch_screen": "Touch screen",
    "wifi": "Wi-Fi",
}

PRICE_CLASSES = {
    0: ("Low cost", "This device is predicted to belong to the low price range."),
    1: ("Medium cost", "This device is predicted to belong to the medium price range."),
    2: ("High cost", "This device is predicted to belong to the high price range."),
    3: ("Very high cost", "This device is predicted to belong to the very high price range."),
}

# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background: #f5f8fc; }
    [data-testid="stSidebar"] { background: #102a43; }
    [data-testid="stSidebar"] * { color: #ffffff !important; }
    .hero {
        padding: 2rem 2.2rem;
        border-radius: 22px;
        color: white;
        background: linear-gradient(120deg, #123b66 0%, #1677c8 100%);
        margin-bottom: 1.2rem;
    }
    .hero h1 { color: white; margin: 0; font-size: 2.5rem; }
    .hero p { color: #e5f2ff; margin: .5rem 0 0 0; font-size: 1.05rem; }
    .info-card {
        background: white;
        border: 1px solid #e3ebf4;
        border-radius: 16px;
        padding: 1.1rem 1.2rem;
        min-height: 118px;
    }
    .info-card h3 { color: #123b66; margin: 0 0 .35rem 0; }
    .info-card p { color: #526477; margin: 0; }
    div.stButton > button {
        background: #1677c8;
        color: white;
        border: 0;
        border-radius: 10px;
        padding: .65rem 1.2rem;
        font-weight: 600;
        width: 100%;
    }
    div.stButton > button:hover { background: #105f9f; color: white; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    for model_path in MODEL_CANDIDATES:
        if model_path.exists():
            try:
                return joblib.load(model_path), model_path
            except Exception as exc:
                raise RuntimeError(
                    f"Found the model file, but it could not be loaded: {exc}"
                ) from exc

    searched = "\n".join(str(path) for path in MODEL_CANDIDATES)
    raise FileNotFoundError(
        "Could not find best_svc_model.pkl. Put it in the project root or in "
        f"the models folder. Checked:\n{searched}"
    )


def get_feature_order(model):
    """Use the model's recorded feature names when available."""
    names = getattr(model, "feature_names_in_", None)
    if names is not None and len(names) == len(DEFAULT_FEATURE_ORDER):
        return list(names)
    return DEFAULT_FEATURE_ORDER.copy()


def predict_price(model, input_df):
    prediction = model.predict(input_df)[0]

    probabilities = None
    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(input_df)[0]
        except Exception:
            probabilities = None

    return int(prediction), probabilities


def hero(title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("# 📱 MobileSense")
    st.caption("Smart Mobile Price Prediction")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["Home", "Price Prediction", "About"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Machine Learning project")


# ---------------------------------------------------------
# Load the model
# ---------------------------------------------------------
try:
    model, model_path = load_model()
    model_error = None
except Exception as exc:
    model, model_path = None, None
    model_error = str(exc)


# ---------------------------------------------------------
# Home
# ---------------------------------------------------------
if page == "Home":
    hero(
        "Make a smarter mobile choice.",
        "MobileSense predicts a mobile phone's relative price range from its technical specifications.",
    )

    st.markdown("### Welcome to MobileSense")
    st.write(
        "Explore how hardware specifications such as RAM, battery capacity, "
        "camera resolution, and connectivity relate to a phone's predicted price category."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="info-card"><h3>📊 20 Features</h3>'
            '<p>Evaluate a phone using 20 technical specifications.</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="info-card"><h3>🤖 SVC Model</h3>'
            '<p>Machine-learning classification using the saved SVC model.</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="info-card"><h3>🏷️ 4 Price Ranges</h3>'
            '<p>Predict one of four relative price classes, from 0 to 3.</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    if model is not None:
        st.success(f"Model loaded successfully: `{model_path.name}`")
    else:
        st.warning("The prediction model is not available yet.")
        st.code("models/best_svc_model.pkl")
        st.caption(model_error)


# ---------------------------------------------------------
# Price Prediction
# ---------------------------------------------------------
elif page == "Price Prediction":
    hero(
        "Price Prediction",
        "Enter the phone specifications below and let MobileSense estimate its price range.",
    )

    if model is None:
        st.error("The model could not be loaded, so prediction is unavailable.")
        st.code("models/best_svc_model.pkl")
        st.caption(model_error)
        st.stop()

    feature_order = get_feature_order(model)

    # Check that the saved model is compatible with the expected 20 inputs.
    if len(feature_order) != 20:
        st.error(
            f"This app expects a model trained with 20 input features, "
            f"but the loaded model reports {len(feature_order)}."
        )
        st.stop()

    with st.form("mobile_prediction_form"):
        st.markdown("#### Core specifications")
        col1, col2, col3 = st.columns(3)

        with col1:
            battery_power = st.number_input(
                "Battery power (mAh)", min_value=500, max_value=2000,
                value=1200, step=50,
            )
            ram = st.number_input(
                "RAM (MB)", min_value=256, max_value=5000,
                value=2000, step=128,
            )
            internal_memory = st.number_input(
                "Internal memory (GB)", min_value=2, max_value=64,
                value=32, step=2,
            )
            mobile_weight = st.number_input(
                "Mobile weight (g)", min_value=80, max_value=250,
                value=150, step=5,
            )

        with col2:
            px_height = st.number_input(
                "Pixel resolution height", min_value=0, max_value=2000,
                value=800, step=50,
            )
            px_width = st.number_input(
                "Pixel resolution width", min_value=500, max_value=2000,
                value=1200, step=50,
            )
            front_camera = st.number_input(
                "Front camera (MP)", min_value=0, max_value=20,
                value=5, step=1,
            )
            primary_camera = st.number_input(
                "Primary camera (MP)", min_value=0, max_value=20,
                value=10, step=1,
            )

        with col3:
            clock_speed = st.number_input(
                "Clock speed (GHz)", min_value=0.5, max_value=3.0,
                value=1.5, step=0.1,
            )
            cores = st.number_input(
                "Number of cores", min_value=1, max_value=8,
                value=4, step=1,
            )
            talk_time = st.number_input(
                "Talk time (hours)", min_value=2, max_value=20,
                value=10, step=1,
            )
            mobile_depth = st.number_input(
                "Mobile depth (cm)", min_value=0.1, max_value=1.0,
                value=0.5, step=0.1,
            )

        with st.expander("Screen specifications"):
            sc_h = st.number_input(
                "Screen height (cm)", min_value=5, max_value=20,
                value=12, step=1,
            )
            sc_w = st.number_input(
                "Screen width (cm)", min_value=0, max_value=20,
                value=7, step=1,
            )

        with st.expander("Connectivity and other features"):
            a, b, c = st.columns(3)
            with a:
                bluetooth = st.selectbox("Bluetooth", [0, 1], index=1,
                                          format_func=lambda x: "Yes" if x else "No")
                dual_sim = st.selectbox("Dual SIM", [0, 1], index=1,
                                        format_func=lambda x: "Yes" if x else "No")
            with b:
                four_g = st.selectbox("4G support", [0, 1], index=1,
                                      format_func=lambda x: "Yes" if x else "No")
                three_g = st.selectbox("3G support", [0, 1], index=1,
                                       format_func=lambda x: "Yes" if x else "No")
            with c:
                touch_screen = st.selectbox("Touch screen", [0, 1], index=1,
                                            format_func=lambda x: "Yes" if x else "No")
                wifi = st.selectbox("Wi-Fi", [0, 1], index=1,
                                    format_func=lambda x: "Yes" if x else "No")

        submitted = st.form_submit_button("🔍 Predict Mobile Price")

    if submitted:
        # Construct the row using the exact feature names/order expected by the model.
        values = {
            "battery_power": battery_power,
            "blue": bluetooth,
            "clock_speed": clock_speed,
            "dual_sim": dual_sim,
            "fc": front_camera,
            "four_g": four_g,
            "int_memory": internal_memory,
            "m_dep": mobile_depth,
            "mobile_wt": mobile_weight,
            "n_cores": cores,
            "pc": primary_camera,
            "px_height": px_height,
            "px_width": px_width,
            "ram": ram,
            "sc_h": sc_h,
            "sc_w": sc_w,
            "talk_time": talk_time,
            "three_g": three_g,
            "touch_screen": touch_screen,
            "wifi": wifi,
        }

        # Match the model's original column order exactly.
        input_df = pd.DataFrame([[values[name] for name in feature_order]],
                                columns=feature_order)

        try:
            predicted_class, probabilities = predict_price(model, input_df)

            if predicted_class not in PRICE_CLASSES:
                st.warning(
                    f"The model returned class {predicted_class}. "
                    "The app's labels are defined for classes 0, 1, 2, and 3."
                )
            else:
                label, description = PRICE_CLASSES[predicted_class]
                st.markdown("---")
                st.markdown("### Prediction result")
                left, right = st.columns([1, 2])
                with left:
                    st.metric("Predicted price class", predicted_class)
                with right:
                    st.subheader(label)
                    st.write(description)

                if probabilities is not None:
                    class_labels = getattr(model, "classes_", np.arange(len(probabilities)))
                    probability_df = pd.DataFrame({
                        "Price class": [f"Class {int(cls)}" for cls in class_labels],
                        "Probability": probabilities,
                    })
                    st.markdown("#### Model confidence by class")
                    st.bar_chart(probability_df.set_index("Price class"))

                with st.expander("Review submitted specifications"):
                    st.dataframe(input_df, use_container_width=True)

                st.caption(
                    "Price classes are relative categories learned from the training dataset; "
                    "they are not exact prices in EGP or another currency."
                )

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info(
                "If this model was trained using a separate scaler or preprocessing "
                "step, that same fitted preprocessing must be included with the model "
                "(ideally inside a scikit-learn Pipeline)."
            )


# ---------------------------------------------------------
# About
# ---------------------------------------------------------
else:
    hero(
        "About MobileSense",
        "A machine-learning project for estimating mobile phone price categories.",
    )

    st.markdown("### Project overview")
    st.write(
        "MobileSense is a classification application that uses a Support Vector "
        "Classifier (SVC) to predict a phone's relative price range from its "
        "hardware and connectivity specifications."
    )

    st.markdown("### Input features")
    st.write(
        "The model uses 20 features, including battery power, Bluetooth, clock speed, "
        "dual SIM, camera specifications, network support, internal memory, processor "
        "cores, screen dimensions, RAM, and Wi-Fi."
    )

    st.markdown("### Output")
    st.write(
        "The prediction is one of four dataset labels: 0 (low cost), 1 (medium cost), "
        "2 (high cost), or 3 (very high cost). These are relative classes, not exact "
        "market prices."
    )

    st.markdown("### Technology")
    st.write("Python · Streamlit · Pandas · NumPy · Scikit-learn · Joblib")

    st.markdown("---")
    st.caption(
        "MobileSense | Smart Mobile Price Prediction. Predictions depend on the "
        "training data and the saved model."
    )
