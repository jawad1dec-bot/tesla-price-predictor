# ─────────────────────────────────────────────────────────────────────────────
#  Tesla Resale Price Predictor — Streamlit App
#  BIDA 3900 Bachelor's Thesis | German Jordanian University
# ─────────────────────────────────────────────────────────────────────────────
#
#  HOW TO RUN:
#  1. Make sure you have: tesla_model.pkl, le_model.pkl, le_damage.pkl, features.pkl
#     in the SAME folder as this file (downloaded from Colab)
#  2. Install requirements:  pip install streamlit joblib scikit-learn pandas numpy
#  3. Run:                    streamlit run streamlit_app.py
#  4. For online sharing:     upload to https://share.streamlit.io
#
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tesla Price Predictor — Jordan",
    page_icon="⚡",
    layout="centered"
)

# ── Load model & encoders ─────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model    = joblib.load('tesla_model.pkl')
    le_model = joblib.load('le_model.pkl')
    le_damage= joblib.load('le_damage.pkl')
    features = joblib.load('features.pkl')
    return model, le_model, le_damage, features

try:
    model, le_model, le_damage, features = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 10px 0 5px 0;'>
    <h1 style='color:#1F3864; font-size:2rem;'>⚡ Tesla Resale Price Predictor</h1>
    <p style='color:#555; font-size:0.95rem;'>
        Estimate the fair resale price of an imported Tesla in Jordan<br>
        <em>BIDA 3900 Thesis — German Jordanian University</em>
    </p>
</div>
<hr style='border:1px solid #e0e0e0; margin-bottom:20px;'>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error("""
    ⚠️ Model files not found. Make sure these 4 files are in the same folder as this app:
    - `tesla_model.pkl`
    - `le_model.pkl`
    - `le_damage.pkl`
    - `features.pkl`

    Run the Google Colab notebook first to generate these files.
    """)
    st.stop()

# ── Input form ────────────────────────────────────────────────────────────────
st.subheader("🔍 Enter Vehicle Details")

col1, col2 = st.columns(2)

with col1:
    tesla_model  = st.selectbox("Tesla Model",
                                options=list(le_model.classes_),
                                help="Select the Tesla model variant")

    year         = st.slider("Year of Manufacture",
                             min_value=2018, max_value=2023, value=2021,
                             help="The model year of the vehicle")

    mileage      = st.number_input("Mileage (miles)",
                                   min_value=5000, max_value=150000,
                                   value=50000, step=1000,
                                   help="Odometer reading from the Copart listing")

with col2:
    battery_health = st.slider("Battery Health / SoH (%)",
                               min_value=60, max_value=100, value=85,
                               help="Estimated State of Health. Use 100% - (2.3% × vehicle age in years) as a baseline.")

    damage       = st.selectbox("Damage Category",
                                options=list(le_damage.classes_),
                                help="Damage type as listed on Copart")

    auction_price= st.number_input("Auction Price (USD)",
                                   min_value=5000, max_value=60000,
                                   value=18000, step=500,
                                   help="The winning bid price on Copart")

repair_cost  = st.number_input("Estimated Repair Cost (USD)",
                               min_value=500, max_value=15000,
                               value=3000, step=250,
                               help="Your estimate of repair costs based on damage type")

import_cost   = st.number_input("Import & Customs Cost (USD)",
                                min_value=1000, max_value=8000,
                                value=3000, step=250,
                                help="Standard Jordan import cost is ~$3,000")

# ── Predict ───────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
predict_btn = st.button("⚡ Predict Resale Price", use_container_width=True, type="primary")

if predict_btn:
    # Encode inputs
    model_enc  = le_model.transform([tesla_model])[0]
    damage_enc = le_damage.transform([damage])[0]

    input_data = pd.DataFrame([[
        model_enc, year, mileage, battery_health,
        damage_enc, auction_price, repair_cost, import_cost
    ]], columns=features)

    predicted = model.predict(input_data)[0]

    # Price range: ±7% around point estimate
    lower = predicted * 0.93
    upper = predicted * 1.07
    total_cost = auction_price + repair_cost + import_cost
    margin = predicted - total_cost

    st.markdown("<hr style='margin:20px 0;'>", unsafe_allow_html=True)
    st.subheader("📊 Prediction Results")

    c1, c2, c3 = st.columns(3)
    c1.metric("Minimum Price", f"${lower:,.0f}")
    c2.metric("Predicted Price", f"${predicted:,.0f}", delta="Point estimate")
    c3.metric("Maximum Price", f"${upper:,.0f}")

    st.markdown("<br>", unsafe_allow_html=True)

    c4, c5 = st.columns(2)
    c4.metric("Total Import Cost", f"${total_cost:,.0f}",
              help="Auction + Repair + Import")
    c5.metric("Estimated Profit Margin", f"${margin:,.0f}",
              delta=f"{(margin/total_cost*100):.1f}% return",
              delta_color="normal")

    # Interpretation
    if margin > 0:
        st.success(f"✅ This vehicle appears profitable. Estimated margin: **${margin:,.0f}** ({margin/total_cost*100:.1f}% return on cost).")
    else:
        st.warning(f"⚠️ At this auction price, the vehicle may not be profitable. Estimated loss: **${abs(margin):,.0f}**.")

    # Input summary
    with st.expander("📋 Input Summary"):
        summary = pd.DataFrame({
            "Variable": ["Model", "Year", "Mileage", "Battery Health", "Damage",
                         "Auction Price", "Repair Cost", "Import Cost"],
            "Value": [tesla_model, year, f"{mileage:,} miles", f"{battery_health}%",
                      damage, f"${auction_price:,}", f"${repair_cost:,}", f"${import_cost:,}"]
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<hr style='margin-top:40px;'>
<p style='text-align:center; color:#aaa; font-size:0.8rem;'>
    BIDA 3900 Bachelor's Thesis · German Jordanian University · 2025–2026<br>
    Tawfiq al Madani · Jawad Jamal · Saif al Shaikh · Supervisor: Dr. Mamoun N. Akroush
</p>
""", unsafe_allow_html=True)
