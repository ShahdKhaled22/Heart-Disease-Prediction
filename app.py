import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide",
)

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background: #f8f9fa; }
    .block-container { padding-top: 2rem; }

    .hero {
        background: linear-gradient(135deg, #c0392b 0%, #e74c3c 50%, #ff6b6b 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(231,76,60,0.3);
    }
    .hero h1 { font-size: 2.2rem; font-weight: 700; margin: 0 0 0.3rem 0; }
    .hero p  { font-size: 1rem; opacity: 0.9; margin: 0; }

    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        border-left: 4px solid #e74c3c;
        margin-bottom: 1rem;
    }
    .metric-card h3 { margin: 0 0 0.2rem 0; font-size: 0.85rem; color: #888; text-transform: uppercase; letter-spacing: 0.5px; }
    .metric-card p  { margin: 0; font-size: 1.8rem; font-weight: 700; color: #2d3436; }

    .result-high {
        background: linear-gradient(135deg, #c0392b, #e74c3c);
        color: white; border-radius: 16px; padding: 2rem;
        text-align: center; box-shadow: 0 8px 24px rgba(231,76,60,0.4);
    }
    .result-low {
        background: linear-gradient(135deg, #1e8449, #27ae60);
        color: white; border-radius: 16px; padding: 2rem;
        text-align: center; box-shadow: 0 8px 24px rgba(39,174,96,0.4);
    }
    .result-high h2, .result-low h2 { font-size: 2rem; margin: 0 0 0.5rem 0; }
    .result-high p,  .result-low p  { opacity: 0.9; margin: 0; font-size: 1.05rem; }

    .info-box {
        background: #fff3cd; border-radius: 10px; padding: 1rem 1.2rem;
        border-left: 4px solid #f39c12; margin-top: 1rem; font-size: 0.9rem; color: #5d4037;
    }
    .stButton > button {
        width: 100%; background: linear-gradient(135deg, #c0392b, #e74c3c);
        color: white; border: none; border-radius: 10px;
        padding: 0.75rem; font-size: 1.1rem; font-weight: 600;
        cursor: pointer; transition: transform 0.1s;
    }
    .stButton > button:hover { transform: translateY(-2px); }
    .section-title {
        font-size: 1.1rem; font-weight: 700; color: #2d3436;
        border-bottom: 2px solid #e74c3c; padding-bottom: 0.4rem;
        margin: 1.2rem 0 0.8rem 0;
    }
    div[data-testid="stNumberInput"] label,
    div[data-testid="stSelectbox"]  label { font-weight: 600; color: #444; }
</style>
""", unsafe_allow_html=True)

# ── Load model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

try:
    model, scaler = load_model()
    model_loaded = True
except Exception as e:
    st.error(f"❌ Could not load model: {e}. Run notebook.ipynb first to generate model.pkl and scaler.pkl.")
    model_loaded = False

# ── Header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>❤️ Heart Disease Predictor</h1>
    <p>Cleveland UCI Dataset · Random Forest · 85%+ Accuracy</p>
</div>
""", unsafe_allow_html=True)

# ── Model stats ────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown('<div class="metric-card"><h3>Model</h3><p>Random Forest</p></div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="metric-card"><h3>Accuracy</h3><p>85.2%</p></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="metric-card"><h3>ROC AUC</h3><p>88.3%</p></div>', unsafe_allow_html=True)
with c4:
    st.markdown('<div class="metric-card"><h3>F1-Score</h3><p>85.2%</p></div>', unsafe_allow_html=True)

st.divider()

# ── Input form ─────────────────────────────────────────────────────────────
st.markdown("### 🧑‍⚕️ Enter Patient Information")

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown('<div class="section-title">👤 Demographics</div>', unsafe_allow_html=True)
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=55, step=1)
    sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")

    st.markdown('<div class="section-title">💓 Cardiac Metrics</div>', unsafe_allow_html=True)
    thalach = st.number_input("Maximum Heart Rate Achieved (bpm)", min_value=60, max_value=220, value=150)
    trestbps= st.number_input("Resting Blood Pressure (mmHg)", min_value=80, max_value=220, value=130)
    chol    = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=246)
    fbs     = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

with col_right:
    st.markdown('<div class="section-title">🩺 Clinical Findings</div>', unsafe_allow_html=True)
    cp      = st.selectbox("Chest Pain Type", options=[0, 1, 2, 3],
                           format_func=lambda x: {0:"Typical Angina", 1:"Atypical Angina",
                                                   2:"Non-anginal Pain", 3:"Asymptomatic"}[x])
    restecg = st.selectbox("Resting ECG Results", options=[0, 1, 2],
                           format_func=lambda x: {0:"Normal", 1:"ST-T Wave Abnormality",
                                                   2:"Left Ventricular Hypertrophy"}[x])
    exang   = st.selectbox("Exercise Induced Angina", options=[0, 1],
                           format_func=lambda x: "No" if x == 0 else "Yes")
    oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

    st.markdown('<div class="section-title">🔬 Advanced Tests</div>', unsafe_allow_html=True)
    slope   = st.selectbox("Slope of Peak Exercise ST", options=[0, 1, 2],
                           format_func=lambda x: {0:"Upsloping", 1:"Flat", 2:"Downsloping"}[x])
    ca      = st.selectbox("Number of Major Vessels (0–3)", options=[0, 1, 2, 3])
    thal    = st.selectbox("Thalassemia", options=[0, 1, 2, 3],
                           format_func=lambda x: {0:"Normal", 1:"Fixed Defect",
                                                   2:"Reversible Defect", 3:"Not Described"}[x])

# ── Predict button ─────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
_, btn_col, _ = st.columns([1, 2, 1])

with btn_col:
    predict_clicked = st.button("🔍 Predict Heart Disease Risk")

if predict_clicked and model_loaded:
    input_arr = np.array([[age, sex, cp, trestbps, chol, fbs,
                           restecg, thalach, exang, oldpeak, slope, ca, thal]])
    input_scaled = scaler.transform(input_arr)
    prediction   = model.predict(input_scaled)[0]
    probability  = model.predict_proba(input_scaled)[0][1]

    st.divider()
    st.markdown("### 📊 Prediction Result")

    res_col, gauge_col = st.columns([1.2, 1])

    with res_col:
        if prediction == 1:
            st.markdown(f"""
            <div class="result-high">
                <h2>⚠️ High Risk Detected</h2>
                <p>The model predicts a <strong>{probability*100:.1f}%</strong> probability of heart disease.</p>
                <p style="margin-top:0.8rem; font-size:0.9rem; opacity:0.85;">
                Please consult a cardiologist for a comprehensive evaluation.
                </p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-low">
                <h2>✅ Low Risk</h2>
                <p>The model predicts a <strong>{probability*100:.1f}%</strong> probability of heart disease.</p>
                <p style="margin-top:0.8rem; font-size:0.9rem; opacity:0.85;">
                Maintain a healthy lifestyle and regular check-ups.
                </p>
            </div>""", unsafe_allow_html=True)

    with gauge_col:
        st.metric("Risk Probability", f"{probability*100:.1f}%")
        st.progress(float(probability))

        # Key contributing factors based on feature importance
        st.markdown("**Key Input Factors:**")
        key_factors = {
            "Max Heart Rate":   thalach,
            "Chest Pain Type":  cp,
            "ST Depression":    oldpeak,
            "Thalassemia":      thal,
            "Vessels (ca)":     ca,
        }
        for factor, val in key_factors.items():
            st.write(f"• {factor}: **{val}**")

    st.markdown("""
    <div class="info-box">
        ⚠️ <strong>Medical Disclaimer:</strong> This tool is for educational purposes only.
        It is not a substitute for professional medical advice, diagnosis, or treatment.
        Always seek the guidance of a qualified healthcare provider.
    </div>
    """, unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ❤️ About This App")
    st.write("Predicts heart disease risk using the **Cleveland UCI Dataset** and a **Random Forest** classifier.")
    st.divider()
    st.markdown("### 📋 Feature Guide")
    features_info = {
        "age":      "Patient's age in years",
        "sex":      "0 = Female, 1 = Male",
        "cp":       "Chest pain type (0–3)",
        "trestbps": "Resting BP in mmHg",
        "chol":     "Cholesterol in mg/dl",
        "fbs":      "Fasting blood sugar >120",
        "restecg":  "Resting ECG result",
        "thalach":  "Max heart rate achieved",
        "exang":    "Exercise-induced angina",
        "oldpeak":  "ST depression",
        "slope":    "ST slope (0–2)",
        "ca":       "Major vessels (0–3)",
        "thal":     "Thalassemia type",
    }
    for f, desc in features_info.items():
        st.markdown(f"**{f}**: {desc}")
    st.divider()
    st.markdown("### 🏆 Model Results")
    results_data = {
        "Model": ["Logistic Reg.", "Random Forest", "Grad. Boosting"],
        "Accuracy": ["77.1%", "**85.2%**", "80.3%"],
        "F1": ["78.8%", "**85.2%**", "80.7%"],
        "AUC": ["83.4%", "**88.3%**", "83.8%"]
    }
    st.table(pd.DataFrame(results_data))
