import streamlit as st
import tensorflow as tf
import numpy as np
import librosa
import pickle
import os

# 1. Page Configuration for Widescreen Laptop Layout
st.set_page_config(
    page_title="Spoken Language Identifier",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Advanced CSS Injection for Custom Premium Theme UI/UX
st.markdown("""
    <style>
    /* Main Background and Workspace Setup */
    .reportview-container {
        background: #f8f9fa;
    }
    
    /* Custom Modern Header Card */
    .header-card {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 30px;
        border-radius: 16px;
        color: white;
        margin-bottom: 30px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    }
    
    /* Metrics and Results Display Cards */
    .prediction-card {
        background: #ffffff;
        padding: 25px;
        border-radius: 16px;
        border-left: 8px solid #00c6ff;
        box-shadow: 0 4px 15px rgba(0,0,0,0.04);
        margin-bottom: 20px;
    }
    
    /* Sleek Language Confidence Meter Layout */
    .meter-container {
        margin-bottom: 12px;
    }
    .meter-label {
        font-weight: 600;
        font-size: 14px;
        color: #4a5568;
        display: flex;
        justify-content: space-between;
        margin-bottom: 4px;
    }
    .meter-bar-bg {
        background-color: #e2e8f0;
        border-radius: 8px;
        overflow: hidden;
        height: 12px;
        width: 100%;
    }
    .meter-bar-fill {
        background: linear-gradient(90deg, #0072ff 0%, #00c6ff 100%);
        height: 100%;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Backend Assets Initialization Setup
MODEL_PATH = "best_lstm_model.keras"
SCALER_PATH = "scaler.pkl"

@st.cache_resource
def load_assets():
    """Natively caches and mounts model tensors for rapid on-demand inference."""
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

# Sidebar Status Panel Configuration
st.sidebar.markdown("### ⚙️ Operational Controls")
st.sidebar.write("---")

try:
    model, scaler = load_assets()
    st.sidebar.markdown("##### 🟢 System Status\n**Model Instance Active & Online**")
    st.sidebar.info("Architecture Focus: Long Short-Term Memory Network with Global Pooling Filters.")
except Exception as e:
    st.sidebar.markdown("##### 🔴 System Status\n**Model Files Offline**")
    st.sidebar.error("Ensure 'best_lstm_model.keras' and 'scaler.pkl' are placed in this directory.")

st.sidebar.write("---")
st.sidebar.markdown("<small>Designed by Fayz Liaqat | Deep Learning Project</small>", unsafe_allow_html=True)

# 4. Global UI Presentation Layout
st.markdown("""
    <div class="header-card">
        <h1 style="margin:0; font-weight:700; font-size:32px;">🎙️ Acoustic Language Identification Framework</h1>
        <p style="margin:5px 0 0 0; opacity:0.85; font-size:16px;">
            Real-time multi-lingual classification system leveraging deep recurrent sequence analysis.
        </p>
    </div>
""", unsafe_allow_html=True)

# Instantiate balanced layout columns optimized specifically for landscape laptop ratios
left_col, right_col = st.columns([1.1, 1.0], gap="large")

with left_col:
    st.markdown("### 📥 Audio Input Capture")
    st.write("Drop your crowdsourced audio files here to compute linguistic probability mappings.")
    
    uploaded_audio = st.file_uploader(
        "Supported file type: .WAV mono recordings channelized at 16,000Hz", 
        type=["wav"], 
        label_visibility="collapsed"
    )
    
    if uploaded_audio is not None:
        st.write("---")
        st.markdown("##### 🎵 Media Preview Channel")
        st.audio(uploaded_audio, format="audio/wav")

# Global target inverted tracking label layout
invLabelMap = {0: "Urdu", 1: "English", 2: "Urdu-English Code-Switched Mix", 3: "Arabic"}
class_flags = {0: "🇵🇰", 1: "🇬🇧", 2: "🔄", 3: "🇸🇦"}

def process_audio_file(uploaded_file):
    """Processes uploaded file data converting waveforms into validated structural shapes."""
    y, sr = librosa.load(uploaded_file, sr=16000, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    seq_matrix = mfcc.T.astype(np.float32)
    return np.expand_dims(seq_matrix, axis=0)

with right_col:
    st.markdown("### 📊 Analytical Diagnostics")
    
    if uploaded_audio is None:
        st.info("System idle. Waiting for an input file sequence execution on the left panel.")
    else:
        with st.spinner("Executing dynamic frame convolutions and LSTM state memory evaluation..."):
            try:
                # Transfrom signal patterns natively on-the-fly
                processed_tensor = process_audio_file(uploaded_audio)
                
                # Fetch raw prediction weights
                predictions = model.predict(processed_tensor, verbose=0)[0]
                predicted_class = np.argmax(predictions)
                highest_confidence = predictions[predicted_class] * 100
                
                # Render beautifully designed custom HTML Prediction Card
                st.markdown(f"""
                    <div class="prediction-card">
                        <span style="color:#718096; font-size:12px; text-transform:uppercase; font-weight:700; letter-spacing:1px;">
                            Classification Resolved
                        </span>
                        <h2 style="margin:5px 0 0 0; color:#1a202c; font-size:28px; font-weight:700;">
                            {class_flags[predicted_class]} {invLabelMap[predicted_class]}
                        </h2>
                        <p style="margin:5px 0 0 0; color:#4a5568; font-size:15px;">
                            Acoustic sequence matching verified at <b>{highest_confidence:.2f}%</b> certainty index.
                        </p>
                    </div>
                """, unsafe_allow_html=True)
                
                st.write("#### Detailed Metric Distribution:")
                
                # Loop through classes and generate highly aesthetic horizontal progress sliders manually via HTML
                for i in range(4):
                    prob_val = predictions[i]
                    percentage_str = f"{prob_val * 100:.1f}%"
                    
                    st.markdown(f"""
                        <div class="meter-container">
                            <div class="meter-label">
                                <span>{class_flags[i]} {invLabelMap[i]}</span>
                                <span>{percentage_str}</span>
                            </div>
                            <div class="meter-bar-bg">
                                <div class="meter-bar-fill" style="width: {prob_val * 100}%;"></div>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
            except Exception as err:
                st.error(f"Signal vector extraction breakdown: {err}")