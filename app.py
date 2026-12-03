import os
import urllib.request
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="3D Print Quality Control | ConvNet V2",
    page_icon="🔍",
    layout="wide"
)

# ==========================================
# 1. LOAD CONVNET V2 MODEL (AUTO-DOWNLOAD IF NEEDED)
# ==========================================
MODEL_PATH = "convnet_v2.keras"
MODEL_URL = "https://github.com/2023214384-jpg/3d-print-qc/releases/download/v1.0/convnet_v2.keras"
CLASS_NAMES = ["Crack", "No Defect", "Stringing"]  # Matches alphabetical folder order: crack, no_defect, stringing

@st.cache_resource
def load_convnet_v2():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading ConvNet V2 model weights (first startup only)..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return tf.keras.models.load_model(MODEL_PATH)

model = load_convnet_v2()

# ==========================================
# 2. SESSION STATE FOR INSPECTION LOGS
# ==========================================
if "inspection_logs" not in st.session_state:
    st.session_state.inspection_logs = []

def predict_defect(pil_image: Image.Image):
    img_rgb = pil_image.convert("RGB").resize((224, 224))
    img_array = np.array(img_rgb, dtype=np.float32)  # [0, 255] range matching ConvNeXtTiny training
    img_batch = np.expand_dims(img_array, axis=0)
    preds = model.predict(img_batch, verbose=0)[0]
    pred_idx = int(np.argmax(preds))
    return CLASS_NAMES[pred_idx], float(preds[pred_idx]), preds

# ==========================================
# 3. SIDEBAR CONTROLS
# ==========================================
st.sidebar.title("⚙️ Inspection Settings")
conf_threshold = st.sidebar.slider(
    "Confidence Threshold (%)", min_value=50, max_value=99, value=75, step=1
)
if st.sidebar.button("🗑️ Clear Inspection History"):
    st.session_state.inspection_logs = []
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.info("**Model:** ConvNet V2 (224×224 RGB)\n\n**Classes:** Crack, Stringing, No Defect")

# ==========================================
# 4. MAIN DASHBOARD HEADER & KPI CARDS
# ==========================================
st.title("🖨️ Additive Manufacturing Defect Inspection Dashboard")
st.caption("Automated Visual Quality Control powered by ConvNet V2 (TensorFlow / Keras)")

logs_df = pd.DataFrame(st.session_state.inspection_logs)
total_inspected = len(logs_df)
crack_count = int((logs_df["Prediction"] == "Crack").sum()) if total_inspected else 0
stringing_count = int((logs_df["Prediction"] == "Stringing").sum()) if total_inspected else 0
pass_count = int((logs_df["Prediction"] == "No Defect").sum()) if total_inspected else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Parts Inspected", total_inspected)
k2.metric("✅ No Defect (Pass)", pass_count)
k3.metric("🚨 Cracks Detected", crack_count)
k4.metric("⚠️ Stringing Detected", stringing_count)

st.markdown("---")

# ==========================================
# 5. IMAGE UPLOAD & LIVE CAMERA TABS
# ==========================================
tab_upload, tab_camera = st.tabs(["📁 Upload Part Image", "📷 Live 3D Printer Camera"])

image_source = None
source_name = ""

with tab_upload:
    uploaded_file = st.file_uploader(
        "Upload a 3D-printed surface image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"]
    )
    if uploaded_file is not None:
        image_source = Image.open(uploaded_file)
        source_name = uploaded_file.name

with tab_camera:
    camera_photo = st.camera_input("Capture live frame from 3D printer camera")
    if camera_photo is not None:
        image_source = Image.open(camera_photo)
        source_name = f"Camera_{datetime.now().strftime('%H%M%S')}.jpg"

if image_source is not None:
    col_img, col_res = st.columns([1, 1.2])

    with col_img:
        st.image(image_source, caption=f"Sample: {source_name}", use_container_width=True)

    with col_res:
        label, confidence, all_probs = predict_defect(image_source)
        conf_pct = confidence * 100

        st.subheader("Classification Result")
        if conf_pct < conf_threshold:
            status = "Uncertain (Below Threshold)"
            st.warning(f"⚠️ **{status}** — Top guess: **{label}** ({conf_pct:.2f}%)")
        elif label == "No Defect":
            status = "PASS"
            st.success(f"✅ **NO DEFECT DETECTED** — Confidence: **{conf_pct:.2f}%**")
        else:
            status = "DEFECTIVE"
            st.error(f"🚨 **DEFECT DETECTED: {label.upper()}** — Confidence: **{conf_pct:.2f}%**")

        prob_df = pd.DataFrame({
            "Class": CLASS_NAMES,
            "Probability (%)": [round(float(p) * 100, 2) for p in all_probs]
        })
        fig_probs = px.bar(
            prob_df, x="Class", y="Probability (%)", color="Class",
            range_y=[0, 100], text="Probability (%)",
            title="ConvNet V2 Class Probability Distribution"
        )
        fig_probs.update_layout(showlegend=False, height=300)
        st.plotly_chart(fig_probs, use_container_width=True)

        if st.button("➕ Log Inspection Result", type="primary"):
            st.session_state.inspection_logs.append({
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Sample": source_name,
                "Prediction": label,
                "Confidence (%)": round(conf_pct, 2),
                "Status": status
            })
            st.rerun()

# ==========================================
# 6. ANALYTICS & CSV EXPORT
# ==========================================
if total_inspected > 0:
    st.markdown("---")
    c_chart, c_table = st.columns([1, 1.4])

    with c_chart:
        tally_df = logs_df["Prediction"].value_counts().reset_index()
        tally_df.columns = ["Defect Category", "Count"]
        fig_tally = px.pie(
            tally_df, names="Defect Category", values="Count",
            title="Session Quality Breakdown", hole=0.4
        )
        st.plotly_chart(fig_tally, use_container_width=True)

    with c_table:
        st.subheader("Inspection Log History")
        st.dataframe(logs_df, use_container_width=True, height=280)
        csv_data = logs_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Inspection Report (CSV)",
            data=csv_data,
            file_name=f"3d_print_qc_report_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
