"""
Clinical Medical Imaging Diagnostics Studio with Explainable AI (XAI)
A professional, research-grade medical imaging dashboard combining deep learning predictions,
Grad-CAM visual explanations, scikit-learn clinical metrics (Accuracy, F1, F2),
uncertainty review flags, and automated PDF report generation.
"""

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from clinical_knowledge import CLINICAL_KNOWLEDGE, get_clinical_info
from dataset import IMAGENET_MEAN, IMAGENET_STD
from gradcam import GradCAM
from models import build_model
from preprocess import enhance_and_standardize_image
from report_generator import generate_pdf_report


# Page configuration
st.set_page_config(
    page_title="Clinical Medical Imaging Diagnostics Studio (XAI)",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom High-End Styling
st.markdown("""
<style>
    /* Global App Styling */
    .stApp {
        background-color: #0b1120 !important;
        color: #f1f5f9 !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    
    /* -------------------------------------------------------------
       Sidebar - Deep Medical Obsidian/Navy (Replaces Odd White)
       ------------------------------------------------------------- */
    [data-testid="stSidebar"] {
        background-color: #0c1427 !important;
        border-right: 1px solid rgba(56, 189, 248, 0.15) !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        background-color: #0c1427 !important;
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0;
    }
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: #f8fafc !important;
        font-weight: 700;
        letter-spacing: -0.01em;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(148, 163, 184, 0.15) !important;
        margin: 18px 0 !important;
    }
    [data-testid="stSidebar"] label {
        color: #94a3b8 !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
    }

    /* -------------------------------------------------------------
       Selectboxes & Dropdowns
       ------------------------------------------------------------- */
    div[data-baseweb="select"] > div {
        background-color: #13223f !important;
        border: 1px solid rgba(56, 189, 248, 0.28) !important;
        border-radius: 8px !important;
        color: #f8fafc !important;
        transition: border 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-baseweb="select"] > div:hover {
        border-color: #38bdf8 !important;
    }
    div[data-baseweb="select"] span, 
    div[data-baseweb="select"] div {
        color: #f8fafc !important;
    }
    div[data-baseweb="select"] svg {
        fill: #38bdf8 !important;
    }
    div[data-baseweb="popover"], 
    div[data-baseweb="menu"], 
    ul[role="listbox"] {
        background-color: #0f1d38 !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
        border-radius: 8px !important;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.6) !important;
    }
    li[role="option"] {
        background-color: transparent !important;
        color: #e2e8f0 !important;
        transition: background 0.15s ease;
    }
    li[role="option"]:hover, 
    li[aria-selected="true"] {
        background-color: #0284c7 !important;
        color: #ffffff !important;
    }

    /* -------------------------------------------------------------
       Sliders - Medical Cyan/Sky (Replaces Mismatched Red)
       ------------------------------------------------------------- */
    div[data-testid="stSlider"] [role="slider"] {
        background-color: #0284c7 !important;
        border: 2px solid #38bdf8 !important;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.5) !important;
    }
    div[data-testid="stSlider"] div[data-baseweb="slider"] div {
        background-color: rgba(56, 189, 248, 0.2) !important;
    }
    div[data-testid="stSlider"] div[data-baseweb="slider"] div[style*="background-color"] {
        background-color: #0284c7 !important;
    }
    div[data-testid="stSlider"] span {
        color: #94a3b8 !important;
        font-weight: 500;
    }

    /* -------------------------------------------------------------
       File Uploader - Deep Slate Card (Replaces Stark White Box)
       ------------------------------------------------------------- */
    [data-testid="stFileUploader"] {
        background: transparent !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: #111d35 !important;
        border: 2px dashed rgba(56, 189, 248, 0.35) !important;
        border-radius: 12px !important;
        padding: 24px 18px !important;
        transition: all 0.25s ease !important;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #38bdf8 !important;
        background-color: #152442 !important;
        box-shadow: 0 0 15px rgba(56, 189, 248, 0.15) !important;
    }
    [data-testid="stFileUploader"] section * {
        color: #cbd5e1 !important;
    }
    [data-testid="stFileUploader"] section button {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(56, 189, 248, 0.4) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 6px 16px !important;
        box-shadow: 0 4px 12px rgba(2, 132, 199, 0.25) !important;
    }
    [data-testid="stFileUploader"] section button:hover {
        background: linear-gradient(135deg, #0369a1 0%, #075985 100%) !important;
        border-color: #38bdf8 !important;
    }
    [data-testid="stFileUploader"] section button * {
        color: #ffffff !important;
    }
    [data-testid="stFileUploader"] small {
        color: #94a3b8 !important;
    }

    /* -------------------------------------------------------------
       Inline Code Blocks - Cyan Pill (Replaces Stark White Blocks)
       ------------------------------------------------------------- */
    code, [data-testid="stMarkdownContainer"] code {
        background-color: #13223f !important;
        color: #38bdf8 !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
        padding: 2px 7px !important;
        border-radius: 6px !important;
        font-size: 0.86rem !important;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
        font-weight: 600 !important;
    }

    /* -------------------------------------------------------------
       Tabs - Modern Underline Navigation
       ------------------------------------------------------------- */
    button[data-testid="stTab"] {
        color: #94a3b8 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        padding: 10px 20px !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        background: transparent !important;
        transition: all 0.2s ease !important;
    }
    button[data-testid="stTab"]:hover {
        color: #f1f5f9 !important;
        background: rgba(30, 41, 59, 0.4) !important;
        border-radius: 8px 8px 0 0;
    }
    button[data-testid="stTab"][aria-selected="true"] {
        color: #38bdf8 !important;
        border-bottom: 2px solid #0284c7 !important;
        background: rgba(14, 165, 233, 0.08) !important;
        border-radius: 8px 8px 0 0;
    }
    div[data-testid="stTabs"] > div:first-child {
        border-bottom: 1px solid rgba(148, 163, 184, 0.15) !important;
        margin-bottom: 1.5rem !important;
    }

    /* -------------------------------------------------------------
       Alerts & Notifications
       ------------------------------------------------------------- */
    div[data-testid="stAlert"] {
        background-color: #111d35 !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
        border-left: 4px solid #0284c7 !important;
        border-radius: 10px !important;
        padding: 14px 18px !important;
    }
    div[data-testid="stAlert"] * {
        color: #e2e8f0 !important;
    }

    /* -------------------------------------------------------------
       Studio Header
       ------------------------------------------------------------- */
    .studio-header {
        background: linear-gradient(135deg, #0c1427 0%, #152442 50%, #0369a1 100%);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 14px;
        padding: 24px 30px;
        margin-bottom: 24px;
        box-shadow: 0 12px 28px -5px rgba(0, 0, 0, 0.5);
    }
    .studio-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
        margin-bottom: 6px;
    }
    .studio-motto {
        font-size: 1.05rem;
        color: #93c5fd;
        font-style: italic;
        margin-bottom: 12px;
    }
    .badge-container {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }
    .badge {
        background-color: rgba(14, 165, 233, 0.15);
        border: 1px solid rgba(14, 165, 233, 0.4);
        color: #38bdf8;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }

    /* -------------------------------------------------------------
       Cards & HUD Badges
       ------------------------------------------------------------- */
    .glass-card {
        background: rgba(17, 29, 53, 0.75);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 18px;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.25);
    }
    .card-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Alert Banner */
    .alert-banner {
        background: rgba(220, 38, 38, 0.18);
        border: 1px solid #ef4444;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 20px;
        color: #fca5a5;
        font-weight: 600;
        box-shadow: 0 0 15px rgba(239, 68, 68, 0.15);
    }
    .safe-banner {
        background: rgba(16, 185, 129, 0.18);
        border: 1px solid #10b981;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 20px;
        color: #6ee7b7;
        font-weight: 600;
        box-shadow: 0 0 15px rgba(16, 185, 129, 0.15);
    }

    /* Metric Badges */
    .metric-box {
        background: rgba(15, 23, 42, 0.9);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #38bdf8;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }

    /* Image panels */
    .image-panel-title {
        text-align: center;
        font-size: 0.88rem;
        font-weight: 700;
        color: #cbd5e1;
        margin-bottom: 8px;
    }

    /* Buttons */
    button[data-testid="baseButton-secondary"], 
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(56, 189, 248, 0.4) !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 10px 24px !important;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.3) !important;
        transition: all 0.2s ease !important;
    }
    button[data-testid="baseButton-secondary"]:hover, 
    div.stDownloadButton > button:hover {
        background: linear-gradient(135deg, #0369a1 0%, #075985 100%) !important;
        border-color: #38bdf8 !important;
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(2, 132, 199, 0.45) !important;
    }
    button[data-testid="baseButton-secondary"] *, 
    div.stDownloadButton > button * {
        color: #ffffff !important;
    }

    /* Progress & Dataframe */
    div[data-testid="stProgress"] > div > div > div > div {
        background: linear-gradient(90deg, #0284c7, #38bdf8) !important;
        border-radius: 8px;
    }
    div[data-testid="stProgress"] > div > div {
        background-color: #13223f !important;
        border-radius: 8px;
        border: 1px solid rgba(56, 189, 248, 0.15);
    }
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(56, 189, 248, 0.2) !important;
        border-radius: 10px;
        background-color: #111d35 !important;
    }
</style>
""", unsafe_allow_html=True)


# Root Directories
BASE_DIR = Path(__file__).resolve().parent
PREPROCESSED_DIR = BASE_DIR / "dataset" / "PREPROCESSED"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"

COLORMAP_OPTIONS = {
    "JET (Clinical Standard)": cv2.COLORMAP_JET,
    "TURBO (High Dynamic Range)": cv2.COLORMAP_TURBO,
    "VIRIDIS (Perceptually Uniform)": cv2.COLORMAP_VIRIDIS,
    "INFERNO (Hot Spots)": cv2.COLORMAP_INFERNO,
    "HOT (Radiological Thermal)": cv2.COLORMAP_HOT,
}


@st.cache_resource
def load_trained_model(checkpoint_path: Path):
    """Loads a PyTorch model checkpoint once and caches it in memory."""
    if not checkpoint_path.exists():
        return None, None, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]
    model_name = checkpoint.get("model_name", "resnet18")

    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, class_names, device


@st.cache_data
def load_metrics(metrics_path: Path):
    """Loads precomputed evaluation metrics."""
    if metrics_path.exists():
        with open(metrics_path) as fp:
            return json.load(fp)
    return None


# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Diagnostic Settings")
    modality_choice = st.selectbox(
        "Imaging Modality",
        ["Brain MRI (Brain Tumor)", "Chest CT (Lung Cancer)", "Chest X-Ray (Pneumonia)"],
        index=0,
    )
    modality_map = {
        "Brain MRI (Brain Tumor)": "mri",
        "Chest CT (Lung Cancer)": "ct",
        "Chest X-Ray (Pneumonia)": "xray",
    }
    selected_modality = modality_map[modality_choice]

    st.markdown("---")
    st.markdown("### 🧠 Explainable AI (Grad-CAM)")
    selected_colormap_name = st.selectbox("Heatmap Colormap", list(COLORMAP_OPTIONS.keys()), index=0)
    selected_colormap = COLORMAP_OPTIONS[selected_colormap_name]
    alpha_blend = st.slider("Heatmap Overlay Transparency", min_value=0.2, max_value=0.9, value=0.5, step=0.05)

    st.markdown("---")
    st.markdown("### 🛡️ Safety & Confidence Controls")
    confidence_threshold = st.slider(
        "Clinical Review Threshold (%)",
        min_value=50.0,
        max_value=98.0,
        value=85.0,
        step=1.0,
        help="Flag predictions falling below this threshold for mandatory human radiologist review."
    )

    st.markdown("---")
    st.markdown("### 📂 Preloaded Test Scan Samples")
    sample_options = {
        "mri": [
            ("Pituitary Tumor Sample", "dataset/PREPROCESSED/mri/test/pituitary/Te-pi_1.jpg"),
            ("Glioma Neoplasm Sample", "dataset/PREPROCESSED/mri/test/glioma/Te-gl_1.jpg"),
            ("Meningioma Sample", "dataset/PREPROCESSED/mri/test/meningioma/Te-me_1.jpg"),
            ("Normal / Non-neoplastic Sample", "dataset/PREPROCESSED/mri/test/notumor/Te-no_1.jpg"),
        ],
        "ct": [
            ("Malignant Carcinoma Sample", "dataset/PREPROCESSED/ct/test/malignant/malignant_Malignant case (1).jpg"),
            ("Benign Nodule Sample", "dataset/PREPROCESSED/ct/test/benign/benign_Bengin case (1).jpg"),
            ("Normal CT Sample", "dataset/PREPROCESSED/ct/test/normal/normal_Normal case (1).jpg"),
        ],
        "xray": [
            ("Acute Pneumonia Sample", "dataset/PREPROCESSED/xray/test/PNEUMONIA/person100_bacteria_475.jpeg"),
            ("Normal Radiograph Sample", "dataset/PREPROCESSED/xray/test/NORMAL/NORMAL2-IM-1427-0001.jpeg"),
        ]
    }
    
    current_samples = sample_options.get(selected_modality, [])
    sample_labels = ["-- Upload Custom File --"] + [s[0] for s in current_samples]
    selected_sample_idx = st.selectbox("Quick-Load Sample", sample_labels, index=1)


# Main Header
st.markdown("""
<div class="studio-header">
    <div class="studio-title">🩺 Clinical Medical Imaging Diagnostics Studio</div>
    <div class="studio-motto">“Transparency in Diagnostics: Making AI Decisions Easier to Understand and Evaluate.”</div>
    <div class="badge-container">
        <span class="badge">Deep Learning</span>
        <span class="badge">PyTorch 2.14</span>
        <span class="badge">Explainable AI (Grad-CAM)</span>
        <span class="badge">Computer Vision</span>
        <span class="badge">Scikit-Learn Evaluation</span>
        <span class="badge">Automated PDF Reporting</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Tabs
tab_studio, tab_metrics, tab_arch = st.tabs([
    "🔬 Diagnostic Studio & Explainability",
    "📊 Model Benchmark & Clinical Metrics",
    "🏗️ System Architecture & Workflow"
])


# =========================================================================
# TAB 1: Diagnostic Studio
# =========================================================================
with tab_studio:
    # 1. Load active model
    checkpoint_file = CHECKPOINTS_DIR / selected_modality / "best_model.pth"
    metrics_file = CHECKPOINTS_DIR / selected_modality / "metrics.json"

    model, class_names, device = load_trained_model(checkpoint_file)
    test_metrics = load_metrics(metrics_file)

    if model is None:
        st.error(f"❌ Model checkpoint not found for {selected_modality.upper()} at `{checkpoint_file}`. "
                 "Please run `python train.py` first.")
        st.stop()

    # 2. Input Image Handling (Upload or Sample)
    col_input1, col_input2 = st.columns([1.5, 1])

    with col_input1:
        uploaded_file = st.file_uploader(
            f"Upload {selected_modality.upper()} Scan (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Select a medical image to analyze with deep learning and Grad-CAM."
        )

    with col_input2:
        st.markdown(f"""
        <div class="glass-card" style="margin-bottom: 0px; padding: 16px 20px;">
            <div style="font-size: 0.8rem; color: #38bdf8; text-transform: uppercase; font-weight: 700; letter-spacing: 0.05em; margin-bottom: 10px; display: flex; align-items: center; gap: 6px;">
                <span>🩺</span> Active AI Diagnostic Engine
            </div>
            <div style="margin-bottom: 8px; font-size: 0.88rem;">
                <span style="color: #94a3b8;">Architecture:</span> <code>ResNet-18 (Fine-tuned)</code>
            </div>
            <div style="margin-bottom: 8px; font-size: 0.88rem;">
                <span style="color: #94a3b8;">Modality Target:</span> <code>{selected_modality.upper()}</code> <span style="color: #64748b; font-size: 0.8rem;">({len(class_names)} Classes)</span>
            </div>
            <div style="margin-bottom: 8px; font-size: 0.88rem;">
                <span style="color: #94a3b8;">Classes:</span> <code>{', '.join(class_names)}</code>
            </div>
            <div style="font-size: 0.88rem;">
                <span style="color: #94a3b8;">Compute Device:</span> <code>{device.type.upper()}</code>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Determine input image
    raw_pil_image = None
    input_source_name = "Uploaded Scan"

    if uploaded_file is not None:
        raw_pil_image = Image.open(uploaded_file)
        input_source_name = uploaded_file.name
    elif selected_sample_idx != "-- Upload Custom File --":
        sample_path = None
        for name, p in current_samples:
            if name == selected_sample_idx:
                sample_path = BASE_DIR / p
                break
        if sample_path and sample_path.exists():
            raw_pil_image = Image.open(sample_path)
            input_source_name = sample_path.name

    if raw_pil_image is not None:
        # Preprocessing
        with st.spinner("Processing medical scan and computing Grad-CAM gradients..."):
            start_infer = time.time()
            
            # Standardize image (convert RGB, autocontrast, resize 224x224)
            proc_img = enhance_and_standardize_image(raw_pil_image, target_size=(224, 224))
            
            # Convert to PyTorch Tensor
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
            tensor = transform(proc_img).unsqueeze(0).to(device)

            # Grad-CAM Generation
            grad_cam = GradCAM(model)
            heatmap, pred_idx, confidence = grad_cam.generate_heatmap(tensor)
            infer_time_ms = (time.time() - start_infer) * 1000

            # Color heatmap & overlay
            color_heatmap, overlay_image = GradCAM.overlay_heatmap(
                proc_img,
                heatmap,
                alpha=alpha_blend,
                colormap=selected_colormap,
            )

            # Softmax probabilities for all classes
            with torch.no_grad():
                logits = model(tensor)
                probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_class = class_names[pred_idx]
        conf_pct = float(confidence * 100)
        requires_review = bool(conf_pct < confidence_threshold)
        clinical_info = get_clinical_info(pred_class)

        # Safety & Review Banner
        if requires_review:
            st.markdown(f"""
            <div class="alert-banner">
                ⚠️ <b>CLINICAL SAFETY ALERT: HUMAN RADIOLOGICAL REVIEW REQUIRED</b><br/>
                The model's diagnostic confidence (<b>{conf_pct:.2f}%</b>) falls below the safety review threshold 
                (<b>{confidence_threshold:.1f}%</b>). This case is automatically flagged for manual evaluation by a qualified specialist.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="safe-banner">
                ✅ <b>CONFIDENCE ACCEPTABLE</b>: Diagnostic confidence (<b>{conf_pct:.2f}%</b>) satisfies the clinical review threshold (<b>{confidence_threshold:.1f}%</b>).
            </div>
            """, unsafe_allow_html=True)

        # 4-Panel Side-by-Side Visualizer (Slide 6 & README 5.3)
        st.markdown("### 🔍 Explainable AI Visual Evidence (Grad-CAM)")
        col1, col2, col3, col4 = st.columns([1, 1, 1, 1.2])

        with col1:
            st.markdown('<div class="image-panel-title">1. Original Scan</div>', unsafe_allow_html=True)
            st.image(proc_img, use_container_width=True)

        with col2:
            st.markdown('<div class="image-panel-title">2. Grad-CAM Heatmap</div>', unsafe_allow_html=True)
            st.image(color_heatmap, use_container_width=True)

        with col3:
            st.markdown('<div class="image-panel-title">3. Scan + Heatmap Overlay</div>', unsafe_allow_html=True)
            st.image(overlay_image, use_container_width=True)

        with col4:
            st.markdown('<div class="image-panel-title">4. Class Probabilities</div>', unsafe_allow_html=True)
            sev_badge_color = clinical_info.get("color", "#38bdf8")
            st.markdown(f"""
            <div style="background: rgba(15, 23, 42, 0.9); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 10px; padding: 12px; margin-bottom: 12px;">
                <div style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase;">Top Prediction</div>
                <div style="font-size: 1.25rem; font-weight: 800; color: {sev_badge_color};">{clinical_info.get('title', pred_class)}</div>
                <div style="font-size: 1.1rem; font-weight: 700; color: #f8fafc;">Confidence: {conf_pct:.2f}%</div>
                <div style="font-size: 0.75rem; color: #64748b; margin-top: 4px;">Latency: {infer_time_ms:.1f} ms</div>
            </div>
            """, unsafe_allow_html=True)

            # Class Probability Bars
            for cls_name, prob in zip(class_names, probs):
                prob_float = float(prob)
                prob_pct = prob_float * 100
                st.write(f"**{cls_name}**: {prob_pct:.1f}%")
                st.progress(float(min(max(prob_float, 0.0), 1.0)))

        st.markdown("---")

        # Detailed Clinical Pathology Report Card
        st.markdown("### 📋 Clinical Pathology & Radiological Characterization")

        col_pat1, col_pat2 = st.columns([1.5, 1])

        with col_pat1:
            st.markdown(f"""
            <div class="glass-card">
                <div class="card-title">📖 Condition Overview & Pathophysiology</div>
                <p style="font-size: 0.95rem; line-height: 1.6; color: #cbd5e1;">{clinical_info.get('overview', '')}</p>
                <div style="margin-top: 14px;">
                    <b style="color: #38bdf8;">Biological Basis & Pathophysiology:</b>
                    <p style="font-size: 0.9rem; line-height: 1.5; color: #94a3b8;">{clinical_info.get('pathophysiology', '')}</p>
                </div>
                <div style="margin-top: 14px;">
                    <b style="color: #38bdf8;">Radiological Hallmarks:</b>
                    <p style="font-size: 0.9rem; line-height: 1.5; color: #94a3b8;">{clinical_info.get('radiologic_findings', '')}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_pat2:
            st.markdown(f"""
            <div class="glass-card">
                <div class="card-title">🩺 Clinical Guidance & Risk Tier</div>
                <div style="margin-bottom: 10px;">
                    <span style="font-size: 0.85rem; color: #94a3b8;">Clinical Risk Severity:</span><br/>
                    <span style="display: inline-block; background-color: {clinical_info.get('color', '#3b82f6')}22; border: 1px solid {clinical_info.get('color', '#3b82f6')}; color: {clinical_info.get('color', '#3b82f6')}; padding: 3px 12px; border-radius: 6px; font-weight: 700; margin-top: 4px;">
                        {clinical_info.get('severity', 'Under Clinical Review')}
                    </span>
                </div>
                <div style="margin-top: 12px;">
                    <b style="color: #f1f5f9; font-size: 0.88rem;">Typical Clinical Symptoms:</b>
                    <p style="font-size: 0.85rem; color: #cbd5e1; line-height: 1.4; margin-top: 4px;">{clinical_info.get('typical_symptoms', '')}</p>
                </div>
                <div style="margin-top: 14px;">
                    <b style="color: #f1f5f9; font-size: 0.88rem;">Recommended Diagnostic Next Steps:</b>
                    <ul style="font-size: 0.84rem; color: #cbd5e1; padding-left: 18px; margin-top: 6px; line-height: 1.5;">
                        {''.join([f"<li>{s}</li>" for s in clinical_info.get('recommended_next_steps', [])])}
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # PDF Report Generation Button
        st.markdown("### 📄 Automated Diagnostic PDF Report Generation")
        report_id = f"CLIN-{selected_modality.upper()}-{int(time.time()) % 1000000:06d}"

        pdf_bytes = generate_pdf_report(
            report_id=report_id,
            modality=selected_modality,
            predicted_class=pred_class,
            confidence=conf_pct,
            threshold=confidence_threshold,
            requires_review=requires_review,
            clinical_info=clinical_info,
            model_name="ResNet-18 (Fine-tuned)",
            inference_time_ms=infer_time_ms,
            orig_img=proc_img,
            heatmap_img=color_heatmap,
            overlay_img=overlay_image,
            test_metrics=test_metrics,
        )

        st.download_button(
            label=f"📥 Download Clinical Diagnostic PDF Report ({report_id}.pdf)",
            data=pdf_bytes,
            file_name=f"{report_id}.pdf",
            mime="application/pdf",
            help="Generates and downloads a medical diagnostic report containing images, Grad-CAM, metrics, and tumor pathology."
        )

    else:
        st.info("👈 Please select a preloaded clinical sample from the sidebar or upload a medical scan to initiate analysis.")


# =========================================================================
# TAB 2: Model Benchmark & Clinical Metrics
# =========================================================================
with tab_metrics:
    st.markdown("### 📊 Held-Out Test Set Performance & Scikit-Learn Benchmarks")
    st.markdown(
        "Quantitative classification metrics measured on held-out test splits. "
        "Includes **F2-Score** to emphasize recall in sensitive medical screening."
    )

    if test_metrics is not None:
        rep = test_metrics.get("classification_report", {})
        macro = rep.get("macro avg", {})
        weighted = rep.get("weighted avg", {})

        test_acc = test_metrics.get("test_acc", 0.0) * 100
        macro_prec = macro.get("precision", 0.0) * 100
        macro_rec = macro.get("recall", 0.0) * 100
        macro_f1 = macro.get("f1-score", 0.0) * 100

        # Calculate F2-Score: (1 + 2^2) * (P * R) / (2^2 * P + R)
        if macro_prec + macro_rec > 0:
            macro_f2 = (5.0 * macro_prec * macro_rec) / ((4.0 * macro_prec) + macro_rec)
        else:
            macro_f2 = 0.0

        # KPI Row
        mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
        with mcol1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{test_acc:.2f}%</div>
                <div class="metric-label">Test Accuracy</div>
            </div>
            """, unsafe_allow_html=True)
        with mcol2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{macro_prec:.2f}%</div>
                <div class="metric-label">Macro Precision</div>
            </div>
            """, unsafe_allow_html=True)
        with mcol3:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{macro_rec:.2f}%</div>
                <div class="metric-label">Sensitivity / Recall</div>
            </div>
            """, unsafe_allow_html=True)
        with mcol4:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{macro_f1:.2f}%</div>
                <div class="metric-label">Macro F1-Score</div>
            </div>
            """, unsafe_allow_html=True)
        with mcol5:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value" style="color: #10b981;">{macro_f2:.2f}%</div>
                <div class="metric-label">Macro F2-Score</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # Why F2-Score is important (From README 5.4 & Slide 8)
        st.markdown("""
        <div class="glass-card" style="border-left: 4px solid #10b981;">
            <div style="font-weight: 700; color: #10b981; font-size: 1.05rem; margin-bottom: 6px;">
                💡 Why is the F2-Score Essential in Clinical Medical Diagnostics?
            </div>
            <p style="font-size: 0.92rem; color: #cbd5e1; line-height: 1.5; margin: 0;">
                In medical screening tasks, failing to identify an actual abnormality (<b>False Negative</b>) is far costlier 
                than a false alarm (False Positive). Missing a malignant lung carcinoma or aggressive brain glioma can delay life-saving treatment. 
                The <b>F2-score gives recall twice the weight of precision</b>, ensuring that models that miss fewer actual positive cases receive higher scores.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Visual Artifacts: Curves & Confusion Matrix
        col_art1, col_art2 = st.columns(2)
        ckpt_dir = CHECKPOINTS_DIR / selected_modality

        curves_path = ckpt_dir / "training_curves.png"
        cm_path = ckpt_dir / "confusion_matrix.png"

        with col_art1:
            st.markdown("#### 📈 Learning Curves (Loss & Accuracy)")
            if curves_path.exists():
                st.image(str(curves_path), use_container_width=True)
            else:
                st.info("Training curves will appear after running `python train.py`.")

        with col_art2:
            st.markdown("#### 🎯 Held-Out Test Confusion Matrix")
            if cm_path.exists():
                st.image(str(cm_path), use_container_width=True)
            else:
                st.info("Confusion matrix will appear after running `python train.py`.")

        # Per-class metrics table
        st.markdown("#### 📑 Per-Class Detailed Breakdown")
        table_rows = []
        for cls, vals in rep.items():
            if isinstance(vals, dict):
                table_rows.append({
                    "Class / Average": cls,
                    "Precision (%)": round(float(vals.get("precision", 0.0)) * 100, 2),
                    "Recall / Sensitivity (%)": round(float(vals.get("recall", 0.0)) * 100, 2),
                    "F1-Score (%)": round(float(vals.get("f1-score", 0.0)) * 100, 2),
                    "Test Support (Samples)": int(vals.get("support", 0)),
                })
        st.dataframe(table_rows, use_container_width=True)

    else:
        st.warning(f"No precomputed metrics found for {selected_modality}. Train the model using `python train_{selected_modality}.py`.")


# =========================================================================
# TAB 3: System Architecture & Workflow
# =========================================================================
with tab_arch:
    st.markdown("### 🏗️ Proposed System Architecture & Clinical Workflow")
    st.markdown("""
    The application follows an end-to-end modular pipeline that decouples image ingestion, preprocessing,
    deep learning inference, explainability (Grad-CAM), clinical metrics evaluation, and structured PDF reporting:
    """)

    # Visual pipeline cards
    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">1. Medical Ingestion</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Accepts standard formats: PNG, JPEG, JPG.<br/>
                • Validates image integrity and dimensions.<br/>
                • Prepared for DICOM header parsing.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">4. Score & Confidence</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Softmax normalized class probabilities.<br/>
                • Confidence safety threshold validation.<br/>
                • Automatic human review flag dispatch.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with pcol2:
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">2. Preprocessing & Normalization</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Converts 1-channel / RGBA to 3-channel RGB.<br/>
                • Medical auto-contrast dynamic range stretching.<br/>
                • High-quality Lanczos resize to 224×224.<br/>
                • ImageNet statistical standardization.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">5. Explainable AI (Grad-CAM)</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Hooks final Conv2d gradients.<br/>
                • Global average pooled channel weights.<br/>
                • Rectified positive contribution heatmap.<br/>
                • Bilinear interpolation & alpha overlay.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with pcol3:
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">3. Deep Learning Inference</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Fine-tuned ResNet-18 residual backbone.<br/>
                • Class-weighted Cross-Entropy loss.<br/>
                • GPU / CPU dynamic hardware acceleration.<br/>
                • Modular architecture design.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
            <div class="card-title">6. Scikit-Learn & PDF Export</div>
            <p style="font-size: 0.88rem; color: #94a3b8;">
                • Precision, Recall, F1, F2-score evaluation.<br/>
                • Confusion matrix generation.<br/>
                • Clinical diagnostic PDF with ReportLab.<br/>
                • Human review disclaimer embedding.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🧰 Technology Stack")

    tech_data = [
        {"Component": "Deep Learning Framework", "Library": "PyTorch & Torchvision", "Role": "Model architectures, training loops, gradient computation, and tensor operations"},
        {"Component": "Explainable AI (XAI)", "Library": "Custom Grad-CAM & OpenCV", "Role": "Feature activation extraction, gradient weighting, and heatmap generation"},
        {"Component": "Evaluation Metrics", "Library": "Scikit-Learn", "Role": "Accuracy, precision, sensitivity, F1-score, F2-score, and confusion matrices"},
        {"Component": "Interactive Web Studio", "Library": "Streamlit", "Role": "Browser-based clinical user interface with real-time reactive visualizers"},
        {"Component": "PDF Report Engine", "Library": "ReportLab", "Role": "Compiling structured medical diagnostic PDF reports with embedded visual evidence"},
        {"Component": "Image Processing", "Library": "Pillow (PIL) & OpenCV", "Role": "Contrast stretching, Lanczos resampling, colormap synthesis, and format conversions"},
        {"Component": "Data & Numerical Ops", "Library": "NumPy & Pandas", "Role": "Array mathematics, tensor bridging, and tabular metric structuring"},
    ]
    st.dataframe(tech_data, use_container_width=True)

    st.markdown("---")
    st.markdown("### 📥 Official Project Documentation")
    docs_pdf_path = BASE_DIR / "Oncovision_XAI_Documentation.pdf"
    if docs_pdf_path.exists():
        with open(docs_pdf_path, "rb") as fp:
            pdf_data = fp.read()
        st.download_button(
            label="📄 Download Oncovision-XAI Technical & Clinical Documentation (PDF)",
            data=pdf_data,
            file_name="Oncovision_XAI_Documentation.pdf",
            mime="application/pdf",
            help="Download the formal technical specification, clinical pathology guide, and benchmark report in PDF format."
        )

    st.markdown("---")
    st.markdown("""
    <div style="font-size: 0.82rem; color: #64748b; line-height: 1.5; padding: 10px 0;">
        <b>REGULATORY & SAFETY DISCLAIMER:</b> This platform is an academic and research prototype designed for 
        scientific evaluation of interpretability and diagnostic decision-support algorithms. It is not an FDA/CE-cleared 
        medical device and must not be used as an autonomous diagnostic authority. All patient findings must be evaluated 
        by certified clinical professionals.
    </div>
    """, unsafe_allow_html=True)
