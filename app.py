import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import os
import json
from PIL import Image

# Import the classification logic from our script
from classify_documents import (
    scan_and_classify, 
    DATASET_DIR, 
    SUPPORTED_EXTENSIONS, 
    VALID_CATEGORIES
)

# ── Directory Setup ──────────────────────────────────────────────────────────

UPLOAD_DIR = DATASET_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# ── Page Configuration ───────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Document Classifier",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a premium look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
        font-weight: bold;
    }
    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .result-card {
        padding: 20px;
        background-color: white;
        border-radius: 10px;
        margin-bottom: 10px;
        border-left: 5px solid #007bff;
    }
    </style>
    """, unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.image("https://img.icons8.com/clouds/200/robot-2.png", width=100)
st.sidebar.title("Configuration")
st.sidebar.markdown("---")

# Folder Stats
all_files = sorted([
    f.name for f in DATASET_DIR.iterdir() 
    if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
])

st.sidebar.info(f"📁 Dataset folder contains **{len(all_files)}** valid images.")

# Settings
mode = st.sidebar.radio("Scan Mode", ["All Files", "Specific Files", "Limit Scan"])

selected_files = None
limit = None

if mode == "Specific Files":
    selected_files = st.sidebar.multiselect("Select Files", all_files)
elif mode == "Limit Scan":
    limit = st.sidebar.number_input("Scan first N files", min_value=1, max_value=len(all_files), value=5)

st.sidebar.markdown("---")
if st.sidebar.button("Clear Results Cache"):
    if os.path.exists("classification_results.json"):
        os.remove("classification_results.json")
    st.sidebar.success("Cache cleared!")

# ── Main UI ──────────────────────────────────────────────────────────────────

st.title("🤖 Multimodal AI Mailroom")
st.markdown("Automate your document routing using **Local Heuristics**, **OCR**, and **Gemini 2.5 Flash**.")

tab1, tab2 = st.tabs(["📊 Current Dataset", "📤 Upload & Classify"])

with tab1:
    col1, col2 = st.columns([2, 1])

    with col1:
        if st.button("🚀 Start Classification Process", key="run_main"):
            with st.spinner("Processing documents... This may take a moment."):
                results = scan_and_classify(DATASET_DIR, specific_files=selected_files, limit=limit)
                if results:
                    st.success(f"Successfully processed {len(results)} documents!")
                    df = pd.DataFrame(results)
                    st.subheader("Classification Results")
                    st.dataframe(df, use_container_width=True)
                    
                    st.subheader("Routing Summary")
                    count_df = df['category'].value_counts().reset_index()
                    count_df.columns = ['Category', 'Count']
                    fig = px.bar(count_df, x='Category', y='Count', color='Category', template="plotly_white")
                    st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Preview Dataset")
        if all_files:
            preview_file = st.selectbox("Select a file to preview", all_files)
            img_path = DATASET_DIR / preview_file
            img = Image.open(img_path)
            st.image(img, caption=preview_file, use_container_width=True)
            
            if os.path.exists("classification_results.json"):
                with open("classification_results.json", "r") as f:
                    saved_res = json.load(f)
                    file_info = next((item for item in saved_res if item["file"] == preview_file), None)
                    if file_info:
                        st.metric("Current Classification", file_info['category'].replace("_", " ").title())

with tab2:
    st.subheader("Upload New Documents")
    uploaded_files = st.file_uploader(
        "Choose image files...", 
        type=["png", "jpg", "jpeg", "webp"], 
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("🔍 Process Uploaded Files", key="run_upload"):
            new_results = []
            progress_bar = st.progress(0)
            
            for i, uploaded_file in enumerate(uploaded_files):
                # Save the file to a separate uploads directory
                save_path = UPLOAD_DIR / uploaded_file.name
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Classify the individual file from the UPLOAD_DIR
                res = scan_and_classify(UPLOAD_DIR, specific_files=[uploaded_file.name])
                if res:
                    new_results.extend(res)
                
                progress_bar.progress((i + 1) / len(uploaded_files))

            if new_results:
                st.success(f"Successfully processed {len(new_results)} uploaded documents!")
                st.dataframe(pd.DataFrame(new_results), use_container_width=True)
                
                # Update main results if they exist
                if os.path.exists("classification_results.json"):
                    with open("classification_results.json", "r") as f:
                        current_data = json.load(f)
                    # Add unique results only
                    existing_files = {item['file'] for item in current_data}
                    for item in new_results:
                        if item['file'] not in existing_files:
                            current_data.append(item)
                    with open("classification_results.json", "w") as f:
                        json.dump(current_data, f, indent=2)

# ── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Multimodal AI Document Pipeline v1.2 | Powered by Gemini & EasyOCR")
