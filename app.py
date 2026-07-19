"""
app.py

Streamlit web app: user uploads a video, picks which model to use, and
the app runs it through the chosen CNN-LSTM model to predict the action.
Includes a confidence threshold to flag likely out-of-distribution videos.
"""

import streamlit as st
import tempfile
import os
import numpy as np

from tensorflow.keras.models import load_model
from src.video_processing import extract_frames

st.set_page_config(page_title="Action Sense", page_icon=":movie_camera:", layout="wide")

st.markdown("""
<style>
.main { background: linear-gradient(135deg, #fdf6ff 0%, #f0f9ff 100%); }
.title-text { font-size: 42px; font-weight: 800; background: linear-gradient(90deg, #ff6b6b, #f7b733, #4ecdc4, #556fb5); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0px; }
.subtitle-text { font-size: 16px; color: #666; margin-top: 0px; }
.result-card { background: white; border-radius: 20px; padding: 25px; box-shadow: 0 8px 24px rgba(0,0,0,0.08); border: 3px solid #4ecdc4; }
.prediction-label { font-size: 28px; font-weight: 800; color: #ff6b6b; }
.confidence-text { font-size: 18px; color: #333; margin-bottom: 10px; }
.prob-bar-bg { background: #eee; border-radius: 10px; height: 22px; width: 100%; margin-bottom: 8px; overflow: hidden; }
.prob-bar-fill { height: 100%; border-radius: 10px; text-align: right; color: white; font-size: 12px; font-weight: 700; padding-right: 6px; line-height: 22px; }
.sidebar-card { background: white; border-radius: 16px; padding: 16px; margin-bottom: 16px; box-shadow: 0 4px 12px rgba(0,0,0,0.06); }
</style>
""", unsafe_allow_html=True)

COLORS = ["#ff6b6b", "#f7b733", "#4ecdc4", "#556fb5", "#a66bff", "#ff8fab"]

MODEL_OPTIONS = {
    "Scratch CNN-LSTM (fast)": {
        "model_path": "models/action_sense_model.keras",
        "class_names_path": "data/processed/class_names.npy",
        "frame_size": (64, 64),
        "preprocess": None
    },
    "Pretrained MobileNetV2-LSTM (accurate)": {
        "model_path": "models/action_sense_model_pretrained.keras",
        "class_names_path": "data/processed/class_names_pretrained.npy",
        "frame_size": (224, 224),
        "preprocess": "mobilenet_v2"
    }
}

@st.cache_resource
def get_model(model_path):
    return load_model(model_path)

with st.sidebar:
    st.markdown("## Action Sense")
    st.markdown(
        "<div class='sidebar-card'>A CNN-LSTM deep learning system that recognizes human actions in video, trained on the UCF101 dataset.</div>",
        unsafe_allow_html=True
    )

    st.markdown("### Model")
    selected_model_name = st.radio("Choose a model", list(MODEL_OPTIONS.keys()))
    model_config = MODEL_OPTIONS[selected_model_name]

    if os.path.exists(model_config["class_names_path"]):
        class_names_preview = np.load(model_config["class_names_path"])
        class_list_html = "".join(
            f"<li style='color:{COLORS[i % len(COLORS)]}; font-weight:600;'>{name}</li>"
            for i, name in enumerate(class_names_preview)
        )
        st.markdown(
            f"<div class='sidebar-card'><b>Recognized actions:</b><ul>{class_list_html}</ul></div>",
            unsafe_allow_html=True
        )
    else:
        st.warning("This model hasn't been trained yet.")

    st.markdown(
        "<div class='sidebar-card' style='font-size:12px; color:#888;'>Built with TensorFlow/Keras, OpenCV, and Streamlit.</div>",
        unsafe_allow_html=True
    )

st.markdown("<p class='title-text'>Action Sense</p>", unsafe_allow_html=True)
st.markdown(
    "<p class='subtitle-text'>Upload a short video and let the model guess the action.</p>",
    unsafe_allow_html=True
)
st.write("")

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### Upload")
    uploaded_file = st.file_uploader("Choose a video", type=["avi", "mp4"])
    if uploaded_file is not None:
        st.video(uploaded_file)

with col2:
    st.markdown("### Prediction")

    if uploaded_file is not None:
        if not os.path.exists(model_config["model_path"]):
            st.error(f"Model file not found: {model_config['model_path']}. Train it first.")
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".avi") as tmp_file:
                tmp_file.write(uploaded_file.read())
                temp_video_path = tmp_file.name

            with st.spinner(f"Analyzing video with {selected_model_name}..."):
                model = get_model(model_config["model_path"])
                class_names = np.load(model_config["class_names_path"])

                frames = extract_frames(temp_video_path, frame_size=model_config["frame_size"])

                if model_config["preprocess"] == "mobilenet_v2":
                    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
                    frames = preprocess_input(frames * 255.0)

                frames = np.expand_dims(frames, axis=0)
                probs = model.predict(frames)[0]
                predicted_idx = np.argmax(probs)
                predicted_class = class_names[predicted_idx]
                confidence = float(probs[predicted_idx])

            os.remove(temp_video_path)

            CONFIDENCE_THRESHOLD = 0.75

            if confidence < CONFIDENCE_THRESHOLD:
                st.markdown(f"""
                <div class="result-card">
                    <div class="prediction-label">Uncertain</div>
                    <div class="confidence-text">
                        Best guess: {predicted_class} ({confidence:.1%}) | Model: {selected_model_name}<br>
                        This is below the {CONFIDENCE_THRESHOLD:.0%} confidence threshold. The video may show
                        an action outside this model's {len(class_names)} trained classes.
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card">
                    <div class="prediction-label">{predicted_class}</div>
                    <div class="confidence-text">Confidence: {confidence:.1%} | Model: {selected_model_name}</div>
                """, unsafe_allow_html=True)

            sorted_probs = sorted(zip(class_names, probs), key=lambda x: -x[1])
            for i, (name, p) in enumerate(sorted_probs):
                color = COLORS[i % len(COLORS)]
                st.markdown(f"""
                <div style="font-size:13px; margin-bottom:2px;">{name}</div>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width:{p*100:.1f}%; background:{color};">
                        {p:.1%}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Upload a video on the left to see a prediction here.")