import os
import tempfile
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREFERRED_MODEL = "pneumonia_cnn_model.keras"

st.set_page_config(
    page_title="Chest X-Ray CNN Classifier",
    page_icon="🫁",
    layout="wide",
)


def detect_class_names(base_dir: str) -> list[str]:
    for folder in ("train", "test"):
        target = os.path.join(base_dir, folder)
        if os.path.isdir(target):
            subdirs = sorted(
                d
                for d in os.listdir(target)
                if os.path.isdir(os.path.join(target, d)) and not d.startswith(".")
            )
            if len(subdirs) >= 2:
                return [name.replace("_", " ").title() for name in subdirs]
    return ["Class 0 (Negative / COVID-19)", "Class 1 (Positive / Normal)"]


def find_model_file(root_dir: str) -> str | None:
    preferred_path = os.path.join(root_dir, PREFERRED_MODEL)
    if os.path.isfile(preferred_path) and os.path.getsize(preferred_path) > 1024:
        return preferred_path

    for current_root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d not in {"venv", ".git", "__pycache__"}]
        for filename in files:
            full_path = os.path.join(current_root, filename)
            if filename.endswith((".keras", ".h5")) and os.path.getsize(full_path) > 1024:
                return full_path
    return None


def get_sample_images(base_dir: str) -> dict[str, str]:
    samples: dict[str, str] = {}
    test_dir = os.path.join(base_dir, "test")
    if not os.path.isdir(test_dir):
        return samples

    for class_folder in sorted(os.listdir(test_dir)):
        folder_path = os.path.join(test_dir, class_folder)
        if not os.path.isdir(folder_path):
            continue
        for fname in sorted(os.listdir(folder_path)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                label = f"{class_folder} — {fname}"
                samples[label] = os.path.join(folder_path, fname)
                if len([k for k in samples if k.startswith(class_folder)]) >= 3:
                    break
    return samples


@st.cache_resource
def load_cnn_model(path: str):
    return tf.keras.models.load_model(path)


model_path = find_model_file(BASE_DIR)

if model_path is None:
    st.title("🫁 Chest X-Ray CNN Classifier")
    st.warning("No trained `.keras` or `.h5` model file found in the project directory.")
    uploaded_model = st.file_uploader(
        "Upload trained Keras model (.keras or .h5)", type=["keras", "h5"]
    )
    if uploaded_model is None:
        st.stop()
    suffix = os.path.splitext(uploaded_model.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_model.getvalue())
        model_path = tmp_file.name

model = load_cnn_model(model_path)

input_shape = model.input_shape
if isinstance(input_shape, list):
    input_shape = input_shape[0]
IMG_HEIGHT = input_shape[1] or 224
IMG_WIDTH = input_shape[2] or 224
IMG_CHANNELS = input_shape[3] or 3

detected_classes = detect_class_names(BASE_DIR)

with st.sidebar:
    st.header("⚙️ Model Configuration")
    st.caption(f"**Model:** `{os.path.basename(model_path)}`")
    st.caption(f"**Input Shape:** `{IMG_WIDTH} × {IMG_HEIGHT} × {IMG_CHANNELS}`")

    custom_labels_raw = st.text_input(
        "Class Labels (Index 0, Index 1, ...)",
        value=", ".join(detected_classes),
        help="Must match alphabetical folder order used during training.",
    )
    class_names = [c.strip() for c in custom_labels_raw.split(",") if c.strip()]

    st.divider()
    st.subheader("🧪 Quick Test Samples")
    sample_map = get_sample_images(BASE_DIR)
    selected_sample = st.selectbox(
        "Pick an image from test/ folder",
        options=["None (Use File Uploader)"] + list(sample_map.keys()),
    )


def preprocess_xray(file_bytes: bytes) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    np_arr = np.frombuffer(file_bytes, np.uint8)
    bgr_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if bgr_img is None:
        raise ValueError("Could not decode the uploaded image file.")

    orig_h, orig_w = bgr_img.shape[:2]
    display_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

    if IMG_CHANNELS == 1:
        processed = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        processed = cv2.resize(processed, (IMG_WIDTH, IMG_HEIGHT))
        processed = np.expand_dims(processed, axis=-1)
    else:
        processed = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        processed = cv2.resize(processed, (IMG_WIDTH, IMG_HEIGHT))

    batch_tensor = np.expand_dims(processed.astype("float32") / 255.0, axis=0)
    return display_rgb, batch_tensor, (orig_w, orig_h)


st.title("🫁 COVID-19 & Pneumonia Chest X-Ray Classifier")
st.write(
    "Upload a frontal chest radiograph or pick a sample from the sidebar to run Convolutional Neural Network inference."
)

uploaded_file = st.file_uploader(
    "Upload Chest X-Ray (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"]
)

image_bytes = None
image_source_name = ""

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    image_source_name = uploaded_file.name
elif selected_sample != "None (Use File Uploader)":
    sample_path = sample_map[selected_sample]
    with open(sample_path, "rb") as f:
        image_bytes = f.read()
    image_source_name = selected_sample

if image_bytes is not None:
    try:
        display_img, input_tensor, (orig_w, orig_h) = preprocess_xray(image_bytes)

        col1, col2 = st.columns([1.1, 1], gap="large")
        with col1:
            st.image(display_img, caption=image_source_name, use_container_width=True)
            st.caption(
                f"Original Resolution: {orig_w}×{orig_h} px → Resized to {IMG_WIDTH}×{IMG_HEIGHT} px"
            )

        with col2:
            with st.spinner("Running CNN inference..."):
                preds = model.predict(input_tensor, verbose=0)[0]

            if len(preds) == 1:
                prob_class_1 = float(preds[0])
                probabilities = [1.0 - prob_class_1, prob_class_1]
            else:
                probabilities = [float(p) for p in preds]

            if len(probabilities) != len(class_names):
                labels = [f"Class {i}" for i in range(len(probabilities))]
                st.warning(
                    f"Model outputs {len(probabilities)} classes, but {len(class_names)} labels are configured in the sidebar."
                )
            else:
                labels = class_names

            top_idx = int(np.argmax(probabilities))
            predicted_label = labels[top_idx]
            confidence = probabilities[top_idx] * 100

            st.subheader("Diagnostic Inference")
            if "normal" in predicted_label.lower():
                st.success(f"**Prediction:** {predicted_label} ({confidence:.2f}% confidence)")
            else:
                st.error(f"**Prediction:** {predicted_label} ({confidence:.2f}% confidence)")

            st.markdown("#### Class Probability Breakdown")
            for idx, (label, prob) in enumerate(zip(labels, probabilities)):
                st.progress(
                    min(max(prob, 0.0), 1.0),
                    text=f"Index {idx} — {label}: {prob * 100:.2f}%",
                )

    except Exception as e:
        st.error(f"Error processing image: {e}")

st.divider()
st.caption("Disclaimer: Educational and research demonstration only; not intended for clinical diagnosis.")