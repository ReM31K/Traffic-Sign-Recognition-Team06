import io
import time

import streamlit as st
from PIL import Image, UnidentifiedImageError

from predict import load_model, predict_image

ALLOWED_TYPES = ["jpg", "jpeg", "png"]
ALLOWED_FORMATS = {"JPEG", "PNG", "MPO"}
MAX_FILE_MB = 10

st.set_page_config(
    page_title="Traffic Sign Recognizer",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


def open_image(raw_bytes):
    if not raw_bytes:
        raise ValueError("The uploaded file is empty.")
    try:
        image = Image.open(io.BytesIO(raw_bytes))
        image.load()
    except UnidentifiedImageError:
        raise ValueError(
            "This file is not a readable image. Please upload a JPG or PNG file."
        )
    except OSError:
        raise ValueError("The image could not be decoded. The file may be corrupted.")

    if image.format not in ALLOWED_FORMATS:
        raise ValueError(
            f"Unsupported image format: {image.format}. Please upload a JPG or PNG file."
        )
    if image.mode == "P":
        image = image.convert("RGB")
    return image


st.title("Traffic Sign Recognition")
st.caption(
    "Upload a photo of a road sign. The CNN, trained on the German Traffic Sign "
    "Recognition Benchmark, returns the predicted sign, its confidence, and the top-3 candidates."
)

with st.sidebar:
    st.header("Model")
    st.write("**Architecture:** CNN (2 conv + 2 dense layers)")
    st.write("**Input:** 32 x 32 RGB")
    st.write("**Classes:** 43 (GTSRB)")
    st.write("**Dataset:** German Traffic Sign Recognition Benchmark")

try:
    get_model()
except Exception as exc:
    st.error(f"The CNN model could not be loaded: {exc}")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a traffic sign image",
    type=ALLOWED_TYPES,
    help=f"JPG or PNG, up to {MAX_FILE_MB} MB.",
)

if uploaded_file is None:
    st.info("Choose a JPG or PNG image to start the classification.")
    st.stop()

if uploaded_file.size > MAX_FILE_MB * 1024 * 1024:
    size_mb = uploaded_file.size / 1024 / 1024
    st.error(f"The file is too large ({size_mb:.1f} MB). The limit is {MAX_FILE_MB} MB.")
    st.stop()

try:
    image = open_image(uploaded_file.getvalue())
    start = time.perf_counter()
    result = predict_image(image)
    elapsed_ms = (time.perf_counter() - start) * 1000
except ValueError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:
    st.error(f"Prediction failed: {exc}")
    st.stop()

image_col, result_col = st.columns([1, 1.2], gap="large")

with image_col:
    st.subheader("Uploaded image")
    st.image(image, caption=uploaded_file.name)

with result_col:
    st.subheader("Prediction")
    with st.container(border=True):
        st.metric("Predicted sign", result["class_name"])
        st.metric("Confidence", f"{result['confidence']:.2%}")
        st.progress(min(max(result["confidence"], 0.0), 1.0))
        st.caption(
            f"Class ID {result['class_id']} - inference time {elapsed_ms:.0f} ms"
        )

    st.subheader("Top-3 predictions")
    for rank, item in enumerate(result["top3"], start=1):
        st.markdown(
            f"**{rank}. {item['class_name']}** (class {item['class_id']}) - "
            f"{item['confidence']:.2%}"
        )
        st.progress(min(max(item["confidence"], 0.0), 1.0))
