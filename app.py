"""Streamlit app for Typhoon TrOCR license-plate reading."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Tuple

import streamlit as st
import torch
from PIL import Image, ImageEnhance
from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    VisionEncoderDecoderModel,
)

MODEL_ID = "typhoon-ocr/trocr-base-thai"
DEFAULT_MAX_LENGTH = 32
DEFAULT_NUM_BEAMS = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class InferenceArtifacts:
    model: VisionEncoderDecoderModel
    processor: AutoImageProcessor
    tokenizer: AutoTokenizer


@st.cache_resource(show_spinner=False)
def load_inference_artifacts() -> InferenceArtifacts:
    """Lazy-load model and processing utilities, cached across Streamlit reruns."""
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
    model.to(device)
    model.eval()
    return InferenceArtifacts(model=model, processor=processor, tokenizer=tokenizer)


def _prepare_image(image: Image.Image) -> Image.Image:
    """Ensure RGB format and apply gentle enhancements for legibility."""
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Lightweight enhancements can help TrOCR with low-contrast plates.
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(1.25)
    enhancer = ImageEnhance.Sharpness(image)
    image = enhancer.enhance(1.1)
    return image


@torch.inference_mode()
def read_plate(
    image: Image.Image,
    max_length: int = DEFAULT_MAX_LENGTH,
    num_beams: int = DEFAULT_NUM_BEAMS,
) -> str:
    """Run TrOCR on the provided image and return the decoded string."""
    artifacts = load_inference_artifacts()
    prepared = _prepare_image(image)
    pixel_values = artifacts.processor(images=prepared, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)

    generated_ids = artifacts.model.generate(
        pixel_values,
        max_length=max_length,
        num_beams=num_beams,
        early_stopping=True,
    )
    prediction = artifacts.tokenizer.batch_decode(
        generated_ids, skip_special_tokens=True
    )[0]
    return prediction.strip()


def _image_from_upload(upload) -> Image.Image:
    """Read PIL image from Streamlit upload widget."""
    image_bytes = upload.read()
    buffer = io.BytesIO(image_bytes)
    image = Image.open(buffer)
    return image


def main() -> None:
    st.set_page_config(
        page_title="Typhoon TrOCR Plate Reader",
        page_icon="🚗",
        layout="wide",
    )

    st.title("Typhoon TrOCR License-Plate Reader")
    st.caption(
        "Upload a car or plate image to recognize Thai license plates using the Typhoon TrOCR model."
    )

    with st.sidebar:
        st.subheader("Inference options")
        num_beams = st.slider("Beam search width", min_value=1, max_value=10, value=DEFAULT_NUM_BEAMS)
        max_length = st.slider(
            "Maximum output length",
            min_value=8,
            max_value=64,
            value=DEFAULT_MAX_LENGTH,
            step=2,
        )
        st.markdown(
            "Tip: Crop the image to focus on the plate for the most accurate results."
        )

    upload = st.file_uploader(
        "Upload a photo (*.jpg, *.png, *.jpeg)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
    )

    if upload is None:
        st.info("👆 Select a car or plate image to start.")
        return

    image = _image_from_upload(upload)

    col_preview, col_result = st.columns([2, 1])

    with col_preview:
        st.subheader("Preview")
        st.image(image, caption="Uploaded image", use_column_width=True)

    with col_result:
        st.subheader("Prediction")
        with st.spinner("Reading plate with Typhoon TrOCR..."):
            prediction = read_plate(image, max_length=max_length, num_beams=num_beams)
        if prediction:
            st.success(f"**Detected plate:** {prediction}")
        else:
            st.warning("No text detected. Try cropping closer to the plate or adjusting lighting.")

        st.caption(
            "Model: [`typhoon-ocr/trocr-base-thai`](https://huggingface.co/typhoon-ocr/trocr-base-thai)"
        )


if __name__ == "__main__":
    main()
