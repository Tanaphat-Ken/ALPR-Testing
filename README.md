# Typhoon TrOCR License Plate Reader

This Streamlit app lets you upload a car or license plate photo and runs the
[`typhoon-ocr/trocr-base-thai`](https://huggingface.co/typhoon-ocr/trocr-base-thai)
model from Hugging Face to recognize Thai license plates.

## Prerequisites

- Python 3.9+
- GPU with CUDA is optional but strongly recommended for faster inference.

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the app

```bash
streamlit run app.py
```

Open the provided local URL in your browser, upload a JPG/PNG image of a car or
a cropped plate, and the app will display the decoded plate text.

## Tips

- Crop or upload images that keep the license plate as large as possible for best accuracy.
- Use the sidebar sliders to tweak beam search width and maximum output length if
  the plate contains more or fewer characters than usual.

## Data samples

Example images are available under `data/210-20250930T155802Z-1-001/210/...`.
The corresponding CSV `data/tb_match_data_20240705_10581-11080.csv` includes
metadata such as ground-truth plate values for experimentation.
