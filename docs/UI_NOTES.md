# Milestone 3 - User Interface (Stephen)

## Files

- `app.py` - Streamlit interface (the whole UI)
- `requirements-ui.txt` - extra packages the UI needs on top of `requirements.txt` (`streamlit`, `pillow`)
- `screenshots/` - images for the presentation

## Run locally

```bash
streamlit run app.py
```

Tested with Python 3.12, `streamlit==1.68.0`, `tensorflow==2.22.0`, Pillow 12.x on macOS arm64.
The 1.7 MB `models/gtsrb_cnn.h5` (saved with the older TF 2.9 stack) loads and predicts correctly under TF 2.22 without retraining.

## How it works

1. `st.file_uploader` accepts `jpg`, `jpeg`, `png` (max 10 MB enforced in `open_image` / size check).
2. `open_image()` opens the bytes with Pillow, fully decodes the image, checks the real format is JPEG/PNG, converts palette images to RGB.
3. `predict.predict_image()` (Ostap) does the model-consistent preprocessing (EXIF rotate, grayscale/RGBA handling, 32x32 resize) and returns:
   `{class_id, class_name, confidence, top3: [{class_id, class_name, confidence} x3]}`.
4. UI shows the uploaded image, predicted class name, confidence as `%` + progress bar, class ID, inference time, and the Top-3 list with bars.
5. Errors (empty file, non-image, corrupted image, unsupported format, model load failure, prediction failure) are caught and shown with `st.error`.

## Verified results (8 packaged test images)

| Image | Predicted class | ID | Confidence |
|---|---|---|---|
| 00224.png | Stop | 14 | 100.00% |
| 00230.png | Road work | 25 | 100.00% |
| 00234.png | Turn right ahead | 33 | 100.00% |
| 00366.png | Speed limit (100 km/h) | 7 | 100.00% |
| 00385.png | Road work | 25 | 100.00% |
| 00533.png | Speed limit (30 km/h) | 1 | 100.00% |
| 00593.png | No entry | 17 | 100.00% |
| 00818.png | Speed limit (30 km/h) | 1 | 100.00% |

JPG (re-encoded `00366.jpg`) also works: Speed limit (100 km/h), 100.00%.
A text file renamed to `.png` shows: "This file is not a readable image. Please upload a JPG or PNG file."

## Screenshots

- `screenshots/01_upload_page.png` - initial upload screen with sidebar model info
- `screenshots/02_prediction_result.png` - result page: image, predicted sign, confidence, Top-3
- `screenshots/03_error_state.png` - error state for an invalid file

## For Jeffrey (Docker)

- Install both: `pip install -r requirements.txt -r requirements-ui.txt`
- Expose port `8501`
- Start command: `streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --browser.gatherUsageStats false`
- Keep `app.py`, `predict.py`, `class_labels.json`, `models/gtsrb_cnn.h5` in the same directory layout.

## For Ostap (presentation / script)

- UI is a single-page Streamlit app: upload -> prediction card -> Top-3.
- Architecture of the UI layer: Browser -> Streamlit (app.py) -> open_image validation -> predict.predict_image() -> Cache'd Keras model (`models/gtsrb_cnn.h5`) + `class_labels.json`.
