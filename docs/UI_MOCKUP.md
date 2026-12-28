# UI Mockup — Traffic Sign Recognition

**For:** Ostap (slide content + presentation script)
**By:** Stephen (UI)
**Assets in `screenshots/`:**

| File | Use for |
|---|---|
| `ui_mockup.png` / `ui_mockup.svg` | Annotated wireframe (both states + callouts) — UI overview slide |
| `01_upload_page.png` | Real app screenshot, before upload — "image upload interface" slide |
| `02_prediction_result.png` | Real app screenshot, result after upload — "classification results" slide |
| `03_error_state.png` | Real app screenshot, invalid file — optional error-handling slide |

---

## 1. One-line summary

A single-page web application built with **Streamlit** (`app.py`): the user uploads a JPG or PNG photo of a traffic sign, and the page displays the uploaded image, the CNN's predicted sign class, the confidence score, and the Top-3 alternative predictions.

---

## 2. Mockup layout — what is on the screen

The mockup shows two states of the same page side by side: **State A (before upload)** on the left and **State B (after upload)** on the right.

| # | Element | Description |
|---|---|---|
| 1 | **File uploader** | Drag-and-drop area with an *Upload* button. Accepts JPG / JPEG / PNG only. |
| 2 | **Hint banner** | Blue info message ("Choose a JPG or PNG image to start the classification") shown while no file is selected. |
| 3 | **Model info sidebar** | Short model summary for context: architecture (CNN, 2 conv + 2 dense layers), input 32×32 RGB, 43 GTSRB classes, dataset name. |
| 4 | **Uploaded image preview** | Left column after upload: the exact image that was submitted, with the file name underneath. |
| 5 | **Predicted sign** | Right column, prediction card: the Top-1 class name in the largest text (e.g. *Stop*). |
| 6 | **Confidence score** | Probability of the Top-1 class shown as a percentage with two decimals (e.g. *100.00%*). |
| 7 | **Confidence bar** | Horizontal progress bar filled in proportion to the confidence (0–100%). |
| 8 | **Detail caption** | Small line under the bar: class ID (0–42) and inference time in milliseconds. |
| 9 | **Top-3 predictions** | Ranked list of the three most probable classes, each with its probability and a bar. |
| 10 | **File chip** | The uploaded file's name and size inside the uploader; uploading another file replaces it. |

**Layout structure (top to bottom):**

```
+--------------------------------------------------------------+
|  sidebar (Model info)  |  Title: Traffic Sign Recognition    |
|   - Architecture       |  Subtitle (one sentence)            |
|   - Input size         |  [ Upload area  (#1) ]              |
|   - Classes            |  [ Hint banner  (#2) ]  (State A)   |
|   - Dataset            |                                     |
|                        |  Uploaded image (#4) | Prediction   |
|                        |  [ image preview ]   | (#5)(6)(7)(8)|
|                        |                      | Top-3 (#9)   |
+--------------------------------------------------------------+
```

---

## 3. Screen states

| State | When it appears | What the user sees |
|---|---|---|
| **A — Initial** | Page opened, no file chosen yet | Uploader + blue hint banner; sidebar with model info |
| **B — Result** | A valid JPG/PNG has been uploaded and classified | File chip, image preview, prediction card, Top-3 list |
| **C — Error** | Invalid upload (see §5) | Red banner with a friendly message; no prediction shown |

Only one page; the state changes in place — there is no page reload or navigation. That keeps the live demo simple: upload, result appears in about a second, upload the next image.

---

## 4. User flow

```
User opens http://localhost:8501
        |
        v
[State A] Uploader + hint banner
        |
        |  user selects / drops a JPG or PNG
        v
open_image()  -- validates: not empty, real format is JPEG/PNG, decodes, <= 10 MB
        |                                   |
        | ok                                | invalid
        v                                   v
predict_image()  (Ostap's predict.py)   [State C] red error banner, stop
   - EXIF rotate, grayscale/RGBA -> RGB
   - resize to 32x32
   - cached CNN model -> 43 softmax scores
   - pick Top-3
        |
        v
[State B] Image preview + Prediction card + Top-3
```

The model is loaded once and cached (`@st.cache_resource` / `lru_cache`), so every following upload only runs the forward pass (roughly 20–35 ms on a laptop CPU).

---

## 5. Error handling

| Situation | Message shown to the user |
|---|---|
| Empty file | "The uploaded file is empty." |
| Not an image (e.g. a text file renamed `.png`) | "This file is not a readable image. Please upload a JPG or PNG file." |
| Corrupted / truncated image | "The image could not be decoded. The file may be corrupted." |
| Real format is not JPEG/PNG | "Unsupported image format: \<format\>. Please upload a JPG or PNG file." |
| File larger than 10 MB | "The file is too large (\<size\> MB). The limit is 10 MB." |
| Model fails to load | "The CNN model could not be loaded: \<reason\>" |
| Any other prediction error | "Prediction failed: \<reason\>" |

Files with other extensions (e.g. `.gif`, `.txt`, `.pdf`) are rejected by the uploader itself and cannot be selected.

---

## 6. Design decisions (why it looks and works this way)

1. **Streamlit, single file.** One Python file (`app.py`), no HTML/JS/CSS to maintain. It runs in any browser, and Jeffrey's Docker image only needs to expose port 8501.
2. **Upload and result on the same page.** The audience sees the input image and the output side by side during the demo — no scrolling, no extra clicks.
3. **Image preprocessing stays in `predict.py`.** The UI does not resize or normalise the image itself; it passes the PIL image to `predict_image()`. That guarantees the UI uses the exact preprocessing the model was trained on and matches the command-line test script.
4. **Two-step result hierarchy.** The Top-1 class and confidence are large and immediately readable from the back of the room; class ID, inference time and Top-3 are smaller supporting detail.
5. **Friendly errors instead of tracebacks.** Non-technical users get one clear sentence, and the app stays alive for the next upload.
6. **Model info in the sidebar.** Gives the audience context (dataset, input size, number of classes) without adding clutter to the main area.

---

## 7. Mapping to Stephen's task list

| Task | Where / how |
|---|---|
| 1. UI mockup | `screenshots/ui_mockup.png` (this document) |
| 2. Show the image upload interface | `screenshots/01_upload_page.png`, callout #1 |
| 3. Show how results are displayed | `screenshots/02_prediction_result.png`, callouts #4–#9 |
| 4. Provide screenshots | `screenshots/01`–`03` |
| 5. UI with Flask or Streamlit | Streamlit, `app.py` |
| 6. JPG/PNG upload | `st.file_uploader(type=["jpg","jpeg","png"])` + format check in `open_image()` |
| 7. Display the uploaded image | Left column, `st.image()` |
| 8. Connect to Ostap's prediction | `from predict import load_model, predict_image` |
| 9. Display predicted class | Prediction card, `result["class_name"]` |
| 10. Display confidence | `result["confidence"]` as `%` + progress bar |
| 11. Top-3 predictions | `result["top3"]` loop with probability bars |
| 12. Basic error handling | §5 above, `try/except` + `st.error()` |
| 13. Test with CNN prediction | Tested on 8 packaged images + a JPG + invalid files (see `UI_NOTES.md`) |

---

## 8. Suggested slide bullets (for the UI slide)

**Title:** User Interface — Streamlit Web App

- Single-page Python web app (`app.py`, Streamlit) — opens in any browser at `localhost:8501`
- **Upload:** JPG / PNG only, drag-and-drop or file picker, file name and size shown
- **Result card:** predicted traffic sign, confidence score (%) with a visual bar, class ID and inference time
- **Top-3 predictions** with probabilities for transparency
- **Validation & error handling:** unreadable, corrupted, wrong-format or oversized files get a clear message
- UI calls the same `predict_image()` pipeline as the CLI — identical preprocessing, no duplicated logic

**Visuals to place on the slide:** `ui_mockup.png` (overview) or `02_prediction_result.png` (real result) next to the bullets; `01_upload_page.png` if the slide is about the upload step.

---

## 9. Speaking notes for Stephen (about 60–75 seconds)

> "Our user interface is a single-page web application built with Streamlit. The user opens it in any browser and uploads a photo of a traffic sign — only JPG and PNG files are accepted, up to ten megabytes.
>
> Once the image is uploaded, the page shows three things: the image itself, so we can see what was submitted, the predicted sign class in large text, and the confidence score as a percentage with a visual bar. Below that we also show the Top-3 predictions, so the user can see how certain the model is and what the runner-up classes were.
>
> The interface does not do any preprocessing itself. It sends the image to Ostap's `predict_image()` function, which applies exactly the same 32-by-32 preprocessing used in training and runs the saved CNN model — so the web app and the command-line test produce identical results. If the file is corrupted, not a real image, or too large, the app catches the problem and shows a clear error message instead of crashing. The whole interface is one Python file, `app.py`, which Jeffrey packages into the Docker image."
