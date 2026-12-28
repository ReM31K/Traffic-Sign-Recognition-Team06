# Traffic Sign Recognition — Milestone 3 (Team 06)

A simple web UI that runs our CNN trained on the German Traffic Sign Recognition Benchmark (GTSRB).
You upload a traffic sign image (JPG or PNG). The app shows the predicted sign, its confidence and the top-3 candidates.
The whole application is packaged in a Docker container, so it runs the same way on any computer.

## 1. Repository contents

| Path | Description |
|---|---|
| `app.py` | Streamlit user interface: upload, validation, result display |
| `predict.py` | Loads the CNN, preprocesses the image (32 × 32 RGB) and returns the top-3 predictions |
| `test_prediction.py` | Command-line test: predicts the class of one image |
| `models/gtsrb_cnn.h5` | Trained CNN model (Milestone 1 settings: batch size 64, learning rate 0.001; 92.35% accuracy on the official test set) |
| `class_labels.json` | Names of the 43 GTSRB classes |
| `test_images/` | 8 sample images for the demo |
| `training/` | Training scripts (`train_cnn.py`, `train_doe.py`) |
| `requirements.txt` | Python dependencies (TensorFlow, Streamlit, Pillow) |
| `Dockerfile` | Instructions to build the Docker image |
| `.dockerignore` | Files that are not copied into the image |
| `docs/` | UI screenshots, Docker architecture diagram, test results |

## 2. Run with Docker (recommended)

**Requirement:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running (Windows, macOS or Linux).
The image works on Intel/AMD and on Apple Silicon (ARM) computers.

```bash
# 1. Unzip the project (or clone the repository) and open a terminal in this folder
cd milestone3_app

# 2. Build the image (first time: a few minutes, it downloads TensorFlow)
docker build -t traffic-sign-app .

# 3. Start the container
docker run -d --name traffic-sign -p 8501:8501 traffic-sign-app
```

Then open **http://localhost:8501** in a browser.

After the first run (for example after restarting the laptop), open Docker Desktop and press **Start** on the `traffic-sign` container, or use:

```bash
docker start traffic-sign   # start again
docker stop traffic-sign    # stop
```

Internet is only needed to build the image. After that, the app works offline.

If port 8501 is already used, choose another one, for example `-p 8502:8501`, and open http://localhost:8502.

### Quick check without the browser

```bash
docker run --rm traffic-sign-app python test_prediction.py test_images/00224.png
```

Expected result: `Stop` (class 14).

## 3. Run without Docker (optional)

Python 3.12:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 4. How the Docker image is built

1. Start from the official `python:3.12-slim` image (small Linux + Python).
2. Copy `requirements.txt` and install the dependencies. This step is cached, so later builds are fast.
3. Copy the code, the trained model and the class labels.
4. Run as a non-root user and expose port 8501.
5. Start Streamlit. A health check calls `/_stcore/health` to confirm the app is running.

The model is **not retrained** in the container: it is loaded from `models/gtsrb_cnn.h5`.

## 5. Tested on

| Computer | OS / CPU | Result |
|---|---|---|
| Jeffrey | macOS, Apple Silicon (arm64), Docker 29.9 | OK — 8/8 test images correct (PNG and JPG), works offline and after a Docker restart |
| Ostap | | to be filled |
| Stephen | | to be filled |
| Assigned group — laptop 1 | | to be filled |
| Assigned group — laptop 2 | | to be filled |
| Assigned group — laptop 3 | | to be filled |

## 6. Limitations

- Educational prototype, not for safety-critical driving use.
- The model expects one cropped traffic sign per image.
- The GTSRB training dataset is not included in the repository because of its size. Download it from the official GTSRB website to retrain.


## 7. Additional project materials

| Path | Contents |
|---|---|
| `evaluate_full_test.py` | Full GTSRB test-set evaluation script |
| `evaluation_results/` | Saved metrics, confusion matrix, per-class results and individual predictions |
| `docs/docker/` | English and Chinese Docker guides |
| `docs/presentation/` | Final slides, speaker script and study notes |
| `docs/screenshots/ostap/` | Windows demonstration screenshots |
| `docs/UI_MOCKUP.md`, `docs/UI_NOTES.md` | Stephen's original UI design and integration notes |
| `docs/demo_images/` | Additional unlabelled demonstration images, separate from the 8 packaged GTSRB examples |
| `docs/reproducibility/requirements-python38-evaluation.txt` | Original pinned Python 3.8 evaluation environment; historical reference only |

For the Docker application, use the root `requirements.txt` (Python 3.12 / TensorFlow 2.22). The earlier UI-only and Python 3.8 dependency lists are not required for Docker. Original UI notes are retained as design/test evidence; follow this README for current build and run instructions.

### Optional: reproduce the full-test evaluation

The saved model and eight sample images are sufficient for normal inference. The full evaluation separately requires the GTSRB test dataset in the layout expected by the script (`Test.csv` with `Path` and `ClassId` columns, plus its referenced images). The dataset is not included in this archive. On the host, use an environment with the evaluation dependencies (see the original pinned environment in `docs/reproducibility/`), then run from the project directory:

```bash
python evaluate_full_test.py --dataset-dir "/path/to/dataset" --out evaluation_results --batch-size 64
```

The existing `evaluation_results/` were obtained on the previous Python 3.8 evaluation environment. No new evaluation or cross-laptop test is claimed by this reorganization.
