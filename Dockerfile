# Traffic Sign Recognition - Streamlit UI + CNN (GTSRB, 43 classes)
# Works on Intel/AMD (amd64) and Apple Silicon / ARM (arm64) computers.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    CUDA_VISIBLE_DEVICES=-1

WORKDIR /app

# 1) Install dependencies first, so this layer is cached between builds
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2) Copy the application, the trained model and the class labels
COPY app.py predict.py test_prediction.py class_labels.json ./
COPY models/ ./models/
COPY test_images/ ./test_images/

# 3) Run as a non-root user
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
