FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENABLE_YOLO_DETECTION=false \
    ENABLE_OPENCV_DETECTION=true \
    YELLOW_SHEET_PREPROCESSING=true \
    OPENCV_CROP_CLASSIFIER=auto

WORKDIR /app

# Minimal runtime shared libraries needed by opencv-python-headless and onnxruntime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY . ./

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
