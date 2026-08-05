from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import shutil
import uuid
import os
import time

app = FastAPI(title="Smart Aphid Monitoring API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
RESULT_DIR = "results"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

model = YOLO("best.pt")

app.mount("/results", StaticFiles(directory="results"), name="results")


@app.get("/")
def home():
    return {
        "status": "API Running"
    }


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    print("========== DETECT REQUEST RECEIVED ==========")

    uid = str(uuid.uuid4())

    input_path = os.path.join(
        UPLOAD_DIR,
        uid + ".jpg"
    )

    print("Saving uploaded image...")

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    print("Image saved successfully.")

    start = time.time()

    print("Running YOLO model...")

    results = model.predict(
        source=input_path,
        conf=0.35,
        save=False
    )

    print("YOLO prediction finished.")

    result = results[0]

    count = len(result.boxes)

    print("Boxes detected:", count)

    annotated = result.plot()

    output_path = os.path.join(
        RESULT_DIR,
        uid + ".jpg"
    )

    import cv2

    print("Saving annotated image...")

    cv2.imwrite(output_path, annotated)

    print("Annotated image saved.")

    elapsed = (time.time() - start) * 1000

    confidences = []

    for b in result.boxes:
        confidences.append(float(b.conf))

    avg_conf = 0

    if len(confidences):
        avg_conf = sum(confidences) / len(confidences)

    print("Returning response.")

    return {
        "count": count,
        "confidence": round(avg_conf, 3),
        "processing_time_ms": round(elapsed, 2),
        "image": f"/results/{uid}.jpg"
    }