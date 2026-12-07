from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from supabase import create_client, Client
from dotenv import load_dotenv

import os
import time
import json
import base64
import shlex
import threading
import shutil
import tempfile
from urllib.parse import urlsplit, unquote
import cv2
from image_preprocessing import prepare_inference_image
from opencv_candidate_detection import run_classical_opencv_detection
from detection_mode import load_detection_flags
from image_thumbnails import ThumbnailUploader
from image_processing_jobs import ProcessingJobs
from developer_mode_store import DeveloperModeStore
import subprocess
import signal

from pathlib import Path
from system_log_sync import (start_log_sync, stop_log_sync,
                             serialized_log_writer, database_managed, LogStorageResponses, quota_restricted)
from datetime import datetime, timezone, timedelta


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

ENV_FILE = BASE_DIR / ".env"
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

INDIA_TZ = timezone(timedelta(hours=5, minutes=30))

BUCKET = os.getenv(
    "SUPABASE_BUCKET",
    "monitoring-images"
)

SUPABASE_PREFIX = "aphid_monitoring"
POLL_SECONDS = int(
    os.getenv("PROCESS_POLL_SECONDS", "30")
)
YOLO_CONF = float(
    os.getenv("YOLO_CONF", "0.17")
)

STATE_FILE = BASE_DIR / "processed_supabase.json"
LOG_SYNC_STATE_FILE = BASE_DIR / "synced_logs.json"


# ============================================================
# ENVIRONMENT
# ============================================================

print("=" * 60)
print("Loading environment")
print("=" * 60)
print("ENV FILE:", ENV_FILE)
print("ENV EXISTS:", ENV_FILE.exists())

if ENV_FILE.exists():
    load_dotenv(ENV_FILE, override=True)
ENABLE_YOLO_DETECTION, ENABLE_OPENCV_DETECTION = load_detection_flags()
DETECTION_MODE = "yolo" if ENABLE_YOLO_DETECTION else "opencv"
if os.getenv("OPENCV_CANDIDATE_DETECTION", "false").strip().lower() == "true":
    print(
        "Ignoring legacy OPENCV_CANDIDATE_DETECTION; the selected "
        f"exclusive detection mode is {DETECTION_MODE}."
    )

# Poll only pending database metadata, never Storage inventories.
IMAGE_WORKER_POLL_INTERVAL = 1800
IMAGE_PENDING_BATCH_SIZE = 100
IMAGE_STORAGE_RECOVERY_MAX_REQUESTS = 20
IMAGE_QUOTA_RETRY_SECONDS = 6 * 60 * 60
DEVICE_ID = os.getenv("DEVICE_ID")
DEVICE_OFFLINE_MINUTES = float(os.getenv("DEVICE_OFFLINE_MINUTES", "15"))

# Per-device Raspberry Pi SSH configuration. Each device can have a LAN
# address and a stable Tailscale/MagicDNS address; the backend tries
# Tailscale first and keeps LAN as a fallback for local recovery.
try:
    DEVELOPER_PI_CONFIG = json.loads(os.getenv("DEVELOPER_PI_CONFIG", "{}"))
except json.JSONDecodeError as exc:
    raise RuntimeError(f"Invalid DEVELOPER_PI_CONFIG JSON: {exc}") from exc

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = (
    os.getenv("SUPABASE_KEY")
    or os.getenv("SUPABASE_SECRET_KEY")
)

if not SUPABASE_URL:
    raise RuntimeError("SUPABASE_URL missing from .env")

if not SUPABASE_KEY:
    raise RuntimeError("SUPABASE_KEY or SUPABASE_SECRET_KEY missing from .env")

print("Supabase URL:", SUPABASE_URL)
print("Supabase bucket:", BUCKET)
print("Device monitoring: automatic")


# ============================================================
# SUPABASE
# ============================================================

supabase: Client = create_client(
    SUPABASE_URL,
    SUPABASE_KEY
)

# Images/detections use their own connection; device management stays on supabase.
IMAGE_SUPABASE_URL = os.getenv("IMAGE_SUPABASE_URL", "").strip()
IMAGE_SUPABASE_KEY = os.getenv("IMAGE_SUPABASE_SECRET_KEY", "").strip()
if not IMAGE_SUPABASE_URL and not IMAGE_SUPABASE_KEY:
    IMAGE_SUPABASE_URL, IMAGE_SUPABASE_KEY = SUPABASE_URL, SUPABASE_KEY
elif not IMAGE_SUPABASE_URL or not IMAGE_SUPABASE_KEY:
    raise RuntimeError("Both IMAGE_SUPABASE_URL and IMAGE_SUPABASE_SECRET_KEY are required")
image_supabase: Client = create_client(IMAGE_SUPABASE_URL, IMAGE_SUPABASE_KEY)

# Developer Mode is isolated from registry/manual queue database dependencies.
developer_mode_store = DeveloperModeStore()

# Independent derivative queue: never changes original uploads or detections.
thumbnail_uploader = ThumbnailUploader(image_supabase, BUCKET, BASE_DIR / "thumbnail_jobs")

print("Supabase client created.")


# ============================================================
# YOLO
# ============================================================

MODEL_PATH = BASE_DIR / "best.pt"

model = None
if ENABLE_YOLO_DETECTION:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"YOLO model not found: {MODEL_PATH}")

    from ultralytics import YOLO

    print()
    print("Loading YOLO model...")
    model = YOLO(str(MODEL_PATH))
    print("YOLO model loaded successfully.")
else:
    print("YOLO model loading skipped: OpenCV detection mode is enabled.")


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Smart Insect Detector API",
    version="2.0"
)

# Keep browser access limited to explicitly configured origins plus
# private local-network origins used by this Windows-hosted deployment.
# This covers localhost, LAN addresses, and Tailscale CGNAT addresses
# without using allow_origins=["*"] while credentials are enabled.
CORS_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip() and origin.strip() != "*"
]

CORS_ALLOWED_ORIGIN_REGEX = os.getenv(
    "CORS_ALLOWED_ORIGIN_REGEX",
    r"^https?://(?:(?:localhost|127\.0\.0\.1)(?::\d+)?|10(?:\.\d{1,3}){3}(?::\d+)?|172\.(?:1[6-9]|2\d|3[0-1])(?:\.\d{1,3}){2}(?::\d+)?|192\.168(?:\.\d{1,3}){2}(?::\d+)?|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])(?:\.\d{1,3}){2}(?::\d+)?)$"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_origin_regex=CORS_ALLOWED_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Developer-Mode-Source"],
)


# This response contract distinguishes the isolated state API from a still-
# running legacy backend. It applies to errors as well as successful responses.
@app.middleware("http")
async def developer_mode_source_header(request, call_next):
    response = await call_next(request)
    parts = request.url.path.strip("/").split("/")
    is_mode_route = (len(parts) >= 3 and parts[0] in ("device", "devices")
                     and parts[2] == "developer-mode")
    is_status_route = (len(parts) == 3 and parts[0] == "devices"
                       and parts[2] == "status")
    if is_mode_route or is_status_route:
        response.headers["X-Developer-Mode-Source"] = "ywiaolpirxpsjvilffqv/device_developer_mode/v1"
        response.headers["Cache-Control"] = "no-store"
    return response


# ============================================================
# STATE
# ============================================================

def load_processed():
    if not STATE_FILE.exists():
        return set()

    try:
        data = json.loads(
            STATE_FILE.read_text(encoding="utf-8")
        )
        return set(data)
    except Exception:
        return set()


def save_processed(processed):
    temporary = STATE_FILE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(sorted(processed), indent=2), encoding="utf-8")
    os.replace(temporary, STATE_FILE)


def load_log_sync_state():
    if not LOG_SYNC_STATE_FILE.exists():
        return {}

    try:
        data = json.loads(
            LOG_SYNC_STATE_FILE.read_text(encoding="utf-8")
        )
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_log_sync_state(state):
    LOG_SYNC_STATE_FILE.write_text(
        json.dumps(state, indent=2, sort_keys=True),
        encoding="utf-8"
    )


processed_supabase = load_processed()
log_sync_state = load_log_sync_state()

# The worker and FastAPI endpoint run in the same process. Keep a small
# in-process claim set so they cannot process the same Storage path at once.
processing_lock = threading.Lock()
processing_sources = set()
image_worker_stop = threading.Event()
image_worker_thread = None
image_quota_retry_at = 0.0
image_recovery_cursor = 0
image_recovery_offsets = {}
processing_jobs = ProcessingJobs(UPLOAD_DIR / ".processing_jobs")
worker_retry_state = {
    job["source_path"]: job["retry"]
    for job in processing_jobs.pending() if job.get("retry")
}
WORKER_RETRY_LIMIT = 3
WORKER_RETRY_COOLDOWN_SECONDS = 6 * 60 * 60


def claim_processing_source(source_path):
    with processing_lock:
        if (
            source_path in processed_supabase
            or source_path in processing_sources
        ):
            return False

        processing_sources.add(source_path)
        return True


def release_processing_source(source_path):
    with processing_lock:
        processing_sources.discard(source_path)


def mark_source_processed(source_path):
    with processing_lock:
        processed_supabase.add(source_path)
        save_processed(processed_supabase)
        processing_jobs.complete(source_path)


def enqueue_processing_source(source_path):
    with processing_lock:
        if source_path not in processed_supabase:
            processing_jobs.enqueue(source_path)


def retry_allowed(source_path):
    now = time.time()
    with processing_lock:
        state = worker_retry_state.get(source_path)
        if not state:
            return True

        if now < state["next_retry_at"]:
            return False

        if state["attempts"] >= WORKER_RETRY_LIMIT:
            worker_retry_state.pop(source_path, None)

        return True


def record_worker_failure(source_path):
    now = time.time()
    with processing_lock:
        previous = worker_retry_state.get(source_path, {})
        attempts = int(previous.get("attempts", 0)) + 1

        if attempts >= WORKER_RETRY_LIMIT:
            delay = WORKER_RETRY_COOLDOWN_SECONDS
        else:
            delay = POLL_SECONDS * (2 ** (attempts - 1))

        worker_retry_state[source_path] = {
            "attempts": attempts,
            "next_retry_at": now + delay,
        }

        processing_jobs.update(source_path, retry=worker_retry_state[source_path])
        processing_jobs.wake.set()
        return attempts, delay


def clear_worker_failure(source_path):
    with processing_lock:
        worker_retry_state.pop(source_path, None)


# ============================================================
# HELPERS
# ============================================================

def parse_capture_time(storage_path):
    """
    Expected:
    aphid_monitoring/PI5-002/2026-08-21/02-41-PM.jpg
    """

    parts = storage_path.strip("/").split("/")

    if len(parts) < 4:
        raise ValueError(f"Invalid capture storage path: {storage_path}")

    date_part = parts[-2]
    filename = Path(parts[-1]).stem
    capture_name, separator, attempt = filename.rpartition("_ATTEMPT-")
    if separator and attempt.isdigit():
        filename = capture_name

    formats = [
        "%Y-%m-%d %I-%M-%p",
        "%Y-%m-%d %I-%M-%S-%p",
        "%Y-%m-%d %I-%M-%S-%f-%p",
    ]

    for fmt in formats:
        try:
            dt_ist = datetime.strptime(
                f"{date_part} {filename}",
                fmt
            ).replace(tzinfo=INDIA_TZ)

            return dt_ist.astimezone(
                timezone.utc
            ).isoformat()

        except ValueError:
            pass

    raise ValueError(f"Unrecognized capture timestamp in storage path: {storage_path}")


def public_url(storage_path):
    """
    Works when the Supabase bucket is PUBLIC.
    """

    return image_supabase.storage.from_(BUCKET).get_public_url(
        storage_path
    )


def is_original_image(path):
    suffix = Path(path).suffix.lower()

    if suffix not in {".jpg", ".jpeg", ".png"}:
        return False

    # Never process already-created result images.
    if Path(path).stem.endswith("_result"):
        return False

    parts = Path(path).parts

    return (
        (len(parts) == 4 or (len(parts) == 5 and parts[2] == "developer"))
        and parts[0] == SUPABASE_PREFIX
        and parts[1].startswith("PI5-")
        and all(part not in ("", ".", "..") and "\\" not in part and ":" not in part
                for part in path.split("/"))
    )


def result_storage_path(source_path):
    source = Path(source_path)

    return (
        source.parent.as_posix()
        + "/"
        + source.stem
        + "_result.jpg"
    )


def local_storage_paths(source_path):
    """Return permanent local paths matching a Supabase storage path."""
    parts = Path(source_path).parts

    if len(parts) == 4:
        device_id, date_folder, filename = parts[1], parts[2], parts[3]
        relative_folder = Path(date_folder)
    elif len(parts) == 5 and parts[2] == "developer":
        device_id, date_folder, filename = parts[1], parts[3], parts[4]
        relative_folder = Path("developer") / date_folder
    else:
        raise RuntimeError(
            f"Unsupported Supabase storage path: {source_path}"
        )

    local_upload = UPLOAD_DIR / device_id / relative_folder / filename
    local_result = (
        RESULT_DIR
        / device_id
        / relative_folder
        / f"{Path(filename).stem}_result.jpg"
    )
    return local_upload, local_result


def ensure_local_image_copies(source_path, include_result=True):
    """Keep cloud originals/results available in the permanent local folders."""
    local_upload, local_result = local_storage_paths(source_path)
    local_upload.parent.mkdir(parents=True, exist_ok=True)
    local_result.parent.mkdir(parents=True, exist_ok=True)

    download_from_supabase(source_path, local_upload)

    if include_result and not valid_local_image(local_result):
        result_path = result_storage_path(source_path)
        download_from_supabase(result_path, local_result)

    return local_upload, local_result


# ============================================================
# YOLO DETECTION
# ============================================================

def run_detection(input_path, output_path):

    start = time.time()

    if ENABLE_OPENCV_DETECTION:
        return run_classical_opencv_detection(
            input_path,
            output_path,
            started_at=start,
        )

    if not ENABLE_YOLO_DETECTION or model is None:
        raise RuntimeError(
            "YOLO detection was selected but the YOLO model is not loaded."
        )

    print()
    print("Running YOLO...")
    print("Confidence:", YOLO_CONF)

    # Shared by device uploads, polling worker, and manual /detect.
    # result.plot() remains in the selected inference image coordinate system.
    inference_path = prepare_inference_image(
        input_path, Path(output_path).parent / "preprocessed"
    )

    results = model.predict(
        source=str(inference_path),
        conf=YOLO_CONF,
        save=False
    )

    result = results[0]

    count = len(result.boxes)

    annotated = result.plot()

    ok = cv2.imwrite(
        str(output_path),
        annotated
    )

    if not ok:
        raise RuntimeError(
            f"Could not write result image: {output_path}"
        )

    confidences = []

    for box in result.boxes:
        confidences.append(
            float(box.conf.item())
        )

    avg_confidence = (
        sum(confidences) / len(confidences)
        if confidences
        else 0.0
    )

    elapsed_ms = (
        time.time() - start
    ) * 1000

    detection = {
        "count": count,
        "confidence": round(
            avg_confidence,
            3
        ),
        "processing_time_ms": round(
            elapsed_ms,
            2
        )
    }

    print("Boxes detected:", count)
    print(
        "Average confidence:",
        detection["confidence"]
    )
    print(
        "Processing time:",
        detection["processing_time_ms"],
        "ms"
    )

    return detection


# ============================================================
# SUPABASE DATABASE
# ============================================================

def detection_completed(row):
    status = str(row.get("processing_status") or "").lower()
    return status == "success" or (not status and bool(row.get("result_image_url")))


def enqueue_pending_database_images():
    """One bounded metadata query; no Storage listing or image downloads."""
    print(f"[{datetime.now(INDIA_TZ).isoformat(timespec='seconds')}] IMAGE WORKER: Polling database...", flush=True)
    rows = (image_supabase.table("detections")
            .select("id,original_image_url")
            .or_("processing_status.eq.pending,and(processing_status.is.null,result_image_url.is.null)")
            .not_.is_("original_image_url", "null")
            .order("id").limit(IMAGE_PENDING_BATCH_SIZE).execute()).data or []
    print(f"[{datetime.now(INDIA_TZ).isoformat(timespec='seconds')}] IMAGE WORKER: Found {len(rows)} pending records", flush=True)
    if not rows:
        print(f"[{datetime.now(INDIA_TZ).isoformat(timespec='seconds')}] IMAGE WORKER: No pending images", flush=True)
    base = urlsplit(public_url(""))
    for row in rows:
        url = urlsplit(str(row.get("original_image_url") or ""))
        if url.scheme != base.scheme or url.netloc != base.netloc or not url.path.startswith(base.path):
            continue
        source_path = unquote(url.path[len(base.path):])
        if is_original_image(source_path):
            enqueue_processing_source(source_path)


def pause_image_worker_for_quota(error):
    """Image-project cooldown is independent of the legacy log project's quota."""
    global image_quota_retry_at
    if not quota_restricted(error):
        return False
    image_quota_retry_at = time.monotonic() + IMAGE_QUOTA_RETRY_SECONDS
    print(f"[{datetime.now(INDIA_TZ).isoformat(timespec='seconds')}] IMAGE WORKER: Image project quota restricted; retry in 6 hours; local files retained", flush=True)
    return True


def enqueue_recent_storage_images():
    """Recover Storage-only uploads; never inventory historical date folders."""
    global image_recovery_cursor
    storage = image_supabase.storage.from_(BUCKET)
    # Root metadata discovers devices, not their historical contents.
    devices = storage.list(SUPABASE_PREFIX, {"limit": 1000, "offset": 0})
    if not isinstance(devices, list):
        raise RuntimeError(devices)
    device_names = sorted({entry.get("name", "") for entry in devices
                           if entry.get("id") is None and entry.get("metadata") is None
                           and entry.get("name", "").startswith("PI5-")
                           and not any(char in entry.get("name", "") for char in ("/", "\\", ":"))})
    today = datetime.now(INDIA_TZ).date()
    dates = [(today - timedelta(days=days)).isoformat() for days in (0, 1)]
    targets = [f"{SUPABASE_PREFIX}/{device}/{mode}{day}"
               for device in device_names for day in dates for mode in ("", "developer/")]
    # Discard offsets for dates that have left the two-day recovery window.
    for key in list(image_recovery_offsets):
        if key not in targets:
            image_recovery_offsets.pop(key)
    calls, found, visited = 1, 0, 0
    while targets and visited < len(targets) and calls < IMAGE_STORAGE_RECOVERY_MAX_REQUESTS:
        index = image_recovery_cursor % len(targets)
        prefix = targets[index]
        offset = image_recovery_offsets.get(prefix, 0)
        page = storage.list(prefix, {"limit": 1000, "offset": offset,
                                    "sortBy": {"column": "name", "order": "asc"}})
        calls += 1
        if not isinstance(page, list):
            raise RuntimeError(page)
        for entry in page:
            name = entry.get("name") or ""
            source_path = prefix + "/" + name
            if (entry.get("id") is not None or entry.get("metadata") is not None) and is_original_image(source_path):
                if source_path not in processed_supabase:
                    enqueue_processing_source(source_path)
                    found += 1
        if len(page) == 1000:
            image_recovery_offsets[prefix] = offset + len(page)
        else:
            image_recovery_offsets.pop(prefix, None)
            image_recovery_cursor = (index + 1) % len(targets)
            visited += 1
    print(f"[{datetime.now(INDIA_TZ).isoformat(timespec='seconds')}] IMAGE WORKER: Recent Storage recovery queued {found} originals ({calls} metadata requests)", flush=True)
    if len(devices) == 1000:
        print("IMAGE WORKER: Device discovery capped at 1000 root entries; additional devices are outside this recovery batch", flush=True)
    if targets and visited < len(targets):
        print("IMAGE WORKER: Storage recovery request cap reached; remaining recent-folder pages resume next cycle", flush=True)


def detection_exists_for_source(source_path):
    parts = Path(source_path).parts
    if len(parts) < 2:
        return False

    source_url = public_url(source_path)
    response = (
        image_supabase
        .table("detections")
        .select("id,processing_status,result_image_url")
        .eq("device_id", parts[1])
        .eq("original_image_url", source_url)
        .limit(1)
        .execute()
    )
    return bool(response.data and detection_completed(response.data[0]))


def save_detection(
    source_path,
    source_url,
    result_url,
    detection,
    device_id,
    detection_mode="yolo",
):
    """
    Save detection result to Supabase unless it already exists.
    """

    captured_at = parse_capture_time(
        source_path
    )

    existing = (
        image_supabase
        .table("detections")
        .select("*")
        .eq("device_id", device_id)
        .eq("original_image_url", source_url)
        .limit(1)
        .execute()
    )

    if existing.data and detection_completed(existing.data[0]):
        print(
            "Detection already exists for this image."
        )

        return {
            "duplicate": True,
            "data": existing.data[0]
        }

    data = {
        "device_id": device_id,
        "captured_at": captured_at,
        "original_image_url": source_url,
        "result_image_url": result_url,
        "processing_status": "success",
        "insect_count": detection["count"],
        "average_confidence": detection["confidence"],
        "processing_time_ms": detection[
            "processing_time_ms"
        ],
    }
    if detection_mode == "opencv":
        data["detection_mode"] = "opencv"
        data["unverified_candidate_count"] = detection[
            "unverified_candidate_count"
        ]

    if existing.data:
        # Complete the pending row without overwriting uploaded telemetry.
        response = (image_supabase.table("detections").update(data)
                    .eq("id", existing.data[0]["id"]).execute())
    else:
        response = image_supabase.table("detections").insert(data).execute()

    print("Detection saved to Supabase DB")

    return {
        "duplicate": False,
        "data": response.data[0] if response.data else None
    }


# ============================================================
# STORAGE LISTING - ALL DEVICES
# ============================================================

def list_source_images():
    """Infrequent recovery inventory; paginate so missed notifications stay recoverable."""
    storage = image_supabase.storage.from_(BUCKET)
    folders = [SUPABASE_PREFIX]
    discovered = []
    while folders:
        prefix = folders.pop()
        offset = 0
        while True:
            entries = storage.list(prefix, {
                "limit": 1000, "offset": offset,
                "sortBy": {"column": "name", "order": "asc"},
            })
            for entry in entries:
                name = entry.get("name")
                if not name or "/" in name or "\\" in name or ":" in name or name in (".", ".."):
                    continue
                object_path = prefix + "/" + name
                if entry.get("id") is None and entry.get("metadata") is None:
                    parts = object_path.split("/")
                    if ((len(parts) == 2 and name.startswith("PI5-"))
                            or (len(parts) == 3)
                            or (len(parts) == 4 and parts[2] == "developer")):
                        folders.append(object_path)
                elif is_original_image(object_path):
                    enqueue_processing_source(object_path)
                    discovered.append(object_path)
            if len(entries) < 1000:
                break
            offset += len(entries)
    return discovered


# ============================================================
# DOWNLOAD FROM SUPABASE
# ============================================================

def valid_local_image(local_path):
    local_path = Path(local_path)
    return local_path.is_file() and cv2.imread(str(local_path)) is not None


def download_from_supabase(storage_path, local_path):
    """Use a valid permanent copy first; never expose a partial download as a cache hit."""
    local_path = Path(local_path)
    if valid_local_image(local_path):
        thumbnail_uploader.submit(local_path, storage_path)
        return
    data = image_supabase.storage.from_(BUCKET).download(storage_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = local_path.with_name(local_path.stem + ".download" + local_path.suffix)
    try:
        temporary.write_bytes(data)
        if not valid_local_image(temporary):
            raise RuntimeError(f"Invalid downloaded image: {storage_path}")
        os.replace(temporary, local_path)
    finally:
        temporary.unlink(missing_ok=True)
    thumbnail_uploader.submit(local_path, storage_path)
    print("Downloaded:", local_path)


def list_storage_entries(storage, path):
    entries = []
    offset = 0
    page_size = 1000

    while True:
        page = storage.list(
            path,
            {
                "limit": page_size,
                "offset": offset,
            }
        )
        entries.extend(page)

        if len(page) < page_size:
            return entries

        offset += len(page)


def log_storage_fingerprint(entry):
    metadata = entry.get("metadata") or {}
    return json.dumps(
        {
            "etag": metadata.get("eTag") or entry.get("eTag"),
            "last_modified": (
                metadata.get("lastModified")
                or entry.get("last_modified")
                or entry.get("updated_at")
            ),
            "size": metadata.get("size") or entry.get("size"),
        },
        sort_keys=True,
    )


def local_log_path(storage_path):
    parts = storage_path.strip("/").split("/")

    if (
        len(parts) < 5
        or parts[0] != SUPABASE_PREFIX
        or not parts[1].startswith("PI5-")
        or parts[2] != "logs"
        or not parts[-1].lower().endswith(".log")
        or any(part in {"", ".", ".."} for part in parts)
    ):
        return None

    return UPLOAD_DIR / parts[1] / "logs" / Path(*parts[3:])


def discover_log_files(storage, logs_root):
    discovered = []

    def walk(path):
        for entry in list_storage_entries(storage, path):
            name = entry.get("name")
            if not name or name in {".", ".."}:
                continue

            child_path = f"{path}/{name}"

            if entry.get("id"):
                if name.lower().endswith(".log"):
                    discovered.append((child_path, entry))
                continue

            walk(child_path)

    walk(logs_root)
    return discovered


@serialized_log_writer(UPLOAD_DIR)
def sync_log_files():
    print("LOG SYNC: checking Supabase logs")
    storage = LogStorageResponses(supabase.storage.from_(BUCKET))

    try:
        device_entries = list_storage_entries(
            storage,
            SUPABASE_PREFIX,
        )
    except Exception as error:
        print("LOG SYNC: failed", SUPABASE_PREFIX, repr(error))
        return

    for device_entry in device_entries:
        device_name = device_entry.get("name")
        if not device_name or not device_name.startswith("PI5-"):
            continue

        logs_root = f"{SUPABASE_PREFIX}/{device_name}/logs"

        try:
            log_files = discover_log_files(storage, logs_root)
        except Exception as error:
            print("LOG SYNC: failed", logs_root, repr(error))
            continue

        for storage_path, entry in log_files:
            local_path = local_log_path(storage_path)
            if local_path is None:
                print("LOG SYNC: failed", storage_path, "unsupported path")
                continue

            # Database-synced hours must not be overwritten by legacy Storage.
            if database_managed(local_path):
                continue

            fingerprint = log_storage_fingerprint(entry)
            if (
                local_path.exists()
                and log_sync_state.get(storage_path) == fingerprint
            ):
                print("LOG SYNC: already up to date", storage_path)
                continue

            temp_path = None
            try:
                data = storage.download(storage_path)
                local_path.parent.mkdir(parents=True, exist_ok=True)

                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=str(local_path.parent),
                    prefix=f".{local_path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as temp_file:
                    temp_path = Path(temp_file.name)
                    temp_file.write(data)
                    temp_file.flush()
                    os.fsync(temp_file.fileno())

                temp_path.replace(local_path)
                log_sync_state[storage_path] = fingerprint
                save_log_sync_state(log_sync_state)
                print("LOG SYNC: downloaded", local_path)

            except Exception as error:
                print("LOG SYNC: failed", storage_path, repr(error))

            finally:
                if temp_path is not None and temp_path.exists():
                    try:
                        temp_path.unlink()
                    except OSError:
                        pass


# ============================================================
# UPLOAD RESULT TO SUPABASE
# ============================================================

def upload_result_to_supabase(
    local_path,
    storage_path
):

    print()
    print("Uploading processed image:")
    print(storage_path)

    with open(local_path, "rb") as f:
        data = f.read()

    result = (
        image_supabase
        .storage
        .from_(BUCKET)
        .upload(
            storage_path,
            data,
            {
                "content-type": "image/jpeg",
                "upsert": "true"
            }
        )
    )

    print("Upload response:", result)

    # Enqueue only after the existing result upload has succeeded.
    thumbnail_uploader.submit(local_path, storage_path)

    url = public_url(storage_path)

    print("Result URL:")
    print(url)

    return url


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def process_image(source_path):

    print()
    print("=" * 70)
    print("NEW SUPABASE IMAGE")
    print("Source:", source_path)
    print("=" * 70)

    if source_path in processed_supabase:

        print(
            "Already processed. Skipping."
        )

        return

    # --------------------------------------------------------
    # Parse storage path
    # --------------------------------------------------------

    parts = Path(source_path).parts

    if len(parts) < 4:

        raise RuntimeError(
            f"Invalid Supabase storage path: "
            f"{source_path}"
        )

    device_id = parts[1]

    # --------------------------------------------------------
    # NORMAL IMAGE
    #
    # aphid_monitoring/PI5-002/2026-09-01/image.jpg
    # --------------------------------------------------------

    if len(parts) == 4:

        date_folder = parts[2]
        filename = parts[3]

        relative_folder = Path(
            date_folder
        )

    # --------------------------------------------------------
    # DEVELOPER IMAGE
    #
    # aphid_monitoring/PI5-002/developer/2026-09-01/image.jpg
    # --------------------------------------------------------

    elif (
        len(parts) == 5
        and parts[2] == "developer"
    ):

        date_folder = parts[3]
        filename = parts[4]

        relative_folder = (
            Path("developer")
            / date_folder
        )

    else:

        raise RuntimeError(
            f"Unsupported Supabase storage path: "
            f"{source_path}"
        )

    print(
        "Device:",
        device_id
    )

    print(
        "Date:",
        date_folder
    )

    print(
        "Filename:",
        filename
    )

    # --------------------------------------------------------
    # LOCAL DIRECTORIES
    # --------------------------------------------------------

    device_upload_dir = (
        UPLOAD_DIR
        / device_id
        / relative_folder
    )

    device_result_dir = (
        RESULT_DIR
        / device_id
        / relative_folder
    )

    device_upload_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    device_result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    input_path = (
        device_upload_dir
        / filename
    )

    output_path = (
        device_result_dir
        / f"{Path(filename).stem}_result.jpg"
    )

    result_path = result_storage_path(
        source_path
    )

    # --------------------------------------------------------
    # Download original
    # --------------------------------------------------------

    job = processing_jobs.get(source_path)
    detection = job.get("detection")
    saved_mode = job.get("detection_mode", "yolo")
    if detection and saved_mode != DETECTION_MODE:
        print(
            f"Re-running {source_path}: checkpoint mode {saved_mode!r} "
            f"differs from selected mode {DETECTION_MODE!r}."
        )
        job = processing_jobs.update(
            source_path,
            detection=None,
            result_url=None,
            detection_mode=DETECTION_MODE,
        )
        detection = None
    # A database-only retry needs neither the original nor another inference.
    if not detection or (not job.get("result_url") and not valid_local_image(output_path)):
        download_from_supabase(source_path, input_path)
        detection = run_detection(input_path, output_path)
        processing_jobs.update(
            source_path,
            detection=detection,
            result_url=None,
            detection_mode=DETECTION_MODE,
        )
        job = processing_jobs.get(source_path)

    print(
        "Local result saved:",
        output_path
    )

    # --------------------------------------------------------
    # Upload result
    # --------------------------------------------------------

    result_url = job.get("result_url")
    if not result_url:
        result_url = upload_result_to_supabase(output_path, result_path)
        processing_jobs.update(source_path, result_url=result_url)

    source_url = public_url(
        source_path
    )

    # --------------------------------------------------------
    # Save database
    # --------------------------------------------------------

    save_detection(
        source_path,
        source_url,
        result_url,
        detection,
        device_id,
        DETECTION_MODE,
    )

    # --------------------------------------------------------
    # Mark processed
    # --------------------------------------------------------

    mark_source_processed(source_path)
    return detection, result_url


# ============================================================
# SUPABASE BACKGROUND WORKER
# ============================================================

def supabase_worker():
    print(f"Persistent image worker started; database poll interval: {IMAGE_WORKER_POLL_INTERVAL} seconds ({IMAGE_WORKER_POLL_INTERVAL / 60:g} minutes)", flush=True)
    next_image_poll = 0
    next_log_sync = 0
    while not image_worker_stop.is_set():
        processing_jobs.wake.clear()
        now = time.monotonic()
        if now >= next_image_poll and now >= image_quota_retry_at:
            try:
                enqueue_pending_database_images()
            except Exception as error:
                print(f"[{datetime.now(INDIA_TZ).isoformat(timespec='seconds')}] IMAGE WORKER: Database polling failed: {error!r}", flush=True)
                pause_image_worker_for_quota(error)
            if time.monotonic() >= image_quota_retry_at:
                try:
                    enqueue_recent_storage_images()
                except Exception as error:
                    print(f"IMAGE WORKER: Recent Storage recovery failed: {error!r}", flush=True)
                    pause_image_worker_for_quota(error)
            next_image_poll = time.monotonic() + IMAGE_WORKER_POLL_INTERVAL

        try:
            for job in processing_jobs.pending():
                if image_worker_stop.is_set() or time.monotonic() < image_quota_retry_at:
                    break
                source_path = job["source_path"]
                if source_path in processed_supabase:
                    processing_jobs.complete(source_path)
                    continue
                if not retry_allowed(source_path) or not claim_processing_source(source_path):
                    continue
                try:
                    # Claim BEFORE checking the database, shared with /device/image.
                    if detection_exists_for_source(source_path):
                        mark_source_processed(source_path)
                    else:
                        print(f"[{datetime.now(INDIA_TZ).isoformat(timespec='seconds')}] IMAGE WORKER: Processing started: {source_path}", flush=True)
                        process_image(source_path)
                        print(f"[{datetime.now(INDIA_TZ).isoformat(timespec='seconds')}] IMAGE WORKER: Processing completed: {source_path}", flush=True)
                    clear_worker_failure(source_path)
                except Exception as error:
                    attempts, delay = record_worker_failure(source_path)
                    pause_image_worker_for_quota(error)
                    print(f"[{datetime.now(INDIA_TZ).isoformat(timespec='seconds')}] IMAGE WORKER: Processing failed: {source_path}: {error!r}; Retry {attempts}/{WORKER_RETRY_LIMIT} in {delay} seconds", flush=True)
                finally:
                    release_processing_source(source_path)

        except Exception as error:
            print(f"[{datetime.now(INDIA_TZ).isoformat(timespec='seconds')}] IMAGE WORKER: Pending queue unavailable: {error!r}", flush=True)

        # Keep the pre-existing log recovery cadence independent of image discovery.
        if time.monotonic() >= next_log_sync:
            try:
                sync_log_files()
            except Exception as error:
                print("LOG SYNC: failed", SUPABASE_PREFIX, repr(error))
            next_log_sync = time.monotonic() + POLL_SECONDS
        processing_jobs.wake.wait(max(1, min(POLL_SECONDS, next_image_poll - time.monotonic())))


# ============================================================
# API
# ============================================================

# ============================================================
# WIND DATA
# ============================================================

WIND_LIVE_SECONDS = float(
    os.getenv("WIND_LIVE_SECONDS", str(DEVICE_OFFLINE_MINUTES * 60))
)
WIND_DATA_COLUMNS = (
    "id,device_id,recorded_at,wind_direction,wind_angle,"
    "previous_position,target_position,motor_direction,movement,"
    "required_pulses,actual_pulses,final_position,status,"
    "battery_percent,battery_voltage"
)


def _parse_timestamp(value):
    if not value:
        return None

    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _is_recent_timestamp(value):
    parsed = _parse_timestamp(value)
    if parsed is None:
        return False

    age_seconds = (datetime.now(timezone.utc) - parsed).total_seconds()
    return 0 <= age_seconds <= WIND_LIVE_SECONDS


def _wind_snapshot_metadata(device_id, latest):
    # Freshness describes this recorded operation only, not device connectivity.
    # Wind views use operation logs exclusively, with no registry/heartbeat reads.
    record_time = latest.get("recorded_at") if latest else None
    return {
        "live": _is_recent_timestamp(record_time),
        "last_communication_at": record_time,
    }


from wind_history import WindHistoryStore, create_wind_router
wind_history_store = WindHistoryStore()
app.include_router(create_wind_router(wind_history_store, _wind_snapshot_metadata))

from image_history import ImageHistoryStore, create_image_history_router
image_history_store = ImageHistoryStore(image_supabase, BUCKET, parse_capture_time)
app.include_router(create_image_history_router(image_history_store))

from annotator import create_annotator_router
app.include_router(create_annotator_router(image_supabase, BUCKET, image_history_store))


# ============================================================
# RASPBERRY PI CONNECTIVITY
# ============================================================

@app.get("/devices/{device_id}/connectivity")
def device_connectivity(device_id: str):
    """Check direct SSH connectivity from the FastAPI server to the Pi."""
    try:
        device_response = (
            supabase
            .table("devices")
            .select("device_id")
            .eq("device_id", device_id)
            .limit(1)
            .execute()
        )

        if not device_response.data:
            raise HTTPException(
                status_code=404,
                detail=f"Device {device_id} not found",
            )

        result = _run_developer_ssh(device_id, "echo APHID_PI_ONLINE", timeout=8)
        online = (
            result.returncode == 0
            and "APHID_PI_ONLINE" in (result.stdout or "")
        )

        return {
            "success": True,
            "device_id": device_id,
            "online": online,
            "message": (
                "Raspberry Pi reachable by SSH."
                if online
                else (result.stderr or result.stdout or "SSH check failed.").strip()
            ),
        }

    except HTTPException:
        raise
    except subprocess.TimeoutExpired:
        return {
            "success": True,
            "device_id": device_id,
            "online": False,
            "message": "Raspberry Pi SSH connectivity check timed out.",
        }
    except Exception as error:
        print("Pi connectivity check error:", repr(error))
        return {
            "success": True,
            "device_id": device_id,
            "online": False,
            "message": str(error),
        }


# ============================================================
# DEVELOPER MODE
# ============================================================

# ============================================================
# DEVELOPER CAMERA UPLOAD
# ============================================================

@app.post("/developer/camera/upload")
def developer_camera_upload(
    file: UploadFile = File(...)
):
    try:
        if not DEVICE_ID:
            raise HTTPException(
                status_code=500,
                detail="DEVICE_ID is not configured"
            )

        filename = Path(file.filename or "capture.jpg").name
        if not filename:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file must have a filename"
            )

        today = datetime.now(INDIA_TZ).strftime("%Y-%m-%d")
        storage_path = (
            f"{SUPABASE_PREFIX}/"
            f"{DEVICE_ID}/"
            f"developer/"
            f"{today}/"
            f"{filename}"
        )

        image_data = file.file.read()

        # Save a local copy for Developer Mode
        local_path = (
            UPLOAD_DIR
            / DEVICE_ID
            / "developer"
            / today
            / filename
        )

        local_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        local_path.write_bytes(image_data)

        print("Local developer image saved:")
        print(local_path)

        result = (
            image_supabase
            .storage
            .from_(BUCKET)
            .upload(
                storage_path,
                image_data,
                {
                    "content-type": file.content_type or "image/jpeg",
                    "upsert": "true"
                }
            )
        )

        print()
        print("=" * 60)
        thumbnail_uploader.submit(local_path, storage_path)
        enqueue_processing_source(storage_path)

        print("DEVELOPER CAMERA IMAGE UPLOADED")
        print("Storage:", storage_path)
        print("Upload response:", result)
        print("=" * 60)

        return {
            "success": True,
            "storage_path": storage_path,
            "image_url": public_url(storage_path)
        }
    except HTTPException:
        raise
    except Exception as error:
        print("Developer camera upload failed:", repr(error))
        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) from error


# ============================================================
# DEVELOPER HARDWARE LISTENER PROCESS
# ============================================================
DEVELOPER_LISTENER_MODULE = "src.developer.developer_hardware_listener"
_developer_listener_process = None
_developer_listener_lock = threading.Lock()
_developer_listener_device_id = None


def _developer_device_config(device_id):
    """Return the SSH configuration for the selected Raspberry Pi."""
    config = DEVELOPER_PI_CONFIG.get(device_id)
    if not isinstance(config, dict):
        raise RuntimeError(
            f"No DEVELOPER_PI_CONFIG entry exists for device {device_id}."
        )

    user = config.get("user")
    lan_host = config.get("host")
    tailscale_host = config.get("tailscale_host")

    if not user:
        raise RuntimeError(f"SSH user is missing for device {device_id}.")
    if not lan_host and not tailscale_host:
        raise RuntimeError(
            f"No host or tailscale_host is configured for device {device_id}."
        )

    return config


def _developer_python(device_id):
    """Return the Python executable on the selected Raspberry Pi."""
    config = _developer_device_config(device_id)
    return config.get(
        "python",
        f"/home/{config['user']}/Projects/AphidMonitoring/venv/bin/python",
    )


def _developer_project_dir(device_id):
    """Return the AphidMonitoring project directory on the selected Pi."""
    config = _developer_device_config(device_id)
    return config.get(
        "project_dir",
        f"/home/{config['user']}/Projects/AphidMonitoring",
    )


def _ssh_base_command(user, host):
    """Build a strict non-interactive SSH command."""
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=3",
        "-o", "ConnectionAttempts=1",
        "-o", "ServerAliveInterval=2",
        "-o", "ServerAliveCountMax=1",
        f"{user}@{host}",
    ]


class DeveloperSSHConnectionError(RuntimeError):
    """Raised when both LAN and Tailscale SSH preflight checks fail."""


def _developer_ssh_command(device_id):
    """Return the working SSH target: Tailscale first, LAN as fallback."""
    config = _developer_device_config(device_id)
    user = config["user"]
    hosts = []

    for host in (config.get("tailscale_host"), config.get("host")):
        if host and host not in hosts:
            hosts.append(host)

    last_error = "unknown SSH error"

    for host in hosts:
        command = _ssh_base_command(user, host)
        try:
            result = subprocess.run(
                command + ["echo APHID_PI_SSH_OK"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
            )
            if (
                result.returncode == 0
                and (result.stdout or "").strip() == "APHID_PI_SSH_OK"
            ):
                print(f"[PI SSH] {device_id}: using {host}")
                return command

            last_error = (result.stderr or result.stdout or "SSH check failed").strip()
        except subprocess.TimeoutExpired:
            last_error = f"SSH connection to {host} timed out"
        except Exception as exc:
            last_error = repr(exc)

        print(f"[PI SSH] {device_id}: {host} unavailable; trying next address.")

    # Keep the detailed cause in the backend console/logs, but let the API
    # classify this separately so the normal UI can show a safe status.
    print(
        f"[PI SSH] {device_id}: LAN and Tailscale connection attempts failed. "
        f"Last error: {last_error}"
    )
    raise DeveloperSSHConnectionError(
        f"Raspberry Pi {device_id} is not reachable by SSH on LAN or Tailscale. "
        f"Last error: {last_error}"
    )


def _developer_listener_log_path():
    """Return the local log file used for the remote developer listener."""
    return BASE_DIR / "developer_hardware_listener.log"


def _format_listener_diagnostics():
    """Return the most recent listener log lines for startup errors."""
    log_path = _developer_listener_log_path()
    if not log_path.exists():
        return "No developer listener log was created."

    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if not lines:
            return "Developer listener log is empty."
        return "\n".join(lines[-40:])
    except Exception as error:
        return f"Could not read developer listener log: {error!r}"


def _run_developer_ssh(device_id, remote_command, timeout=10):
    """Run a short SSH command using Tailscale first and LAN fallback."""
    command = _developer_ssh_command(device_id) + [remote_command]
    return subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )


def _read_pi_developer_mode(device_id):
    """Read one explicit Pi flag; missing/ambiguous values are never OFF."""
    env_path = f"{_developer_project_dir(device_id)}/config/.env"
    python_bin = _developer_python(device_id)
    remote_script = f"""
from pathlib import Path
import re
path = Path({env_path!r}).resolve(strict=True)
values = []
for line in path.read_text(encoding="utf-8").splitlines():
    match = re.match(r"^[ \t]*(?:export[ \t]+)?DEVELOPER_MODE[ \t]*=[ \t]*(.*)$", line)
    if match:
        values.append(match.group(1).strip())
if len(values) != 1 or values[0] not in ("0", "1"):
    raise RuntimeError("DEVELOPER_MODE must contain exactly one explicit 0 or 1")
print("APHID_DEVELOPER_MODE_ACTUAL=" + values[0])
"""
    encoded = base64.b64encode(remote_script.encode("utf-8")).decode("ascii")
    remote_command = (
        f"{shlex.quote(python_bin)} -c "
        f"\"import base64; exec(base64.b64decode('{encoded}'))\""
    )
    result = _run_developer_ssh(device_id, remote_command, timeout=12)
    markers = [line for line in (result.stdout or "").splitlines()
               if line.startswith("APHID_DEVELOPER_MODE_ACTUAL=")]
    if result.returncode != 0 or len(markers) != 1 or markers[0] not in (
            "APHID_DEVELOPER_MODE_ACTUAL=0", "APHID_DEVELOPER_MODE_ACTUAL=1"):
        raise RuntimeError("The Pi .env Developer Mode value could not be confirmed.")
    return markers[0].endswith("=1")


def _set_pi_developer_mode(device_id, enabled):
    """Update only DEVELOPER_MODE in the selected Pi's existing .env file."""
    project_dir = _developer_project_dir(device_id)
    python_bin = _developer_python(device_id)
    env_path = f"{project_dir}/config/.env"
    value = "1" if enabled else "0"

    # Encode the remote Python so the existing SSH shell receives no path,
    # value, or file-content quoting surprises. The script edits one key only.
    remote_script = f"""
from pathlib import Path
import re
import os
import stat
import tempfile

path = Path({env_path!r}).resolve(strict=True)
if not path.is_file():
    raise RuntimeError(f"Missing environment file: {{path}}")

with path.open("r", encoding="utf-8", newline="") as handle:
    text = handle.read()

newline = "\\r\\n" if "\\r\\n" in text else "\\n"
replacement = "DEVELOPER_MODE={value}" + newline
lines = text.splitlines(keepends=True)
updated = []
found = False
for line in lines:
    if re.match(r"^\\s*(?:export\\s+)?DEVELOPER_MODE\\s*=", line):
        if not found:
            updated.append(replacement)
            found = True
        continue
    updated.append(line)

if not found:
    if text and not text.endswith(("\\n", "\\r")):
        updated.append(newline)
    updated.append(replacement)

# Atomic replacement preserves file mode/ownership and unrelated configuration.
original_stat = path.stat()
temporary_path = None
try:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=path.parent, delete=False) as handle:
        temporary_path = Path(handle.name)
        os.chmod(temporary_path, stat.S_IMODE(original_stat.st_mode))
        if (os.geteuid(), os.getegid()) != (original_stat.st_uid, original_stat.st_gid):
            os.chown(temporary_path, original_stat.st_uid, original_stat.st_gid)
        handle.write("".join(updated))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)
finally:
    if temporary_path is not None and temporary_path.exists():
        temporary_path.unlink()

# Reopen the actual file; acknowledge only an exact resulting value.
verified = path.read_text(encoding="utf-8")
values = []
for line in verified.splitlines():
    match = re.match(r"^[ \\t]*(?:export[ \\t]+)?DEVELOPER_MODE[ \\t]*=[ \\t]*(.*)$", line)
    if match:
        values.append(match.group(1).strip())
if values != [{value!r}]:
    raise RuntimeError("Developer Mode read-back verification failed")
print("APHID_DEVELOPER_MODE_VERIFIED={value}")
"""
    encoded = base64.b64encode(
        remote_script.encode("utf-8")
    ).decode("ascii")
    remote_command = (
        f"{shlex.quote(python_bin)} -c "
        f"\"import base64; exec(base64.b64decode('{encoded}'))\""
    )

    result = _run_developer_ssh(
        device_id,
        remote_command,
        timeout=12,
    )
    output = ((result.stdout or "") + (result.stderr or "")).strip()
    marker = f"APHID_DEVELOPER_MODE_VERIFIED={value}"
    if result.returncode != 0 or marker not in (result.stdout or "").splitlines():
        raise RuntimeError(
            f"Pi Developer Mode update failed for {device_id}: "
            f"{output or 'SSH command returned no diagnostics.'}"
        )

    return {
        "updated": True,
        "value": value,
        "env_path": env_path,
        "message": f"Pi DEVELOPER_MODE set to {value}.",
    }


def start_developer_hardware_listener(device_id):
    """Start the combined roller+camera listener on the selected Pi via SSH."""
    global _developer_listener_process, _developer_listener_device_id

    with _developer_listener_lock:
        if (_developer_listener_process is not None
                and _developer_listener_process.poll() is None):
            if _developer_listener_device_id == device_id:
                return {
                    "running": True,
                    "pid": _developer_listener_process.pid,
                    "message": "Developer hardware listener already running.",
                }
            raise RuntimeError(
                f"Developer hardware listener is already running for {_developer_listener_device_id}. "
                "Stop that device's Developer Mode before switching devices."
            )

        project_dir = _developer_project_dir(device_id)
        python_bin = _developer_python(device_id)
        remote_command = (
            f"cd {project_dir!s} && "
            f"exec {python_bin} -m {DEVELOPER_LISTENER_MODULE}"
        )
        command = _developer_ssh_command(device_id) + [remote_command]
        log_path = _developer_listener_log_path()

        print("\n" + "=" * 70)
        print("STARTING COMBINED DEVELOPER HARDWARE LISTENER ON RASPBERRY PI")
        print("Device:", device_id)
        print("Command:", " ".join(command))
        print("Log:", log_path)
        print("=" * 70)

        try:
            log_file = open(log_path, "a", encoding="utf-8", buffering=1)
            log_file.write("\n" + "=" * 80 + "\n")
            log_file.write(f"Starting listener for {device_id} at {datetime.now().isoformat()}\n")
            log_file.write("Command: " + " ".join(command) + "\n")
            log_file.write("=" * 80 + "\n")
            log_file.flush()

            kwargs = {
                "stdin": subprocess.DEVNULL,
                "stdout": log_file,
                "stderr": subprocess.STDOUT,
            }
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True

            _developer_listener_process = subprocess.Popen(command, **kwargs)
            _developer_listener_device_id = device_id

            time.sleep(2.0)

            if _developer_listener_process.poll() is not None:
                code = _developer_listener_process.returncode
                _developer_listener_process = None
                _developer_listener_device_id = None
                diagnostics = _format_listener_diagnostics()
                raise RuntimeError(
                    "Could not start Raspberry Pi developer listener. "
                    f"SSH process exited with code {code}.\n\n"
                    f"SSH/remote diagnostics:\n{diagnostics}"
                )

            return {
                "running": True,
                "pid": _developer_listener_process.pid,
                "message": f"Combined roller and camera listeners started on {device_id}.",
            }
        except Exception:
            _developer_listener_process = None
            _developer_listener_device_id = None
            raise


def stop_developer_hardware_listener(device_id=None):
    """
    Stop the developer listener AND explicitly terminate any orphaned remote
    developer listener process so its GPIO handles are released.

    The cleanup is deliberately targeted to the developer listener process.
    It does NOT kill unrelated Raspberry Pi services or normal automatic
    monitoring processes.
    """
    global _developer_listener_process, _developer_listener_device_id

    with _developer_listener_lock:
        process = _developer_listener_process
        tracked_device_id = _developer_listener_device_id
        target_device_id = device_id or tracked_device_id
        _developer_listener_process = None
        _developer_listener_device_id = None

        print("\n" + "=" * 70)
        print("STOPPING DEVELOPER HARDWARE + RELEASING GPIO")
        print("Device:", target_device_id)
        print("=" * 70)

        # First ask the remote combined listener to shut down normally.
        # This runs its emergency_cleanup(), including wind motor_stop(),
        # roller_off(), camera cleanup, and GPIO object cleanup.
        remote_cleanup_ok = False
        remote_cleanup_output = ""
        if target_device_id:
            remote_cleanup_command = (
                "pids=$(pgrep -f '[s]rc\\.developer\\.developer_hardware_listener' || true); "
                "if [ -n \"$pids\" ]; then "
                "kill -TERM $pids 2>/dev/null || true; "
                "sleep 1; "
                "pids=$(pgrep -f '[s]rc\\.developer\\.developer_hardware_listener' || true); "
                "if [ -n \"$pids\" ]; then kill -KILL $pids 2>/dev/null || true; fi; "
                "fi; "
                "echo APHID_DEVELOPER_GPIO_RELEASED"
            )
            try:
                result = _run_developer_ssh(
                    target_device_id,
                    remote_cleanup_command,
                    timeout=8,
                )
                remote_cleanup_output = (
                    (result.stdout or "") + (result.stderr or "")
                ).strip()
                remote_cleanup_ok = (
                    result.returncode == 0
                    and "APHID_DEVELOPER_GPIO_RELEASED" in remote_cleanup_output
                )
                print(
                    "[DEVELOPER LISTENER] Remote GPIO cleanup:",
                    "OK" if remote_cleanup_ok else remote_cleanup_output,
                )
            except Exception as error:
                print(
                    "[DEVELOPER LISTENER] Remote GPIO cleanup error:",
                    repr(error),
                )

        # Then terminate the local SSH process if it is still alive.
        if process is not None and process.poll() is None:
            print("Local SSH PID:", process.pid)
            try:
                if os.name == "nt":
                    process.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    os.killpg(process.pid, signal.SIGTERM)

                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
            except Exception as error:
                print("[DEVELOPER LISTENER] Local SSH stop error:", repr(error))
                try:
                    process.kill()
                except Exception:
                    pass

        return {
            "running": False,
            "gpio_released": remote_cleanup_ok,
            "message": (
                "Developer hardware stopped and remote GPIO resources released."
                if remote_cleanup_ok
                else "Developer hardware stop requested; remote GPIO cleanup could not be confirmed."
            ),
        }


class DeveloperModeRequest(BaseModel):
    enabled: bool


# Serialize Pi configuration plus dashboard updates in this API process.
# Existing Pi behavior owns hardware lifecycle; no listener is started/stopped.
_developer_mode_update_lock = threading.Lock()


def _confirmed_developer_mode(device_id):
    # Existing per-device SSH configuration supplies identity; never invent a device.
    if device_id not in DEVELOPER_PI_CONFIG:
        raise HTTPException(404, "Device has no configured Developer Mode SSH identity.")
    return developer_mode_store.read(device_id)


@app.get("/devices/{device_id}/developer-mode/pi-state")
def read_pi_developer_mode(device_id: str):
    # Cancellable browser probes are read-only: a disconnected caller cannot
    # leave a deferred database publication, toggle or shutdown request behind.
    if device_id not in DEVELOPER_PI_CONFIG:
        raise HTTPException(404, "Device has no configured Developer Mode SSH identity.")
    with _developer_mode_update_lock:
        try:
            actual = _read_pi_developer_mode(device_id)
        except DeveloperSSHConnectionError:
            raise HTTPException(503, "Pi SSH is unavailable on Tailscale and LAN.") from None
        except subprocess.TimeoutExpired:
            raise HTTPException(503, "Pi SSH/.env read timed out; Developer Mode is unknown.") from None
        except Exception:
            raise HTTPException(503, "Pi .env Developer Mode could not be confirmed; check the configured path and explicit 0/1 flag.") from None
        return {"device_id": device_id, "developer_mode": actual,
                "pi_connected": True, "pi_state_confirmed": True}


@app.post("/devices/{device_id}/developer-mode/synchronize")
def synchronize_developer_mode(device_id: str):
    # One bounded attempt. The browser owns backoff/cancellation; no background
    # worker or deferred toggle survives a cancelled connection flow.
    if device_id not in DEVELOPER_PI_CONFIG:
        raise HTTPException(404, "Device has no configured Developer Mode SSH identity.")
    with _developer_mode_update_lock:
        try:
            actual = _read_pi_developer_mode(device_id)
        except DeveloperSSHConnectionError:
            raise HTTPException(503, "Pi SSH is unavailable on Tailscale and LAN; retrying connection.") from None
        except subprocess.TimeoutExpired:
            raise HTTPException(503, "Pi SSH/.env read timed out; actual Developer Mode remains unknown.") from None
        except Exception:
            raise HTTPException(503, "Pi .env Developer Mode value could not be confirmed; check the configured path and explicit 0/1 flag.") from None
        # Publish only a verified Pi value. This does not edit the Pi or request
        # shutdown; the existing monitor remains the owner of ON-to-OFF handling.
        row = developer_mode_store.update(device_id, actual)
        return {"success": True, "device_id": device_id,
                "developer_mode": row["developer_mode"], "pi_connected": True,
                "source": "device_developer_mode", "pi_state_confirmed": True}


@app.post("/devices/{device_id}/developer-mode")
def set_developer_mode(device_id: str, data: DeveloperModeRequest):
    with _developer_mode_update_lock:
        # Require a confirmed destination state before any Pi configuration change.
        _confirmed_developer_mode(device_id)

        try:
            pi_update = _set_pi_developer_mode(device_id, data.enabled)
        except Exception as error:
            print(f"[DEVELOPER MODE] Pi configuration update unconfirmed for {device_id}: {error!r}")
            raise HTTPException(
                status_code=503,
                detail="Raspberry Pi configuration update could not be verified. Supabase was not updated by this request. Verify the Pi state before retrying.",
            ) from error

        try:
            # Request returned rows so we verify the committed value, rather
            # than reporting the requested value after an empty/RLS update.
            confirmed_row = developer_mode_store.update(device_id, data.enabled)
        except Exception as error:
            # A transport failure can occur after a commit. Do not claim that
            # the database was unchanged or attempt a compensating rollback.
            print(f"[DEVELOPER MODE] Supabase update failed for {device_id}: {error!r}")
            raise HTTPException(
                status_code=503,
                detail="Pi configuration was verified, but the Supabase dashboard update could not be confirmed. Verify both states before retrying.",
            ) from error

        rows = [confirmed_row]
        if (not isinstance(rows, list) or len(rows) != 1
                or rows[0].get("device_id") != device_id
                or rows[0].get("developer_mode") is not data.enabled):
            print(f"[DEVELOPER MODE] Unconfirmed update for {device_id}")
            raise HTTPException(
                status_code=503,
                detail="Pi configuration was verified, but Supabase did not confirm the requested dashboard state. Verify both states before retrying.",
            )

        print(f"[DEVELOPER MODE] Supabase confirmed {device_id}: {data.enabled}")
        return {
            "success": True,
            "device_id": device_id,
            "developer_mode": rows[0]["developer_mode"],
            "hardware_listener": {
                "running": None,
                "message": "Hardware lifecycle and safe shutdown are handled independently by the Pi developer monitor.",
            },
            "pi_configuration": pi_update,
        }


@app.get("/devices/{device_id}/developer-mode")
def get_developer_mode(device_id: str):
    row = _confirmed_developer_mode(device_id)
    return {
        "success": True,
        "device_id": device_id,
        "developer_mode": row["developer_mode"],
        # Legacy compatibility fields are unknown, not read from the old registry.
        "last_seen": None,
        "last_image_at": None,
    }


@app.get("/device/{device_id}/developer-mode")
def device_developer_mode(device_id: str):
    # Errors/unknown state must be non-2xx: legacy monitors coerce null to OFF.
    row = _confirmed_developer_mode(device_id)
    return {"device_id": device_id, "developer_mode": row["developer_mode"]}

@app.api_route("/health", methods=["GET", "POST"])
async def health(request: Request):
    """Lightweight liveness/readiness contract and Supabase webhook wakeup target."""
    if request.method == "POST":
        try:
            payload = await request.json()
            record = payload.get("record") if isinstance(payload, dict) else None
            if isinstance(record, dict):
                candidate_path = record.get("name") or ""
                if not candidate_path and record.get("original_image_url"):
                    base = urlsplit(public_url(""))
                    parsed = urlsplit(str(record["original_image_url"]))
                    if (
                        parsed.scheme == base.scheme
                        and parsed.netloc == base.netloc
                        and parsed.path.startswith(base.path)
                    ):
                        candidate_path = unquote(parsed.path[len(base.path):])
                if candidate_path and is_original_image(candidate_path):
                    enqueue_processing_source(candidate_path)
        except Exception:
            pass
    return {
        "status": "ok",
        "service": "smart-aphid-monitoring-api",
        "supabase_configured": bool(SUPABASE_URL and SUPABASE_KEY),
        "yolo_loaded": model is not None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/")
def home():

    return {
        "status": "API Running",
        "storage": "Supabase",
        "supabase": True,
        "yolo": True,
        "device_monitoring": "automatic",
        "bucket": BUCKET
    }


def _get_device_status_snapshot(device_id):
    """Return unknown LTE fields; telemetry is intentionally disabled."""
    return {
        "device_status": "unknown",
        "lte_status": "unknown",
        "lte_connected": None,
        "telemetry_received_at": None,
        "cellular_signal_dbm": None,
        "telemetry_age_seconds": None,
    }


def _get_pi_connectivity_snapshot(device_id):
    """Perform the existing backend-to-Pi SSH check for device health."""
    try:
        result = _run_developer_ssh(device_id, "echo APHID_PI_ONLINE", timeout=8)
        online = (
            result.returncode == 0
            and "APHID_PI_ONLINE" in (result.stdout or "")
        )
        return {
            "device_online": online,
            "device_status": "online" if online else "offline",
            "device_connectivity": "ssh",
            "device_message": (
                "Raspberry Pi reachable by SSH."
                if online
                else (result.stderr or result.stdout or "SSH check failed.").strip()
            ),
        }
    except Exception as error:
        return {
            "device_online": False,
            "device_status": "offline",
            "device_connectivity": "ssh",
            "device_message": str(error),
        }


@app.get("/devices/{device_id}/status")
def device_status(device_id: str):
    """Return device SSH connectivity and compatibility status fields."""
    device_row = _confirmed_developer_mode(device_id)
    telemetry_snapshot = _get_device_status_snapshot(device_id)
    connectivity_snapshot = _get_pi_connectivity_snapshot(device_id)
    return {
        "success": True,
        "device_id": device_id,
        "backend_connected": True,
        "lte_connected": telemetry_snapshot["lte_connected"],
        "developer_mode": device_row["developer_mode"],
        **telemetry_snapshot,
        **connectivity_snapshot,
    }


@app.get("/devices")
def get_devices():
    """
    Return all Raspberry Pi devices registered in Supabase.
    Device names are generated from device_id.
    """
    try:
        response = (
            supabase
            .table("devices")
            .select("device_id")
            .order("device_id")
            .execute()
        )
        devices = []
        for device in response.data or []:
            device_id = device.get("device_id", "")
            status_snapshot = _get_device_status_snapshot(device_id)
            devices.append({
                "device_id": device_id,
                "name": f"Raspberry Pi 5 - {device_id.replace('PI5-', '')}",
                "backend_connected": True,
                "device_online": (
                    True if status_snapshot["device_status"] == "online"
                    else False if status_snapshot["device_status"] == "offline"
                    else None
                ),
                "lte_connected": status_snapshot["lte_connected"],
                **status_snapshot,
            })
        return {"devices": devices}
    except Exception as e:
        print("Failed to load devices:", repr(e))
        raise HTTPException(status_code=500, detail=f"Failed to load devices: {str(e)}")


@app.get("/devices/{device_id}")
def get_device(device_id: str):
    """Return one registered device for saved frontend sessions."""
    try:
        response = (
            supabase
            .table("devices")
            .select("device_id")
            .eq("device_id", device_id)
            .limit(1)
            .execute()
        )

        if not response.data:
            return {
                "success": True,
                "device": None,
            }

        status_snapshot = _get_device_status_snapshot(device_id)
        device = {
            "device_id": device_id,
            "name": f"Raspberry Pi 5 - {device_id.replace('PI5-', '')}",
            "device_online": status_snapshot["device_status"] == "online",
            **status_snapshot,
        }

        return {
            "success": True,
            "device": device,
        }

    except Exception as error:
        print(f"Failed to load device {device_id}:", repr(error))
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load device: {str(error)}",
        )
@app.get(
    "/devices/{device_id}/detections/latest"
)
def latest_detection(device_id: str):

    response = (
        image_supabase
        .table("detections")
        .select("*")
        .eq("device_id", device_id)
        .order(
            "captured_at",
            desc=True
        )
        .limit(1)
        .execute()
    )

    if not response.data:
        return {
            "success": True,
            "detection": None
        }

    return {
        "success": True,
        "detection": response.data[0]
    }


@app.get(
    "/devices/{device_id}/dashboard"
)
def dashboard(device_id: str):

    response = (
        image_supabase
        .table("detections")
        .select("*")
        .eq("device_id", device_id)
        .order(
            "captured_at",
            desc=True
        )
        .limit(1)
        .execute()
    )

    detection = (
        response.data[0]
        if response.data
        else None
    )

    return {
        "success": True,
        "device_id": device_id,
        "detection": detection
    }


@app.get("/devices/{device_id}/telemetry")
async def get_device_telemetry(device_id: str):
    return {
        "success": False,
        "device_id": device_id,
        "telemetry": None,
        "error": "Telemetry is disabled."
    }


# ============================================================
# MANUAL FRONTEND DETECTION
# ============================================================

@app.post("/detect")
def detect(file: UploadFile = File(...)):

    uid = f"frontend_{int(time.time())}"

    input_path = (
        UPLOAD_DIR
        / f"{uid}.jpg"
    )

    output_path = (
        RESULT_DIR
        / f"{uid}_result.jpg"
    )

    with input_path.open("wb") as buffer:
        shutil.copyfileobj(
            file.file,
            buffer
        )

    detection = run_detection(
        input_path,
        output_path
    )

    result_storage = (
        f"{SUPABASE_PREFIX}/"
        "manual/"
        f"{uid}_result.jpg"
    )

    result_url = upload_result_to_supabase(
        output_path,
        result_storage
    )

    return {
        "success": True,
        "count": detection["count"],
        "confidence": detection["confidence"],
        "processing_time_ms": detection[
            "processing_time_ms"
        ],
        "result_image_url": result_url
    }




# ============================================================
# MANUAL HARDWARE CONTROL COMMAND BUS
# ============================================================

class ManualCommandRequest(BaseModel):
    command: str = Field(min_length=1, max_length=80)
    payload: dict = Field(default_factory=dict)


MANUAL_COMMANDS = {
    "roller_on", "roller_off",
    "motor_forward", "motor_reverse", "motor_stop",
    "move_left", "move_right",
    "home_start", "home_stop", "position_reset",
    "camera_on", "camera_off", "capture",
    "emergency_stop",
}


def default_manual_state():
    return {
        "roller": "off",
        "motor": "stop",
        "alignment_status": "idle",
        "homing": False,
        "current_angle": 0,
        "target_angle": 0,
        "wind_direction": None,
        "home_limit": False,
        "encoder": 0,
        "camera": False,
        "wind_kmh": 0,
        "pi_online": False,
        "esp32_online": False,
        "emergency_stop": False,
    }


def get_manual_state_row(device_id):
    try:

        response = (
            supabase
            .table("device_manual_state")
            .select(
                "device_id,"
                "roller,"
                "motor,"
                "alignment_status,"
                "homing,"
                "current_angle,"
                "target_angle,"
                "wind_direction,"
                "home_limit,"
                "encoder,"
                "camera,"
                "wind_kmh,"
                "pi_online,"
                "esp32_online,"
                "emergency_stop"
            )
            .eq("device_id", device_id)
            .limit(1)
            .execute()
        )

        return (
            response.data[0]
            if response.data
            else None
        )

    except Exception as exc:

        print(
            "Manual state read error:",
            repr(exc)
        )

        return None


@app.get("/devices/{device_id}/manual-state")
def manual_state(device_id: str):

    try:

        # ========================================================
        # CHECK DEVICE
        # ========================================================

        device_response = (
            supabase
            .table("devices")
            .select(
                "device_id"
            )
            .eq(
                "device_id",
                device_id
            )
            .limit(1)
            .execute()
        )

        if not device_response.data:

            raise HTTPException(
                status_code=404,
                detail=(
                    f"Device {device_id} not found"
                )
            )

        device_mode = _confirmed_developer_mode(device_id)["developer_mode"]

        # ========================================================
        # READ MANUAL STATE ONLY ONCE
        # ========================================================

        row = get_manual_state_row(
            device_id
        )

        # ========================================================
        # CREATE DEFAULT STATE IF NONE EXISTS
        # ========================================================

        if row is None:

            state = default_manual_state()

            try:

                insert_data = {
                    "device_id": device_id,
                    **state
                }

                insert_response = (
                    supabase
                    .table(
                        "device_manual_state"
                    )
                    .insert(
                        insert_data
                    )
                    .execute()
                )

                if insert_response.data:

                    row = insert_response.data[0]

            except Exception as exc:

                print(
                    "Manual state initialization error:",
                    repr(exc)
                )

        # ========================================================
        # BUILD RESPONSE STATE
        # ========================================================

        state = default_manual_state()

        if row:

            for key in state:

                if (
                    key in row
                    and row[key] is not None
                ):

                    state[key] = row[key]

        # ========================================================
        # RESPONSE
        # ========================================================

        return {
            "success": True,

            "device_id": device_id,

            "developer_mode": device_mode,

            "state": state,
        }

    except HTTPException:

        raise

    except Exception as exc:

        print(
            "Manual state error:",
            repr(exc)
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not load manual state."
            )
        ) from exc


def clear_pi_local_emergency_stop(device_id):
    """Clear the physical/local emergency-stop latch on the Raspberry Pi."""
    import shlex

    remote_python = shlex.quote(_developer_python(device_id))
    project_dir = shlex.quote(_developer_project_dir(device_id))
    command = (
        f"cd {project_dir} && "
        f"{remote_python} -c "
        f"\"from src.developer.emergency_stop import clear; clear()\""
    )

    ssh_command = _developer_ssh_command(device_id) + [command]

    print("[EMERGENCY RESET] Clearing local Pi emergency-stop latch...")

    result = subprocess.run(
        ssh_command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=15,
    )

    if result.returncode != 0:
        stdout = (result.stdout or "").strip()
        stderr = (result.stderr or "").strip()
        detail = stderr or stdout or "No SSH diagnostic output."
        raise RuntimeError(
            "Could not clear Raspberry Pi local emergency stop. "
            f"SSH exited with code {result.returncode}. {detail}"
        )

    print("[EMERGENCY RESET] Raspberry Pi local emergency stop cleared.")
    return True


@app.post("/devices/{device_id}/clear-emergency")
def clear_emergency(device_id: str):
    """
    Clear the remote emergency latch and cancel stale START commands.

    Safety behavior:
    - Roller is explicitly left OFF.
    - Camera is explicitly left OFF.
    - Pending roller_on / camera_on / capture commands are cancelled.
    - Clearing emergency does NOT start any hardware.
    - A fresh ROLLER ON or CAMERA command is required after reset.
    """
    device_response = (
        supabase.table("devices")
        .select("device_id")
        .eq("device_id", device_id)
        .limit(1)
        .execute()
    )

    if not device_response.data:
        raise HTTPException(
            status_code=404,
            detail=f"Device {device_id} not found",
        )

    if not _confirmed_developer_mode(device_id)["developer_mode"]:
        raise HTTPException(
            status_code=409,
            detail="Developer Mode is OFF. Enable it before clearing the emergency stop.",
        )

    try:
        # First clear the local Raspberry Pi latch. If this fails, do NOT
        # clear the Supabase latch, otherwise the UI could say RESET while
        # the Pi still has its physical software interlock active.
        clear_pi_local_emergency_stop(device_id)

        # Keep hardware safely OFF while removing the remote latch.
        supabase.table("device_manual_state").update({
            "emergency_stop": False,
            "roller": "off",
            "camera": False,
        }).eq("device_id", device_id).execute()

        # Prevent commands created before the emergency from starting
        # hardware immediately after the reset.
        for command_name in ("roller_on", "camera_on", "capture"):
            try:
                supabase.table("device_manual_commands").update({
                    "status": "failed",
                }).eq("device_id", device_id).eq(
                    "command", command_name
                ).eq("status", "pending").execute()
            except Exception as cancel_error:
                print(
                    f"Could not cancel pending {command_name} commands:",
                    repr(cancel_error),
                )

        state = default_manual_state()
        state_row = get_manual_state_row(device_id)
        if state_row:
            for key in state:
                if key in state_row and state_row[key] is not None:
                    state[key] = state_row[key]

        return {
            "success": True,
            "message": "EMERGENCY STOP CLEARED. Roller and camera remain OFF.",
            "state": state,
        }

    except Exception as exc:
        print("Clear emergency error:", repr(exc))
        raise HTTPException(
            status_code=500,
            detail=f"Could not clear emergency stop: {exc}",
        ) from exc


@app.post("/devices/{device_id}/manual-command")
def manual_command(device_id: str, data: ManualCommandRequest):
    print("DEBUG command received:", repr(data.command))
    print("DEBUG MANUAL_COMMANDS:", repr(MANUAL_COMMANDS))

    if data.command not in MANUAL_COMMANDS:
        raise HTTPException(status_code=400, detail=f"Unsupported manual command: {data.command}")

    device_response = (
        supabase.table("devices").select("device_id")
        .eq("device_id", device_id).limit(1).execute()
    )
    if not device_response.data:
        raise HTTPException(status_code=404, detail=f"Device {device_id} not found")
    if not _confirmed_developer_mode(device_id)["developer_mode"]:
        raise HTTPException(status_code=409, detail="Developer Mode is OFF. Enable it before using manual hardware control.")

    # Ensure manual state exists
    row = get_manual_state_row(device_id)
    if row is None:
        try:
            insert_data = {
                "device_id": device_id,
                **default_manual_state()
            }
            supabase.table("device_manual_state").insert(insert_data).execute()
        except Exception as exc:
            print("Manual state initialization error:", repr(exc))

    # ============================================================
    # EMERGENCY STOP
    # ============================================================
    # Do not queue a generic emergency_stop command. The roller and
    # camera listeners use their own command RPCs, so instead latch
    # the emergency state and queue the two physical OFF commands.
    # The Pi listeners also check the latched state directly, so the
    # hardware is stopped even if an OFF command is delayed.
    if data.command == "emergency_stop":
        try:
            supabase.table("device_manual_state").update({
                "emergency_stop": True,
                "roller": "off",
                "camera": False,
            }).eq("device_id", device_id).execute()

            stop_rows = [
                {
                    "device_id": device_id,
                    "command": "roller_off",
                    "payload": {"reason": "emergency_stop"},
                    "status": "pending",
                },
                {
                    "device_id": device_id,
                    "command": "camera_off",
                    "payload": {"reason": "emergency_stop"},
                    "status": "pending",
                },
            ]

            inserted = supabase.table("device_manual_commands").insert(stop_rows).execute()

            state = default_manual_state()
            state_row = get_manual_state_row(device_id)
            if state_row:
                for key in state:
                    if key in state_row and state_row[key] is not None:
                        state[key] = state_row[key]

            return {
                "success": True,
                "queued": True,
                "command_id": None,
                "message": "EMERGENCY STOP ACTIVE. Roller and camera stop commands sent.",
                "state": state,
            }

        except Exception as exc:
            print("Emergency stop error:", repr(exc))
            raise HTTPException(
                status_code=500,
                detail=f"Could not activate emergency stop: {exc}"
            ) from exc

    command_row = {
        "device_id": device_id,
        "command": data.command,
        "payload": data.payload,
        "status": "pending",
    }
    try:
        inserted = supabase.table("device_manual_commands").insert(command_row).execute()
    except Exception as exc:
        print("Manual command queue error:", repr(exc))
        raise HTTPException(status_code=500, detail=f"Could not queue hardware command: {exc}") from exc

    messages = {
        "roller_on": "Roller ON command queued; waiting for device confirmation.",
        "roller_off": "Roller OFF command queued; waiting for device confirmation.",
        "motor_forward": "Motor FORWARD command queued; waiting for device confirmation.",
        "motor_reverse": "Motor REVERSE command queued; waiting for device confirmation.",
        "motor_stop": "Motor STOP command queued; waiting for device confirmation.",
        "move_left": "MOVE LEFT command queued; waiting for encoder feedback.",
        "move_right": "MOVE RIGHT command queued; waiting for encoder feedback.",
        "home_start": "Homing command queued; waiting for home feedback.",
        "home_stop": "Stop homing command queued.",
        "position_reset": "Position reset command queued.",
        "camera_on": "Camera ON command queued.",
        "camera_off": "Camera OFF command queued.",
        "capture": "Capture command queued; waiting for camera confirmation.",
    }
    
    # Build response state
    state = default_manual_state()
    row = get_manual_state_row(device_id)
    if row:
        for key in state:
            if key in row and row[key] is not None:
                state[key] = row[key]
    
    return {
        "success": True,
        "queued": True,
        "command_id": inserted.data[0].get("id") if inserted.data else None,
        "message": messages.get(data.command, "Manual command queued."),
        "state": state,
    }


@app.get("/devices/{device_id}/manual-command")
def get_manual_command(
    device_id: str,
    command_type: str | None = None,
):
    try:
        query = (
            supabase
            .table("device_manual_commands")
            .select("*")
            .eq("device_id", device_id)
            .eq("status", "pending")
        )

        if command_type:
            query = query.eq("command", command_type)

        result = (
            query
            .order("created_at", desc=False)
            .limit(1)
            .execute()
        )

        if not result.data:
            return {
                "success": True,
                "command": None,
            }

        return {
            "success": True,
            "command": result.data[0],
        }

    except Exception as e:
        print("[API] Manual command error:", repr(e))

        return {
            "success": False,
            "command": None,
            "error": str(e),
        }


class ManualCommandAck(BaseModel):
    status: str = Field(pattern="^(completed|failed)$")
    message: str | None = None
    state: dict = Field(default_factory=dict)
    capture_url: str | None = None


@app.patch("/devices/{device_id}/manual-command/{command_id}")
def acknowledge_manual_command(
    device_id: str,
    command_id: str,
    data: ManualCommandAck
):
    try:

        # Store result information inside the existing
        # JSON 'response' column.
        response_data = {
            "message": data.message,
            "capture_url": data.capture_url,
        }

        update_data = {
            "status": data.status,
            "response": response_data,
        }

        # Store error separately when command fails.
        if data.status == "failed":
            update_data["error_message"] = data.message

        updated = (
            supabase
            .table("device_manual_commands")
            .update(update_data)
            .eq("id", command_id)
            .eq("device_id", device_id)
            .execute()
        )

        if not updated.data:
            raise HTTPException(
                status_code=404,
                detail="Command not found"
            )

        # Update manual state only when state was supplied.
        if data.state:

            existing = get_manual_state_row(
                device_id
            )

            merged = default_manual_state()

            if existing:
                merged.update({
                    key: existing.get(key)
                    for key in merged
                    if existing.get(key) is not None
                })

            merged.update({
                key: value
                for key, value in data.state.items()
                if key in merged
            })

            supabase.table(
                "device_manual_state"
            ).upsert({
                "device_id": device_id,
                **merged
            }).execute()

        return {
            "success": True,
            "status": data.status,
            "capture_url": data.capture_url,
            "state": {
                **default_manual_state(),
                **(get_manual_state_row(device_id) or {})
            },
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            "[API] Manual command acknowledgement error:",
            repr(exc)
        )

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )


@app.get("/devices/{device_id}/manual-command/{command_id}")
def get_manual_command_status(
    device_id: str,
    command_id: int
):
    try:
        response = (
            supabase
            .table("device_manual_commands")
            .select("*")
            .eq("device_id", device_id)
            .eq("id", command_id)
            .limit(1)
            .execute()
        )

        if not response.data:
            raise HTTPException(
                status_code=404,
                detail="Manual command not found"
            )

        return {
            "success": True,
            "command": response.data[0]
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            "Manual command status error:",
            repr(exc)
        )

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc


# ============================================================
# RASPBERRY PI DEVICE IMAGE PROCESSING
# ============================================================

class DeviceImageRequest(BaseModel):
    device_id: str = Field(min_length=1, max_length=100)
    storage_path: str = Field(min_length=1, max_length=500)


@app.post("/device/image")
def device_image(data: DeviceImageRequest):

    source_claimed = False

    try:
        parts = data.storage_path.split("/")
        if (not is_original_image(data.storage_path)
                or any(part in ("", ".", "..") or "\\" in part or ":" in part for part in parts)
                or parts[1] != data.device_id
                or not (len(parts) == 4 or (len(parts) == 5 and parts[2] == "developer"))):
            raise HTTPException(status_code=400, detail="Invalid device image storage path")
        # Reserve before waking the worker, so this synchronous request keeps its
        # existing response behavior rather than racing its own notification.
        source_claimed = claim_processing_source(data.storage_path)
        if not source_claimed and data.storage_path not in processed_supabase:
            raise HTTPException(status_code=409, detail="Image is already being processed.")
        # Persist before network operations; an endpoint failure remains recoverable.
        enqueue_processing_source(data.storage_path)
        device_response = (
            supabase
            .table("devices")
            .select("device_id")
            .eq("device_id", data.device_id)
            .limit(1)
            .execute()
        )

        if not device_response.data:

            supabase.table("devices").insert({
                "device_id": data.device_id
            }).execute()

            print("=" * 60)
            print("NEW DEVICE REGISTERED")
            print("Device :", data.device_id)
            print("=" * 60)

        source_url = public_url(
            data.storage_path
        )

        existing = (
            image_supabase
            .table("detections")
            .select("*")
            .eq("device_id", data.device_id)
            .eq("original_image_url", source_url)
            .limit(1)
            .execute()
        )

        if existing.data and detection_completed(existing.data[0]):
            mark_source_processed(data.storage_path)
            existing_detection = existing.data[0]

            return {
                "success": True,
                "duplicate": True,
                "device_id": data.device_id,
                "storage_path": data.storage_path,
                "count": existing_detection.get("insect_count", 0),
                "confidence": existing_detection.get(
                    "average_confidence", 0
                ),
                "processing_time_ms": existing_detection.get(
                    "processing_time_ms", 0
                ),
                "result_image_url": existing_detection.get(
                    "result_image_url"
                ),
                "captured_at": existing_detection.get(
                    "captured_at"
                ),
                "message": "Image already processed"
            }

        if not source_claimed:
            raise HTTPException(status_code=409, detail="Image is already processed locally.")
        detection, result_url = process_image(data.storage_path)
        clear_worker_failure(data.storage_path)
        captured_at = parse_capture_time(data.storage_path)

        return {
            "success": True,
            "duplicate": False,
            "device_id": data.device_id,
            "storage_path": data.storage_path,
            "count": detection["count"],
            "confidence": detection["confidence"],
            "processing_time_ms": detection[
                "processing_time_ms"
            ],
            "result_image_url": result_url,
            "captured_at": captured_at
        }

    except HTTPException:
        raise

    except Exception as error:
        if source_claimed:
            record_worker_failure(data.storage_path)
        print(
            "Device image processing failed:",
            repr(error)
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) from error

    finally:
        # Permanent originals/results and detection checkpoints serve retries.
        if source_claimed:
            release_processing_source(data.storage_path)


# ============================================================
# START WORKER
# ============================================================

@app.on_event("startup")
def startup_event():
    global image_worker_thread
    if image_worker_thread is not None and image_worker_thread.is_alive():
        return
    if ENABLE_OPENCV_DETECTION:
        try:
            (
                image_supabase.table("detections")
                .select("detection_mode,unverified_candidate_count")
                .limit(0)
                .execute()
            )
        except Exception as error:
            raise RuntimeError(
                "OpenCV mode requires the reviewed migration "
                "20261202_detection_mode_columns.sql to be applied to "
                "public.detections."
            ) from error
    image_worker_stop.clear()

    try:
        thumbnail_uploader.start()
    except Exception as error:
        print("Thumbnail worker unavailable; image workflow continues:", type(error).__name__)

    print()
    print(
        "Starting Supabase background worker..."
    )

    image_worker_thread = threading.Thread(
        target=supabase_worker,
        name="pending-image-worker",
        daemon=True
    )

    image_worker_thread.start()

    print(
        "Supabase background worker started."
    )


@app.on_event("shutdown")
def shutdown_image_worker():
    image_worker_stop.set()
    processing_jobs.wake.set()
    if image_worker_thread is not None:
        image_worker_thread.join(timeout=5)


# Isolated read-only database log worker; existing startup worker is unchanged.
@app.on_event("startup")
def startup_system_log_sync():
    start_log_sync(supabase, UPLOAD_DIR)


@app.on_event("shutdown")
def shutdown_system_log_sync():
    stop_log_sync()


@app.on_event("shutdown")
def shutdown_image_thumbnails():
    thumbnail_uploader.stop()
