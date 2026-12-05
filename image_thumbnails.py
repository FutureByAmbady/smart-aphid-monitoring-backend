"""Additive thumbnails for successful image operations; no detection DB/schema writes.

Only local images supplied by successful upload/download hooks are used. Pending
JPEGs survive a restart; failed uploads retry independently of capture/detection.
"""
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path, PurePosixPath

log = logging.getLogger(__name__)


class ThumbnailUploader:
    def __init__(self, client, bucket, root):
        self.client, self.bucket, self.root = client, bucket, Path(root)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None

    def start(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self.root.mkdir(parents=True, exist_ok=True)
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="image-thumbnails", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()

    def submit(self, local_path, source_path):
        """Never propagate thumbnail errors into an original image operation."""
        try:
            import cv2
            source = PurePosixPath(str(source_path))
            if source.is_absolute() or ".." in source.parts or not source.parts or source.parts[0] == "thumbnails":
                raise ValueError("Invalid original image storage path")
            target = "thumbnails/v2/" + source.with_suffix(".jpg").as_posix()
            identity = hashlib.sha256(target.encode()).hexdigest()
            self.root.mkdir(parents=True, exist_ok=True)
            pending = self.root / (identity + ".pending.json")
            complete = self.root / (identity + ".metadata.json")
            jpeg = self.root / (identity + ".jpg")
            with self._lock:
                if pending.exists() or complete.exists():
                    return None
                image = cv2.imread(str(local_path))
                if image is None:
                    raise ValueError("Cannot read local image for thumbnail")
                height, width = image.shape[:2]
                scale = min(480 / width, 360 / height, 1)
                width, height = max(1, round(width * scale)), max(1, round(height * scale))
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 65])
                if not ok:
                    raise ValueError("Thumbnail encoding failed")
                data = encoded.tobytes()
                if len(data) > 256 * 1024:
                    raise ValueError("Thumbnail exceeds safety limit")
                storage = self.client.storage.from_(self.bucket)
                metadata = {
                    "source_path": source.as_posix(),
                    "source_url": storage.get_public_url(source.as_posix()),
                    "thumbnail_path": target,
                    "thumbnail_url": storage.get_public_url(target),
                    "width": width, "height": height, "bytes": len(data),
                }
                self._atomic(jpeg, data)
                self._atomic(pending, json.dumps({"metadata": metadata, "attempts": 0, "retry_at": 0}).encode())
            self._wake.set()
            return metadata
        except Exception:
            log.warning("Thumbnail preparation skipped; original image operation continues", exc_info=True)
            return None

    @staticmethod
    def _atomic(path, data):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, path)

    def _upload(self, path, job):
        metadata = job["metadata"]
        jpeg = path.with_name(path.name.replace(".pending.json", ".jpg"))
        storage = self.client.storage.from_(self.bucket)
        try:
            storage.upload(metadata["thumbnail_path"], jpeg.read_bytes(), {
                "content-type": "image/jpeg", "cache-control": "31536000",
                "upsert": "false", "metadata": metadata,
            })
        except Exception as exc:
            # A previous successful create may have lost its HTTP response.
            # Verify that exact object only; never list Storage or overwrite it.
            if "duplicate" not in str(exc).lower() and "409" not in str(exc):
                raise
            existing = storage.info(metadata["thumbnail_path"])
            if not existing:
                raise
        metadata["uploaded_at"] = time.time()
        complete = path.with_name(path.name.replace(".pending.json", ".metadata.json"))
        self._atomic(complete, json.dumps(metadata).encode())
        path.unlink(missing_ok=True)
        jpeg.unlink(missing_ok=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                for path in self.root.glob("*.pending.json"):
                    if self._stop.is_set():
                        break
                    job = None
                    try:
                        job = json.loads(path.read_text())
                        if job.get("retry_at", 0) > time.time():
                            continue
                        self._upload(path, job)
                    except Exception:
                        log.warning("Thumbnail upload deferred; original workflow unaffected", exc_info=True)
                        if job is not None:
                            job["attempts"] = job.get("attempts", 0) + 1
                            job["retry_at"] = time.time() + min(3600, 30 * 2 ** min(job["attempts"], 7))
                            self._atomic(path, json.dumps(job).encode())
            except Exception:
                log.warning("Thumbnail queue temporarily unavailable", exc_info=True)
            self._wake.wait(30)
            self._wake.clear()
