"""Local processing checkpoints; no database schema or remote queue required."""
import hashlib
import json
import os
import threading
from pathlib import Path


class ProcessingJobs:
    def __init__(self, root):
        self.root = Path(root)
        self.lock = threading.RLock()
        self.wake = threading.Event()

    def _path(self, source):
        return self.root / (hashlib.sha256(source.encode()).hexdigest() + '.json')

    def get(self, source):
        with self.lock:
            path = self._path(source)
            return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}

    def update(self, source, **changes):
        with self.lock:
            job = self.get(source)
            job.update(changes, source_path=source)
            self.root.mkdir(parents=True, exist_ok=True)
            path = self._path(source)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(job), encoding='utf-8')
            os.replace(temporary, path)
            return job

    def enqueue(self, source):
        with self.lock:
            if not self._path(source).exists():
                self.update(source)
        self.wake.set()

    def complete(self, source):
        with self.lock:
            self._path(source).unlink(missing_ok=True)

    def pending(self):
        with self.lock:
            jobs = []
            for path in self.root.glob('*.json'):
                # Preserve unreadable checkpoints for inspection, not silent deletion.
                try:
                    jobs.append(json.loads(path.read_text(encoding='utf-8')))
                except (OSError, ValueError) as error:
                    print('Cannot read image processing checkpoint:', path, repr(error))
            return jobs
