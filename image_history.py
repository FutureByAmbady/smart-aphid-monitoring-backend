"""Read-only image history. Never creates detections or runs hardware controls."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response
import hashlib
import json
from collections import OrderedDict
from copy import deepcopy
import threading
import time


# Fixed read-only generated assets root; never accept a root or filename from config/query.
THUMBNAIL_ROOT = Path(__file__).resolve().parents[1] / 'docs/image-migration/generated-thumbnails/thumbnails/v1'
MANUAL_ANNOTATIONS_DIR = Path(__file__).resolve().parent / 'manual_annotations'


def get_manual_annotation(detection_id):
    """Retrieve verified manual annotation if available as local JSON."""
    if detection_id is None:
        return None
    try:
        # Ignore synthetic storage IDs (e.g., "storage:...")
        if isinstance(detection_id, str) and not detection_id.isdigit():
            return None
        file_path = MANUAL_ANNOTATIONS_DIR / f"{detection_id}.json"
        if not file_path.is_file():
            return None
        data = json.loads(file_path.read_text(encoding='utf-8'))
        if isinstance(data, dict) and data.get('verified', False):
            return data
    except Exception:
        return None
    return None


class ImageHistoryStore:
    def __init__(self, client, bucket, parse_capture_time):
        self.client, self.bucket, self.parse_capture_time = client, bucket, parse_capture_time
        self._cache = OrderedDict()
        self._inventory = None
        self._inventory_expires = 0
        self._recovery_cache = OrderedDict()
        self._inventory_truncated = False
        self._recovery_truncated = False
        self.cache_ttl = 60
        self.inventory_ttl = 3600
        self.max_cache_entries = 32
        self._lock = threading.Lock()

    def invalidate_cache(self):
        """Invalidate history cache when manual annotations change."""
        with self._lock:
            self._cache.clear()
            self._recovery_cache.clear()

    def _objects(self):
        storage = self.client.storage.from_(self.bucket)
        pending = ['aphid_monitoring']
        files = set()
        calls = 0
        self._inventory_truncated = False
        while pending:
            prefix = pending.pop()
            offset = 0
            while True:
                if calls >= 100 or len(files) >= 10000:
                    self._inventory_truncated = True
                    return files
                calls += 1
                page = storage.list(prefix, {'limit': 1000, 'offset': offset, 'sortBy': {'column': 'name', 'order': 'asc'}})
                for entry in page:
                    name = entry.get('name')
                    if not name or '/' in name or name in ('.', '..'):
                        continue
                    path = prefix + '/' + name
                    if entry.get('id') is None and entry.get('metadata') is None:
                        pending.append(path)
                    else:
                        if len(files) >= 10000:
                            self._inventory_truncated = True
                            return files
                        files.add(path)
                if len(page) < 1000:
                    break
                offset += len(page)
        return files

    def _path(self, url):
        if not url:
            return None
        marker = '/storage/v1/object/public/' + self.bucket + '/'
        path = unquote(urlsplit(url).path)
        return path.split(marker, 1)[1] if marker in path else None

    def _thumbnail(self, url):
        path = self._path(url)
        if not path:
            return None
        # Derive additive variants; never change or overwrite the original object.
        base = url.split('/storage/v1/object/public/' + self.bucket + '/', 1)[0]
        from urllib.parse import quote
        return base + '/storage/v1/object/public/' + self.bucket + '/thumbnails/v2/' + quote(str(PurePosixPath(path).with_suffix('.jpg')), safe='/')

    def _query(self, device_id, start_date, end_date, count=None):
        query = self.client.table('detections').select(
            'id,device_id,captured_at,original_image_url,result_image_url,insect_count,average_confidence,processing_time_ms',
            **({'count': count} if count else {}))
        if device_id:
            query = query.eq('device_id', device_id)
        india = timezone(timedelta(hours=5, minutes=30))
        if start_date:
            query = query.gte('captured_at', datetime.combine(start_date, datetime.min.time(), india).isoformat())
        if end_date:
            query = query.lt('captured_at', datetime.combine(end_date + timedelta(days=1), datetime.min.time(), india).isoformat())
        return query.order('captured_at', desc=True).order('id', desc=True)

    def _read(self, device_id=None, start_date=None, end_date=None):
        records = []
        offset = 0
        self._recovery_truncated = False
        while True:
            response = self._query(device_id, start_date, end_date).range(offset, offset + 999).execute()
            page = response.data or []
            records.extend(page)
            if len(page) < 1000:
                break
            offset += len(page)
            if offset >= 5000:
                self._recovery_truncated = True
                break
        if self._inventory is None or time.monotonic() >= self._inventory_expires:
            self._inventory = self._objects()
            self._inventory_expires = time.monotonic() + self.inventory_ttl
        files = self._inventory
        represented = {self._path(row.get('original_image_url')) for row in records}
        storage = self.client.storage.from_(self.bucket)
        for path in sorted(files):
            source = PurePosixPath(path)
            parts = source.parts
            if len(parts) < 4 or not parts[1].startswith('PI5-') or source.suffix.lower() not in ('.jpg', '.jpeg', '.png') or source.stem.endswith('_result') or path in represented:
                continue
            result_path = str(source.with_name(source.stem + '_result.jpg'))
            try:
                captured = self.parse_capture_time(path)
                if hasattr(captured, 'isoformat'):
                    captured = captured.isoformat()
            except (ValueError, TypeError, IndexError):
                captured = None
            if device_id and parts[1] != device_id:
                continue
            if start_date or end_date:
                try:
                    day = datetime.fromisoformat(str(captured).replace('Z', '+00:00')).astimezone(timezone(timedelta(hours=5, minutes=30))).date()
                except (ValueError, TypeError):
                    continue
                if (start_date and day < start_date) or (end_date and day > end_date):
                    continue
            records.append({
                'id': 'storage:' + path,  # UI identity only; never inserted into the database.
                'device_id': parts[1], 'captured_at': captured,
                'original_image_url': storage.get_public_url(path),
                'result_image_url': storage.get_public_url(result_path) if result_path in files else None,
                'insect_count': None, 'average_confidence': None, 'processing_time_ms': None,
                'storage_path': path, 'record_source': 'storage',
                'processing_status': 'Detection metadata unavailable',
            })
        def timestamp(row):
            try:
                return datetime.fromisoformat(str(row.get('captured_at')).replace('Z', '+00:00')).timestamp()
            except (ValueError, TypeError):
                return float('-inf')
        records.sort(key=timestamp, reverse=True)
        return records

    def history(self, device_id=None, start_date=None, end_date=None, offset=0, limit=50, include_storage=False):
        if start_date and end_date and start_date > end_date:
            raise HTTPException(422, 'Start date must be on or before end date.')
        if end_date == date.max:
            raise HTTPException(422, 'End date is outside the supported range.')
        key = (device_id, start_date, end_date, offset, limit, include_storage)
        # Serializes cache misses, coalescing simultaneous identical polls. TTL and LRU
        # bound retained metadata; no Storage listing occurs on the normal DB path.
        with self._lock:
            now = time.monotonic()
            cached = self._cache.get(key)
            if cached and cached[0] > now:
                self._cache.move_to_end(key)
                return deepcopy(cached[1])
            if include_storage:
                recovery_key = (device_id, start_date, end_date)
                recovery = self._recovery_cache.get(recovery_key)
                if recovery and recovery[0] > now:
                    records, recovery_partial = recovery[1], recovery[2]
                    self._recovery_cache.move_to_end(recovery_key)
                else:
                    records = self._read(device_id, start_date, end_date)
                    recovery_partial = self._recovery_truncated or self._inventory_truncated
                    self._recovery_cache[recovery_key] = (time.monotonic() + self.inventory_ttl, records, recovery_partial)
                    self._recovery_cache.move_to_end(recovery_key)
                    while len(self._recovery_cache) > 4:
                        self._recovery_cache.popitem(last=False)
                total = len(records)
                rows = records[offset:offset + limit]
            else:
                response = self._query(device_id, start_date, end_date, 'exact').range(offset, offset + limit - 1).execute()
                rows = response.data or []
                total = getattr(response, 'count', None)

            # Build row copies and merge verified manual annotations when present
            merged_rows = []
            for row in rows:
                row_copy = dict(row, thumbnail_url=self._thumbnail(row.get('original_image_url')),
                                result_thumbnail_url=self._thumbnail(row.get('result_image_url')))

                # Preserve the original AI count in ai_insect_count
                row_copy['ai_insect_count'] = row.get('insect_count')

                # Check for locally saved manual verified annotation
                annotation = get_manual_annotation(row.get('id'))
                if annotation and annotation.get('verified') and 'manual_count' in annotation:
                    # Keep existing insect_count as displayed count, using manual count when verified
                    row_copy['manual_count'] = annotation['manual_count']
                    row_copy['is_verified'] = True
                    row_copy['insect_count'] = annotation['manual_count']
                else:
                    row_copy['manual_count'] = None
                    row_copy['is_verified'] = False

                merged_rows.append(row_copy)
            rows = merged_rows

            result = {'success': True, 'detections': rows, 'total': total, 'offset': offset, 'limit': limit,
                      'has_more': offset + len(rows) < total if total is not None else len(rows) == limit,
                      'source': 'detections_and_storage' if include_storage else 'detections',
                      'storage_discovery': include_storage, 'recovery_partial': recovery_partial if include_storage else False,
                      'recovery_note': 'Recovery inventory is cached for up to one hour; limited to 5000 detection rows, 10000 storage objects and 100 listing calls.' if include_storage else None,
                      'timezone': 'Asia/Kolkata'}
            self._cache[key] = (time.monotonic() + self.cache_ttl, result)
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_cache_entries:
                self._cache.popitem(last=False)
            return deepcopy(result)


def create_image_history_router(store):
    router = APIRouter()

    @router.get('/images/thumbnails/{path:path}', name='image_thumbnail')
    def image_thumbnail(path: str, request: Request):
        # Windows drive/UNC/backslash paths and traversal must never reach the filesystem.
        parts = path.split('/')
        if (not parts or parts[0] != 'aphid_monitoring' or
                any(part in ('', '.', '..') or ':' in part or '\\' in part or '\x00' in part for part in parts) or
                PurePosixPath(path).suffix.lower() != '.jpg'):
            raise HTTPException(404, 'Thumbnail unavailable.')
        try:
            root = THUMBNAIL_ROOT.resolve(strict=True)
            candidate = root.joinpath(*parts).resolve(strict=True)
            if not candidate.is_relative_to(root) or not candidate.is_file():
                raise HTTPException(404, 'Thumbnail unavailable.')
            data = candidate.read_bytes()
        except (OSError, RuntimeError, ValueError):
            raise HTTPException(404, 'Thumbnail unavailable.') from None
        etag = '"' + hashlib.sha256(data).hexdigest() + '"'
        headers = {'Cache-Control': 'public, max-age=31536000, immutable', 'ETag': etag,
                   'X-Content-Type-Options': 'nosniff'}
        # Content-derived ETags permit conditional cache reuse without a body.
        tags = request.headers.get('if-none-match', '').split(',')
        if any(tag.strip().removeprefix('W/') in (etag, '*') for tag in tags):
            return Response(status_code=304, headers=headers)
        return Response(content=data, media_type='image/jpeg', headers=headers)

    @router.get('/images/history')
    def history(request: Request, device_id: str | None = Query(None, min_length=1, max_length=128),
                start_date: date | None = None, end_date: date | None = None,
                offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100),
                include_storage: bool = False):
        try:
            result = store.history(device_id, start_date, end_date, offset, limit, include_storage)
            # Main local app serves generated bytes from this backend. No automatic
            # remote/original fallback when a variant has not yet been generated.
            from urllib.parse import quote
            for row in result['detections']:
                for key in ('thumbnail_url', 'result_thumbnail_url'):
                    canonical = row.get(key)
                    if canonical and '/thumbnails/v2/' in canonical:
                        path = unquote(canonical.split('/thumbnails/v2/', 1)[1])
                        row[key] = str(request.url_for('image_thumbnail', path=quote(path, safe='/')))
            return result
        except HTTPException:
            raise
        except Exception:
            # Never return SDK exceptions or credentials to the browser.
            raise HTTPException(503, 'Image history is temporarily unavailable.') from None

    return router
