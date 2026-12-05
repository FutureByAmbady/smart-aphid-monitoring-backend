"""Read-only primary-first wind history; never participates in physical control or workers."""
from datetime import date, datetime, time, timedelta, timezone
import os
import httpx
from fastapi import APIRouter, HTTPException, Query
from wind_timeline import combined_wind_page

INDIA_TZ = timezone(timedelta(hours=5, minutes=30))
COLUMNS = ('id', 'device_id', 'recorded_at', 'created_at', 'wind_direction', 'wind_angle',
           'previous_position', 'target_position', 'motor_direction', 'movement',
           'required_pulses', 'actual_pulses', 'final_position', 'status',
           'battery_percent', 'battery_voltage')


class WindHistoryStore:
    def __init__(self, url=None, key=None, transport=None):
        self.url = (url if url is not None else os.getenv('WIND_SUPABASE_URL', '')).rstrip('/')
        self.key = key if key is not None else os.getenv('WIND_SUPABASE_SECRET_KEY', '')
        self.transport = transport

    def query(self, params, table="wind_data"):
        if not self.url or not self.key:
            raise HTTPException(503, 'Wind history is not configured on this server.')
        try:
            # Modern sb_secret keys are API keys, not JWT Bearer tokens.
            with httpx.Client(timeout=15, transport=self.transport) as client:
                response = client.get(self.url + '/rest/v1/' + table,
                                      params=params, headers={'apikey': self.key,
                                      'Prefer': 'count=exact', 'Accept-Profile': 'public'})
            if response.status_code == 416 and response.json().get('code') == 'PGRST103':
                total_text = response.headers.get('content-range', '').split('/')[-1]
                return [], int(total_text) if total_text.isdigit() else None
            response.raise_for_status()
            rows = response.json()
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                raise ValueError('Unexpected response')
            total_text = response.headers.get('content-range', '').split('/')[-1]
            total = int(total_text) if total_text.isdigit() else None
            return rows, total
        except (httpx.HTTPError, ValueError, TypeError):
            # Do not expose credentials, request headers, or upstream response bodies.
            raise HTTPException(503, 'Wind data history is temporarily unavailable.') from None

    def history(self, device_id=None, start_date=None, end_date=None, offset=0, limit=24):
        if start_date and end_date and start_date > end_date:
            raise HTTPException(422, 'Start date must be on or before end date.')
        start = datetime.combine(start_date, time.min, INDIA_TZ) if start_date else None
        try:
            end = datetime.combine(end_date + timedelta(days=1), time.min, INDIA_TZ) if end_date else None
        except OverflowError:
            raise HTTPException(422, 'End date is outside the supported range.') from None
        if start and end and (end - start).days > 366:
            raise HTTPException(422, 'Wind date range must not exceed 366 days.')
        def load(table, raw_offset, page_size, columns, device, first, last):
            params = [('select', ','.join(key for key in COLUMNS if key != 'created_at')), ('order', 'recorded_at.desc.nullslast,id.desc'),
                      ('offset', str(raw_offset)), ('limit', str(page_size))]
            if device:
                params.append(('device_id', 'eq.' + device))
            if first:
                params.append(('recorded_at', 'gte.' + first.isoformat()))
            if last:
                params.append(('recorded_at', 'lt.' + last.isoformat()))
            rows, _ = self.query(params, table)
            return rows
        # Configuration errors remain explicit, rather than looking like empty data.
        if not self.url or not self.key:
            raise HTTPException(503, 'Wind history is not configured on this server.')
        result = combined_wind_page(load, device_id, start, end, offset, limit, COLUMNS)
        if result['partial'] and not result['rows']:
            raise HTTPException(503, 'Wind history is temporarily unavailable.')
        history = [{**{key: row.get(key) for key in COLUMNS},
                    **{key: row[key] for key in ('source', 'source_label', 'record_kind', 'period_start')},
                    **({'priority_unverified': True} if row.get('priority_unverified') else {})}
                   for row in result['rows']]
        return {'success': True, 'device_id': device_id, 'source': 'wind_data',
                'sources': result['sources'], 'history': history, 'history_total': None,
                'offset': offset, 'limit': limit, 'history_has_more': result['has_more'],
                'start_date': start_date, 'end_date': end_date, 'timezone': 'Asia/Kolkata',
                'period_minutes': 60, 'timestamp_field': 'recorded_at',
                'partial': result['partial'], 'truncated': result['truncated'],
                'warnings': [result['warning']] if result['warning'] else []}

    def devices(self):
        found = set()
        for table in ('wind_data', 'wind_operation_logs'):
            offset = 0
            while True:
                rows, total = self.query([('select', 'device_id'), ('order', 'id.asc'),
                                          ('offset', str(offset)), ('limit', '1000')], table)
                found.update(row['device_id'] for row in rows if row.get('device_id'))
                offset += len(rows)
                if not rows or (total is not None and offset >= total) or (total is None and len(rows) < 1000):
                    break
        return {'devices': sorted(found), 'source': 'wind_data', 'sources': ['wind_data', 'wind_operation_logs']}


def create_wind_router(store, snapshot_metadata):
    router = APIRouter()

    @router.get('/wind/devices')
    def devices():
        return store.devices()

    @router.get('/wind/history')
    def history(device_id: str | None = Query(None, min_length=1, max_length=128),
                start_date: date | None = None, end_date: date | None = None,
                offset: int = Query(0, ge=0), limit: int = Query(24, ge=1, le=100)):
        return store.history(device_id, start_date, end_date, offset, limit)

    @router.get('/devices/{device_id}/wind')
    def snapshot(device_id: str, start_date: date | None = None, end_date: date | None = None,
                 offset: int = Query(0, ge=0), limit: int = Query(24, ge=1, le=100)):
        result = store.history(device_id, start_date, end_date, offset, limit)
        # The compass always represents latest telemetry, not a selected historical period.
        latest_rows = store.history(device_id, limit=1)['history'] if start_date or end_date or offset else result['history']
        latest = latest_rows[0] if latest_rows else None
        result.update(snapshot_metadata(device_id, latest))
        result.update({'latest': latest, 'last_known': latest})
        return result

    return router
