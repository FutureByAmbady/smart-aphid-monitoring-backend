"""Developer Mode state only; no registry, command queue or hardware access."""
import base64
import json
import os
from datetime import datetime, timezone

import httpx
from fastapi import HTTPException

DESTINATION_URL = "https://ywiaolpirxpsjvilffqv.supabase.co"


class DeveloperModeStore:
    def __init__(self):
        self.url = os.getenv("DEVELOPER_MODE_SUPABASE_URL", "").strip().rstrip("/")
        self.key = os.getenv("DEVELOPER_MODE_SUPABASE_SECRET_KEY", "").strip()

    def _headers(self):
        # Never fall back to the registry project or a browser/public key.
        if self.url != DESTINATION_URL or not self.key:
            raise HTTPException(503, "Destination Developer Mode database is not configured.")
        headers = {"apikey": self.key, "Accept-Profile": "public",
                   "Content-Profile": "public", "Prefer": "return=representation"}
        if not self.key.startswith("sb_secret_"):
            try:
                payload = self.key.split(".")[1]
                claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
                if claims.get("role") != "service_role":
                    raise ValueError("A server-side service-role key is required")
            except (IndexError, ValueError, TypeError):
                raise HTTPException(503, "Developer Mode requires a server-side secret key.") from None
            headers["Authorization"] = "Bearer " + self.key
        return headers

    def _request(self, method, device_id, values=None):
        headers = self._headers()
        try:
            with httpx.Client(timeout=15) as client:
                response = client.request(
                    method, self.url + "/rest/v1/device_developer_mode",
                    params={"device_id": "eq." + device_id,
                            "select": "device_id,developer_mode,updated_at"},
                    headers=headers, json=values,
                )
            response.raise_for_status()
            rows = response.json()
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                raise ValueError("Invalid state response")
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status in (401, 403):
                detail = "Destination Developer Mode database rejected server credentials or permissions."
            elif status == 402:
                detail = "Destination Developer Mode database is quota-restricted (HTTP 402)."
            elif status == 404:
                detail = "Destination device_developer_mode table/API is unavailable."
            else:
                detail = f"Destination Developer Mode database returned HTTP {status}."
            raise HTTPException(503, detail) from None
        except (httpx.HTTPError, ValueError, TypeError):
            raise HTTPException(503, "Destination Developer Mode database is unavailable; state is unknown.") from None
        if not rows:
            raise HTTPException(404, "Device has no destination Developer Mode state. Provision it before use.")
        if len(rows) != 1 or rows[0].get("device_id") != device_id:
            raise HTTPException(503, "Destination Developer Mode state could not be confirmed.")
        return rows[0]

    def read(self, device_id):
        row = self._request("GET", device_id)
        if type(row.get("developer_mode")) is not bool:
            # A non-2xx response is essential: legacy Pi clients coerce null to OFF.
            raise HTTPException(503, "Developer Mode has not been initialized from a confirmed Pi state. State is unknown, not OFF.")
        return row

    def update(self, device_id, enabled):
        row = self._request("PATCH", device_id, {
            "developer_mode": enabled,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        if row.get("developer_mode") is not enabled:
            raise HTTPException(503, "Destination database did not confirm the requested Developer Mode state.")
        return row
