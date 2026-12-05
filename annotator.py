import os
import json
import time
from pathlib import Path
from urllib.parse import urlsplit, unquote
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request, Response, status, Header, Query
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MANUAL_ANNOTATIONS_DIR = BASE_DIR / "manual_annotations"
MANUAL_ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"

ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD") or os.getenv("ANNOTATOR_PASSWORD") or os.getenv("DEVELOPER_MODE_PASSWORD") or "admin123"

class BoundingBox(BaseModel):
    id: Optional[str] = None
    x: float
    y: float
    w: float
    h: float
    label: Optional[str] = "aphid"

class AnnotationPayload(BaseModel):
    detection_id: int
    manual_count: int
    verified: bool = True
    boxes: List[BoundingBox] = Field(default_factory=list)
    notes: Optional[str] = ""

def verify_admin(request: Request, x_admin_password: Optional[str] = None) -> bool:
    token = (
        x_admin_password
        or request.headers.get("x-admin-password")
        or request.cookies.get("annotator_session")
        or request.query_params.get("key")
        or request.query_params.get("password")
    )
    if not token or token.strip() != ADMIN_PASSWORD:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin authentication required"
        )
    return True

def create_annotator_router(client, bucket: str, image_history_store=None):
    router = APIRouter(prefix="/internal")

    def _resolve_local_image_path(url_or_path: str, is_result: bool = False):
        if not url_or_path:
            return None
        marker = f"/storage/v1/object/public/{bucket}/"
        path_str = unquote(urlsplit(url_or_path).path)
        if marker in path_str:
            storage_path = path_str.split(marker, 1)[1]
        else:
            storage_path = url_or_path

        parts = Path(storage_path).parts
        if len(parts) >= 4 and parts[0] == "aphid_monitoring":
            device_id = parts[1]
            if len(parts) == 4:
                date_folder, filename = parts[2], parts[3]
                rel = Path(date_folder)
            elif len(parts) == 5 and parts[2] == "developer":
                date_folder, filename = parts[3], parts[4]
                rel = Path("developer") / date_folder
            else:
                return None

            if is_result or "_result" in filename:
                stem = Path(filename).stem.replace("_result", "")
                result_file = RESULT_DIR / device_id / rel / f"{stem}_result.jpg"
                if result_file.is_file():
                    return result_file
            else:
                upload_file = UPLOAD_DIR / device_id / rel / filename
                if upload_file.is_file():
                    return upload_file

        return None

    @router.get("/annotator", response_class=HTMLResponse)
    def annotator_page(request: Request):
        return HTMLResponse(content=ANNOTATOR_HTML, status_code=200)

    @router.post("/api/auth/login")
    async def login(request: Request):
        data = await request.json()
        password = data.get("password", "")
        if password.strip() == ADMIN_PASSWORD:
            response = JSONResponse(content={"success": True, "message": "Authenticated"})
            response.set_cookie(
                key="annotator_session",
                value=ADMIN_PASSWORD,
                max_age=86400 * 7,
                httponly=False,
                samesite="lax"
            )
            return response
        raise HTTPException(status_code=401, detail="Invalid password")

    @router.get("/api/auth/status")
    def auth_status(request: Request):
        try:
            verify_admin(request)
            return {"authenticated": True}
        except HTTPException:
            return {"authenticated": False}

    @router.get("/api/detections")
    def list_detections(request: Request, limit: int = Query(50, ge=1, le=100)):
        verify_admin(request)
        detections = []
        try:
            res = (
                client.table("detections")
                .select("id,device_id,captured_at,original_image_url,result_image_url,insect_count,average_confidence,processing_time_ms")
                .order("captured_at", desc=True)
                .order("id", desc=True)
                .limit(limit)
                .execute()
            )
            detections = res.data or []
        except Exception as e:
            print("Annotator: Supabase query fallback:", e)

        results = []
        for det in detections:
            det_id = det.get("id")
            annotation_file = MANUAL_ANNOTATIONS_DIR / f"{det_id}.json"
            has_annotation = annotation_file.is_file()
            verified = False
            manual_count = None
            if has_annotation:
                try:
                    ann = json.loads(annotation_file.read_text(encoding="utf-8"))
                    verified = bool(ann.get("verified", False))
                    manual_count = ann.get("manual_count")
                except Exception:
                    pass

            results.append({
                "id": det_id,
                "device_id": det.get("device_id"),
                "captured_at": det.get("captured_at"),
                "original_image_url": det.get("original_image_url"),
                "result_image_url": det.get("result_image_url"),
                "ai_insect_count": det.get("insect_count"),
                "insect_count": manual_count if verified and manual_count is not None else det.get("insect_count"),
                "has_annotation": has_annotation,
                "is_verified": verified,
                "manual_count": manual_count,
            })

        return {"success": True, "detections": results}

    @router.get("/api/detections/{detection_id}")
    def get_detection(detection_id: int, request: Request):
        verify_admin(request)
        det = None
        try:
            res = (
                client.table("detections")
                .select("id,device_id,captured_at,original_image_url,result_image_url,insect_count,average_confidence,processing_time_ms")
                .eq("id", detection_id)
                .limit(1)
                .execute()
            )
            if res.data:
                det = res.data[0]
        except Exception as e:
            print("Annotator: single detection query error:", e)

        if not det:
            det = {
                "id": detection_id,
                "device_id": "Unknown",
                "captured_at": None,
                "original_image_url": None,
                "result_image_url": None,
                "insect_count": None
            }

        annotation_file = MANUAL_ANNOTATIONS_DIR / f"{detection_id}.json"
        annotation_data = None
        if annotation_file.is_file():
            try:
                annotation_data = json.loads(annotation_file.read_text(encoding="utf-8"))
            except Exception:
                annotation_data = None

        return {
            "success": True,
            "detection": det,
            "annotation": annotation_data
        }

    @router.get("/api/image-file")
    def get_image_file(
        request: Request,
        detection_id: Optional[int] = Query(None),
        kind: str = Query("original", pattern="^(original|result)$"),
        url: Optional[str] = Query(None)
    ):
        verify_admin(request)
        target_url = url
        if not target_url and detection_id:
            try:
                res = (
                    client.table("detections")
                    .select("original_image_url,result_image_url")
                    .eq("id", detection_id)
                    .limit(1)
                    .execute()
                )
                if res.data:
                    row = res.data[0]
                    target_url = row.get("result_image_url") if kind == "result" else row.get("original_image_url")
            except Exception as e:
                print("Error looking up image URL:", e)

        if not target_url:
            raise HTTPException(status_code=404, detail="Image URL not found")

        local_path = _resolve_local_image_path(target_url, is_result=(kind == "result"))
        if local_path and local_path.is_file():
            return FileResponse(path=str(local_path), media_type="image/jpeg")

        marker = f"/storage/v1/object/public/{bucket}/"
        path_str = unquote(urlsplit(target_url).path)
        if marker in path_str:
            storage_path = path_str.split(marker, 1)[1]
            try:
                data = client.storage.from_(bucket).download(storage_path)
                return Response(content=data, media_type="image/jpeg")
            except Exception as e:
                print("Supabase storage download failed:", e)

        raise HTTPException(status_code=404, detail="Image could not be retrieved")

    @router.post("/api/annotations/{detection_id}")
    def save_annotation(detection_id: int, payload: AnnotationPayload, request: Request):
        verify_admin(request)
        if payload.detection_id != detection_id:
            raise HTTPException(status_code=400, detail="Path ID does not match body detection_id")

        boxes_list = [(box.model_dump() if hasattr(box, "model_dump") else box.dict()) for box in payload.boxes]
        manual_count = len(boxes_list)

        annotation_data = {
            "detection_id": detection_id,
            "manual_count": manual_count,
            "verified": bool(payload.verified),
            "boxes": boxes_list,
            "notes": payload.notes or "",
            "updated_at": datetime.now(timezone.utc).isoformat()
        }

        file_path = MANUAL_ANNOTATIONS_DIR / f"{detection_id}.json"
        temp_path = file_path.with_suffix(".tmp")
        try:
            temp_path.write_text(json.dumps(annotation_data, indent=2), encoding="utf-8")
            os.replace(temp_path, file_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

        if image_history_store and hasattr(image_history_store, "invalidate_cache"):
            image_history_store.invalidate_cache()

        return {
            "success": True,
            "detection_id": detection_id,
            "manual_count": manual_count,
            "verified": payload.verified,
            "message": f"Annotation saved successfully for detection #{detection_id}"
        }

    @router.delete("/api/annotations/{detection_id}")
    def delete_annotation(detection_id: int, request: Request):
        verify_admin(request)
        file_path = MANUAL_ANNOTATIONS_DIR / f"{detection_id}.json"
        if file_path.is_file():
            file_path.unlink()

        if image_history_store and hasattr(image_history_store, "invalidate_cache"):
            image_history_store.invalidate_cache()

        return {
            "success": True,
            "detection_id": detection_id,
            "message": f"Manual annotation for detection #{detection_id} deleted"
        }

    return router

ANNOTATOR_HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Aphid Monitoring &bull; Manual Annotation Tool</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-border: #334155;
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --emerald: #10b981;
      --emerald-dark: #059669;
      --emerald-light: #d1fae5;
      --accent: #38bdf8;
      --danger: #ef4444;
      --warning: #f59e0b;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      flex-direction: column;
      height: 100vh;
      overflow: hidden;
    }
    header {
      background: var(--panel);
      border-bottom: 1px solid var(--panel-border);
      padding: 10px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-shrink: 0;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 16px;
      letter-spacing: -0.02em;
    }
    .brand span.badge {
      background: rgba(16, 185, 129, 0.15);
      color: var(--emerald);
      border: 1px solid rgba(16, 185, 129, 0.3);
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      text-transform: uppercase;
      font-weight: 600;
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .app-body {
      display: flex;
      flex: 1;
      overflow: hidden;
    }
    .sidebar {
      width: 320px;
      background: var(--panel);
      border-right: 1px solid var(--panel-border);
      display: flex;
      flex-direction: column;
      flex-shrink: 0;
    }
    .sidebar-header {
      padding: 14px 16px;
      border-bottom: 1px solid var(--panel-border);
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .sidebar-title {
      font-size: 13px;
      font-weight: 600;
      text-transform: uppercase;
      color: var(--text-muted);
      letter-spacing: 0.05em;
    }
    .detection-list {
      flex: 1;
      overflow-y: auto;
      padding: 8px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .detection-item {
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid transparent;
      background: rgba(255, 255, 255, 0.03);
      cursor: pointer;
      transition: all 0.15s ease;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .detection-item:hover {
      background: rgba(255, 255, 255, 0.08);
      border-color: var(--panel-border);
    }
    .detection-item.active {
      background: rgba(16, 185, 129, 0.15);
      border-color: var(--emerald);
    }
    .detection-item-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .det-id {
      font-weight: 700;
      font-size: 14px;
      color: #fff;
    }
    .det-time {
      font-size: 11px;
      color: var(--text-muted);
    }
    .det-count-badge {
      font-size: 11px;
      font-weight: 600;
      padding: 2px 6px;
      border-radius: 6px;
      background: rgba(255, 255, 255, 0.1);
      color: var(--text);
    }
    .det-count-badge.verified {
      background: var(--emerald);
      color: #064e3b;
      font-weight: 700;
    }
    .workspace {
      flex: 1;
      display: flex;
      flex-direction: column;
      background: #090d16;
      position: relative;
      overflow: hidden;
    }
    .toolbar {
      background: var(--panel);
      border-bottom: 1px solid var(--panel-border);
      padding: 8px 16px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .tool-group {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    button.btn {
      background: rgba(255, 255, 255, 0.08);
      color: var(--text);
      border: 1px solid var(--panel-border);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.15s ease;
    }
    button.btn:hover {
      background: rgba(255, 255, 255, 0.15);
      border-color: var(--text-muted);
    }
    button.btn.active {
      background: var(--emerald);
      color: #064e3b;
      border-color: var(--emerald-dark);
    }
    button.btn-primary {
      background: var(--emerald);
      color: #064e3b;
      border-color: var(--emerald-dark);
      font-weight: 700;
    }
    button.btn-primary:hover {
      background: #059669;
      color: #fff;
    }
    button.btn-danger {
      background: rgba(239, 68, 68, 0.15);
      color: var(--danger);
      border-color: rgba(239, 68, 68, 0.3);
    }
    button.btn-danger:hover {
      background: var(--danger);
      color: #fff;
    }
    .canvas-container {
      flex: 1;
      position: relative;
      overflow: hidden;
      cursor: crosshair;
      user-select: none;
    }
    canvas#annotationCanvas {
      position: absolute;
      top: 0;
      left: 0;
      touch-action: none;
    }
    .info-footer {
      background: var(--panel);
      border-top: 1px solid var(--panel-border);
      padding: 10px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      font-size: 13px;
    }
    .counts-summary {
      display: flex;
      align-items: center;
      gap: 20px;
    }
    .count-card {
      display: flex;
      flex-direction: column;
    }
    .count-label {
      font-size: 11px;
      text-transform: uppercase;
      color: var(--text-muted);
      font-weight: 600;
    }
    .count-value {
      font-size: 18px;
      font-weight: 800;
      color: #fff;
    }
    .count-value.verified {
      color: var(--emerald);
    }
    .modal-overlay {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.85);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 9999;
    }
    .modal-card {
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 12px;
      padding: 24px;
      width: 100%;
      max-width: 380px;
      box-shadow: 0 20px 25px -5px rgba(0,0,0,0.5);
    }
    .modal-title {
      font-size: 18px;
      font-weight: 700;
      margin-bottom: 8px;
      color: #fff;
    }
    .modal-sub {
      font-size: 13px;
      color: var(--text-muted);
      margin-bottom: 20px;
      line-height: 1.4;
    }
    input.text-input {
      width: 100%;
      background: #0f172a;
      border: 1px solid var(--panel-border);
      color: #fff;
      padding: 10px 12px;
      border-radius: 6px;
      font-size: 14px;
      margin-bottom: 16px;
      outline: none;
    }
    input.text-input:focus {
      border-color: var(--emerald);
    }
    .toast {
      position: fixed;
      bottom: 60px;
      right: 24px;
      background: #064e3b;
      color: #ecfdf5;
      border: 1px solid var(--emerald);
      padding: 10px 18px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
      box-shadow: 0 10px 15px -3px rgba(0,0,0,0.4);
      display: none;
      z-index: 999;
      animation: fadeIn 0.2s ease;
    }
    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(10px); }
      to { opacity: 1; transform: translateY(0); }
    }
  </style>
</head>
<body>

  <!-- ADMIN AUTH MODAL -->
  <div class="modal-overlay" id="authModal">
    <div class="modal-card">
      <h3 class="modal-title">Admin Access Required</h3>
      <p class="modal-sub">Please enter the administrator password to access the private Manual Aphid Annotation Tool.</p>
      <input type="password" id="adminPasswordInput" class="text-input" placeholder="Enter password (default: admin123)" autofocus>
      <div style="display: flex; justify-content: flex-end; gap: 8px;">
        <button class="btn btn-primary" id="loginBtn" style="padding: 10px 18px; width: 100%;">Sign In</button>
      </div>
      <p id="authError" style="color: var(--danger); font-size: 12px; margin-top: 10px; display: none;">Invalid password. Please try again.</p>
    </div>
  </div>

  <!-- TOAST NOTIFICATION -->
  <div class="toast" id="toastMessage"></div>

  <!-- HEADER -->
  <header>
    <div class="brand">
      <span>Aphid Monitoring System</span>
      <span class="badge">Internal Annotator</span>
    </div>
    <div class="header-actions">
      <span id="authStatusText" style="font-size: 12px; color: var(--emerald);">Admin Authenticated</span>
      <button class="btn" id="logoutBtn" style="padding: 4px 10px; font-size: 11px;">Logout</button>
    </div>
  </header>

  <div class="app-body">
    <!-- SIDEBAR: DETECTION LIST -->
    <aside class="sidebar">
      <div class="sidebar-header">
        <span class="sidebar-title">Captured Images</span>
        <button class="btn" id="refreshListBtn" title="Refresh detection list" style="padding: 4px 8px;">&#x21bb;</button>
      </div>
      <div class="detection-list" id="detectionList">
        <div style="padding: 20px; text-align: center; color: var(--text-muted); font-size: 13px;">Loading detections...</div>
      </div>
    </aside>

    <!-- WORKSPACE -->
    <main class="workspace">
      <!-- TOOLBAR -->
      <div class="toolbar">
        <div class="tool-group">
          <button class="btn active" id="modeDrawBtn" title="Draw bounding box (Click and drag)">[+] Draw Box</button>
          <button class="btn" id="modeSelectBtn" title="Select, Move, and Resize box (Click box)">[&#x2194;] Select / Resize</button>
          <button class="btn" id="modePanBtn" title="Pan image (Click and drag)">[&#x270B;] Pan</button>
          <div style="width: 1px; height: 20px; background: var(--panel-border); margin: 0 4px;"></div>
          <button class="btn btn-danger" id="deleteBoxBtn" title="Delete selected box (Del / Backspace)">Delete Box</button>
          <button class="btn" id="clearBoxesBtn" title="Clear all boxes">Clear All</button>
        </div>

        <div class="tool-group">
          <button class="btn" id="toggleImageKindBtn" title="Toggle between Original and AI Annotated Result">View AI Result</button>
          <div style="width: 1px; height: 20px; background: var(--panel-border); margin: 0 4px;"></div>
          <button class="btn" id="zoomOutBtn" title="Zoom Out (-)">-</button>
          <span id="zoomLabel" style="font-size: 12px; min-width: 44px; text-align: center; font-weight: 600;">100%</span>
          <button class="btn" id="zoomInBtn" title="Zoom In (+)">+</button>
          <button class="btn" id="zoomFitBtn" title="Fit to Screen">Fit</button>
        </div>
      </div>

      <!-- CANVAS CONTAINER -->
      <div class="canvas-container" id="canvasContainer">
        <canvas id="annotationCanvas"></canvas>
      </div>

      <!-- FOOTER / COUNTER SUMMARY -->
      <div class="info-footer">
        <div class="counts-summary">
          <div class="count-card">
            <span class="count-label">Detection ID</span>
            <span class="count-value" id="currentIdDisplay">#--</span>
          </div>
          <div class="count-card">
            <span class="count-label">AI Detected Count</span>
            <span class="count-value" id="aiCountDisplay">--</span>
          </div>
          <div class="count-card">
            <span class="count-label">Manual Box Count</span>
            <span class="count-value verified" id="manualCountDisplay">0</span>
          </div>
          <div class="count-card">
            <span class="count-label">Verification Status</span>
            <span id="statusBadge" style="font-size: 12px; font-weight: 700; padding: 2px 8px; border-radius: 4px; background: rgba(245, 158, 11, 0.2); color: var(--warning); margin-top: 2px;">UNVERIFIED</span>
          </div>
        </div>

        <div style="display: flex; align-items: center; gap: 10px;">
          <button class="btn btn-danger" id="unverifyBtn" style="display: none;">Unverify & Reset</button>
          <button class="btn btn-primary" id="saveVerifiedBtn" style="padding: 8px 18px; font-size: 13px;">Save & Mark as Verified</button>
        </div>
      </div>
    </main>
  </div>

  <script>
    let adminToken = sessionStorage.getItem("annotator_admin_key") || "";
    let detections = [];
    let currentDetection = null;
    let boxes = [];
    let selectedBoxIndex = -1;
    let resizeHandle = null;
    let imageKind = "original";
    let currentImage = new Image();
    let isImageLoaded = false;
    let currentMode = "draw";

    let scale = 1.0;
    let panX = 0;
    let panY = 0;
    let isPanning = false;
    let isDrawing = false;
    let isDraggingBox = false;
    let isResizingBox = false;
    let startX = 0, startY = 0;
    let dragStartX = 0, dragStartY = 0;

    const authModal = document.getElementById("authModal");
    const adminPasswordInput = document.getElementById("adminPasswordInput");
    const loginBtn = document.getElementById("loginBtn");
    const authError = document.getElementById("authError");
    const logoutBtn = document.getElementById("logoutBtn");
    const toast = document.getElementById("toastMessage");
    const detectionListEl = document.getElementById("detectionList");
    const refreshListBtn = document.getElementById("refreshListBtn");
    const canvasContainer = document.getElementById("canvasContainer");
    const canvas = document.getElementById("annotationCanvas");
    const ctx = canvas.getContext("2d");

    const modeDrawBtn = document.getElementById("modeDrawBtn");
    const modeSelectBtn = document.getElementById("modeSelectBtn");
    const modePanBtn = document.getElementById("modePanBtn");
    const deleteBoxBtn = document.getElementById("deleteBoxBtn");
    const clearBoxesBtn = document.getElementById("clearBoxesBtn");
    const toggleImageKindBtn = document.getElementById("toggleImageKindBtn");
    const zoomInBtn = document.getElementById("zoomInBtn");
    const zoomOutBtn = document.getElementById("zoomOutBtn");
    const zoomFitBtn = document.getElementById("zoomFitBtn");
    const zoomLabel = document.getElementById("zoomLabel");
    const saveVerifiedBtn = document.getElementById("saveVerifiedBtn");
    const unverifyBtn = document.getElementById("unverifyBtn");

    const currentIdDisplay = document.getElementById("currentIdDisplay");
    const aiCountDisplay = document.getElementById("aiCountDisplay");
    const manualCountDisplay = document.getElementById("manualCountDisplay");
    const statusBadge = document.getElementById("statusBadge");

    function showToast(msg, duration = 3000) {
      toast.textContent = msg;
      toast.style.display = "block";
      setTimeout(() => { toast.style.display = "none"; }, duration);
    }

    async function apiFetch(path, options = {}) {
      options.headers = options.headers || {};
      if (adminToken) {
        options.headers["X-Admin-Password"] = adminToken;
      }
      const res = await fetch(path, options);
      if (res.status === 401) {
        authModal.style.display = "flex";
        throw new Error("Unauthorized");
      }
      return res;
    }

    async function checkAuth() {
      try {
        const res = await apiFetch("/internal/api/auth/status");
        const data = await res.json();
        if (!data.authenticated) {
          authModal.style.display = "flex";
        } else {
          authModal.style.display = "none";
          loadDetections();
        }
      } catch {
        authModal.style.display = "flex";
      }
    }

    loginBtn.addEventListener("click", async () => {
      const pwd = adminPasswordInput.value.trim();
      if (!pwd) return;
      try {
        const res = await fetch("/internal/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ password: pwd })
        });
        if (res.ok) {
          adminToken = pwd;
          sessionStorage.setItem("annotator_admin_key", pwd);
          authModal.style.display = "none";
          authError.style.display = "none";
          loadDetections();
        } else {
          authError.style.display = "block";
        }
      } catch (e) {
        authError.style.display = "block";
      }
    });

    logoutBtn.addEventListener("click", () => {
      sessionStorage.removeItem("annotator_admin_key");
      adminToken = "";
      authModal.style.display = "flex";
    });

    adminPasswordInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") loginBtn.click();
    });

    async function loadDetections() {
      try {
        detectionListEl.innerHTML = '<div style="padding: 20px; text-align: center; color: var(--text-muted); font-size: 13px;">Loading detections...</div>';
        const res = await apiFetch("/internal/api/detections?limit=50");
        const data = await res.json();
        detections = data.detections || [];
        renderDetectionList();
        if (detections.length > 0 && !currentDetection) {
          selectDetection(detections[0].id);
        }
      } catch (err) {
        detectionListEl.innerHTML = '<div style="padding: 20px; text-align: center; color: var(--danger); font-size: 13px;">Failed to load detections.</div>';
      }
    }

    refreshListBtn.addEventListener("click", loadDetections);

    function renderDetectionList() {
      if (detections.length === 0) {
        detectionListEl.innerHTML = '<div style="padding: 20px; text-align: center; color: var(--text-muted); font-size: 13px;">No detections found.</div>';
        return;
      }
      detectionListEl.innerHTML = "";
      detections.forEach(det => {
        const item = document.createElement("div");
        item.className = "detection-item" + (currentDetection && currentDetection.id === det.id ? " active" : "");
        item.onclick = () => selectDetection(det.id);

        const row1 = document.createElement("div");
        row1.className = "detection-item-row";
        const idSpan = document.createElement("span");
        idSpan.className = "det-id";
        idSpan.textContent = `#${det.id} · ${det.device_id || "Pi"}`;

        const badge = document.createElement("span");
        badge.className = "det-count-badge" + (det.is_verified ? " verified" : "");
        badge.textContent = det.is_verified ? `Verified: ${det.manual_count}` : `AI: ${det.ai_insect_count ?? 0}`;

        row1.appendChild(idSpan);
        row1.appendChild(badge);

        const row2 = document.createElement("div");
        row2.className = "detection-item-row";
        const timeSpan = document.createElement("span");
        timeSpan.className = "det-time";
        timeSpan.textContent = det.captured_at ? new Date(det.captured_at).toLocaleString() : "Time unavailable";
        row2.appendChild(timeSpan);

        item.appendChild(row1);
        item.appendChild(row2);
        detectionListEl.appendChild(item);
      });
    }

    async function selectDetection(id) {
      try {
        const res = await apiFetch(`/internal/api/detections/${id}`);
        const data = await res.json();
        currentDetection = data.detection;
        boxes = (data.annotation && data.annotation.boxes) ? data.annotation.boxes : [];
        selectedBoxIndex = -1;

        currentIdDisplay.textContent = `#${currentDetection.id}`;
        aiCountDisplay.textContent = currentDetection.insect_count ?? "--";
        manualCountDisplay.textContent = boxes.length;

        const isVerified = data.annotation && data.annotation.verified;
        updateVerificationBadge(isVerified);

        renderDetectionList();
        loadImageForCurrentDetection();
      } catch (err) {
        console.error("Select detection error:", err);
      }
    }

    function updateVerificationBadge(isVerified) {
      if (isVerified) {
        statusBadge.textContent = "VERIFIED";
        statusBadge.style.background = "rgba(16, 185, 129, 0.2)";
        statusBadge.style.color = "var(--emerald)";
        unverifyBtn.style.display = "inline-flex";
      } else {
        statusBadge.textContent = "UNVERIFIED";
        statusBadge.style.background = "rgba(245, 158, 11, 0.2)";
        statusBadge.style.color = "var(--warning)";
        unverifyBtn.style.display = "none";
      }
    }

    function loadImageForCurrentDetection() {
      if (!currentDetection) return;
      isImageLoaded = false;
      const imageUrl = `/internal/api/image-file?detection_id=${currentDetection.id}&kind=${imageKind}`;
      currentImage = new Image();
      currentImage.crossOrigin = "anonymous";
      currentImage.onload = () => {
        isImageLoaded = true;
        resetZoomFit();
        redraw();
      };
      currentImage.onerror = () => {
        console.error("Failed to load image from proxy");
      };
      currentImage.src = imageUrl;
    }

    toggleImageKindBtn.addEventListener("click", () => {
      if (imageKind === "original") {
        imageKind = "result";
        toggleImageKindBtn.textContent = "View Original";
      } else {
        imageKind = "original";
        toggleImageKindBtn.textContent = "View AI Result";
      }
      loadImageForCurrentDetection();
    });

    function resizeCanvas() {
      const rect = canvasContainer.getBoundingClientRect();
      canvas.width = rect.width;
      canvas.height = rect.height;
      redraw();
    }
    window.addEventListener("resize", resizeCanvas);

    function resetZoomFit() {
      if (!isImageLoaded) return;
      const cw = canvas.width;
      const ch = canvas.height;
      const iw = currentImage.naturalWidth || currentImage.width;
      const ih = currentImage.naturalHeight || currentImage.height;
      if (!iw || !ih) return;

      const scaleX = (cw - 40) / iw;
      const scaleY = (ch - 40) / ih;
      scale = Math.min(scaleX, scaleY, 1.0);
      panX = (cw - iw * scale) / 2;
      panY = (ch - ih * scale) / 2;
      zoomLabel.textContent = `${Math.round(scale * 100)}%`;
      redraw();
    }

    zoomFitBtn.addEventListener("click", resetZoomFit);
    zoomInBtn.addEventListener("click", () => {
      scale = Math.min(scale * 1.25, 10.0);
      zoomLabel.textContent = `${Math.round(scale * 100)}%`;
      redraw();
    });
    zoomOutBtn.addEventListener("click", () => {
      scale = Math.max(scale / 1.25, 0.1);
      zoomLabel.textContent = `${Math.round(scale * 100)}%`;
      redraw();
    });

    function setMode(mode) {
      currentMode = mode;
      modeDrawBtn.classList.toggle("active", mode === "draw");
      modeSelectBtn.classList.toggle("active", mode === "select");
      modePanBtn.classList.toggle("active", mode === "pan");
      if (mode === "pan") canvasContainer.style.cursor = "grab";
      else if (mode === "draw") canvasContainer.style.cursor = "crosshair";
      else canvasContainer.style.cursor = "default";
      redraw();
    }
    modeDrawBtn.addEventListener("click", () => setMode("draw"));
    modeSelectBtn.addEventListener("click", () => setMode("select"));
    modePanBtn.addEventListener("click", () => setMode("pan"));

    function screenToImage(sx, sy) {
      return {
        x: (sx - panX) / scale,
        y: (sy - panY) / scale
      };
    }
    function imageToScreen(ix, iy) {
      return {
        x: ix * scale + panX,
        y: iy * scale + panY
      };
    }

    function redraw() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (isImageLoaded) {
        ctx.save();
        ctx.drawImage(
          currentImage,
          panX, panY,
          currentImage.width * scale,
          currentImage.height * scale
        );
        ctx.restore();
      }

      boxes.forEach((box, index) => {
        const isSelected = (index === selectedBoxIndex);
        const pt = imageToScreen(box.x, box.y);
        const bw = box.w * scale;
        const bh = box.h * scale;

        ctx.save();
        ctx.lineWidth = isSelected ? 3 : 2;
        ctx.strokeStyle = isSelected ? "#38bdf8" : "#10b981";
        ctx.fillStyle = isSelected ? "rgba(56, 189, 248, 0.2)" : "rgba(16, 185, 129, 0.2)";

        ctx.fillRect(pt.x, pt.y, bw, bh);
        ctx.strokeRect(pt.x, pt.y, bw, bh);

        ctx.fillStyle = isSelected ? "#38bdf8" : "#10b981";
        const badgeText = `#${index + 1}`;
        ctx.font = "bold 11px sans-serif";
        const tm = ctx.measureText(badgeText);
        ctx.fillRect(pt.x, pt.y - 16, tm.width + 6, 16);
        ctx.fillStyle = "#0f172a";
        ctx.fillText(badgeText, pt.x + 3, pt.y - 4);

        if (isSelected && currentMode === "select") {
          ctx.fillStyle = "#fff";
          ctx.strokeStyle = "#0f172a";
          ctx.lineWidth = 1.5;
          const handleSize = 7;
          const handles = [
            { x: pt.x, y: pt.y },
            { x: pt.x + bw, y: pt.y },
            { x: pt.x + bw, y: pt.y + bh },
            { x: pt.x, y: pt.y + bh }
          ];
          handles.forEach(h => {
            ctx.fillRect(h.x - handleSize/2, h.y - handleSize/2, handleSize, handleSize);
            ctx.strokeRect(h.x - handleSize/2, h.y - handleSize/2, handleSize, handleSize);
          });
        }
        ctx.restore();
      });

      if (isDrawing && currentMode === "draw") {
        const pt = imageToScreen(startX, startY);
        const cur = imageToScreen(dragStartX, dragStartY);
        const rw = cur.x - pt.x;
        const rh = cur.y - pt.y;

        ctx.save();
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "#10b981";
        ctx.fillStyle = "rgba(16, 185, 129, 0.25)";
        ctx.fillRect(pt.x, pt.y, rw, rh);
        ctx.strokeRect(pt.x, pt.y, rw, rh);
        ctx.restore();
      }
    }

    function hitTestHandle(sx, sy, box) {
      const pt = imageToScreen(box.x, box.y);
      const bw = box.w * scale;
      const bh = box.h * scale;
      const r = 8;
      if (Math.hypot(sx - pt.x, sy - pt.y) <= r) return "nw";
      if (Math.hypot(sx - (pt.x + bw), sy - pt.y) <= r) return "ne";
      if (Math.hypot(sx - (pt.x + bw), sy - (pt.y + bh)) <= r) return "se";
      if (Math.hypot(sx - pt.x, sy - (pt.y + bh)) <= r) return "sw";
      return null;
    }

    function hitTestBox(ix, iy) {
      for (let i = boxes.length - 1; i >= 0; i--) {
        const b = boxes[i];
        if (ix >= b.x && ix <= b.x + b.w && iy >= b.y && iy <= b.y + b.h) {
          return i;
        }
      }
      return -1;
    }

    canvas.addEventListener("mousedown", (e) => {
      const rect = canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const imgPos = screenToImage(sx, sy);

      if (currentMode === "pan" || e.button === 1 || e.spaceKey) {
        isPanning = true;
        startX = sx;
        startY = sy;
        canvasContainer.style.cursor = "grabbing";
        return;
      }

      if (currentMode === "select") {
        if (selectedBoxIndex >= 0) {
          const handle = hitTestHandle(sx, sy, boxes[selectedBoxIndex]);
          if (handle) {
            isResizingBox = true;
            resizeHandle = handle;
            startX = imgPos.x;
            startY = imgPos.y;
            return;
          }
        }
        const hit = hitTestBox(imgPos.x, imgPos.y);
        selectedBoxIndex = hit;
        if (hit >= 0) {
          isDraggingBox = true;
          startX = imgPos.x;
          startY = imgPos.y;
          dragStartX = boxes[hit].x;
          dragStartY = boxes[hit].y;
        }
        redraw();
        return;
      }

      if (currentMode === "draw") {
        isDrawing = true;
        startX = imgPos.x;
        startY = imgPos.y;
        dragStartX = imgPos.x;
        dragStartY = imgPos.y;
      }
    });

    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const imgPos = screenToImage(sx, sy);

      if (isPanning) {
        panX += sx - startX;
        panY += sy - startY;
        startX = sx;
        startY = sy;
        redraw();
        return;
      }

      if (isResizingBox && selectedBoxIndex >= 0) {
        const b = boxes[selectedBoxIndex];
        const dx = imgPos.x - startX;
        const dy = imgPos.y - startY;
        startX = imgPos.x;
        startY = imgPos.y;

        if (resizeHandle === "se") {
          b.w += dx;
          b.h += dy;
        } else if (resizeHandle === "sw") {
          b.x += dx;
          b.w -= dx;
          b.h += dy;
        } else if (resizeHandle === "ne") {
          b.y += dy;
          b.w += dx;
          b.h -= dy;
        } else if (resizeHandle === "nw") {
          b.x += dx;
          b.y += dy;
          b.w -= dx;
          b.h -= dy;
        }
        redraw();
        return;
      }

      if (isDraggingBox && selectedBoxIndex >= 0) {
        const dx = imgPos.x - startX;
        const dy = imgPos.y - startY;
        boxes[selectedBoxIndex].x = dragStartX + dx;
        boxes[selectedBoxIndex].y = dragStartY + dy;
        redraw();
        return;
      }

      if (isDrawing) {
        dragStartX = imgPos.x;
        dragStartY = imgPos.y;
        redraw();
      }
    });

    canvas.addEventListener("mouseup", (e) => {
      if (isPanning) {
        isPanning = false;
        canvasContainer.style.cursor = currentMode === "pan" ? "grab" : "default";
      }
      if (isResizingBox) {
        isResizingBox = false;
        const b = boxes[selectedBoxIndex];
        if (b.w < 0) { b.x += b.w; b.w = Math.abs(b.w); }
        if (b.h < 0) { b.y += b.h; b.h = Math.abs(b.h); }
        redraw();
      }
      if (isDraggingBox) {
        isDraggingBox = false;
      }
      if (isDrawing) {
        isDrawing = false;
        const rect = canvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        const endPos = screenToImage(sx, sy);

        let bx = Math.min(startX, endPos.x);
        let by = Math.min(startY, endPos.y);
        let bw = Math.abs(endPos.x - startX);
        let bh = Math.abs(endPos.y - startY);

        if (bw >= 5 && bh >= 5) {
          boxes.push({
            id: `box_${Date.now()}_${boxes.length + 1}`,
            x: Math.round(bx * 10) / 10,
            y: Math.round(by * 10) / 10,
            w: Math.round(bw * 10) / 10,
            h: Math.round(bh * 10) / 10,
            label: "aphid"
          });
          selectedBoxIndex = boxes.length - 1;
          manualCountDisplay.textContent = boxes.length;
        }
        redraw();
      }
    });

    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;

      const zoomFactor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      const newScale = Math.min(Math.max(scale * zoomFactor, 0.1), 10.0);

      panX = mouseX - (mouseX - panX) * (newScale / scale);
      panY = mouseY - (mouseY - panY) * (newScale / scale);
      scale = newScale;

      zoomLabel.textContent = `${Math.round(scale * 100)}%`;
      redraw();
    }, { passive: false });

    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT") return;
      if (e.key === "Delete" || e.key === "Backspace") {
        if (selectedBoxIndex >= 0 && selectedBoxIndex < boxes.length) {
          boxes.splice(selectedBoxIndex, 1);
          selectedBoxIndex = -1;
          manualCountDisplay.textContent = boxes.length;
          redraw();
        }
      } else if (e.key === "Escape") {
        selectedBoxIndex = -1;
        isDrawing = false;
        isPanning = false;
        redraw();
      }
    });

    deleteBoxBtn.addEventListener("click", () => {
      if (selectedBoxIndex >= 0 && selectedBoxIndex < boxes.length) {
        boxes.splice(selectedBoxIndex, 1);
        selectedBoxIndex = -1;
        manualCountDisplay.textContent = boxes.length;
        redraw();
      } else {
        showToast("Select a box first to delete it");
      }
    });

    clearBoxesBtn.addEventListener("click", () => {
      if (boxes.length === 0) return;
      if (confirm(`Are you sure you want to remove all ${boxes.length} bounding boxes?`)) {
        boxes = [];
        selectedBoxIndex = -1;
        manualCountDisplay.textContent = 0;
        redraw();
      }
    });

    saveVerifiedBtn.addEventListener("click", async () => {
      if (!currentDetection) {
        showToast("No detection selected");
        return;
      }
      try {
        saveVerifiedBtn.disabled = true;
        saveVerifiedBtn.textContent = "Saving...";

        const payload = {
          detection_id: currentDetection.id,
          manual_count: boxes.length,
          verified: true,
          boxes: boxes,
          notes: "Verified via internal annotator"
        };

        const res = await apiFetch(`/internal/api/annotations/${currentDetection.id}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });

        if (res.ok) {
          updateVerificationBadge(true);
          showToast(`Success: Saved ${boxes.length} verified aphids for Detection #${currentDetection.id}`);
          const det = detections.find(d => d.id === currentDetection.id);
          if (det) {
            det.is_verified = true;
            det.manual_count = boxes.length;
            renderDetectionList();
          }
        } else {
          const err = await res.json();
          alert("Save failed: " + (err.detail || "Server error"));
        }
      } catch (err) {
        alert("Failed to save annotation: " + err.message);
      } finally {
        saveVerifiedBtn.disabled = false;
        saveVerifiedBtn.textContent = "Save & Mark as Verified";
      }
    });

    unverifyBtn.addEventListener("click", async () => {
      if (!currentDetection) return;
      if (!confirm(`Reset verification for Detection #${currentDetection.id}? The dashboard will revert to the AI count.`)) return;

      try {
        const res = await apiFetch(`/internal/api/annotations/${currentDetection.id}`, {
          method: "DELETE"
        });
        if (res.ok) {
          updateVerificationBadge(false);
          showToast(`Verification removed for Detection #${currentDetection.id}`);
          const det = detections.find(d => d.id === currentDetection.id);
          if (det) {
            det.is_verified = false;
            det.manual_count = null;
            renderDetectionList();
          }
        }
      } catch (err) {
        alert("Reset failed: " + err.message);
      }
    });

    window.addEventListener("DOMContentLoaded", () => {
      resizeCanvas();
      checkAuth();
    });
  </script>
</body>
</html>
'''
