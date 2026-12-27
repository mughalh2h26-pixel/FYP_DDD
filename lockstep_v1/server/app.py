# lockstep/server/app.py
"""
LockStep Guard Fleet Dashboard backend (FYP-I prototype).

Implements the interfaces the SRS/dashboard need (SRS Module 7 + 8, SI-8):

    POST /api/alerts       edge -> backend (AlertEvent JSON, SRS Listing 1)
    GET  /api/alerts       newest-first history (FR-34)
    GET  /api/vehicles     latest state per vehicle (FR-33)
    GET  /api/health       liveness
    WS   /ws/alerts        live broadcast to dashboard clients

It also serves the built Vite dashboard from web/dist at / when it exists.

Run (dev):     uvicorn server.app:app --reload --port 8000   (from lockstep/)
Requires:      fastapi, uvicorn, websockets  (see server/requirements.txt)
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import db  # local module (server/db.py)

WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"

app = FastAPI(title="LockStep Guard Fleet API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # dev only; lock down in FYP-II (SEC-2/3)
    allow_methods=["*"],
    allow_headers=["*"],
)

db.init_db()

# ---- live websocket fan-out --------------------------------------------------
class Hub:
    def __init__(self) -> None:
        self.clients: List[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.clients:
            self.clients.remove(ws)

    async def broadcast(self, msg: Dict[str, Any]) -> None:
        dead = []
        for ws in self.clients:
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


hub = Hub()


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "ts": time.time(), "vehicles": len(db.list_vehicles())}


@app.post("/api/alerts")
async def post_alert(payload: Dict[str, Any]) -> Dict[str, Any]:
    if "alert_id" not in payload:
        payload["alert_id"] = str(uuid.uuid4())
    if "ts" not in payload:
        payload["ts"] = time.time()
    if "started_at" not in payload:
        payload["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())

    inserted = db.insert_alert(payload)          # False => duplicate (FR-31)
    if payload.get("vehicle_id"):
        loc = payload.get("location") or {}
        vis = payload.get("vision") or {}
        st = payload.get("steering") or {}
        db.upsert_vehicle(
            payload["vehicle_id"],
            plate_no=payload.get("plate_no") or payload["vehicle_id"],
            operating_mode=payload.get("operating_mode", "normal"),
            latest_alert=payload.get("alert_type"),
            alert_level=payload.get("alert_level"),
            lat=loc.get("latitude"), lng=loc.get("longitude"),
            speed_kmh=loc.get("speed_kmh"),
            ear=vis.get("ear"), mar=vis.get("mar"),
            steer_quiet_s=st.get("quiet_s"),
        )
    if inserted:
        await hub.broadcast({"type": "alert", "alert": payload})
    return {"id": payload["alert_id"], "stored": inserted}


@app.get("/api/alerts")
def get_alerts(limit: int = 50) -> List[Dict[str, Any]]:
    return db.list_alerts(limit)


@app.get("/api/vehicles")
def get_vehicles() -> List[Dict[str, Any]]:
    return db.list_vehicles()


@app.websocket("/ws/alerts")
async def ws_alerts(ws: WebSocket) -> None:
    await hub.connect(ws)
    try:
        while True:
            await ws.receive_text()               # keep-alive; we only push
    except WebSocketDisconnect:
        hub.disconnect(ws)


# ---- static dashboard (only if it has been built) ----------------------------
if WEB_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/")
    def index() -> Any:
        return FileResponse(WEB_DIST / "index.html")
else:
    @app.get("/")
    def index_placeholder() -> Any:
        return JSONResponse({
            "message": "Dashboard not built. Run `npm install && npm run build` in lockstep/web.",
            "api": ["/api/health", "/api/vehicles", "/api/alerts", "/ws/alerts"],
        })
