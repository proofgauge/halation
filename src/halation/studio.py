"""Local color-grading studio served with the Python standard library."""

from __future__ import annotations

import base64
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from halation.lut import cube_text, export_stock_lut
from halation.pipeline import GradeParams, grade_frame
from halation.scene import render_night_street
from halation.scopes import attach_scopes, render_scopes_panel
from halation.stocks import get_stock, list_stocks

STUDIO_DIR = Path(__file__).resolve().parent / "studio"
MAX_BODY = 12 * 1024 * 1024
PREVIEW_MAX = 640

_SAMPLE_LOCK = threading.Lock()
_SAMPLE_FRAME: np.ndarray | None = None


def sample_frame() -> np.ndarray:
    global _SAMPLE_FRAME
    with _SAMPLE_LOCK:
        if _SAMPLE_FRAME is None:
            _SAMPLE_FRAME = render_night_street(640, 360, t=0.35)
        return _SAMPLE_FRAME.copy()


def _png_bytes(srgb: np.ndarray) -> bytes:
    arr = np.clip(np.asarray(srgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _resize_srgb(srgb: np.ndarray, width: int, height: int) -> np.ndarray:
    arr = np.clip(np.asarray(srgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    image = Image.fromarray(arr, mode="RGB").resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0


def _decode_image_b64(payload: str) -> np.ndarray:
    raw = payload.split(",", 1)[-1]
    data = base64.b64decode(raw)
    with Image.open(io.BytesIO(data)) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((PREVIEW_MAX, PREVIEW_MAX), Image.Resampling.LANCZOS)
        return (np.asarray(rgb, dtype=np.float32) / 255.0).astype(np.float32)


def _float(data: dict[str, Any], key: str, default: float) -> float:
    if key not in data or data[key] is None or data[key] == "":
        return default
    return float(data[key])


def _optional_float(data: dict[str, Any], key: str) -> float | None:
    if key not in data or data[key] is None or data[key] == "":
        return None
    return float(data[key])


def params_from_payload(data: dict[str, Any]) -> GradeParams:
    stock_id = str(data.get("stock") or "kodak-2383")
    get_stock(stock_id)
    return GradeParams(
        stock=stock_id,
        halation=_optional_float(data, "halation"),
        grain=_optional_float(data, "grain"),
        weave=0.0,
        anamorphic=_float(data, "anamorphic", 0.0),
        vignette=_optional_float(data, "vignette"),
        ca=_optional_float(data, "ca"),
        exposure=_float(data, "exposure", 0.0),
        temp=_float(data, "temp", 0.0),
        tint=_float(data, "tint", 0.0),
        contrast=_float(data, "contrast", 1.0),
        saturation=_float(data, "saturation", 1.0),
        halation_threshold=_optional_float(data, "halation_threshold"),
        halation_radius=_optional_float(data, "halation_radius"),
        grain_size=_float(data, "grain_size", 1.0),
        seed=int(data.get("seed") or 2383),
        frame_index=0,
    )


def preview_png(data: dict[str, Any]) -> bytes:
    if data.get("image_b64"):
        frame = _decode_image_b64(str(data["image_b64"]))
    else:
        frame = sample_frame()
    params = params_from_payload(data)
    graded = grade_frame(frame, params)
    if data.get("scopes"):
        panel_h = int(render_scopes_panel(graded).shape[0])
        picture = graded
        if picture.shape[0] != panel_h:
            new_w = max(1, int(round(picture.shape[1] * panel_h / picture.shape[0])))
            picture = _resize_srgb(picture, new_w, panel_h)
        graded = attach_scopes(picture, source_for_scopes=graded)
    return _png_bytes(graded)


def export_lut_bytes(data: dict[str, Any]) -> tuple[bytes, str]:
    stock_id = str(data.get("stock") or "kodak-2383")
    size = int(data.get("size") or 33)
    lut = export_stock_lut(
        stock_id,
        size=size,
        exposure=_float(data, "exposure", 0.0),
        temp=_float(data, "temp", 0.0),
        tint=_float(data, "tint", 0.0),
        contrast=_float(data, "contrast", 1.0),
        saturation=_float(data, "saturation", 1.0),
    )
    return cube_text(lut).encode("utf-8"), f"{stock_id}.cube"


def stocks_payload() -> list[dict[str, Any]]:
    out = []
    for stock in list_stocks():
        out.append(
            {
                "id": stock.id,
                "name": stock.name,
                "description": stock.description,
                "halation": stock.default_halation,
                "grain": stock.default_grain,
                "ca": stock.default_ca,
                "vignette": stock.default_vignette,
                "halation_threshold": stock.halation_threshold,
                "halation_radius": stock.halation_radius,
            }
        )
    return out


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "halation-studio/2.1.0"

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send(self, code: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > MAX_BODY:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self._serve_file("index.html", "text/html; charset=utf-8")
            return
        if path == "/studio.css":
            self._serve_file("studio.css", "text/css; charset=utf-8")
            return
        if path == "/studio.js":
            self._serve_file("studio.js", "application/javascript; charset=utf-8")
            return
        if path == "/api/stocks":
            body = json.dumps(stocks_payload()).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
            return
        if path == "/api/sample":
            self._send(200, _png_bytes(sample_frame()), "image/png")
            return
        if path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            data = self._read_json()
            if path == "/api/preview":
                self._send(200, preview_png(data), "image/png")
                return
            if path == "/api/export-lut":
                payload, filename = export_lut_bytes(data)
                self._send(
                    200,
                    payload,
                    "text/plain; charset=utf-8",
                    extra={"Content-Disposition": f'attachment; filename="{filename}"'},
                )
                return
            self._send(404, b"not found", "text/plain; charset=utf-8")
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self._send(400, body, "application/json; charset=utf-8")

    def _serve_file(self, name: str, content_type: str) -> None:
        path = STUDIO_DIR / name
        if not path.is_file():
            self._send(404, b"missing studio asset", "text/plain; charset=utf-8")
            return
        self._send(200, path.read_bytes(), content_type)


def create_server(host: str = "127.0.0.1", port: int = 8766) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), StudioHandler)
    server.daemon_threads = True
    return server


def serve_studio(
    host: str = "127.0.0.1",
    port: int = 8766,
    open_browser: bool = True,
) -> int:
    server = create_server(host, port)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    print(f"halation studio  {url}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstudio stopped")
    finally:
        server.server_close()
    return 0
