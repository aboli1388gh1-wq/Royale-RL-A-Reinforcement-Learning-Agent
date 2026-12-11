"""Local HTTP bridge from the native MediaProjection app to Termux inference."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .compat import MODEL_DIR
from .image_processing import FrameProcessor, decode_frame
from .models import load_card_classifier, load_rl_model

LOG = logging.getLogger("royalerl.android")
MAX_FRAME_BYTES = 16 * 1024 * 1024


class InferenceService:
    def __init__(self):
        self.lock = threading.RLock()
        self.processor = None
        self.rl_status = "not loaded"
        self.card_status = "not loaded"
        self.error = None
        self.running = False
        self.last_frame_at = None
        self.started_at = time.time()

    @staticmethod
    def available_ram_mb():
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            available_pages = os.sysconf("SC_AVPHYS_PAGES")
            return round((page_size * available_pages) / (1024 * 1024), 1)
        except (OSError, ValueError, AttributeError):
            return None

    def load(self):
        with self.lock:
            if self.processor is not None:
                self.running, self.error = True, None
                return
            self.running = False
            self.error = None
            available = self.available_ram_mb()
            minimum = float(os.getenv("ROYALERL_MIN_FREE_RAM_MB", "256"))
            if available is not None and available < minimum:
                self.error = f"Low memory: {available:.0f} MB available; need at least {minimum:.0f} MB free to load models"
                raise MemoryError(self.error)
            try:
                import torch
                torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
                try:
                    torch.set_num_interop_threads(1)
                except RuntimeError:
                    pass
                self.rl_status = "loading original CPU checkpoint"
                try:
                    rl = load_rl_model(MODEL_DIR / "rl_agent.pt")
                    self.rl_status = "loaded: rl_agent.pt (CPU)"
                except Exception as exc:
                    self.rl_status = f"error: {type(exc).__name__}: {exc}"
                    raise
                self.card_status = "loading original MobileNetV2 checkpoint"
                try:
                    classifier, names = load_card_classifier(MODEL_DIR / "hand_classifier_best.pth")
                    self.card_status = "loaded: hand_classifier_best.pth (CPU)"
                except Exception as exc:
                    self.card_status = f"error: {type(exc).__name__}: {exc}"
                    raise
                self.processor = FrameProcessor(rl, classifier, names)
                self.running = True
                LOG.info("Both original model state_dicts loaded strictly on CPU")
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                self.processor = None
                self.running = False
                LOG.exception("Model initialization failed")
                raise

    def stop(self):
        with self.lock:
            self.running = False

    def process(self, payload: bytes) -> dict:
        with self.lock:
            if not self.running or self.processor is None:
                raise RuntimeError("Inference is stopped or models are not loaded. POST /start first.")
            if len(payload) > MAX_FRAME_BYTES:
                raise ValueError(f"Frame exceeds {MAX_FRAME_BYTES} bytes")
            available = self.available_ram_mb()
            minimum = float(os.getenv("ROYALERL_MIN_FREE_RAM_MB", "128"))
            if available is not None and available < minimum:
                self.running = False
                self.error = f"Low memory: inference paused with {available:.0f} MB free (minimum {minimum:.0f} MB)"
                raise MemoryError(self.error)
            frame = decode_frame(payload)
            try:
                state, action = self.processor.complete_decision_cycle(frame)
            except MemoryError:
                self.running = False
                self.error = "Out of memory during inference; stopped frame processing to protect Android"
                raise
            except RuntimeError as exc:
                if "memory" in str(exc).lower() and ("alloc" in str(exc).lower() or "out of" in str(exc).lower()):
                    self.running = False
                    self.error = f"CPU inference allocation failed; stopped: {exc}"
                raise
            self.last_frame_at = time.time()
            return {
                "ok": True,
                "state": state,
                "action": action,
                "fps": round(self.processor.last_fps, 2),
                "capture_permission": "granted (native app provided frame)",
            }

    def snapshot(self):
        with self.lock:
            memory = None
            try:
                import resource
                memory = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                # Linux reports KiB; Android Linux does too.
                memory_mb = round(memory / 1024.0, 1)
            except Exception:
                memory_mb = None
            try:
                import psutil
                memory_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
            except Exception:
                pass
            return {
                "service": "RoyaleRL-Android",
                "running": self.running,
                "rl_model": self.rl_status,
                "card_model": self.card_status,
                "device": "CPU only",
                "fps": round(self.processor.last_fps, 2) if self.processor else 0.0,
                "last_frame_at": self.last_frame_at,
                "memory_mb": memory_mb,
                "free_ram_mb": self.available_ram_mb(),
                "error": self.error,
                "capture": "MediaProjection frames received" if self.last_frame_at else "awaiting native app permission/frame",
                "enemy_detector": "disabled (incompatible training checkpoint; see README)",
            }


SERVICE = InferenceService()


class Handler(BaseHTTPRequestHandler):
    server_version = "RoyaleRLAndroid/1.0"

    def log_message(self, fmt, *args):
        LOG.info("%s - %s", self.address_string(), fmt % args)

    def _send(self, status: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") == "/status":
            self._send(200, SERVICE.snapshot())
        elif self.path.rstrip("/") == "/health":
            self._send(200, {"ok": True, "app": "RoyaleRL-Android"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        route = self.path.rstrip("/")
        if route in ("/start", "/stop"):
            try:
                if route == "/start":
                    SERVICE.load()
                else:
                    SERVICE.stop()
                self._send(200, SERVICE.snapshot())
            except Exception as exc:
                self._send(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}", "status": SERVICE.snapshot()})
            return
        if route == "/frame":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_FRAME_BYTES:
                    raise ValueError(f"Invalid Content-Length: {length}")
                payload = self.rfile.read(length)
                if len(payload) != length:
                    raise ValueError("Truncated frame upload")
                self._send(200, SERVICE.process(payload))
            except RuntimeError as exc:
                self._send(409, {"ok": False, "error": str(exc)})
            except Exception as exc:
                SERVICE.error = f"{type(exc).__name__}: {exc}"
                LOG.exception("Frame processing failed")
                self._send(422, {"ok": False, "error": SERVICE.error})
            return
        self._send(404, {"error": "not found"})


def main():
    logging.basicConfig(level=os.getenv("ROYALERL_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(message)s")
    host = os.getenv("ROYALERL_HOST", "127.0.0.1")
    port = int(os.getenv("ROYALERL_PORT", "8765"))
    server = ThreadingHTTPServer((host, port), Handler)
    LOG.info("Listening on http://%s:%d", host, port)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        SERVICE.stop()


if __name__ == "__main__":
    main()
