"""Local HTTP bridge between the native Android app and Termux inference.

Binds to loopback only. Endpoints:

    GET  /health   -> liveness
    GET  /status   -> models, device, fps, last frame, policy audit, errors
    POST /start    -> strict CPU load of the original checkpoints + policy audit
                     (optional original OCR/YOLO when ROYALERL_FULL_VISION=1)
    POST /stop     -> stop accepting frames (models stay in memory)
    POST /frame    -> one JPEG frame -> state + action
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .compat import MODEL_DIR
from .image_processing import FrameProcessor, decode_frame
from .models import load_card_classifier, load_rl_model
from .policy_audit import audit_policy

LOG = logging.getLogger("royalerl.android")
MAX_FRAME_BYTES = 16 * 1024 * 1024


VALID_ACTION_RESULTS = {"none", "pending", "success", "failed", "not_permitted"}


def _parse_action_result(value: str | None) -> str:
    result = str(value or "none").strip().lower()
    return result if result in VALID_ACTION_RESULTS else "invalid"


def _parse_memavailable_mb(lines):
    """Return Linux MemAvailable from /proc/meminfo, or None if absent/invalid."""
    for line in lines:
        if line.startswith("MemAvailable:"):
            fields = line.split()
            try:
                return round(int(fields[1]) / 1024.0, 1) if len(fields) >= 2 else None
            except (ValueError, IndexError):
                return None
    return None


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
        self.policy_audit = None
        self.original_vision = None
        self.learner = None
        self.vision_status = "not loaded"
        self.last_decision = None
        self.last_state = None
        self.frames_processed = 0
        self.frames_rejected = 0
        self.tap_permission_enabled = False
        self.previous_action_result_received = "none"

    @staticmethod
    def available_ram_mb():
        # Android's libc implementation of SC_AVPHYS_PAGES may expose only
        # immediately-free pages and omit reclaimable cache. Linux MemAvailable
        # is the kernel's estimate of RAM that can be allocated without swapping,
        # so prefer it and retain sysconf as a portability fallback.
        try:
            with open("/proc/meminfo", "r", encoding="ascii") as meminfo:
                available = _parse_memavailable_mb(meminfo)
            if available is not None:
                return available
        except OSError:
            pass
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            available_pages = os.sysconf("SC_AVPHYS_PAGES")
            return round((page_size * available_pages) / (1024 * 1024), 1)
        except (OSError, ValueError, AttributeError):
            return None

    def load(self, run_audit: bool = True):
        with self.lock:
            if self.processor is not None:
                self.running, self.error = True, None
                return
            self.running = False
            self.error = None
            available = self.available_ram_mb()
            minimum = float(os.getenv("ROYALERL_MIN_FREE_RAM_MB", "256"))
            if available is not None and available < minimum:
                self.error = (f"Low memory: {available:.0f} MB available; need at least "
                              f"{minimum:.0f} MB free to load the models")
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
                    self.rl_status = "loaded: rl_agent.pt (strict, CPU)"
                except Exception as exc:
                    self.rl_status = f"error: {type(exc).__name__}: {exc}"
                    raise
                self.card_status = "loading original MobileNetV2 checkpoint"
                try:
                    classifier, names = load_card_classifier(MODEL_DIR / "hand_classifier_best.pth")
                    self.card_status = "loaded: hand_classifier_best.pth (strict, CPU)"
                except Exception as exc:
                    self.card_status = f"error: {type(exc).__name__}: {exc}"
                    raise

                full_vision = os.getenv("ROYALERL_FULL_VISION", "0").strip().lower() not in ("0", "false", "no", "off")
                original_vision = None
                if full_vision:
                    self.vision_status = "loading original EasyOCR + YOLOv9"
                    from .legacy_vision import OriginalVisionExtras
                    original_vision = OriginalVisionExtras(MODEL_DIR)
                    self.vision_status = "original EasyOCR + YOLOv9 active"
                else:
                    self.vision_status = "disabled by ROYALERL_FULL_VISION=0"
                from .legacy_learning import OnDeviceTrainer
                self.learner = OnDeviceTrainer(rl, MODEL_DIR / "rl_agent.pt")
                if self.learner.adaptive_loaded:
                    self.rl_status = "loaded: rl_agent.pt + Android adaptive weights (strict, CPU)"
                self.original_vision = original_vision
                self.processor = FrameProcessor(
                    rl, classifier, names, original_vision=original_vision, learner=self.learner
                )
                self.policy_audit = None
                if run_audit:
                    try:
                        self.policy_audit = audit_policy(rl)
                        LOG.warning("Policy audit: %s", self.policy_audit["verdict"])
                    except Exception as exc:  # the audit must never block startup
                        self.policy_audit = {"error": f"{type(exc).__name__}: {exc}"}
                if self.learner is not None:
                    self.learner.last_policy_audit = self.policy_audit
                self.running = True
                LOG.info("Both original model state_dicts loaded strictly on CPU")
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                if self.vision_status.startswith("loading original"):
                    self.vision_status = f"error: {type(exc).__name__}: {exc}"
                self.processor = None
                self.running = False
                LOG.exception("Model initialization failed")
                raise

    def stop(self):
        with self.lock:
            self.running = False

    def process(self, payload: bytes, *, allow_tap: bool = False,
                previous_action_result: str = "none") -> dict:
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
            self.tap_permission_enabled = bool(allow_tap)
            self.previous_action_result_received = str(previous_action_result).strip().lower()
            frame = decode_frame(payload)
            try:
                previous_action_applied = str(previous_action_result).strip().lower() == "success"
                state, action = self.processor.complete_decision_cycle(
                    frame,
                    record_experience=self.tap_permission_enabled,
                    previous_action_applied=previous_action_applied,
                )
            except MemoryError:
                self.running = False
                self.error = "Out of memory during inference; stopped frame processing to protect Android"
                raise
            except RuntimeError as exc:
                text = str(exc).lower()
                if "memory" in text and ("alloc" in text or "out of" in text):
                    self.running = False
                    self.error = f"CPU inference allocation failed; stopped: {exc}"
                raise
            self.frames_processed += 1
            if state.get("decision_status") == "no_legal_action":
                self.frames_rejected += 1
            self.last_frame_at = time.time()
            self.last_state = state
            self.last_decision = action
            return {
                "ok": True,
                "state": state,
                "action": action,
                "fps": round(self.processor.last_fps, 2),
                "cycle_ms": self.processor.last_cycle_ms,
                "frames": self.frames_processed,
                "rejected": self.frames_rejected,
                "capture_permission": "granted (the native app supplied a frame)",
                "tap_permission_enabled": self.tap_permission_enabled,
                "previous_action_result_received": str(previous_action_result).strip().lower(),
        }

    def snapshot(self):
        with self.lock:
            memory_mb = None
            try:
                import resource
                memory_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
            except Exception:
                pass
            policy = None
            current_audit = (self.learner.last_policy_audit
                             if self.learner and self.learner.last_policy_audit
                             and "state_independent" in self.learner.last_policy_audit
                             else self.policy_audit)
            if current_audit:
                policy = {
                    "state_independent": current_audit.get("state_independent"),
                    "constant_action": current_audit.get("constant_action"),
                    "max_logit_delta": current_audit.get("max_logit_delta"),
                    "distinct_action_indices": current_audit.get("distinct_action_indices"),
                    "always_selects": current_audit.get("always_selects"),
                    "always_selects_decoded": current_audit.get("always_selects_decoded"),
                    "verdict": current_audit.get("verdict"),
                }
            return {
                "service": "RoyaleRL-Android",
                "running": self.running,
                "rl_model": self.rl_status,
                "card_model": self.card_status,
                "device": "CPU only",
                "fps": round(self.processor.last_fps, 2) if self.processor else 0.0,
                "cycle_ms": self.processor.last_cycle_ms if self.processor else 0.0,
                "action_interval_s": self.processor.action_interval_s if self.processor else 2.0,
                "last_frame_at": self.last_frame_at,
                "frames": self.frames_processed,
                "rejected": self.frames_rejected,
                "memory_mb": memory_mb,
                "free_ram_mb": self.available_ram_mb(),
                "error": self.error,
                "capture": "frames received" if self.last_frame_at else "awaiting native app permission/frame",
                "window": (self.last_state or {}).get("window"),
                "last_decision": self.last_decision,
                "last_state": ({
                    key: (self.last_state or {}).get(key)
                    for key in (
                        "screen", "hand", "card_confidence", "elixir", "elixir_source",
                        "screen_anchor", "decision_status", "decision_diagnostics", "window",
                    )
                } if self.last_state else None),
                "tap_permission_enabled": self.tap_permission_enabled,
                "previous_action_result_received": self.previous_action_result_received,
                "learning": {
                    "mode": (self.learner.last_status if self.learner else "not initialized"),
                    "training_enabled": bool(self.learner and self.learner.enabled),
                    "epsilon": round(self.learner.epsilon, 4) if self.learner else None,
                    "replay_size": self.learner.buffer.size if self.learner else 0,
                    "replay_capacity": self.learner.buffer.capacity if self.learner else 0,
                    "adaptive_checkpoint": (str(self.learner.adaptive_checkpoint)
                                             if self.learner else None),
                    "completed_episodes": (len(self.processor.episode_recorder.completed)
                                           if self.processor else 0),
                    "last_episode": self.processor.last_episode if self.processor else None,
                },
                "policy": policy,
                "vision": self.vision_status,
                "enemy_detector": ("active: original YOLOv9 checkpoint" if self.original_vision
                                   else "disabled: full original vision is not loaded"),
                "tower_ocr": ("active: original EasyOCR" if self.original_vision
                              else "unavailable: full original vision is not loaded"),
            }


SERVICE = InferenceService()


class Handler(BaseHTTPRequestHandler):
    server_version = "RoyaleRLAndroid/1.1"

    def log_message(self, fmt, *args):
        LOG.debug("%s - %s", self.address_string(), fmt % args)

    def _send(self, status: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = self.path.split("?")[0].rstrip("/")
        if route == "/status":
            self._send(200, SERVICE.snapshot())
        elif route == "/health":
            self._send(200, {"ok": True, "app": "RoyaleRL-Android"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        route = self.path.split("?")[0].rstrip("/")
        if route in ("/start", "/stop"):
            try:
                if route == "/start":
                    SERVICE.load()
                else:
                    SERVICE.stop()
                self._send(200, SERVICE.snapshot())
            except Exception as exc:
                self._send(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                                 "status": SERVICE.snapshot()})
            return
        if route == "/frame":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_FRAME_BYTES:
                    raise ValueError(f"Invalid Content-Length: {length}")
                payload = self.rfile.read(length)
                if len(payload) != length:
                    raise ValueError("Truncated frame upload")
                allow_tap = self.headers.get("X-RoyaleRL-Allow-Tap", "").strip().lower() in {
                    "1", "true", "yes", "on"
                }
                action_result = _parse_action_result(
                    self.headers.get("X-RoyaleRL-Action-Result", "none")
                )
                self._send(200, SERVICE.process(
                    payload, allow_tap=allow_tap, previous_action_result=action_result
                ))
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
    LOG.info("Listening on http://%s:%d (loopback only)", host, port)
    LOG.info("Original models: %s", MODEL_DIR)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        SERVICE.stop()


if __name__ == "__main__":
    main()
