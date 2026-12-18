"""Multi-model local switcher hub for LookAtMyQuant on a 6 GB GPU.

Serves the Claude-style chat UI on :8080, manages a single active `lamq serve`
backend on an internal port (:8089) so only one model occupies GPU VRAM at a
time, exposes `/api/hub/models`, `/api/hub/switch`, and `/api/hub/thermals`,
and proxies `/v1/*`, `/api/search`, and `/health` transparently.
"""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
VENV_LAMQ = ROOT / ".venv/bin/lamq"
CHAT_HTML = ROOT / "runtime_mlx/chat.html"
BACKEND_PORT = 8089

sys.path.insert(0, str(ROOT))
from deepseek_v41.thermal import read_thermals  # noqa: E402


def _hf_snapshot_dir(repo_id: str) -> Path | None:
    slug = "models--" + repo_id.replace("/", "--")
    snaps = Path.home() / ".cache/huggingface/hub" / slug / "snapshots"
    if not snaps.is_dir():
        return None
    dirs = [d for d in snaps.iterdir() if d.is_dir()]
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


def _model_specs() -> list[dict]:
    inkling_dir = _hf_snapshot_dir("shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB")
    qwen4_dir = _hf_snapshot_dir("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB")
    ds_dir = ROOT / "models/deepseek-v41-6gb"
    ds_dspark_dir = ROOT / "models/DeepSeek-V4.1-Flash-1214-LookAtMyQuant-dspark"
    ds_has_dspark = (ds_dspark_dir / "dspark_rtr2.safetensors").is_file()
    ds_ready = (ds_dir / "manifest.json").is_file() and (
        ROOT / "models/DeepSeek-V4.1-Flash-1214-LookAtMyQuant-engram-fp4/layer_1_weight.bin"
    ).is_file()
    cartridges = ROOT / "cartridges"

    def _pick_cartridge(model_dir: Path | None, bundled_name: str) -> Path | None:
        if model_dir and (model_dir / "abliteration.safetensors").is_file():
            return model_dir / "abliteration.safetensors"
        bundled = cartridges / bundled_name
        return bundled if bundled.is_file() else None

    inkling_ablit = _pick_cartridge(inkling_dir, "inkling-2-mini-abliteration.safetensors")
    qwen4_ablit = _pick_cartridge(qwen4_dir, "qwen4-35b-abliteration.safetensors")
    ds_ablit = _pick_cartridge(ds_dir, "deepseek-v41-abliteration.safetensors")

    return [
        {
            "id": "inkling-2-mini",
            "name": "Inkling-2-Mini",
            "short": "Inkling 2 Mini",
            "subtitle": "Fastest local chat · 26.4B · 8.7 GB RAM/VRAM",
            "badge": "Fast",
            "vram": "3.4 GB",
            "ready": bool(inkling_dir and (inkling_dir / "manifest.json").is_file()),
            "abliterated": bool(inkling_ablit),
            "cmd": [
                str(VENV_LAMQ),
                "serve",
                "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB",
                "--device",
                "cuda",
                "--memory-preset",
                "1.6gb",
                "--global-kv", "k2v1",
                "--cpu-cache-mb",
                "6144",
                "--context", "500000",
                "--prompt-cache",
                "2",
                "--prefill-chunk",
                "256",
                "--port",
                str(BACKEND_PORT),
            ],
            "env": {
                "LAMQ_ABLITERATE": str(inkling_ablit) if inkling_ablit else "1",
                "LAMQ_ABLITERATE_SCALE": "1.15",
            },
        },
        {
            "id": "qwen4-35b",
            "name": "Qwen4-35B-A3B",
            "short": "Qwen4 35B",
            "subtitle": "Best coding & math · 35B MoE + MTP · 95% AIME",
            "badge": "Balanced",
            "vram": "3.6 GB",
            "ready": bool(qwen4_dir and (qwen4_dir / "manifest.json").is_file()),
            "abliterated": bool(qwen4_ablit),
            "cmd": [
                str(VENV_LAMQ),
                "serve",
                "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB",
                "--device",
                "cuda",
                "--mtp",
                "--prefill-chunk", "128",
                "--router-mode",
                "stock",
                "--no-warmup",
                "--context", "500000",
                "--prompt-cache",
                "2",
                "--port",
                str(BACKEND_PORT),
            ],
            "env": {
                "LAMQ_QWEN4_PINNED_EXPERT_MB": "6144",
                "LAMQ_ABLITERATE": str(qwen4_ablit) if qwen4_ablit else "1",
                "LAMQ_ABLITERATE_SCALE": "1.15",
            },
        },
        {
            "id": "deepseek-v41",
            "name": "DeepSeek-V4.1-Flash (Lossless)",
            "short": "DeepSeek V4.1",
            "subtitle": (
                "Full 749B stock 0.5+2b · Engram + DSpark k=3 (zero loss)"
                if ds_has_dspark
                else "Frontier 749B MoE + Engram · stock 0.5+2b"
            ),
            "badge": "Lossless",
            "vram": "4.5 GB" if ds_has_dspark else "4.8 GB",
            "ready": ds_ready,
            "abliterated": bool(ds_ablit),
            "cmd": [
                str(VENV_LAMQ),
                "serve",
                str(ds_dir),
                "--device",
                "cuda",
                "--preset",
                "3.5gb" if ds_has_dspark else "4.8gb",
                "--engram",
                "fp4",
                *(
                    [
                        "--drafter",
                        "rtr2",
                        "--no-offload-head",
                        "--spine-gpu-layers",
                        "10",
                    ]
                    if ds_has_dspark
                    else []
                ),
                "--router-mode",
                "stock",
                "--cpu-cache-mb",
                "4096",
                "--context", "1048576",
                "--abliterate",
                "--abliterate-scale", "1.15",
                "--port",
                str(BACKEND_PORT),
            ],
            "env": {},
        },
        {
            "id": "deepseek-v41-turbo",
            "name": "DeepSeek-V4.1-Flash (Turbo)",
            "short": "DeepSeek V4.1 Turbo",
            "subtitle": (
                "749B · lossless stock routing + DSpark k=3 + 10 GB cache · 1M context"
                if ds_has_dspark
                else "749B MoE + Engram · stock routing"
            ),
            "badge": "Turbo",
            "vram": "4.6 GB" if ds_has_dspark else "4.8 GB",
            "ready": ds_ready,
            "abliterated": bool(ds_ablit),
            "cmd": [
                str(VENV_LAMQ),
                "serve",
                str(ds_dir),
                "--device",
                "cuda",
                "--preset",
                "3.5gb" if ds_has_dspark else "4.8gb",
                "--engram",
                "fp4",
                *(
                    [
                        "--drafter",
                        "rtr2",
                        "--no-offload-head",
                        "--spine-gpu-layers",
                        "14",
                    ]
                    if ds_has_dspark
                    else []
                ),
                "--router-mode",
                "stock",
                "--cpu-cache-mb",
                "10240",
                "--context",
                "1048576",
                "--abliterate",
                "--abliterate-scale",
                "1.15",
                "--port",
                str(BACKEND_PORT),
            ],
            "env": {},
        },
    ]


class BackendManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.active_id: str | None = None
        self.target_id: str | None = None
        self.switching: bool = False
        self.phase: str = ""
        self.error: str | None = None

    def _stop_locked(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None
        # Wait briefly for internal backend port to be fully released
        for _ in range(20):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", BACKEND_PORT)) != 0:
                    break
            time.sleep(0.15)

    def switch_async(self, model_id: str) -> dict:
        specs = {s["id"]: s for s in _model_specs()}
        if model_id not in specs:
            raise ValueError(f"Unknown model_id: {model_id}")
        spec = specs[model_id]
        if not spec["ready"]:
            raise ValueError(f"Model {model_id} is still downloading")
        if self.switching:
            return {"ok": True, "switching": True, "target": self.target_id}
        self.switching = True
        self.target_id = model_id
        self.phase = f"Switching to {spec['name']}…"
        self.error = None
        t = threading.Thread(target=self._run_switch, args=(model_id,), daemon=True)
        t.start()
        return {"ok": True, "switching": True, "target": model_id}

    def _run_switch(self, model_id: str):
        try:
            self.switch(model_id)
        except Exception as exc:
            self.error = str(exc)

    def switch(self, model_id: str) -> dict:
        specs = {s["id"]: s for s in _model_specs()}
        if model_id not in specs:
            raise ValueError(f"Unknown model_id: {model_id}")
        spec = specs[model_id]
        if not spec["ready"]:
            raise ValueError(f"Model {model_id} is still downloading")

        with self.lock:
            self.switching = True
            self.target_id = model_id
            self.phase = f"Unloading previous model…"
            self.error = None
            try:
                self._stop_locked()
                self.phase = f"Loading {spec['name']} onto RTX 4050…"
                env = os.environ.copy()
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                env.pop("LAMQ_MAX_GPU_TEMP", None)
                env.pop("LAMQ_MAX_CPU_TEMP", None)
                env.pop("LAMQ_MAX_NVME_TEMP", None)
                env.update(spec["env"])
                if not spec["abliterated"] and "--abliterate" in spec["cmd"]:
                    cmd = [c for c in spec["cmd"] if c != "--abliterate"]
                else:
                    cmd = list(spec["cmd"])
                if not spec["abliterated"]:
                    env.pop("LAMQ_ABLITERATE", None)
                log_f = open(ROOT / "lamq-hub-backend.log", "wb")
                self.proc = subprocess.Popen(
                    cmd, cwd=str(ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT
                )
                # Wait up to 240s for backend /v1/models to respond (covers cold SSD load + Triton JIT)
                deadline = time.monotonic() + 240
                while time.monotonic() < deadline:
                    if self.proc.poll() is not None:
                        raise RuntimeError(f"Backend exited with code {self.proc.returncode}")
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=1.5)
                        conn.request("GET", "/v1/models")
                        resp = conn.getresponse()
                        resp.read()
                        conn.close()
                        if resp.status == 200:
                            self.active_id = model_id
                            self.phase = ""
                            return {"ok": True, "active": self.active_id}
                    except OSError:
                        pass
                    time.sleep(0.5)
                raise TimeoutError("Timed out waiting for model backend to start")
            except Exception as exc:
                self.error = str(exc)
                self.phase = ""
                raise
            finally:
                self.switching = False
                self.target_id = None

    def shutdown(self):
        with self.lock:
            self._stop_locked()


MANAGER = BackendManager()


class Reply:
    """Own one SSE connection independently of any browser tab."""
    def __init__(self):
        self.cv = threading.Condition()
        self.parts = []
        self.done = self.cancelled = False
        self.status = None
        self.mime = "application/json"
        self.finished = 0
        self.sock = None

    def receive(self, body, headers):
        conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=600)
        try:
            conn.request("POST", "/v1/chat/completions", body, headers)
            self.sock = conn.sock
            with conn.getresponse() as resp:
                with self.cv:
                    self.mime = resp.getheader("Content-Type", self.mime)
                    self.status = resp.status
                    self.cv.notify_all()
                size = 0
                while not self.cancelled:
                    part = resp.read1(16384)
                    if not part:
                        break
                    size += len(part)
                    if size > 16 << 20:
                        break
                    with self.cv:
                        self.parts.append(part)
                        self.cv.notify_all()
        except Exception as exc:
            with self.cv:
                if self.status is None:
                    self.status = 503
                    self.parts.append(json.dumps({"error":{"message":str(exc)}}).encode())
        finally:
            conn.close()
            with self.cv:
                self.done = True
                self.finished = time.monotonic()
                self.cv.notify_all()

    def replay(self, handler):
        with self.cv:
            self.cv.wait_for(lambda: self.status or self.done)
        handler.close_connection = True
        handler.send_response(self.status or 503)
        handler.send_header("Content-Type", self.mime)
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.end_headers()
        n = 0
        while True:
            with self.cv:
                self.cv.wait_for(lambda: n < len(self.parts) or self.done)
                if n == len(self.parts):
                    return
                batch = self.parts[n:]
                n += len(batch)
            handler.wfile.write(b"".join(batch))
            handler.wfile.flush()


replies = {}
reply_lock = threading.RLock()
forwarding = 0

def model_busy():
    with reply_lock:
        return bool(forwarding or any(not job.done for job in replies.values()))


def violet_stream(handler, key, body, headers):
    import uuid
    try:
        if str(uuid.UUID(key)) != key:
            raise ValueError
    except ValueError:
        return handler._send_json(400, {"error":{"message":"Invalid reply identifier"}})
    action = handler.headers.get("X-Violet-Action", "start")
    with reply_lock:
        now = time.monotonic()
        for name, item in list(replies.items()):
            if item.done and now-item.finished > 3600:
                replies.pop(name)
        job = replies.get(key)
        if job is None and action == "start":
            if MANAGER.switching or model_busy():
                return handler._send_json(409, {"error":{"message":"Model is busy. Wait for the current reply."}})
            while len(replies) >= 12:
                old = next((k for k,v in replies.items() if v.done), None)
                if old is None:
                    return handler._send_json(429, {"error":{"message":"Too many active replies"}})
                del replies[old]
            job = replies[key] = Reply()
            threading.Thread(target=job.receive, args=(body, headers), daemon=True).start()
    if job is None:
        return handler._send_json(410, {"error":{"message":"Reply unavailable. Your message is saved. Use Regenerate to retry."}})
    if action == "stop":
        job.cancelled = True
        try:
            if job.sock:
                job.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        return handler._send_json(200, {"ok":True})
    try:
        job.replay(handler)
    except (BrokenPipeError, ConnectionResetError):
        pass


class HubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _proxy(self, method: str):
        origin = self.headers.get("Origin")
        if origin:
            parsed = urlparse(origin)
            if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
                self._send_json(403, {"error": {"message": "cross-origin requests are not allowed"}})
                return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else None
        conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=600)
        strip_headers = {
            "host",
            "connection",
            "transfer-encoding",
            "origin",
            "referer",
        }
        fwd_headers = {
            k: v
            for k, v in self.headers.items()
            if k.lower() not in strip_headers and not k.lower().startswith("sec-fetch-")
        }
        key = self.headers.get("X-Violet-Stream")
        if key and method == "POST" and self.path == "/v1/chat/completions":
            return violet_stream(self, key, body, fwd_headers)
        sent = False
        try:
            conn.request(method, self.path, body=body, headers=fwd_headers)
            resp = conn.getresponse()
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in ("transfer-encoding", "connection"):
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            sent = True
            self.close_connection = True
            while True:
                # Forward each available SSE event, including prefill heartbeats.
                chunk = resp.read1(4096)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except Exception as exc:
            if not sent:
                self._send_json(503, {"error": {"message": f"Backend unavailable: {exc}"}})
        finally:
            if sent:
                resp.close()
            conn.close()

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            data = CHAT_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/hub/models":
            specs = [
                {
                    k: s[k]
                    for k in ("id", "name", "short", "subtitle", "badge", "vram", "ready", "abliterated")
                }
                for s in _model_specs()
            ]
            self._send_json(
                200,
                {
                    "active": MANAGER.active_id,
                    "busy": model_busy(),
                    "target": MANAGER.target_id,
                    "switching": MANAGER.switching,
                    "phase": MANAGER.phase,
                    "error": MANAGER.error,
                    "models": specs,
                },
            )
            return
        if path == "/api/hub/thermals":
            self._send_json(200, read_thermals())
            return
        self._proxy("GET")

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/hub/switch":
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            model_id = payload.get("model_id", "")
            try:
                with reply_lock:
                    if model_busy():
                        return self._send_json(409, {"error":"A reply is still running."})
                    res = MANAGER.switch_async(model_id)
                self._send_json(202, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        global forwarding
        if path == "/v1/chat/completions" and not self.headers.get("X-Violet-Stream"):
            with reply_lock:
                want = self.headers.get("X-Violet-Model")
                if MANAGER.switching or model_busy() or (want and want != MANAGER.active_id):
                    self.close_connection = True
                    return self._send_json(409, {"error":{"message":"VIOLET busy or selected model changed."}})
                forwarding += 1
            try:
                self._proxy("POST")
            finally:
                with reply_lock:
                    forwarding -= 1
            return
        self._proxy("POST")


def main():
    port = int(os.getenv("LAMQ_HUB_PORT", "8080"))
    initial = os.getenv("LAMQ_HUB_MODEL", "inkling-2-mini")
    server = ThreadingHTTPServer(("127.0.0.1", port), HubHandler)

    def _cleanup(*_a):
        MANAGER.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)
    print(f"[local_hub] starting initial model '{initial}' asynchronously...", flush=True)
    try:
        MANAGER.switch_async(initial)
    except Exception as exc:
        print(f"[local_hub] initial model failed: {exc}", flush=True)
    print(f"[local_hub] ready on http://127.0.0.1:{port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
