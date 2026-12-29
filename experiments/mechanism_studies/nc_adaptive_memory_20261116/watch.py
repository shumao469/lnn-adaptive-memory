"""Read-only local dashboard for the adaptive-memory linear development pilot."""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import json
import os
from pathlib import Path
import re
import time


HOME_DIR = Path(__file__).resolve().parent
RUN_DIR = HOME_DIR / "runs" / "pilot_20261116"
HOST, PORT, INTERVAL = "127.0.0.1", 8778, 3
LOCAL_TZ = timezone(timedelta(hours=8))
STATUS_PATH = "progress.json"
LIMIT = 1024 * 1024
LOG_NAMES = ("worker.log", "pilot.log", "stdout.log", "stderr.log", "worker.out.log", "worker.err.log",
             "pilot.stdout.log", "pilot.stderr.log")
COUNT = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*(?:_completed|_expected|_total|_done|_planned)$")


def bounded_read(path, limit=LIMIT):
    """Windows read handle shares deletion so the worker's atomic replace can win."""
    if path.resolve() != path:
        raise ValueError("Progress path redirected")
    if os.name != "nt":
        with path.open("rb") as stream:
            return stream.read(limit + 1)
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    call = kernel.CreateFileW
    call.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                     wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    call.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    handle = call(str(path), 0x80000000, 0x1 | 0x2 | 0x4, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        err = ctypes.get_last_error()
        if err in (2, 3):
            raise FileNotFoundError(path)
        raise ctypes.WinError(err)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        close(handle)
        raise
    with os.fdopen(fd, "rb") as stream:
        return stream.read(limit + 1)


def alive(pid):
    if type(pid) is not int or pid <= 0:
        return None
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        kernel.GetExitCodeProcess.restype = ctypes.c_int
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle.restype = ctypes.c_int
        handle = kernel.OpenProcess(0x1000, 0, pid)
        if not handle:
            return False if ctypes.get_last_error() == 87 else None
        try:
            code = ctypes.c_uint32()
            return code.value == 259 if kernel.GetExitCodeProcess(handle, ctypes.byref(code)) else None
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return None


def timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return stamp if stamp.tzinfo else stamp.replace(tzinfo=LOCAL_TZ)
    except ValueError:
        return None


def finite_positive(value):
    return type(value) in (int, float) and 0 <= value < float("inf")


def plain(value):
    if isinstance(value, str):
        return value.replace("\x00", "")[:600]
    if value is None or type(value) in (bool, int, float):
        return value
    if isinstance(value, dict):
        return {str(k)[:100]: plain(v) for k, v in list(value.items())[:30] if not isinstance(v, (dict, list))}
    if isinstance(value, list):
        return [plain(v) for v in value[:30] if not isinstance(v, (dict, list))]
    return None


def inspect(run=RUN_DIR):
    run = Path(run).absolute()
    if run.resolve() != run:
        raise ValueError("Pilot run path redirected")
    now = datetime.now(timezone.utc)
    record, notes = {}, []
    snapshot = run / STATUS_PATH
    try:
        raw = bounded_read(snapshot)
        if len(raw) > LIMIT:
            raise ValueError("Progress snapshot oversized")
        record = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(record, dict):
            raise ValueError("Progress snapshot must be an object")
        json.dumps(record, allow_nan=False)
    except FileNotFoundError:
        record = {}
    except (OSError, ValueError, TypeError) as exc:
        record = {}
        notes.append(f"进度快照暂不可用：{type(exc).__name__}")
    stage = plain(record.get("stage") or record.get("phase"))
    state = plain(record.get("status")) or ("snapshot_unverified" if notes else "waiting_for_worker")
    pid = record.get("pid") if type(record.get("pid")) is int else record.get("worker_pid")
    running = alive(pid)
    if running is False and state in ("running", "started", "starting"):
        notes.append("进度记录仍标注运行中，但其 PID 未存活，请检查日志。")
    stamp = timestamp(record.get("updated_at") or record.get("updated_at_utc") or record.get("timestamp"))
    if stamp is None and record:
        try:
            stamp = datetime.fromtimestamp(snapshot.stat().st_mtime, timezone.utc)
        except OSError:
            pass
    age = round((now - stamp).total_seconds(), 1) if stamp else None
    eta = record.get("eta_remaining_seconds_range")
    if not (isinstance(eta, list) and len(eta) == 2 and all(finite_positive(x) for x in eta) and eta[0] <= eta[1]):
        eta = record.get("eta_remaining_seconds", record.get("eta_seconds"))
        eta = [eta, eta] if finite_positive(eta) else None
    metrics = {k: plain(v) for k, v in record.items() if COUNT.fullmatch(k)}
    for key in ("counts", "progress", "jobs", "steps", "rollouts", "elapsed_seconds", "current_job", "current_model", "current_condition"):
        if key in record:
            metrics[key] = plain(record[key])
    log_metadata = {}
    for filename in LOG_NAMES:
        log = run / filename
        try:
            if log.resolve() == log and log.is_file():
                stat = log.stat()
                log_metadata[filename] = {"bytes": stat.st_size, "updated_at": datetime.fromtimestamp(stat.st_mtime, LOCAL_TZ).isoformat(timespec="seconds")}
        except OSError:
            continue
    for key in ("error", "error_type", "message"):
        if isinstance(record.get(key), str) and record[key]:
            notes.append(plain(record[key]))
    return {"title": "NC S4 · 自适应记忆线性试验", "status": state, "stage": stage, "progress": metrics,
            "generated_at_local": now.astimezone(LOCAL_TZ).isoformat(timespec="seconds"), "monitor_pid": os.getpid(),
            "worker_state_reported_at": stamp.astimezone(LOCAL_TZ).isoformat(timespec="seconds") if stamp else None,
            "worker_state_age_s": age, "worker_pid": pid, "worker_pid_alive_unbound": running,
            "eta_remaining_seconds_range": eta, "eta_basis": plain(record.get("eta_basis")),
            "source": str(snapshot), "log_metadata": log_metadata, "notes": notes, "refresh_seconds": INTERVAL,
            "scope": "linear development pilot only; no protected data, hardware or confirmatory release",
            "worker_control_enabled": False}


def report_text(state):
    lines = [state["title"], f"采样：{state['generated_at_local']}；刷新：{INTERVAL} 秒", f"状态：{state['status']}；阶段：{state['stage'] or '待发布'}",
             f"工作 PID：{state['worker_pid']}；存活（进程探测）：{state['worker_pid_alive_unbound']}；状态距今 {state['worker_state_age_s']} 秒"]
    for key, value in state["progress"].items():
        lines.append(f"{key}：{json.dumps(value, ensure_ascii=False)}")
    eta = state["eta_remaining_seconds_range"]
    if eta:
        lines.append(f"预计剩余：{eta[0]:.1f}–{eta[1]:.1f} 秒；依据：{state['eta_basis'] or '工作进程报告'}")
    else:
        lines.append("预计剩余：等待工作进程发布。")
    for name, item in state["log_metadata"].items():
        lines.append(f"日志 {name}：{item['bytes']} 字节；更新 {item['updated_at']}")
    lines.extend(state["notes"])
    lines.extend(["", "来源：" + state["source"], "仅线性开发试验；此页不训练、不启动正式测试，也不读取受保护材料。"])
    return "\n".join(lines) + "\n"


def page(state):
    return (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta http-equiv="refresh" content="{INTERVAL}"><title>NC S4 · 线性试验</title>'
            '<style>body{margin:28px auto;max-width:1040px;padding:20px;background:#10171f;color:#e8edf3;font:15px/1.65 system-ui}'
            'a{color:#73c7ff;margin-right:18px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#192431;padding:20px;border-radius:8px}</style>'
            '</head><body><h1>NC S4 · 自适应记忆</h1><p><a href="/status.json">实时 JSON</a><a href="/progress.txt">文本进度</a></p><pre>'
            + html.escape(report_text(state)) + '</pre></body></html>')


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route = self.path.partition("?")[0]
        if route not in {"/", "/index.html", "/status.json", "/progress.txt"}:
            self.send_error(404)
            return
        state = inspect()
        if route == "/status.json":
            text, content_type = json.dumps(state, ensure_ascii=False, indent=2), "application/json"
        elif route == "/progress.txt":
            text, content_type = report_text(state), "text/plain"
        else:
            text, content_type = page(state), "text/html"
        raw = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Print one read-only snapshot and exit")
    args = parser.parse_args()
    if args.once:
        print(json.dumps(inspect(), ensure_ascii=True, indent=2))
        return
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
