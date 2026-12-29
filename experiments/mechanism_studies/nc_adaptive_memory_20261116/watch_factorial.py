"""Read-only loopback dashboard for the S4 synthetic factorial pilot."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import json
from pathlib import Path

import watch


RUN_DIR = Path(__file__).resolve().parent / "runs" / "factorial_20261116"
HOST, PORT = "127.0.0.1", 8780
TITLE = "NC S4 · 析因开发试验"
SCOPE = "synthetic factorial development pilot; no protected data, hardware, or formal release"


def eta_range(value):
    if isinstance(value, list) and len(value) == 2 and all(watch.finite_positive(x) for x in value) and value[0] <= value[1]:
        return value
    if watch.finite_positive(value):
        return [value, value]
    return None


def snapshot(run=RUN_DIR):
    run = Path(run).absolute()
    result = watch.inspect(run)
    result.update(title=TITLE, scope=SCOPE, total_eta_remaining_seconds_range=None, current_condition=None)
    try:
        data = watch.bounded_read(run / "progress.json")
        if len(data) > watch.LIMIT:
            return result
        obj = json.loads(data.decode("utf-8-sig"))
        if not isinstance(obj, dict):
            return result
        json.dumps(obj, allow_nan=False)
    except (OSError, ValueError, TypeError):
        return result
    # The base and detail reads can straddle an atomic publication. Never mix
    # details from a different stage, worker or observed count.
    phase = obj.get("stage") or obj.get("phase")
    pid = obj.get("pid") if type(obj.get("pid")) is int else obj.get("worker_pid")
    if phase != result["stage"] or pid != result["worker_pid"] or obj.get("status") != result["status"]:
        return result
    if any(obj.get(k) != result["progress"].get(k) for k in ("jobs_completed", "jobs_expected")):
        return result
    value = next((obj[key] for key in ("total_eta_remaining_seconds_range", "eta_total_remaining_seconds_range",
                                     "eta_remaining_total_seconds_range", "total_eta_remaining_seconds") if key in obj), None)
    result["total_eta_remaining_seconds_range"] = eta_range(value)
    result["current_condition"] = watch.plain(obj.get("current_condition"))
    if result["current_condition"] is not None:
        result["progress"]["current_condition"] = result["current_condition"]
    return result


def report(state):
    text = watch.report_text(state).replace("仅线性开发试验；", "仅合成析因开发试验；")
    eta = state["total_eta_remaining_seconds_range"]
    if eta is not None:
        text = text.replace("\n来源：", f"\n整项预计剩余：{eta[0]:.1f}–{eta[1]:.1f} 秒。\n来源：", 1)
    return text


def page(state):
    return (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="{watch.INTERVAL}">'
            '<title>NC S4 · 析因试验</title><style>body{margin:26px auto;max-width:1030px;padding:20px;background:#10171f;color:#e8edf3;font:15px/1.65 system-ui}'
            'a{color:#73c7ff;margin-right:18px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#192431;padding:20px;border-radius:8px}</style></head>'
            '<body><h1>NC S4 · 析因试验</h1><p><a href="/status.json">实时 JSON</a><a href="/progress.txt">文本进度</a></p><pre>'
            + html.escape(report(state)) + '</pre></body></html>')


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route = self.path.partition("?")[0]
        if route not in {"/", "/index.html", "/status.json", "/progress.txt"}:
            self.send_error(404)
            return
        try:
            state = snapshot()
        except (OSError, ValueError):
            self.send_error(503, "Pilot progress unavailable")
            return
        if route == "/status.json":
            body, media = json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False), "application/json"
        elif route == "/progress.txt":
            body, media = report(state), "text/plain"
        else:
            body, media = page(state), "text/html"
        raw = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", media + "; charset=utf-8")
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
    parser.add_argument("--once", action="store_true", help="Print one snapshot; no listener or file writes")
    args = parser.parse_args()
    if args.once:
        print(json.dumps(snapshot(), ensure_ascii=True, indent=2, allow_nan=False))
        return
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
