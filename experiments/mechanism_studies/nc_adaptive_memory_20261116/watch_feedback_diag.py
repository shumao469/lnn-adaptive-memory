"""Read-only local dashboard for the double-integrator feedback diagnostic."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import json
from pathlib import Path

import watch
import watch_factorial


RUN_DIR = Path(__file__).resolve().parent / "runs" / "feedback_diag_20261116"
HOST, PORT = "127.0.0.1", 8781
TITLE = "NC S4 · 双积分器反馈诊断"
ROUTES = {"/": "html", "/index.html": "html", "/status.json": "json", "/progress.txt": "text"}
SUMMARY_NAMES = ("summary.json", "feedback_summary.json", "feedback_diag_summary.json", "diagnostic_summary.json")


def snapshot(run=RUN_DIR):
    run = Path(run).absolute()
    state = watch_factorial.snapshot(run)
    state.update(title=TITLE, scope="synthetic double-integrator feedback diagnostic; not hardware or formal validation",
                 files={}, summaries={})
    # Report source output metadata; never serve a path or directory directly.
    try:
        paths = sorted(run.iterdir()) if run.resolve() == run and run.is_dir() else []
    except OSError:
        paths = []
    for path in paths:
        try:
            if path.suffix not in (".json", ".jsonl", ".log") or path.resolve() != path or not path.is_file():
                continue
            state["files"][path.name] = path.stat().st_size
            if state["status"] == "completed" and path.name in SUMMARY_NAMES:
                raw = watch.bounded_read(path, limit=watch.LIMIT)
                if len(raw) > watch.LIMIT:
                    continue
                data = json.loads(raw.decode("utf-8-sig"))
                if not isinstance(data, dict):
                    continue
                json.dumps(data, allow_nan=False)
                # Compact metadata only; not an assertion of independently verified results.
                keys = ("status", "scope", "completed_at_utc", "elapsed_seconds", "protocol_sha256", "rows",
                        "row_count", "rollout_counts", "paired_rows", "paired_rollouts", "source_protocol_sha256")
                state["summaries"][path.name] = {k: watch.plain(data[k]) for k in keys if k in data}
        except (OSError, ValueError, TypeError):
            continue
    return state


def report(state):
    base = watch_factorial.report(state).replace("仅合成析因开发试验；", "仅合成双积分器反馈诊断；")
    lines = [base.rstrip(), "", "输出文件（文件大小，不代表任务完成）："]
    lines.extend(f"- {name}：{size:,} 字节" for name, size in state["files"].items())
    if not state["files"]:
        lines.append("- 等待工作进程。")
    if state["summaries"]:
        lines.extend(["", "工作进程完成摘要（尚未由监控独立核验）："])
        lines.extend(f"- {name}：{json.dumps(value, ensure_ascii=False)}" for name, value in state["summaries"].items())
    return "\n".join(lines) + "\n"


def page(state):
    return (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="{watch.INTERVAL}">'
            '<title>NC S4 · 反馈诊断</title><style>body{margin:26px auto;max-width:1030px;padding:20px;background:#10171f;color:#e8edf3;font:15px/1.65 system-ui}'
            'a{color:#73c7ff;margin-right:18px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#192431;padding:20px;border-radius:8px}</style></head>'
            '<body><h1>NC S4 · 双积分器反馈诊断</h1><p><a href="/status.json">实时 JSON</a><a href="/progress.txt">文本进度</a></p><pre>'
            + html.escape(report(state)) + '</pre></body></html>')


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        fmt = ROUTES.get(self.path.partition("?")[0])
        if fmt is None:
            self.send_error(404)
            return
        try:
            s = snapshot()
            if fmt == "json":
                body, mime = json.dumps(s, ensure_ascii=False, indent=2, allow_nan=False), "application/json"
            elif fmt == "text":
                body, mime = report(s), "text/plain"
            else:
                body, mime = page(s), "text/html"
        except (OSError, ValueError, TypeError):
            self.send_error(503, "Diagnostic progress unavailable")
            return
        raw = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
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
    parser.add_argument("--once", action="store_true", help="Read one snapshot without listening")
    args = parser.parse_args()
    if args.once:
        print(json.dumps(snapshot(), ensure_ascii=True, indent=2, allow_nan=False))
        return
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
