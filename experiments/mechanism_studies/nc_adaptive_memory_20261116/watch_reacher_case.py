"""Read-only local progress for the Reacher scene audit and candidate retest."""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import html
import json
from pathlib import Path

import watch
import watch_factorial
import watch_reacher_margin as margin
import watch_reacher_retest as retest


RUN_DIR = Path(__file__).resolve().parent / "runs" / "reacher_case_20261116"
HOST, PORT = "127.0.0.1", 8784
TITLE = "NC · Reacher 场景审计与复验"
STAGES = {
    "prepare_inputs": "核验来源与检查点",
    "scene_audit": "审计 R↑ 配对轨迹与控制代价",
    "exploratory_calibration": "在开发场景筛查候选改动",
    "paired_reacher_feedback": "运行新场景配对闭环",
    "paired_analysis": "核验跟踪容差与控制代价",
    "complete": "完成",
}
SUMMARY_KEYS = (
    "status", "elapsed_seconds", "audit_scenes", "calibration_rollouts", "rollouts",
    "total_rollouts", "paired_scenes", "failure_counts", "checks_passed",
    "selected_candidate", "decision", "protocol_sha256",
)


def snapshot(run=RUN_DIR):
    run = Path(run).absolute()
    state = watch_factorial.snapshot(run)
    state.update(title=TITLE, scope="Reacher 测量噪声升高仿真场景审计与复验",
                 summary=None, delay_gates=None)
    state["stage_label"] = STAGES.get(state["stage"], state["stage"])
    state["status_label"] = retest.STATUSES.get(state["status"], state["status"])
    if state["status"] == "completed":
        try:
            summary = margin.read_object(run / "summary.json")
            state["summary"] = {key: watch.plain(summary[key]) for key in SUMMARY_KEYS if key in summary}
        except (OSError, TypeError, ValueError):
            pass
        try:
            state["delay_gates"] = margin.delay_gates(run)
        except (OSError, TypeError, ValueError):
            pass
    return state


def report(state):
    text = retest.report(state)
    if state["delay_gates"]:
        outcomes = "，".join(f"{int(delay) * 20} ms {'通过' if ok else '未通过'}"
                             for delay, ok in state["delay_gates"].items())
        text = text.replace("数据来源", f"各档判据 {outcomes}\n数据来源", 1)
    return text


def page(state):
    return (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="{watch.INTERVAL}">'
            f'<title>{TITLE}</title><style>body{{margin:26px auto;max-width:1030px;padding:20px;background:#10171f;color:#e8edf3;font:15px/1.65 system-ui}}'
            'a{color:#73c7ff;margin-right:18px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#192431;padding:20px;border-radius:8px}</style></head>'
            f'<body><h1>{TITLE}</h1><p><a href="/status.json">实时 JSON</a><a href="/progress.txt">文本进度</a></p><pre>'
            + html.escape(report(state)) + '</pre></body></html>')


class Handler(retest.Handler):
    def do_GET(self):
        media = retest.MEDIA_BY_ROUTE.get(self.path.partition("?")[0])
        if media is None:
            self.send_error(404)
            return
        try:
            state = snapshot()
            if media == "application/json":
                body = json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False)
            elif media == "text/plain":
                body = report(state)
            else:
                body = page(state)
        except (OSError, TypeError, ValueError):
            self.send_error(503, "Reacher scene progress unavailable")
            return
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Print one snapshot and exit")
    args = parser.parse_args()
    if args.once:
        print(json.dumps(snapshot(), ensure_ascii=True, indent=2, allow_nan=False))
        return
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
