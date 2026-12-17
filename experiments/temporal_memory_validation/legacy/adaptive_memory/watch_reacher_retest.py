"""Read-only localhost progress monitor for the Reacher paired simulation."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import json
from pathlib import Path

import watch
import watch_factorial


RUN_DIR = Path(__file__).resolve().parent / "runs" / "reacher_retest_20261116"
HOST, PORT = "127.0.0.1", 8782
TITLE = "NC · Reacher 闭环复验"
STAGES = {
    "prepare_inputs": "准备模型与新配对场景",
    "train_residual": "训练固定增益残差观测器",
    "paired_reacher_feedback": "运行配对闭环",
    "paired_analysis": "核验配对并汇总指标",
    "complete": "完成",
}
STATUSES = {
    "waiting_for_worker": "等待计算进程",
    "running": "计算中",
    "completed": "已完成",
    "needs_attention": "需检查日志",
    "failed": "计算失败",
    "snapshot_unverified": "进度快照待核验",
}
MEDIA_BY_ROUTE = {
    "/": "text/html",
    "/index.html": "text/html",
    "/status.json": "application/json",
    "/progress.txt": "text/plain",
}


def snapshot(run=RUN_DIR):
    run = Path(run).absolute()
    state = watch_factorial.snapshot(run)
    state.update(title=TITLE, scope="Reacher 小规模配对闭环仿真", summary=None)
    state["stage_label"] = STAGES.get(state["stage"], state["stage"])
    state["status_label"] = STATUSES.get(state["status"], state["status"])
    try:
        if state["status"] == "completed":
            raw = watch.bounded_read(run / "summary.json")
            if len(raw) <= watch.LIMIT:
                summary = json.loads(raw.decode("utf-8-sig"))
                if isinstance(summary, dict):
                    json.dumps(summary, allow_nan=False)
                    keys = ("status", "elapsed_seconds", "protocol_sha256", "rollout_counts",
                            "trial_counts", "row_count", "paired_rows", "paired_rollouts", "completed_at_utc")
                    state["summary"] = {key: watch.plain(summary[key]) for key in keys if key in summary}
    except (OSError, TypeError, ValueError):
        pass
    return state


def report(state):
    stage_label = state["stage_label"] or "等待发布"
    lines = [f"更新时间 {state['generated_at_local']} · 每 {watch.INTERVAL} 秒刷新",
             f"{state['status_label']} · {stage_label}"]
    progress = state["progress"]
    done, expected = progress.get("jobs_completed"), progress.get("jobs_expected")
    if type(done) is int and type(expected) is int:
        lines.append(f"当前阶段 {done:,} / {expected:,}")
    condition = state["current_condition"]
    if condition is not None:
        lines.append(f"当前场景 {json.dumps(condition, ensure_ascii=False)}")
    for label, key in (("当前阶段预计剩余", "eta_remaining_seconds_range"),
                       ("全程预计剩余", "total_eta_remaining_seconds_range")):
        eta = state[key]
        if eta:
            lines.append(f"{label} {eta[0]:.0f}–{eta[1]:.0f} 秒")
    elapsed = progress.get("elapsed_seconds_total", progress.get("elapsed_seconds"))
    if watch.finite_positive(elapsed):
        lines.append(f"已运行 {elapsed:.0f} 秒")
    if state["summary"]:
        lines.append("完成摘要 " + json.dumps(state["summary"], ensure_ascii=False))
    lines.extend(state["notes"])
    lines.append(f"数据来源 {state['source']}")
    return "\n".join(lines) + "\n"


def page(state):
    return (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="{watch.INTERVAL}">'
            f'<title>{TITLE}</title><style>body{{margin:26px auto;max-width:1030px;padding:20px;background:#10171f;color:#e8edf3;font:15px/1.65 system-ui}}'
            'a{color:#73c7ff;margin-right:18px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#192431;padding:20px;border-radius:8px}</style></head>'
            f'<body><h1>{TITLE}</h1><p><a href="/status.json">实时 JSON</a><a href="/progress.txt">文本进度</a></p><pre>'
            + html.escape(report(state)) + '</pre></body></html>')


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        media = MEDIA_BY_ROUTE.get(self.path.partition("?")[0])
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
        except (OSError, ValueError, TypeError):
            self.send_error(503, "Reacher progress unavailable")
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

    def log_message(self, *_):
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
