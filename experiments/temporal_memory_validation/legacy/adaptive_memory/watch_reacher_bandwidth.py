"""Read-only loopback progress for the Reacher actuator-bandwidth scan."""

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


RUN_DIR = Path(__file__).resolve().parent / "runs" / "reacher_bandwidth_20261116"
HOST, PORT = "127.0.0.1", 8787
TITLE = "Reacher 虚拟台架 · 执行器带宽扫描"
STAGES = {
    "prep": "核验检查点和新快轨迹",
    "commissioning": "核验编码器、执行器响应与装调接口",
    "bandwidth_rollouts": "运行消融与力矩响应扫描",
    "paired_analysis": "核验配对、跟踪容差和控制代价",
    "complete": "完成",
}
SUMMARY_KEYS = (
    "status", "elapsed_seconds", "rollouts", "total_rollouts", "paired_scenes",
    "failure_counts", "checks_passed", "decision", "protocol_sha256",
)
RANGE_KEYS = (
    "passing_tau_ms", "max_passing_tau_ms", "min_bandwidth_hz", "next_failing_tau_ms",
    "next_failing_bandwidth_hz", "tested_tau_ms", "selected_profile",
)


def available(path):
    try:
        return margin.read_object(path)
    except (OSError, TypeError, ValueError):
        return {}


def same_snapshot(record, state):
    return (
        (record.get("stage") or record.get("phase")) == state["stage"]
        and record.get("status") == state["status"]
        and record.get("pid", record.get("worker_pid")) == state["worker_pid"]
        and all(record.get(k) == state["progress"].get(k)
                for k in ("jobs_completed", "jobs_expected"))
    )


def profile_progress(record):
    details = record.get("profile_progress")
    if not isinstance(details, dict):
        return {}
    keys = ("completed", "expected", "tau_ms", "encoder_bits", "status")
    return {
        str(profile)[:100]: {key: watch.plain(item[key]) for key in keys if key in item}
        for profile, item in list(details.items())[:30] if isinstance(item, dict)
    }


def bandwidth_result(summary, analysis):
    for result in (summary.get("bandwidth_range"), summary, analysis.get("bandwidth_range"), analysis):
        if isinstance(result, dict):
            view = {key: watch.plain(result[key]) for key in RANGE_KEYS if key in result}
            if view:
                return view
    return None


def snapshot(run=RUN_DIR):
    run = Path(run).absolute()
    state = watch_factorial.snapshot(run)
    state.update(title=TITLE, scope="配对快轨迹的 Reacher 虚拟台架",
                 summary=None, bandwidth_range=None, profile_progress={})
    state["stage_label"] = STAGES.get(state["stage"], state["stage"])
    state["status_label"] = retest.STATUSES.get(state["status"], state["status"])
    record = available(run / "progress.json")
    if same_snapshot(record, state):
        state["profile_progress"] = profile_progress(record)
    if state["status"] == "completed":
        summary = available(run / "summary.json")
        analysis = available(run / "analysis.json")
        state["summary"] = {key: watch.plain(summary[key]) for key in SUMMARY_KEYS if key in summary}
        state["bandwidth_range"] = bandwidth_result(summary, analysis)
    return state


def report(state):
    text = retest.report(state)
    details = []
    for profile, cell in state["profile_progress"].items():
        done, expected = cell.get("completed"), cell.get("expected")
        count = f" {done:,} / {expected:,}" if type(done) is int and type(expected) is int else ""
        tau = cell.get("tau_ms")
        response = f"，τ={tau:g} ms" if watch.finite_positive(tau) else ""
        bits = cell.get("encoder_bits")
        encoder = f"，{bits} 位编码器" if type(bits) is int and bits > 0 else ""
        details.append(f"{profile}{count}{response}{encoder}")
    if state["bandwidth_range"]:
        results = state["bandwidth_range"]
        tau = results.get("max_passing_tau_ms")
        hz = results.get("min_bandwidth_hz")
        failing = results.get("next_failing_tau_ms")
        if watch.finite_positive(tau):
            details.append(f"最慢达标响应 τ={tau:g} ms")
        if watch.finite_positive(hz):
            details.append(f"达标格点对应最低带宽 {hz:.1f} Hz")
        if watch.finite_positive(failing):
            details.append(f"相邻未达标格点 τ={failing:g} ms")
        if not watch.finite_positive(tau) and "passing_tau_ms" in results:
            points = results["passing_tau_ms"]
            details.append(f"达标格点 τ（ms）{points}")
    if details:
        text = text.replace("数据来源", "\n".join(details) + "\n数据来源", 1)
    return text


def page(state):
    return (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="{watch.INTERVAL}">'
        f'<title>{TITLE}</title><style>body{{margin:26px auto;max-width:1030px;color:#e8edf3;background:#10171f;padding:20px;font:15px/1.65 system-ui}}'
        'a{color:#73c7ff;margin-right:18px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#192431;padding:20px;border-radius:8px}</style>'
        f'</head><body><h1>{TITLE}</h1><p><a href="/status.json">实时 JSON</a><a href="/progress.txt">文本进度</a></p><pre>'
        + html.escape(report(state)) + '</pre></body></html>'
    )


class Handler(retest.Handler):
    def do_GET(self):
        media = retest.MEDIA_BY_ROUTE.get(self.path.partition("?")[0])
        if media is None:
            self.send_error(404)
            return
        try:
            state = snapshot()
            if media == "application/json":
                content = json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False)
            elif media == "text/plain":
                content = report(state)
            else:
                content = page(state)
        except (OSError, TypeError, ValueError):
            self.send_error(503, "Reacher bandwidth progress unavailable")
            return
        raw = content.encode("utf-8")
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
