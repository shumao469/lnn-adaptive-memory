"""Read-only loopback progress for Reacher's 1.484375 ms confirmation."""

from functools import partial
from pathlib import Path

import watch_reacher_bandwidth as dashboard
from watch_reacher_bandwidth_boundary import STAGES, SUMMARY_KEYS


RUN_DIR = Path(__file__).resolve().parent / "runs" / "reacher_bandwidth_boundary_1484375ms_20261117"
PORT = 8794
TITLE = "Reacher 虚拟台架 · 1.484375 ms 响应边界复验"
BRANCH_STAGES = {
    **STAGES,
    "initial_1ms": "运行 1.484375 ms 主复验",
    "first_analysis": "核验 1.484375 ms 判据并选择下一档",
    "branch_rollouts": "运行 1.4921875 ms 或 1.4765625 ms 分支复验",
}


def report(state):
    text = dashboard.retest.report(state)
    details = []
    for name, profile in state["profile_progress"].items():
        completed, expected = profile.get("completed"), profile.get("expected")
        count = f" {completed:,} / {expected:,}" if type(completed) is int and type(expected) is int else ""
        tau, bits = profile.get("tau_ms"), profile.get("encoder_bits")
        response = f"，τ={tau} ms" if dashboard.watch.finite_positive(tau) else ""
        encoder = f"，{bits} 位编码器" if type(bits) is int and bits > 0 else ""
        details.append(f"{name}{count}{response}{encoder}")
    results = state["bandwidth_range"] or {}
    for key, prefix, unit in (
        ("max_passing_tau_ms", "最慢达标响应 τ=", "ms"),
        ("min_bandwidth_hz", "达标格点对应最低带宽 ", "Hz"),
        ("next_failing_tau_ms", "相邻未达标格点 τ=", "ms"),
    ):
        value = results.get(key)
        if dashboard.watch.finite_positive(value):
            details.append(f"{prefix}{value} {unit}")
    if not dashboard.watch.finite_positive(results.get("max_passing_tau_ms")) and "passing_tau_ms" in results:
        details.append(f"达标格点 τ（ms）{results['passing_tau_ms']}")
    if details:
        text = text.replace("数据来源", "\n".join(details) + "\n数据来源", 1)
    return text


if __name__ == "__main__":
    dashboard.snapshot = partial(dashboard.snapshot, RUN_DIR)
    dashboard.TITLE = TITLE
    dashboard.PORT = PORT
    dashboard.STAGES = BRANCH_STAGES
    dashboard.SUMMARY_KEYS = SUMMARY_KEYS
    dashboard.report = report
    dashboard.main()
