"""Read-only loopback progress for the Reacher boundary confirmation."""

from functools import partial
from pathlib import Path

import watch_reacher_bandwidth as dashboard


RUN_DIR = Path(__file__).resolve().parent / "runs" / "reacher_bandwidth_boundary_20261117"
PORT = 8789
TITLE = "Reacher 虚拟台架 · 力矩响应边界复验"
STAGES = {
    **dashboard.STAGES,
    "initial_1ms": "运行 1.0 ms 主复验",
    "first_analysis": "核验 1.0 ms 判据并选择下一档",
    "branch_rollouts": "运行条件分支复验",
}
SUMMARY_KEYS = (
    *dashboard.SUMMARY_KEYS,
    "first_tau_ms", "second_tau_ms", "first_passed", "second_passed",
    "highest_confirmed_tau_ms", "confirmed_cutoff_hz",
)


if __name__ == "__main__":
    dashboard.snapshot = partial(dashboard.snapshot, RUN_DIR)
    dashboard.TITLE = TITLE
    dashboard.PORT = PORT
    dashboard.STAGES = STAGES
    dashboard.SUMMARY_KEYS = SUMMARY_KEYS
    dashboard.main()
