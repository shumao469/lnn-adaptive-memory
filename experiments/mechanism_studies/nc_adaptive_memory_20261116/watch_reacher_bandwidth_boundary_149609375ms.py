"""Read-only loopback progress for Reacher's 1.49609375 ms confirmation."""

from functools import partial
from pathlib import Path

import watch_reacher_bandwidth as dashboard
from watch_reacher_bandwidth_boundary import STAGES, SUMMARY_KEYS
from watch_reacher_bandwidth_boundary_1484375ms import report


RUN_DIR = Path(__file__).resolve().parent / "runs" / "reacher_bandwidth_boundary_149609375ms_20261117"
PORT = 8795
TITLE = "Reacher 虚拟台架 · 1.49609375 ms 响应边界复验"
BRANCH_STAGES = {
    **STAGES,
    "initial_1ms": "运行 1.49609375 ms 主复验",
    "first_analysis": "核验 1.49609375 ms 判据并选择下一档",
    "branch_rollouts": "运行 1.498046875 ms 或 1.494140625 ms 分支复验",
}


if __name__ == "__main__":
    dashboard.snapshot = partial(dashboard.snapshot, RUN_DIR)
    dashboard.TITLE = TITLE
    dashboard.PORT = PORT
    dashboard.STAGES = BRANCH_STAGES
    dashboard.SUMMARY_KEYS = SUMMARY_KEYS
    dashboard.report = report
    dashboard.main()
