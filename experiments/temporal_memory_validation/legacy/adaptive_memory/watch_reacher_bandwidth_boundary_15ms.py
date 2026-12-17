"""Read-only loopback progress for the Reacher 1.5 ms boundary confirmation."""

from functools import partial
from pathlib import Path

import watch_reacher_bandwidth as dashboard
from watch_reacher_bandwidth_boundary import STAGES, SUMMARY_KEYS


RUN_DIR = Path(__file__).resolve().parent / "runs" / "reacher_bandwidth_boundary_15ms_20261117"
PORT = 8792
TITLE = "Reacher 虚拟台架 · 1.5 ms 响应边界复验"
BRANCH_STAGES = {
    **STAGES,
    "initial_1ms": "运行 1.5 ms 主复验",
    "first_analysis": "核验 1.5 ms 判据并选择下一档",
    "branch_rollouts": "运行 1.75 ms 或 1.375 ms 分支复验",
}


if __name__ == "__main__":
    dashboard.snapshot = partial(dashboard.snapshot, RUN_DIR)
    dashboard.TITLE = TITLE
    dashboard.PORT = PORT
    dashboard.STAGES = BRANCH_STAGES
    dashboard.SUMMARY_KEYS = SUMMARY_KEYS
    dashboard.main()
