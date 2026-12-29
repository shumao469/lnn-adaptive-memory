"""Read-only loopback progress for the Reacher focused bandwidth confirmation."""

from functools import partial
from pathlib import Path

import watch_reacher_bandwidth as dashboard


RUN_DIR = Path(__file__).resolve().parent / "runs" / "reacher_bandwidth_confirm_20261116"
PORT = 8788
TITLE = "Reacher 虚拟台架 · 带宽格点复验"


if __name__ == "__main__":
    dashboard.snapshot = partial(dashboard.snapshot, RUN_DIR)
    dashboard.TITLE = TITLE
    dashboard.PORT = PORT
    dashboard.main()
