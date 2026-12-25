"""The plan keeps being played while a solve is running."""

import sys
import threading
import time

import numpy as np
import pytest

from nmpc_acados_px4_utils.controller.nmpc import ControlPlan


def test_stage_follows_elapsed_time():
    plan = ControlPlan(t0=10.0, u=np.arange(50 * 4).reshape(50, 4), dt=0.04)
    assert [plan.index(10.0 + t) for t in (-0.01, 0.0, 0.039, 0.041, 0.1, 5.0)] == [0, 0, 0, 1, 2, 49]


@pytest.fixture(scope='module')
def mpc():
    from nmpc_acados_px4_utils.controller.nmpc import QuadrotorEulerErrMPC, QuadrotorEulerModel
    return QuadrotorEulerErrMPC(False, QuadrotorEulerModel(mass=2.0643), 2.0, 50)


def test_other_threads_run_during_a_solve(mpc):
    """Solve back to back for a second; a thread that wakes every 1 ms must not stall."""
    sys.setswitchinterval(5e-4)
    done = threading.Event()
    gaps = []

    def publisher():
        last = time.monotonic()
        while not done.is_set():
            time.sleep(0.001)
            now = time.monotonic()
            gaps.append(now - last)
            last = now
    th = threading.Thread(target=publisher)
    th.start()
    end = time.monotonic() + 1.0
    while time.monotonic() < end:
        mpc.ocp_solver.solve()
    done.set()
    th.join()
    assert np.percentile(gaps, 95) < 0.005
