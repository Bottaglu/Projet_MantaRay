import numpy as np
import pytest

from manta_sim.body import (
    body_accel,
    body_params_from_config,
    coriolis_added,
    coriolis_rigid_body,
    damping_matrix,
    kinetic_energy,
)
from manta_sim.config import load_config
from manta_sim.frames import quat_from_euler

ID = np.array([1.0, 0, 0, 0])
Z6 = np.zeros(6)


def params(**ov):
    return body_params_from_config(load_config(overrides=ov or None))


def test_neutral_at_rest_stays_still():
    p = params(**{"body.buoyancy_ratio": 1.0})
    assert body_accel(Z6, ID, Z6, p) == pytest.approx(np.zeros(6), abs=1e-12)


def test_heavy_sinks():
    p = params(**{"body.buoyancy_ratio": 0.98})
    assert body_accel(Z6, ID, Z6, p)[2] > 0


def test_restoring_pitch():
    p = params(**{"body.buoyancy_ratio": 1.0, "body.z_g": 0.01})
    q = quat_from_euler(0.0, np.radians(10), 0.0)
    assert body_accel(Z6, q, Z6, p)[4] < 0


def test_coriolis_does_no_work():
    p = params()
    rng = np.random.default_rng(0)
    for _ in range(100):
        nu = rng.normal(size=6)
        C = coriolis_rigid_body(nu, p) + coriolis_added(nu, p)
        assert nu @ C @ nu == pytest.approx(0, abs=1e-12)


def test_damping_dissipates():
    p = params()
    rng = np.random.default_rng(1)
    for _ in range(50):
        nu = rng.normal(size=6)
        assert nu @ damping_matrix(nu, p) @ nu > 0


def test_no_damping_flag_and_energy_helper():
    p = params()
    p.include_damping = False
    assert np.all(damping_matrix(np.ones(6), p) == 0)
    assert kinetic_energy(np.ones(6), p) == pytest.approx(0.5 * np.ones(6) @ p.M @ np.ones(6))
