import numpy as np

from manta_sim.frames import (
    paper_to_body,
    quat_derivative,
    quat_from_euler,
    quat_mul,
    quat_normalize,
    quat_to_euler,
    quat_to_rot,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def test_identity_rot():
    assert np.allclose(quat_to_rot(IDENTITY), np.eye(3))


def test_yaw_90_maps_body_x_to_east():
    R = quat_to_rot(quat_from_euler(0.0, 0.0, np.pi / 2))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_pitch_up_positive():
    R = quat_to_rot(quat_from_euler(0.0, np.radians(10), 0.0))
    assert (R @ [1, 0, 0])[2] < 0  # NED : nez vers le haut = z négatif


def test_euler_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(100):
        roll, yaw = rng.uniform(-np.pi, np.pi, 2)
        pitch = rng.uniform(-np.radians(85), np.radians(85))
        out = quat_to_euler(quat_from_euler(roll, pitch, yaw))
        assert np.allclose(out, (roll, pitch, yaw), atol=1e-9)


def test_quat_mul_composes_rotations():
    a = quat_from_euler(0.3, -0.2, 0.5)
    b = quat_from_euler(-0.1, 0.4, 0.2)
    assert np.allclose(quat_to_rot(quat_mul(a, b)), quat_to_rot(a) @ quat_to_rot(b))


def test_quat_normalize():
    assert np.isclose(np.linalg.norm(quat_normalize([2.0, 0, 0, 0])), 1.0)


def test_derivative_matches_finite_difference():
    omega = np.array([0.3, -0.5, 0.8])
    q = quat_from_euler(0.2, 0.1, -0.4)
    q0, n = q.copy(), 100000
    dt = 1.0 / n
    for _ in range(n):  # RK4
        k1 = quat_derivative(q, omega)
        k2 = quat_derivative(q + 0.5 * dt * k1, omega)
        k3 = quat_derivative(q + 0.5 * dt * k2, omega)
        k4 = quat_derivative(q + dt * k3, omega)
        q = q + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    angle = np.linalg.norm(omega)
    axis = omega / angle
    dq = np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])
    assert np.allclose(q, quat_mul(q0, dq), atol=1e-6)


def test_paper_to_body_is_involution():
    w = np.arange(1.0, 7.0)
    assert np.array_equal(paper_to_body(paper_to_body(w)), w)


def test_paper_to_body_signs():
    assert np.array_equal(paper_to_body(np.ones(6)), [1, -1, -1, 1, -1, -1])
