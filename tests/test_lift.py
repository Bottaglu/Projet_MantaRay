"""Portance corps + ailes (spec décision 10B et précisions : centre de surface, atan,
loi de plaque plane sin α·cos α), FRD au CdM.

Convention vérifiée en Task 9 : nez haut en nage avant ⇔ w > 0 (FRD) ; un moment de rappel
pour un nez haut est M_y < 0.
"""
import math

import numpy as np
import pytest

from manta_sim.config import load_config
from manta_sim.lift import body_lift

DEG = math.pi / 180


def cfg_with(**ov):
    return load_config(overrides={f"lift.{k}": v for k, v in ov.items()})


def nu_incidence(alpha, V=0.4):
    """Nage avant à la vitesse V, incidence alpha (nez haut ⇔ w > 0)."""
    return np.array([V * math.cos(alpha), 0, V * math.sin(alpha), 0, 0, 0])


def test_zero_speed_zero_lift():
    tau = body_lift(np.zeros(6), load_config())
    assert np.all(np.isfinite(tau))
    assert np.allclose(tau, 0.0)


@pytest.mark.parametrize("nu", [
    [0.4, 0, 0.03, 0, 0, 0],
    [0.3, 0.1, -0.05, 0.2, 0.5, -0.3],
    [0.2, 0, 0.1, 0, -1.0, 0],
])
def test_lift_perpendicular_to_flow(nu):
    cfg = load_config()
    nu = np.asarray(nu, dtype=float)
    tau = body_lift(nu, cfg)
    r_ac = np.array([-cfg["lift.x_ac"], 0, 0])
    v_ac = nu[:3] + np.cross(nu[3:], r_ac)
    v_xz = np.array([v_ac[0], 0, v_ac[2]])
    F = tau[:3]
    assert np.linalg.norm(F) > 0
    assert F[1] == 0.0
    assert abs(F @ v_xz) < 1e-12 * np.linalg.norm(F) * np.linalg.norm(v_xz) + 1e-15
    assert np.allclose(tau[3:], np.cross(r_ac, F))


def test_lift_points_up_for_nose_up():
    """α > 0 (w > 0) en nage avant : portance vers le haut du corps (F_z < 0 en FRD)."""
    tau = body_lift(nu_incidence(5 * DEG), cfg_with(x_ac=0.0))
    assert tau[2] < 0
    assert np.allclose(tau[3:], 0.0)


def test_lift_magnitude():
    cfg = load_config()
    a, V = 5 * DEG, 0.4
    tau = body_lift(nu_incidence(a, V), cfg)
    L = 0.5 * cfg["env.rho"] * cfg["lift.S_ref"] * cfg["lift.C_La"] * V ** 2 \
        * math.sin(a) * math.cos(a)
    assert np.linalg.norm(tau[:3]) == pytest.approx(L)


def test_nose_up_restores_when_ac_behind():
    nu = nu_incidence(5 * DEG)
    assert body_lift(nu, cfg_with(x_ac=0.03))[4] < 0      # CdP derrière le CdM : rappel
    assert body_lift(nu, cfg_with(x_ac=-0.03))[4] > 0     # CdP devant : déstabilisant


def test_pitch_rate_damped_when_ac_behind():
    """ω×r_ac : q > 0 (le nez monte) avec x_ac > 0 donne w_ac > 0 → M_y < 0 (amortissement)."""
    nu = np.array([0.4, 0, 0, 0, 0.5, 0])
    assert body_lift(nu, cfg_with(x_ac=0.03))[4] < 0


def test_flat_plate_law_zero_at_90_deg():
    """C_L = C_Lα·sin α·cos α : portance nulle à 90° (u = 0 exactement et u ≈ 0)."""
    cfg = load_config()
    for nu in ([0.0, 0, 0.3, 0, 0, 0], [1e-9, 0, 0.3, 0, 0, 0], [-1e-9, 0, -0.3, 0, 0, 0]):
        tau = body_lift(np.asarray(nu), cfg)
        assert np.all(np.isfinite(tau))
        assert np.allclose(tau, 0.0, atol=1e-6)  # continu : ∝ u·w, ≈ 5e-8 N à u = 1e-9


def test_pure_heave_no_spurious_thrust():
    """Pilonnement pur (u = 0) : aucune force d'avance F_x, ni aucune autre composante."""
    cfg = load_config()
    for w in (0.3, -0.3):
        tau = body_lift(np.array([0.0, 0, w, 0, 0, 0]), cfg)
        assert tau[0] == 0.0
        assert np.all(tau == 0.0)


def test_flat_plate_law_small_angle_slope():
    """Aux petits angles, même pente C_Lα que la loi linéaire ½ρ·S·C_Lα·V²·α."""
    cfg = load_config()
    V = 0.4
    k = 0.5 * cfg["env.rho"] * cfg["lift.S_ref"] * cfg["lift.C_La"] * V ** 2
    for a in (1e-3, 1 * DEG):
        L = np.linalg.norm(body_lift(nu_incidence(a, V), cfg)[:3])
        assert L == pytest.approx(k * a, rel=1e-3)
    a = 30 * DEG
    L = np.linalg.norm(body_lift(nu_incidence(a, V), cfg)[:3])
    assert L == pytest.approx(k * math.sin(a) * math.cos(a))


@pytest.mark.parametrize("w", [0.03, -0.03])
def test_reverse_flow_lift_opposes_heave(w):
    """Marche arrière (u < 0) : F_z est de signe opposé à w (amortissement du pilonnement)."""
    tau = body_lift(np.array([-0.4, 0, w, 0, 0, 0]), cfg_with(x_ac=0.0))
    assert tau[2] * w < 0


@pytest.mark.parametrize("w", [0.03, -0.03])
def test_forward_flow_lift_opposes_heave(w):
    tau = body_lift(np.array([0.4, 0, w, 0, 0, 0]), cfg_with(x_ac=0.0))
    assert tau[2] * w < 0


def test_lift_off_when_C_La_zero():
    assert np.allclose(body_lift(nu_incidence(5 * DEG), cfg_with(C_La=0.0)), 0.0)
