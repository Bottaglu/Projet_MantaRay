import math

import numpy as np
import pytest

from manta_sim.actuation import Commands, FinState, fin_setpoints
from manta_sim.config import load_config
from manta_sim.frames import paper_to_body
from manta_sim.propulsion import (
    PowerLaw,
    hydro_wrench,
    laws_from_config,
    paper_wrench,
    pitch_disturbance,
)

UNIT = {
    "propulsion.k_x": 1.0, "propulsion.k_yz": 1.0, "propulsion.k_le": 1.0,
    "geometry.a_p": 1.0, "geometry.b_p": 1.0, "geometry.a_c": 1.0,
    "geometry.b_c": 1.0, "geometry.l_c": 1.0, "geometry.d_le": 1.0,
}


@pytest.fixture
def cfg():
    return load_config(overrides=UNIT)


@pytest.fixture
def laws(cfg):
    return laws_from_config(cfg)


def nu_fwd(u):
    """ν FRD [u, v, w, p, q, r] en translation pure selon x."""
    return np.array([u, 0.0, 0.0, 0.0, 0.0, 0.0])


def wrench(cfg, laws, omega=2 * math.pi, u=0.0, **cmd):
    return hydro_wrench(fin_setpoints(Commands(**cmd)), omega, nu_fwd(u), laws, cfg)


def test_power_law_uses_abs_amplitude(cfg, laws):
    v = PowerLaw(1, 2, 2.5)(abs(-0.3), 2.0)
    assert math.isfinite(v) and v > 0
    fs = FinState(A1=0.4, A2=-0.3, alpha_u1=0.1, alpha_u2=-0.2, theta1=0.1, theta2=0.2)
    assert not np.any(np.isnan(hydro_wrench(fs, 3.0, nu_fwd(0.2), laws, cfg)))


def test_zero_frequency_zero_force(cfg, laws):
    w = wrench(cfg, laws, omega=0.0, u=0.0, A_m=0.5, A_d=0.1, alpha_m=0.2, theta_m=0.3)
    assert np.allclose(w, 0.0)


def test_symmetric_flapping_pure_thrust(cfg, laws):
    w = wrench(cfg, laws, A_m=0.5)
    assert w[0] > 0
    assert np.allclose(w[1:], 0.0, atol=1e-12)


def test_stronger_left_fin_turns_right(cfg, laws):
    w = wrench(cfg, laws, A_m=0.5, A_d=-0.2)  # A1 = 0.6 (gauche) > |A2| = 0.4
    assert w[5] > 0  # FRD : lacet positif = vers la droite


def test_alpha_d_gives_roll_only(cfg, laws):
    w = wrench(cfg, laws, A_m=0.5, alpha_d=0.3)
    assert abs(w[3]) > 1e-3
    assert abs(w[2]) < 1e-12 and abs(w[4]) < 1e-12


def test_caudal_inactive_at_rest(cfg, laws):
    assert np.allclose(wrench(cfg, laws, omega=0.0, u=0.0, theta_m=0.3), 0.0)


def test_caudal_drag_opposes_motion(cfg, laws):
    fwd = wrench(cfg, laws, omega=0.0, u=0.3, theta_m=0.3)[0]
    bwd = wrench(cfg, laws, omega=0.0, u=-0.3, theta_m=0.3)[0]
    assert fwd < 0 < bwd


def test_theta_m_gives_pitch(cfg, laws):
    w = wrench(cfg, laws, omega=0.0, u=0.3, theta_m=0.2)
    assert abs(w[4]) > 1e-3
    assert abs(w[3]) < 1e-12


def test_pitch_disturbance_scaling(cfg):
    p1 = pitch_disturbance(0.5, 2.0, math.pi / 2, cfg)
    p2 = pitch_disturbance(0.5, 4.0, math.pi / 2, cfg)
    assert p1 != 0 and p2 == pytest.approx(4 * p1)
    off = dict(cfg, **{"propulsion.pitch_disturbance_on": 0.0})
    assert pitch_disturbance(0.5, 2.0, math.pi / 2, off) == 0.0


def test_hydro_wrench_is_paper_wrench_in_frd(cfg, laws):
    fs = FinState(A1=0.4, A2=-0.3, alpha_u1=0.1, alpha_u2=-0.2, theta1=0.1, theta2=0.2)
    assert np.allclose(hydro_wrench(fs, 3.0, nu_fwd(0.2), laws, cfg),
                       paper_to_body(paper_wrench(fs, 3.0, nu_fwd(0.2), laws, cfg)))


def test_moments_match_paper_eqs():
    """r×F (F_y au CdM) = éq. (1)–(5) ; éq. (6) avec signes a_p, d_le inversés et bras a_c."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        g = rng.uniform(0.02, 0.5, 6)
        k = rng.uniform(0.1, 3.0, 3)
        cfg = load_config(overrides={
            "geometry.a_p": g[0], "geometry.b_p": g[1], "geometry.a_c": g[2],
            "geometry.b_c": g[3], "geometry.l_c": g[4], "geometry.d_le": g[5],
            "propulsion.k_x": k[0], "propulsion.k_yz": k[1], "propulsion.k_le": k[2],
        })
        laws = laws_from_config(cfg)
        A1, A2 = rng.uniform(-1, 1, 2)
        au1, au2, t1, t2 = rng.uniform(-0.7, 0.7, 4)
        om, u = rng.uniform(0.5, 10.0), rng.uniform(-0.5, 0.5)
        fs = FinState(A1, A2, au1, au2, t1, t2)
        w = paper_wrench(fs, om, nu_fwd(u), laws, cfg)

        a_p, b_p, a_c, b_c, l_c, d_le = g
        fx1, fx2 = laws.f_x(abs(A1), om), laws.f_x(abs(A2), om)
        fy1, fy2 = laws.f_yz(abs(A1), om), laws.f_yz(abs(A2), om)
        fl1, fl2 = laws.f_le(abs(A1), om), laws.f_le(abs(A2), om)
        Kd = cfg["caudal.c_d"] * u * abs(u)
        s1, c1, s2, c2 = math.sin(t1), math.cos(t1), math.sin(t2), math.cos(t2)
        sa1, ca1, sa2, ca2 = math.sin(au1), math.cos(au1), math.sin(au2), math.cos(au2)

        eq1 = fx1 + fx2 - Kd * (s1**2 + s2**2)
        eq2 = fy1 * ca1 - fy2 * ca2
        eq3 = fy1 * sa1 - fy2 * sa2 - Kd * (s1 * c1 - s2 * c2)
        eq4 = a_p * (fy1 * sa1 + fy2 * sa2) - a_c * Kd * (s1 * c1 + s2 * c2)
        eq5 = (-b_p * (fy1 * sa1 - fy2 * sa2)
               - b_c * Kd * (s1 * (c1 + l_c / b_c) - s2 * (c2 + l_c / b_c)))
        eq6_corr = (-d_le * (fl1 - fl2) - a_p * (fx1 - fx2)
                    + a_c * Kd * (s1**2 - s2**2))
        assert np.allclose(w, [eq1, eq2, eq3, eq4, eq5, eq6_corr], atol=1e-12)


def caudal_only(cfg, theta1, theta2, nu):
    """Torseur FRD des seules gouvernes (ailes immobiles : ω = 0)."""
    fs = FinState(A1=0.0, A2=0.0, alpha_u1=0.0, alpha_u2=0.0, theta1=theta1, theta2=theta2)
    return hydro_wrench(fs, 0.0, np.asarray(nu, dtype=float), laws_from_config(cfg), cfg)


def test_caudal_incidence_restores_pitch(cfg):
    # Incidence corps α = atan2(w, u) en FRD (convention aéronautique). Nez haut au-dessus
    # de la trajectoire : la vitesse, vue du corps, a une composante vers le bas-corps,
    # donc w > 0 en FRD (z bas). [La note du plan « w < 0 » ne vaut que pour une vitesse
    # écrite en FLU, où w_FLU = −w_FRD.] α = +5° ⇒ w = u·tan 5° > 0.
    u = 0.3
    w = u * math.tan(math.radians(5.0))
    T_y = caudal_only(cfg, 0.0, 0.0, [u, 0.0, w, 0.0, 0.0, 0.0])[4]
    assert abs(T_y) > 1e-6
    assert T_y < 0  # rappel : piqué (M_y < 0) contre une incidence positive
    T_y_neg = caudal_only(cfg, 0.0, 0.0, [u, 0.0, -w, 0.0, 0.0, 0.0])[4]
    assert T_y_neg == pytest.approx(-T_y)


def test_caudal_pitch_rate_damps(cfg):
    q = 0.5  # FRD : q > 0 = cabrer (nez vers le haut)
    T_y = caudal_only(cfg, 0.0, 0.0, [0.3, 0.0, 0.0, 0.0, q, 0.0])[4]
    assert abs(T_y) > 1e-6
    assert T_y * q < 0


def test_caudal_zero_flow_no_nan(cfg):
    w = caudal_only(cfg, 0.3, -0.2, np.zeros(6))
    assert not np.any(np.isnan(w))
    assert np.allclose(w, 0.0, atol=0.0)


def test_caudal_force_is_newtonian_plate(cfg):
    """N = c_d·V|V|·sin α_eff = c_d·|W|·(W·n̂), W = vitesse de l'eau / gouverne, tout signe de u."""
    rng = np.random.default_rng(2)
    a_c, b_c, l_c = cfg["geometry.a_c"], cfg["geometry.b_c"], cfg["geometry.l_c"]
    for _ in range(200):
        t1, t2 = rng.uniform(-0.7, 0.7, 2)
        nu = rng.uniform(-0.5, 0.5, 6)
        got = paper_wrench(FinState(0.0, 0.0, 0.0, 0.0, t1, t2), 0.0, nu,
                           laws_from_config(cfg), cfg)
        v_p = nu[0:3] * [1, -1, -1]
        om_p = nu[3:6] * [1, -1, -1]
        F = np.zeros(3)
        T = np.zeros(3)
        for side, th in ((1.0, t1), (-1.0, t2)):
            s, c = math.sin(th), math.cos(th)
            n = np.array([-s, 0.0, -side * c])
            r = np.array([-b_c, side * a_c, 0.0]) + l_c * np.array([-c, 0.0, side * s])
            vel = v_p + np.cross(om_p, r)
            W = -np.array([vel[0], 0.0, vel[2]])
            F_i = cfg["caudal.c_d"] * np.linalg.norm(W) * (W @ n) * n
            F += F_i
            T += np.cross(r, F_i)
        assert np.allclose(got, np.concatenate([F, T]), atol=1e-12)


def test_caudal_reverse_force_opposes_normal_flow(cfg):
    # Marche arrière, θ1 > 0 (bord de fuite gauche vers le haut) : l'eau arrive par l'arrière.
    for u in (0.3, -0.3):
        w = caudal_only(cfg, 0.3, 0.0, [u, 0.0, 0.05, 0.0, 0.0, 0.0])
        assert np.all(np.isfinite(w))
    fwd = caudal_only(cfg, 0.3, 0.0, [0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
    bwd = caudal_only(cfg, 0.3, 0.0, [-0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(bwd, -fwd)


def test_power_law_rejects_negative_inputs():
    law = PowerLaw(1.0, 2.0, 2.0)
    with pytest.raises(ValueError):
        law(-0.1, 1.0)
    with pytest.raises(ValueError):
        law(0.1, -1.0)
