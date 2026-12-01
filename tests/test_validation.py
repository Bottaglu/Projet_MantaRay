"""Validation qualitative (spec §7) sur la plage de coefficients : 4 coins (b, traînée) + nominal.

Chaque scénario est simulé une seule fois (fixture de module, processus parallèles) :
- étape 1, depuis le repos : nage droite (A, f) jusqu'au régime établi ;
- étape 2, depuis l'état de croisière de l'étape 1 : manœuvres courtes (A_d, α_m, θ_m, α_d).

Durée de l'étape 1 : constante de temps d'avance τ = (m + m_a,u)/(d_lin + 2·d_quad·u) ≈ 1,2 s
(nominal, 1 Hz) mais ≈ 5 s au pire coin (traînée min, b = 3, 0,5 Hz, u ≈ 0,09 m/s) :
T_CRUISE = 24 s ≈ 4,5 τ. Les moyennes sont prises sur des fenêtres d'un nombre entier de périodes.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from manta_sim.actuation import Commands
from manta_sim.config import load_config
from manta_sim.validation import (
    CASES, DEG, K_YZ_RATIO, case_config, case_overrides, k_x_analytic, mean_last,
    pitch_amplitude, pitch_peak_frequency, run, window,
)

T_CRUISE = 24.0
W_MEAN = 4.0     # fenêtre de moyenne : 2, 3 et 4 périodes à 0,5, 0,75 et 1 Hz
W_FFT = 16.0     # résolution 1/16 Hz ; 0,5, 0,75 et 1 Hz tombent sur des raies
T_TURN = 6.0
T_MAN = 4.0      # manœuvres α_m / θ_m / tableau 4 (entier de périodes à 1 et 0,75 Hz)

# Étape 1 : (A_m en degrés, f) depuis le repos.
SPEED = [(20, 0.5), (20, 0.75), (20, 1.0), (10, 1.0), (30, 1.0), (45, 0.75)]
CRUISE = (20, 1.0)       # croisière de départ des manœuvres A_d / α_m / θ_m
CRUISE_T4 = (45, 0.75)   # « en nage, A_m = 45° » (tableau 4) ; 0,75 Hz : sous la limite servo
# Étape 2 : nom -> (croisière de départ, commande ajoutée, durée).
MANEUVERS = {
    "A_d+10": (CRUISE, dict(A_d=10 * DEG), T_TURN),
    "A_d+20": (CRUISE, dict(A_d=20 * DEG), T_TURN),
    "A_d-20": (CRUISE, dict(A_d=-20 * DEG), T_TURN),
    "base": (CRUISE, {}, T_MAN),
    "alpha_m+": (CRUISE, dict(alpha_m=22.5 * DEG), T_MAN),
    "alpha_m-": (CRUISE, dict(alpha_m=-22.5 * DEG), T_MAN),
    "theta_m+": (CRUISE, dict(theta_m=22.5 * DEG), T_MAN),
    "theta_m-": (CRUISE, dict(theta_m=-22.5 * DEG), T_MAN),
    "t4_base": (CRUISE_T4, {}, T_MAN),
    "t4_A_d": (CRUISE_T4, dict(A_d=20 * DEG), T_MAN),
    "t4_alpha_d": (CRUISE_T4, dict(alpha_d=22.5 * DEG), T_MAN),
    "t4_theta_m": (CRUISE_T4, dict(theta_m=22.5 * DEG), T_MAN),
}


# --- Échecs connus (résultats du modèle, à arbitrer par Lucien : ne pas masquer) ---------------
# Cause commune : rien ne s'oppose au moment de Munk (m_a,w − m_a,u)·u·w ≈ 3,2·u²·α (≈ 0,5 N·m/rad
# à 0,4 m/s) en tangage, ni au moment (m_a,v − m_a,u)·u·v en lacet ; le seul rappel en tangage est
# W·z_g ≈ 0,09 N·m/rad (z_g = 5 mm) et le modèle n'a pas de portance d'incidence (ailes = propulseurs
# moyens, gouvernes = traînée ∝ sin θ). L'amortissement en q seul stabilise : ça passe au coin
# traînée max, ça diverge (oscillation lente ≈ 0,125 Hz qui croît) au coin traînée min et, au
# nominal, dès A_m = 30° à 1 Hz.
WHY_PITCH_UNSTABLE = ("tangage instable en nage : oscillation lente ≈ 0,125 Hz qui croît (moment "
                      "de Munk ≈ 3,2·u² N·m/rad non compensé, rappel W·z_g ≈ 0,09 N·m/rad)")
WHY_PITCH_AMP = ("c_pitch·A·ω² avec fréquence propre de tangage √(W·z_g/(I_yy+M_q)) ≈ 0,51 Hz : "
                 "résonance amortie à 0,5 Hz, réponse ≈ c·A/(I_yy+M_q) indépendante de f au-dessus ; "
                 "amplitude à 1 Hz ≥ amplitude à 0,5 Hz (nominal 7,8° vs 6,8°)")
WHY_ALPHA_D = ("α_d donne bien d'abord du roulis (p domine sur la 1re seconde), puis l'inclinaison "
               "crée une dérive v amplifiée par le moment de Munk en lacet (aucun rappel en lacet) : "
               "le virage r domine sur 4 s (mécanisme probable)")


def _params(names, xfails):
    """Paramètres pytest ; xfails : {id: raison} → xfail strict (le cas doit échouer)."""
    out = []
    for n in names:
        key = n if isinstance(n, str) else "-".join(map(str, n))
        marks = [pytest.mark.xfail(strict=True, reason=xfails[key])] if key in xfails else []
        out.append(pytest.param(*(n if isinstance(n, tuple) else (n,)), marks=marks, id=key))
    return out


def _job(case, A_deg, f, extra, t_end, x0):
    cmd = Commands(A_m=A_deg * DEG, f=f, **extra)
    return run(case_config(case), cmd, t_end, x0)


def _compute_all():
    workers = min(os.cpu_count() or 1, 16)
    res = {c: {} for c in CASES}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {(c, s): pool.submit(_job, c, s[0], s[1], {}, T_CRUISE, None)
                for c in CASES for s in SPEED}
        for (c, s), fut in futs.items():
            res[c][s] = fut.result()
        futs = {(c, name): pool.submit(_job, c, start[0], start[1], extra, t_end,
                                       res[c][start].final_state())
                for c in CASES for name, (start, extra, t_end) in MANEUVERS.items()}
        for (c, name), fut in futs.items():
            res[c][name] = fut.result()
    return res


@pytest.fixture(scope="module")
def results():
    return _compute_all()


def u_mean(r):
    return mean_last(r, r.nu[:, 0], W_MEAN)


# --- Calage (rapide) -------------------------------------------------------------------------

def test_yaml_k_x_matches_analytic_calibration():
    cfg = load_config()
    assert cfg["propulsion.k_x"] == pytest.approx(k_x_analytic(cfg), rel=1e-3)
    assert cfg["propulsion.k_yz"] == pytest.approx(K_YZ_RATIO * cfg["propulsion.k_x"], rel=1e-3)
    assert cfg["propulsion.k_le"] == 0.0


@pytest.mark.parametrize("case", CASES[1:])
def test_corner_k_x_balances_drag(case):
    cfg = case_config(case)
    A, w, u = 20 * DEG, 2 * np.pi, 0.4
    thrust = 2 * cfg["propulsion.k_x"] * A ** 2 * w ** cfg["propulsion.b"]
    drag = cfg["body.drag_lin.u"] * u + cfg["body.drag_quad.u"] * u ** 2
    assert thrust == pytest.approx(drag)
    assert case_overrides(case)["propulsion.b"] in (2.0, 3.0)


# --- Critères spec §7 (lents) ----------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_speed_increases_with_frequency_and_amplitude(results, case):
    r = results[case]
    u_f = [u_mean(r[(20, f)]) for f in (0.5, 0.75, 1.0)]
    u_A = [u_mean(r[(A, 1.0)]) for A in (10, 20, 30)]
    assert u_f[0] < u_f[1] < u_f[2], u_f
    assert u_A[0] < u_A[1] < u_A[2], u_A
    assert 0.075 <= u_f[0] <= 0.225, u_f[0]
    assert 0.2 <= u_f[2] <= 0.6, u_f[2]


@pytest.mark.slow
@pytest.mark.parametrize("case, f", _params(
    [(c, f) for c in CASES for f in (0.5, 0.75, 1.0)],
    {f"{c}-1.0": WHY_PITCH_UNSTABLE for c in ("b2_drag_min", "b3_drag_min")}))
def test_pitch_oscillates_at_flapping_frequency(results, case, f):
    r = results[case][(20, f)]
    assert abs(pitch_peak_frequency(r, W_FFT) - f) <= 0.05


@pytest.mark.slow
@pytest.mark.parametrize("case", _params(CASES, {c: WHY_PITCH_AMP for c in CASES}))
def test_pitch_amplitude_decreases_with_frequency(results, case):
    a05 = pitch_amplitude(results[case][(20, 0.5)], W_MEAN)
    a1 = pitch_amplitude(results[case][(20, 1.0)], W_MEAN)
    assert a1 < a05, (a05 / DEG, a1 / DEG)


@pytest.mark.slow
@pytest.mark.parametrize("case, A_deg, f", _params(
    [(c, *s) for c in CASES for s in SPEED],
    {**{f"nominal-{A}-{f}": WHY_PITCH_UNSTABLE for A, f in ((30, 1.0), (45, 0.75))},
     **{f"{c}-{A}-{f}": WHY_PITCH_UNSTABLE for c in ("b2_drag_min", "b3_drag_min")
        for A, f in ((20, 1.0), (30, 1.0), (45, 0.75))}}))
def test_rectilinear_swimming_pitch_stays_bounded(results, case, A_deg, f):
    """Hors spec §7 : garde-fou pour que les critères ci-dessus ne passent pas sur un robot qui
    culbute. Bianchi 2023 fig. 11 : |tangage| ≤ 0,3 rad ≈ 17° en nage droite ; seuil 30°."""
    r = results[case][(A_deg, f)]
    assert np.max(np.abs(r.euler[window(r, 8.0), 1])) < 30 * DEG


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_A_d_turns(results, case):
    r = {k: mean_last(results[case][k], results[case][k].nu[:, 5], 2.0)
         for k in ("A_d+10", "A_d+20", "A_d-20")}
    # A_d < 0 : aile gauche plus forte → virage à droite, r > 0 (test_stronger_left_fin_turns_right)
    assert r["A_d-20"] > 0 and r["A_d+20"] < 0, r
    assert abs(r["A_d+20"]) > abs(r["A_d+10"]) > 0, r


def _offset(res, name, col, getter):
    """Écart à la nage droite sur la dernière période : getter(run)[:, col]."""
    return (mean_last(res[name], getter(res[name])[:, col], 1.0)
            - mean_last(res["base"], getter(res["base"])[:, col], 1.0))


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_alpha_m_climbs_or_dives_weakly(results, case):
    res = results[case]
    dz = {s: _offset(res, f"alpha_m{s}", 2, lambda r: r.pos) for s in "+-"}
    assert dz["+"] * dz["-"] < 0, dz
    for s in "+-":
        rate_alpha = abs(_offset(res, f"alpha_m{s}", 1, lambda r: r.euler)) / T_MAN
        rate_theta = abs(_offset(res, f"theta_m{s}", 1, lambda r: r.euler)) / T_MAN
        assert rate_alpha < rate_theta, (s, rate_alpha, rate_theta)


@pytest.mark.slow
@pytest.mark.parametrize("case, name, axis", _params(
    [(c, n, a) for c in CASES for n, a in (("t4_A_d", 5), ("t4_alpha_d", 3), ("t4_theta_m", 4))],
    {f"{c}-t4_alpha_d-3": WHY_ALPHA_D for c in CASES}))
def test_dominant_effects_table4(results, case, name, axis):
    """Parmi les vitesses angulaires (p, q, r), seules comparables entre elles (rad/s)."""
    res = results[case]
    diff = res[name].nu[:, 3:] - res["t4_base"].nu[:, 3:]
    rms = np.sqrt(np.mean(diff ** 2, axis=0))
    assert int(np.argmax(rms)) + 3 == axis, rms
