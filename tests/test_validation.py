"""Validation qualitative (spec §7) sur la plage de coefficients : 4 coins (b, traînée), 4 coins à
un paramètre (x_ac et Z_ẇ à leurs bornes, décision 10C) + nominal.

Chaque scénario est simulé une seule fois (fixture de module, processus parallèles) :
- étape 1, depuis le repos : nage droite (A, f) jusqu'au régime établi ;
- étape 2, depuis l'état de croisière de l'étape 1 : manœuvres courtes (A_d, α_m, θ_m, α_d).

Durée de l'étape 1 : constante de temps d'avance τ = (m + m_a,u)/(d_lin + 2·d_quad·u) ≈ 1,2 s
(nominal, 1 Hz) mais ≈ 5 s au pire coin (traînée min, b = 3, 0,5 Hz, u ≈ 0,09 m/s) :
T_CRUISE = 24 s ≈ 4,5 τ. Les moyennes sont prises sur des fenêtres d'un nombre entier de périodes.

Ordres de grandeur (spec §7.2, §7.3). Amplitude du tangage parasite (§7.2, 24° → 16° de Bianchi) :
déjà couverte par le calage de c_pitch (8° de demi-crête-à-crête à A = 20°, 1 Hz). Vitesse de
lacet en virage (§7.3) : Bianchi 2023 §3.2 donne des vitesses de lacet moyennes (0,36 rad/s une
aile immobile, 0,12 rad/s demi-amplitude, 0,32 rad/s ailes en opposition, f = 1 Hz, A_l = 20°) ;
les trois tests `test_yaw_rate_magnitude_*` (nominal) les comparent à un facteur ×0,5…×2.
Ils échouent (xfail strict) : le modèle donne ≈ 0,95 rad/s et ≈ 0,86 rad/s pour les deux premiers
(×2,6 et ×7) et 0 rad/s pour le dernier (k_le = 0, aucune donnée : spec §5.7).

Échecs attendus : chaque test xfail porte `raises=` la classe d'échec attendue
(TumbleFailure ou CriterionFailure) ; la garde anti-culbute est évaluée avant les critères, donc
un xfail « culbute » ne peut pas masquer un autre échec, et un échec d'un autre type, ou un
critère qui échoue alors que seule la culbute était attendue (et inversement), fait échouer le test.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from manta_sim.actuation import Commands
from manta_sim.config import bounds, load_config
from manta_sim.validation import (
    CASES, DEG, K_YZ_RATIO, SINGLE_CORNERS, case_config, case_overrides, k_x_analytic, mean_last,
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
# Depuis la portance corps + ailes (décision 10B, x_ac nominal = −0,057 m, devant le CdM) : plus aucune
# culbute aux coins de traînée ni au nominal. Mécanisme probable (non démontré) : la portance
# (Z_w ≈ −½ρ·S_ref·C_Lα·u ≈ −73 N·s/m à 0,4 m/s) fait suivre à la vitesse l'orientation du corps et
# amortit w, donc la source du moment de Munk (m_a,w − m_a,u)·u·w ; son moment propre (x_ac < 0) est
# déstabilisant mais plus faible. Culbutes restantes :
# - coin Z_ẇ max (18,9 kg, plaque elliptique avec ailes) : moment de Munk ×5,8 (18,6 kg contre
#   3,2 kg), oscillation lente à 0,125 Hz qui croît dès A = 20°, f = 0,75 Hz ;
# - coin b2_drag_min, manœuvre A_d depuis A_m = 45°, 0,75 Hz (32,7° ; croisière sous 30°).
WHY_TUMBLE_ZW = ("culbute au coin Z_ẇ max (18,9 kg) : |tangage| ≥ 30° (oscillation lente ≈ 0,125 Hz qui "
                 "croît) ; mécanisme probable : moment de Munk (m_a,w − m_a,u)·u·w ×5,8 par rapport au "
                 "nominal, non compensé par la portance (x_ac nominal −0,057 m, devant le CdM)")
WHY_PITCH_AMP = ("amplitude à 1 Hz ≥ amplitude à 0,5 Hz (nominal 4,87° vs 4,50° ; traînée max 3,77° vs "
                 "2,97–3,11° ; x_ac max 6,04° vs 5,32° ; Z_ẇ min 5,06° vs 4,51°) ; mécanisme probable "
                 "(analyse antérieure à la portance, non refaite) : moment parasite c_pitch·A·ω² au-dessus "
                 "de la fréquence propre de tangage, réponse ≈ c·A/(I_yy+M_q) indépendante de f")
WHY_ALPHA_D = ("sur 4 s, r domine p ; sur la 1re seconde p domine (test fenêtre 1 s) : l'effet α_d → "
               "roulis existe, le résultat à 4 s reflète une dérive ; mécanisme probable : "
               "l'inclinaison crée une dérive v amplifiée par le moment de Munk en lacet (aucun rappel "
               "en lacet ; la portance n'agit que dans le plan x-z)")
WHY_T4_AD_DRAG_MIN = ("culbute pendant la manœuvre A_d = 20° depuis la croisière A_m = 45°, 0,75 Hz "
                      "(traînée min, b = 2) : |θ| max 32,7° sur 4 s ; la croisière reste sous 30° et la "
                      "1re seconde passe")
MAX = ("b2_drag_max", "b3_drag_max")
ZW = "zw_max"
TUMBLE_MAX = 30 * DEG  # Bianchi 2023 fig. 11 : |tangage| ≤ 0,3 rad ≈ 17° en nage droite


class TumbleFailure(AssertionError):
    """Garde anti-culbute : |tangage| ≥ TUMBLE_MAX sur la fenêtre d'analyse."""


class CriterionFailure(AssertionError):
    """Critère qualitatif de la spec §7 non tenu (sans culbute)."""


def check(cond, msg):
    if not cond:
        raise CriterionFailure(f"CRITERE: {msg}")


def max_pitch(r, mask):
    return float(np.max(np.abs(r.euler[mask, 1])))


def assert_no_tumble(checks):
    """checks : [(étiquette, run, masque)]. Chaque scénario utilisé par un critère doit rester
    sous TUMBLE_MAX sur sa fenêtre d'analyse : une ligne verte = critère tenu ET pas de culbute.
    Les manœuvres θ_m (tangage commandé) en sont exemptées ; leur croisière de départ est vérifiée."""
    bad = {lab: round(max_pitch(r, m) / DEG, 1) for lab, r, m in checks if max_pitch(r, m) >= TUMBLE_MAX}
    if bad:
        raise TumbleFailure(f"TUMBLE: culbute (|θ| max en °) : {bad}")


def cruise_check(res, start):
    r = res[start]
    return (f"croisière {start}", r, window(r, 8.0))


def _params(names, xfails):
    """Paramètres pytest ; xfails : {id: (classe d'échec, raison)} → xfail strict (le cas doit
    échouer, avec exactement cette classe)."""
    out = []
    for n in names:
        key = n if isinstance(n, str) else "-".join(map(str, n))
        marks = ([pytest.mark.xfail(strict=True, raises=xfails[key][0], reason=xfails[key][1])]
                 if key in xfails else [])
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
    assert cfg["propulsion.b"] in (2.0, 3.0)


@pytest.mark.parametrize("case, key, side", [(c, k, s) for c, (k, s) in SINGLE_CORNERS.items()])
def test_single_corner_sets_one_parameter_to_its_bound(case, key, side):
    """Coins de la décision 10C : un paramètre à sa borne, le reste nominal (k_x recalé = nominal)."""
    ov = case_overrides(case)
    assert ov[key] == bounds()[key][side]
    assert set(ov) == {key, "propulsion.k_x", "propulsion.k_yz"}
    nom = load_config()
    assert ov["propulsion.k_x"] == pytest.approx(nom["propulsion.k_x"], rel=1e-3)


# --- Critères spec §7 (lents) ----------------------------------------------------------------
# Chaque test évalue d'abord la garde anti-culbute, puis les critères (CriterionFailure).

def _T(reason):
    return (TumbleFailure, reason)


def _C(reason):
    return (CriterionFailure, reason)


@pytest.mark.slow
@pytest.mark.parametrize("case", _params(CASES, {
    ZW: _T(WHY_TUMBLE_ZW + " (A = 20°, 0,75 et 1 Hz : 32° et 46° ; A = 30°, 1 Hz : 90°)")}))
def test_speed_increases_with_frequency_and_amplitude(results, case):
    r = results[case]
    assert_no_tumble([(k, r[k], window(r[k], W_MEAN))
                      for k in ((20, 0.5), (20, 0.75), (20, 1.0), (10, 1.0), (30, 1.0))])
    u_f = [u_mean(r[(20, f)]) for f in (0.5, 0.75, 1.0)]
    u_A = [u_mean(r[(A, 1.0)]) for A in (10, 20, 30)]
    check(u_f[0] < u_f[1] < u_f[2], f"u(f) non croissante : {u_f}")
    check(u_A[0] < u_A[1] < u_A[2], f"u(A) non croissante : {u_A}")
    check(0.075 <= u_f[0] <= 0.225, f"u(0,5 Hz) hors [0,075 ; 0,225] : {u_f[0]}")
    check(0.2 <= u_f[2] <= 0.6, f"u(1 Hz) hors [0,2 ; 0,6] : {u_f[2]}")


@pytest.mark.slow
@pytest.mark.parametrize("case, f", _params(
    [(c, f) for c in CASES for f in (0.5, 0.75, 1.0)],
    {f"{ZW}-0.75": _T(WHY_TUMBLE_ZW + " (34°)"),
     f"{ZW}-1.0": _T(WHY_TUMBLE_ZW + " (51°, pic FFT à 0,125 Hz)")}))
def test_pitch_oscillates_at_flapping_frequency(results, case, f):
    r = results[case][(20, f)]
    assert_no_tumble([((20, f), r, window(r, W_FFT))])
    f_pk = pitch_peak_frequency(r, W_FFT)
    check(abs(f_pk - f) <= 0.05, f"pic FFT du tangage à {f_pk} Hz au lieu de {f} Hz")


@pytest.mark.slow
@pytest.mark.parametrize("case", _params(CASES, {
    **{c: _C(WHY_PITCH_AMP) for c in ("nominal", *MAX, "xac_max", "zw_min")},
    ZW: _T(WHY_TUMBLE_ZW + " (A = 20°, 1 Hz : 46°)")}))
def test_pitch_amplitude_decreases_with_frequency(results, case):
    assert_no_tumble([(k, results[case][k], window(results[case][k], W_MEAN))
                      for k in ((20, 0.5), (20, 1.0))])
    a05 = pitch_amplitude(results[case][(20, 0.5)], W_MEAN)
    a1 = pitch_amplitude(results[case][(20, 1.0)], W_MEAN)
    check(a1 < a05, f"amplitude de tangage (°) à 0,5 Hz = {a05 / DEG:.2f}, à 1 Hz = {a1 / DEG:.2f}")


@pytest.mark.slow
@pytest.mark.parametrize("case", _params(
    CASES, {ZW: _T(WHY_TUMBLE_ZW + " (croisière de départ A = 20°, 1 Hz : 48°)")}))
def test_A_d_turns(results, case):
    res = results[case]
    assert_no_tumble([cruise_check(res, CRUISE)]
                     + [(k, res[k], window(res[k], 2.0)) for k in ("A_d+10", "A_d+20", "A_d-20")])
    r = {k: mean_last(res[k], res[k].nu[:, 5], 2.0) for k in ("A_d+10", "A_d+20", "A_d-20")}
    # A_d < 0 : aile gauche plus forte → virage à droite, r > 0 (test_stronger_left_fin_turns_right)
    check(r["A_d-20"] > 0 and r["A_d+20"] < 0, f"signe du lacet vs A_d : {r}")
    check(abs(r["A_d+20"]) > abs(r["A_d+10"]) > 0, f"|r| non croissant avec |A_d| : {r}")


def _offset(res, name, col, getter):
    """Écart à la nage droite sur la dernière période : getter(run)[:, col]."""
    return (mean_last(res[name], getter(res[name])[:, col], 1.0)
            - mean_last(res["base"], getter(res["base"])[:, col], 1.0))


@pytest.mark.slow
@pytest.mark.parametrize("case", _params(
    CASES, {ZW: _T(WHY_TUMBLE_ZW + " (croisière de départ et nage droite : 43–50°)")}))
def test_alpha_m_climbs_or_dives_weakly(results, case):
    res = results[case]
    # fenêtre d'analyse : dernière période (offsets) ; θ_m± exemptés (tangage commandé)
    assert_no_tumble([cruise_check(res, CRUISE)]
                     + [(k, res[k], window(res[k], 1.0)) for k in ("base", "alpha_m+", "alpha_m-")])
    dz = {s: _offset(res, f"alpha_m{s}", 2, lambda r: r.pos) for s in "+-"}
    check(dz["+"] * dz["-"] < 0, f"α_m± ne font pas varier z en sens opposés : {dz}")
    for s in "+-":
        rate_alpha = abs(_offset(res, f"alpha_m{s}", 1, lambda r: r.euler)) / T_MAN
        rate_theta = abs(_offset(res, f"theta_m{s}", 1, lambda r: r.euler)) / T_MAN
        check(rate_alpha < rate_theta,
              f"effet de α_m{s} sur le tangage (rad/s) {rate_alpha:.4f} ≥ celui de θ_m {rate_theta:.4f}")


T4 = (("t4_A_d", 5), ("t4_alpha_d", 3), ("t4_theta_m", 4))
T4_WINDOWS = (1.0, T_MAN)  # 1re seconde après l'échelon (effet direct) et manœuvre entière


@pytest.mark.slow
@pytest.mark.parametrize("case, name, axis, win", _params(
    [(c, n, a, w) for c in CASES for n, a in T4 for w in T4_WINDOWS],
    {**{f"{ZW}-{n}-{a}-{w}": _T(WHY_TUMBLE_ZW + " (croisière A_m = 45°, 0,75 Hz : 88–90°)")
        for n, a in T4 for w in T4_WINDOWS},
     **{f"{c}-t4_alpha_d-3-{T_MAN}": _C(WHY_ALPHA_D) for c in CASES if c != ZW},
     f"b2_drag_min-t4_A_d-5-{T_MAN}": _T(WHY_T4_AD_DRAG_MIN)}))
def test_dominant_effects_table4(results, case, name, axis, win):
    """Parmi les vitesses angulaires (p, q, r), seules comparables entre elles (rad/s), RMS de
    ν − ν_base sur [0, win]. Les deux fenêtres sont rapportées ; aucune ne suffit seule."""
    res = results[case]
    m = res[name].t <= win + 1e-9
    names = ("t4_base", name) if name != "t4_theta_m" else ("t4_base",)
    assert_no_tumble([cruise_check(res, CRUISE_T4)] + [(k, res[k], m) for k in names])
    diff = res[name].nu[m, 3:] - res["t4_base"].nu[m, 3:]
    rms = np.sqrt(np.mean(diff ** 2, axis=0))
    check(int(np.argmax(rms)) + 3 == axis, f"axe dominant {int(np.argmax(rms)) + 3} ≠ {axis}, rms = {rms}")


# --- Ordre de grandeur du lacet en virage (spec §7.3), Bianchi 2023 §3.2, f = 1 Hz, nominal ----
# Mapping Bianchi (A_l, A_r) -> (A_m, A_d) via éq. (7) : A1 = A_m − A_d/2, A2 = −(A_m + A_d/2),
# aile 1 = gauche ; virage à droite = aile gauche plus forte (A_d < 0). Bianchi compte A_r < 0
# pour des ailes en opposition, ce qui correspond à A1 = A2 chez Scudeletti (même signe).
#   (20°, 0°)   -> A_m = 10°, A_d = −20° : 0,36 rad/s (aile droite immobile)
#   (20°, 10°)  -> A_m = 15°, A_d = −10° : 0,12 rad/s (demi-amplitude)
#   (20°, −20°) -> A_m = 0°,  A_d = −40° : 0,32 rad/s (ailes en opposition)
YAW_BIANCHI = {"still": (10, -20, 0.36), "half": (15, -10, 0.12), "opposed": (0, -40, 0.32)}
YAW_XFAIL = {
    "still": "modèle ≈ 0,95 rad/s contre 0,36 (×2,6) : pas de calage du lacet (k_yz = 0,3·k_x, spec §5.7)",
    "half": "modèle ≈ 0,86 rad/s contre 0,12 (×7) : Bianchi note un lacet non constant avec avance ; "
            "le modèle quasi stationnaire n'en rend pas compte",
    "opposed": "modèle 0 rad/s contre 0,32 : k_le = 0 (aucune donnée, spec §5.7), donc aucun couple "
               "de lacet pour deux ailes en opposition",
}


@pytest.mark.slow
@pytest.mark.parametrize("key", [pytest.param(
    k, id=k, marks=pytest.mark.xfail(strict=True, raises=CriterionFailure, reason=YAW_XFAIL[k]))
    for k in YAW_BIANCHI])
def test_yaw_rate_magnitude_within_factor_2_of_bianchi(key):
    A_m, A_d, ref = YAW_BIANCHI[key]
    r = run(load_config(), Commands(A_m=A_m * DEG, A_d=A_d * DEG, f=1.0), 10.0)
    assert_no_tumble([(key, r, window(r, 4.0))])
    yaw = mean_last(r, r.nu[:, 5], 4.0)
    check(0.5 * ref <= yaw <= 2.0 * ref, f"r moyen = {yaw:.3f} rad/s, Bianchi {ref} rad/s (×0,5…×2)")
