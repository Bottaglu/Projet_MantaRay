"""Calage provisoire (Bianchi 2023 §3.2) et scénarios de validation qualitative (spec §7).

Partagé par scripts/calibrate.py, scripts/run_scenario.py et tests/test_validation.py.

Calage (PROVISOIRE, à remplacer par les mesures au banc) :
1. k_x analytique : en régime établi, poussée des deux ailes = traînée d'avance,
   2·k_x·A^a·ω^b = d_lin·u + d_quad·u², avec A = 20°, f = 1 Hz, u = 0,4 m/s.
2. c_pitch par dichotomie sur `simulate` : demi-amplitude crête-à-crête du tangage à
   A = 20°, f = 1 Hz égale à 8° (Bianchi : « 16° » lu crête-à-crête sur la fig. 11).
3. drag_quad.r par dichotomie, drag_lin.r = 0,5·drag_quad.r lié (après c_pitch, qui l'influence à peine) : vitesse de lacet moyenne
   du cas Bianchi « still » (aile gauche 20°, droite immobile, 1 Hz) égale à 0,36 rad/s.
   Recalé au nominal seulement : aux coins, drag_quad.r est lui-même un paramètre à sa borne.
4. k_yz = 0,3·k_x et k_le = 0 : aucune donnée (spec §5.7), choix par défaut du propriétaire.

Plage de validation : coins b ∈ {2, 3} × traînée {min, max} (toutes les traînées du corps à
leur borne d'incertitude), k_x recalé à chaque coin par la formule 1, plus le nominal (YAML).
Décision 10C : coins x_ac ∈ {min, max} (lift.x_ac) et Z_ẇ ∈ {min, max} (body.added_mass.w), un
paramètre à sa borne, les autres nominaux ; k_x recalé de même (il ne dépend que de b et de la
traînée, donc égal au nominal ici).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from manta_sim.actuation import Commands
from manta_sim.config import bounds, load_config
from manta_sim.sim import OpenLoop, State, simulate

DEG = math.pi / 180.0

# Mapping Bianchi (A_l, A_r) -> (A_m, A_d) via éq. (7) de Scudeletti : A1 = A_m − A_d/2,
# A2 = −(A_m + A_d/2), aile 1 = gauche ; virage à droite = aile gauche plus forte (A_d < 0).
#   (20°, 0°) -> A_m = 10°, A_d = −20° ; (20°, 10°) -> 15°, −10° ; (20°, −20°) -> 0°, −40°.
YAW_BIANCHI = {"still": (10, -20, 0.36), "half": (15, -10, 0.12), "opposed": (0, -40, 0.32)}

# Points de calage, Bianchi 2023 §3.2 (texte p. 12-13 et fig. 11).
A_REF = 20 * DEG
F_REF = 1.0
U_REF = 0.4
PITCH_AMP_REF = 8 * DEG  # demi-crête-à-crête ; « 16° » de Bianchi = crête-à-crête (fig. 11)
YAW_REF = 0.36           # rad/s, Bianchi 2023 §3.2 : aile gauche 20°, droite immobile, 1 Hz
K_YZ_RATIO = 0.3         # ESTIMATION sans donnée (spec §5.7)
R_REF = 0.5              # rad/s : drag_lin.r = drag_quad.r·R_REF (même convention que p et q, YAML)
YAW_R_PHYS = (0.10, 0.30)  # kg.m2, plage physique de drag_quad.r (théorie des tranches, YAML)

_AXES = ("u", "v", "w", "p", "q", "r")
DRAG_KEYS = tuple(f"body.drag_{kind}.{a}" for kind in ("lin", "quad") for a in _AXES)

CASES = ("nominal", "b2_drag_min", "b2_drag_max", "b3_drag_min", "b3_drag_max",
         "xac_min", "xac_max", "zw_min", "zw_max")
# Coins à un paramètre (décision 10C) : nom -> (clé YAML, borne 0 = min / 1 = max).
SINGLE_CORNERS = {"xac_min": ("lift.x_ac", 0), "xac_max": ("lift.x_ac", 1),
                  "zw_min": ("body.added_mass.w", 0), "zw_max": ("body.added_mass.w", 1)}


def k_x_analytic(cfg: dict, A: float = A_REF, f: float = F_REF, u: float = U_REF) -> float:
    """k_x tel que 2·k_x·A^a·ω^b = d_lin,u·u + d_quad,u·u² (régime établi, 2 ailes)."""
    drag = cfg["body.drag_lin.u"] * u + cfg["body.drag_quad.u"] * u * u
    omega = 2 * math.pi * f
    return drag / (2 * A ** cfg["propulsion.a"] * omega ** cfg["propulsion.b"])


def case_overrides(case: str) -> dict[str, float]:
    """Surcharges (SI) d'un cas de la plage. Le nominal n'en a aucune : il teste le YAML."""
    if case == "nominal":
        return {}
    bnd = bounds()
    if case in SINGLE_CORNERS:
        key, side = SINGLE_CORNERS[case]
        ov = {key: bnd[key][side]}
    else:
        b_tag, drag_tag = case.split("_", 1)
        b = {"b2": 2.0, "b3": 3.0}[b_tag]
        side = {"drag_min": 0, "drag_max": 1}[drag_tag]
        ov = {key: bnd[key][side] for key in DRAG_KEYS}
        ov["propulsion.b"] = b
    k_x = k_x_analytic(load_config(overrides=ov))
    ov["propulsion.k_x"] = k_x
    ov["propulsion.k_yz"] = K_YZ_RATIO * k_x
    return ov


def case_config(case: str, extra: dict[str, float] | None = None) -> dict:
    ov = case_overrides(case)
    ov.update(extra or {})
    return load_config(overrides=ov)


# --- Scénarios -------------------------------------------------------------------------------

@dataclass
class Run:
    """Extrait léger d'un Log (transportable entre processus)."""
    t: np.ndarray
    pos: np.ndarray
    euler: np.ndarray
    nu: np.ndarray
    q: np.ndarray

    def final_state(self) -> State:
        return State(pos=self.pos[-1].copy(), q=self.q[-1].copy(), nu=self.nu[-1].copy())


def run(cfg: dict, cmd: Commands, t_end: float, x0: State | None = None) -> Run:
    log = simulate(cfg, OpenLoop(lambda t: cmd), t_end, x0=x0)
    return Run(t=log.t, pos=log.pos, euler=log.euler, nu=log.nu, q=log.q)


def window(r: Run, duration: float) -> np.ndarray:
    """Masque des `duration` dernières secondes (choisir un nombre entier de périodes)."""
    return r.t >= r.t[-1] - duration - 1e-9


def mean_last(r: Run, values: np.ndarray, duration: float) -> float:
    return float(np.mean(values[window(r, duration)]))


def pitch_amplitude(r: Run, duration: float) -> float:
    """Demi-amplitude crête-à-crête du tangage sur la fenêtre finale (rad)."""
    th = r.euler[window(r, duration), 1]
    return float((th.max() - th.min()) / 2)


def pitch_peak_frequency(r: Run, duration: float) -> float:
    """Fréquence (Hz) du pic de la FFT du tangage (tendance linéaire retirée, DC exclu)."""
    m = window(r, duration)
    t, th = r.t[m], r.euler[m, 1]
    th = th - np.polyval(np.polyfit(t, th, 1), t)
    spec = np.abs(np.fft.rfft(th))
    freqs = np.fft.rfftfreq(len(th), d=t[1] - t[0])
    k = 1 + int(np.argmax(spec[1:]))
    return float(freqs[k])


def calibrate_c_pitch(case: str = "nominal", extra: dict[str, float] | None = None,
                      target: float = PITCH_AMP_REF, t_end: float = 12.0, lo: float = 0.0,
                      hi: float = 0.04, iters: int = 14) -> tuple[float, float]:
    """Dichotomie sur c_pitch : demi-crête-à-crête du tangage à A = 20°, f = 1 Hz = target.
    Renvoie (c_pitch, amplitude obtenue en rad). Amplitude supposée croissante en c_pitch."""
    cmd = Commands(A_m=A_REF, f=F_REF)

    def amp(c):
        cfg = case_config(case, {**(extra or {}), "propulsion.c_pitch": c})
        return pitch_amplitude(run(cfg, cmd, t_end), 4.0 / F_REF)

    if amp(hi) < target:
        raise ValueError(f"c_pitch > {hi} : élargir la borne haute")
    for _ in range(iters):
        mid = (lo + hi) / 2
        if amp(mid) < target:
            lo = mid
        else:
            hi = mid
    c = (lo + hi) / 2
    return c, amp(c)


def yaw_rate(cfg: dict, key: str = "still", t_end: float = 10.0, window_s: float = 4.0) -> float:
    """Vitesse de lacet moyenne (rad/s) d'un cas Bianchi de YAW_BIANCHI, à 1 Hz."""
    A_m, A_d, _ = YAW_BIANCHI[key]
    r = run(cfg, Commands(A_m=A_m * DEG, A_d=A_d * DEG, f=1.0), t_end)
    return mean_last(r, r.nu[:, 5], window_s)


def calibrate_yaw_damping(cfg: dict, target: float = YAW_REF, lo: float = 0.0, hi: float = 2.0,
                          iters: int = 14) -> float:
    """Dichotomie sur body.drag_quad.r (body.drag_lin.r = R_REF·drag_quad.r lié) : lacet moyen du
    cas « still » = target (0,36 rad/s). |r| supposé décroissant avec l'amortissement. `cfg` = configuration de base (non modifiée)."""
    def rate(k):  # drag_lin.r suit drag_quad.r (précisions 2 de la décision 10)
        return abs(yaw_rate({**cfg, "body.drag_quad.r": k, "body.drag_lin.r": R_REF * k}))

    if rate(lo) < target or rate(hi) > target:
        raise ValueError(f"drag_quad.r hors de [{lo}, {hi}] : élargir les bornes")
    for _ in range(iters):
        mid = (lo + hi) / 2
        if rate(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
