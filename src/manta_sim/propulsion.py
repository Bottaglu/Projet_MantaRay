"""Ailes pectorales et gouvernes caudales comme « propulseurs généralisés ».

Base : Scudeletti 2026, éq. (1)–(6) (PDF p. 6), approximation quasi stationnaire,
forces moyennes sur une période de battement. Les lois f_x, f_yz, f_le sont des
PowerLaw provisoires (coefficients ESTIMATION, à identifier au banc).

Repère de l'article = FLU (X avant, Y gauche, Z haut), nageoire 1 = gauche.
Le calcul est fait dans ce repère puis converti en FRD par `paper_to_body`.

Forces (reproduisent exactement (1)–(3) une fois sommées) :
- aile i : (f_x(|A_i|), ±f_yz(|A_i|) cos α_ui, ±f_yz(|A_i|) sin α_ui), + pour i = 1 ;
- gouverne i : force normale à la plaque, de module K_d sin θ_i, K_d = c_d·u|u|,
  n̂1 = (−sin θ1, 0, −cos θ1), n̂2 = (−sin θ2, 0, +cos θ2)
  → F1 = (−K_d s1², 0, −K_d s1 c1), F2 = (−K_d s2², 0, +K_d s2 c2).

Moments = Σ r_i × F_i (décision de Lucien, option A), avec :
- aile i : F_x, F_z appliquées en (b_p, ±a_p, 0) ; F_y appliquée AU CdM (pas de
  moment : hypothèse implicite de l'article, choix de Lucien). Bras y = a_p imposé
  par (4), bras x = b_p imposé par (5) ;
- gouverne i : charnière en (−b_c, ±a_c, 0), centre de poussée à l_c le long de la
  corde, qui tourne avec θ_i (corde ⟂ n̂, vers l'arrière) :
  t̂1 = (−cos θ1, 0, +sin θ1), t̂2 = (−cos θ2, 0, −sin θ2).
  Ex. gouverne 1, point (−b_c − l_c c1, a_c, l_c s1) :
  T_y = z F_x − x F_z = −K_d b_c s1 c1 − K_d l_c s1 (s1² + c1²)
      = −b_c K_d s1 (c1 + l_c/b_c), soit le terme de (5). Un point fixe ne le
  reproduit pas (il faudrait z = l_c / sin θ).
- f_le : couple de lacet pur −d_le[f_le(A1) − f_le(A2)] (pas de force, comme dans
  (1)–(3)), même structure et même correction de signe que le terme f_x.

Résultat : (1)–(5) reproduites terme à terme. Écarts à l'éq. (6) :
1. termes a_p et d_le de signe opposé : avec le FLU, le signe de l'article ferait
   tourner à gauche une aile gauche plus forte ; r×F donne −a_p[f_x(A1) − f_x(A2)]
   (une aile gauche plus forte fait tourner à droite) ;
2. terme gouvernes K_d[sin²θ1 − sin²θ2] sans bras de levier dans l'article
   (incohérence d'unités) : r×F donne naturellement a_c·K_d[sin²θ1 − sin²θ2]
   (ajout du bras de levier, absent de l'éq. (6) — à confirmer).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from manta_sim.actuation import FinState
from manta_sim.frames import paper_to_body


class ForceLaw(Protocol):
    def __call__(self, A_abs: float, omega: float) -> float: ...


@dataclass
class PowerLaw:
    """k·A^a·ω^b (provisoire, remplaçable par une table identifiée au banc)."""
    k: float
    a: float
    b: float

    def __call__(self, A_abs: float, omega: float) -> float:
        if A_abs < 0 or omega < 0:
            raise ValueError(f"A_abs et omega doivent être ≥ 0 (reçu {A_abs}, {omega})")
        if A_abs == 0 or omega == 0:
            return 0.0
        return self.k * A_abs ** self.a * omega ** self.b


@dataclass
class FinLaws:
    f_x: ForceLaw
    f_yz: ForceLaw
    f_le: ForceLaw


def laws_from_config(cfg: dict) -> FinLaws:
    a, b = cfg["propulsion.a"], cfg["propulsion.b"]
    return FinLaws(
        f_x=PowerLaw(cfg["propulsion.k_x"], a, b),
        f_yz=PowerLaw(cfg["propulsion.k_yz"], a, b),
        f_le=PowerLaw(cfg["propulsion.k_le"], a, b),
    )


def paper_wrench(fs: FinState, omega: float, u: float, laws: FinLaws, cfg: dict) -> np.ndarray:
    """[Fx, Fy, Fz, Tx, Ty, Tz] au CdM dans le repère de l'article (FLU)."""
    a_p, b_p = cfg["geometry.a_p"], cfg["geometry.b_p"]
    a_c, b_c, l_c = cfg["geometry.a_c"], cfg["geometry.b_c"], cfg["geometry.l_c"]
    d_le = cfg["geometry.d_le"]
    K_d = cfg["caudal.c_d"] * u * abs(u)

    F = np.zeros(3)
    T = np.zeros(3)

    # Ailes pectorales : side = +1 (aile 1, gauche), −1 (aile 2, droite).
    for side, A, alpha in ((1.0, fs.A1, fs.alpha_u1), (-1.0, fs.A2, fs.alpha_u2)):
        fx = laws.f_x(abs(A), omega)
        fyz = laws.f_yz(abs(A), omega)
        F_xz = np.array([fx, 0.0, side * fyz * math.sin(alpha)])
        F_lat = side * fyz * math.cos(alpha)  # appliquée au CdM : aucun moment
        F += F_xz + [0.0, F_lat, 0.0]
        T += np.cross([b_p, side * a_p, 0.0], F_xz)
        T[2] -= side * d_le * laws.f_le(abs(A), omega)  # couple f_le, signe corrigé

    # Gouvernes caudales : force normale au centre de poussée sur la corde tournante.
    for side, theta in ((1.0, fs.theta1), (-1.0, fs.theta2)):
        s, c = math.sin(theta), math.cos(theta)
        n = np.array([-s, 0.0, -side * c])
        t = np.array([-c, 0.0, side * s])
        F_c = K_d * s * n
        r = np.array([-b_c, side * a_c, 0.0]) + l_c * t
        F += F_c
        T += np.cross(r, F_c)

    return np.concatenate([F, T])


def hydro_wrench(fs: FinState, omega: float, u: float, laws: FinLaws, cfg: dict) -> np.ndarray:
    """[Fx, Fy, Fz, Tx, Ty, Tz] hydrodynamique des ailes et gouvernes, FRD au CdM."""
    return paper_to_body(paper_wrench(fs, omega, u, laws, cfg))


def pitch_disturbance(A_m_eff: float, omega: float, phase: float, cfg: dict) -> float:
    """Tangage parasite à la fréquence de battement, moment autour de y FRD (N·m).

    c_pitch·|A_m_eff|·ω²·sin(phase) : effets inertiels des ailes (ESTIMATION, c_pitch
    à caler sur Bianchi 2023). Nul si propulsion.pitch_disturbance_on = 0.
    """
    if not cfg["propulsion.pitch_disturbance_on"]:
        return 0.0
    return cfg["propulsion.c_pitch"] * abs(A_m_eff) * omega ** 2 * math.sin(phase)
