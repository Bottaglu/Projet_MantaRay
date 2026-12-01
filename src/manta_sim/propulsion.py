"""Ailes pectorales et gouvernes caudales comme « propulseurs généralisés ».

Base : Scudeletti 2026, éq. (1)–(6) (PDF p. 6), approximation quasi stationnaire,
forces moyennes sur une période de battement. Les lois f_x, f_yz, f_le sont des
PowerLaw provisoires (coefficients ESTIMATION, à identifier au banc).

Repère de l'article = FLU (X avant, Y gauche, Z haut), nageoire 1 = gauche.
Le calcul est fait dans ce repère puis converti en FRD par `paper_to_body`.

Forces (reproduisent exactement (1)–(3) une fois sommées) :
- aile i : (f_x(|A_i|), ±f_yz(|A_i|) cos α_ui, ±f_yz(|A_i|) sin α_ui), + pour i = 1 ;
- gouverne i : force normale à la plaque (incidence effective),
  N_i = c_d·V_i|V_i|·sin α_eff,i, portée par
  n̂1 = (−sin θ1, 0, −cos θ1), n̂2 = (−sin θ2, 0, +cos θ2).
  Si ν = (u, 0, 0, 0, 0, 0) : V_i = u, α_eff,i = θ_i, d'où K_d = c_d·u|u| et
  → F1 = (−K_d s1², 0, −K_d s1 c1), F2 = (−K_d s2², 0, +K_d s2 c2).

Incidence effective des gouvernes (dérivation, repère de l'article FLU) :
- vitesse du point de la gouverne (centre de poussée r_i, défini plus bas) :
  v_i = v + ω × r_i, avec v = (u, −v, −w) et ω = (p, −q, −r) tirés de ν FRD
  (même involution diag(1, −1, −1) que paper_to_body) ; on garde (u_i, w_i) =
  composantes x et z de v_i (plan de la gouverne, la composante y est ignorée).
- eau vue par la gouverne : W = −(u_i, 0, w_i). Plaque plane (Newton) :
  N_i = c_d·|W|·(W·n̂_i). Gouverne 1 : W·n̂1 = u_i s1 + w_i c1 ;
  gouverne 2 : W·n̂2 = u_i s2 − w_i c2.
- avec V_i = sgn(u_i)·√(u_i² + w_i²) (signé par u_i, sgn(0) = +1) et
  φ_i = atan(w_i/u_i) = atan2(sgn(u_i)·w_i, |u_i|) ∈ [−π/2, π/2] :
  u_i = V_i cos φ_i, w_i = V_i sin φ_i, donc W·n̂_i = V_i sin(θ_i + side·φ_i) et
      N_i = c_d·V_i|V_i|·sin α_eff,i,  α_eff,i = θ_i + side·φ_i,
  side = +1 (gouverne 1, gauche), −1 (gouverne 2, droite) : le signe vient de la
  convention antisymétrique de θ (θ1 > 0 bord de fuite gauche en haut, θ2 > 0 bord
  de fuite droit en bas, cf. n̂1, n̂2). Le φ « demi-plan » est imposé par V signé :
  avec atan2(w, u) plein cercle, la marche arrière (φ = π) changerait deux fois de
  signe et inverserait la force.
- conséquences : V_i = 0 ⇒ N_i = 0 sans NaN ; en marche arrière, la force s'oppose
  toujours à la composante normale de l'écoulement (forme Newton ci-dessus) ;
  queue qui descend (incidence corps > 0, ou q > 0 FRD) ⇒ w_i < 0 ⇒ force vers le
  haut sur les deux gouvernes ⇒ moment piqueur (M_y FRD < 0) : rappel et amortissement.

Moments = Σ r_i × F_i (recalculés, l'article étant incohérent entre ses éq. 4 et 6), avec :
- aile i : F_x, F_z appliquées en (b_p, ±a_p, 0) ; F_y appliquée AU CdM (pas de
  moment : hypothèse implicite de l'article). Bras y = a_p imposé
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

Résultat : avec ν = (u, 0, 0, 0, 0, 0), (1)–(5) reproduites terme à terme
(la vitesse du point de la gouverne vaut alors (u, 0, 0) quel que soit r_i). Écarts à l'éq. (6) :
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


def paper_wrench(fs: FinState, omega: float, nu: np.ndarray, laws: FinLaws,
                 cfg: dict) -> np.ndarray:
    """[Fx, Fy, Fz, Tx, Ty, Tz] au CdM dans le repère de l'article (FLU).

    nu = [u, v, w, p, q, r] en FRD (converti ici vers le repère de l'article).
    """
    a_p, b_p = cfg["geometry.a_p"], cfg["geometry.b_p"]
    a_c, b_c, l_c = cfg["geometry.a_c"], cfg["geometry.b_c"], cfg["geometry.l_c"]
    d_le = cfg["geometry.d_le"]
    c_d = cfg["caudal.c_d"]
    nu = np.asarray(nu, dtype=float)
    if nu.shape != (6,):
        raise ValueError(f"nu doit être un vecteur de 6 composantes (reçu {nu.shape})")
    flip = np.array([1.0, -1.0, -1.0])  # FRD ↔ FLU
    v_p, om_p = nu[0:3] * flip, nu[3:6] * flip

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

    # Gouvernes caudales : force normale au centre de poussée sur la corde tournante,
    # incidence effective calculée avec la vitesse de l'eau en ce point (docstring).
    for side, theta in ((1.0, fs.theta1), (-1.0, fs.theta2)):
        s, c = math.sin(theta), math.cos(theta)
        n = np.array([-s, 0.0, -side * c])
        t = np.array([-c, 0.0, side * s])
        r = np.array([-b_c, side * a_c, 0.0]) + l_c * t
        vel = v_p + np.cross(om_p, r)
        u_i, w_i = vel[0], vel[2]
        sgn = 1.0 if u_i >= 0.0 else -1.0
        V_i = sgn * math.hypot(u_i, w_i)
        if V_i == 0.0:
            continue  # pas d'écoulement : force nulle (évite atan2(0, 0))
        alpha_eff = theta + side * math.atan2(sgn * w_i, abs(u_i))
        F_c = c_d * V_i * abs(V_i) * math.sin(alpha_eff) * n
        F += F_c
        T += np.cross(r, F_c)

    return np.concatenate([F, T])


def hydro_wrench(fs: FinState, omega: float, nu: np.ndarray, laws: FinLaws,
                 cfg: dict) -> np.ndarray:
    """[Fx, Fy, Fz, Tx, Ty, Tz] hydrodynamique des ailes et gouvernes, FRD au CdM.

    nu = [u, v, w, p, q, r] FRD (vitesses du corps), utilisé pour l'incidence des gouvernes.
    """
    return paper_to_body(paper_wrench(fs, omega, nu, laws, cfg))


def pitch_disturbance(A_m_eff: float, omega: float, phase: float, cfg: dict) -> float:
    """Tangage parasite à la fréquence de battement, moment autour de y FRD (N·m).

    c_pitch·|A_m_eff|·ω²·sin(phase) : effets inertiels des ailes (ESTIMATION, c_pitch
    à caler sur Bianchi 2023). Nul si propulsion.pitch_disturbance_on = 0.
    """
    if not cfg["propulsion.pitch_disturbance_on"]:
        return 0.0
    return cfg["propulsion.c_pitch"] * abs(A_m_eff) * omega ** 2 * math.sin(phase)
