"""Portance corps + ailes dans le plan x-z (spec décision 10B), quasi stationnaire.

Torseur en FRD au centre de masse :
- point d'application r_ac = [−x_ac, 0, 0] (x_ac > 0 : centre de poussée DERRIÈRE le CdM) ;
- vitesse locale v_ac = v + ω × r_ac (son terme q·x_ac sur w_ac amortit le tangage si x_ac > 0) ;
- incidence α = atan2(w_ac, u_ac) saturée à ±alpha_max (au-delà, la plaque à faible allongement
  décroche : la loi linéaire n'est plus valable, on borne la force) ;
- L = ½·ρ·S_ref·C_Lα·V²·α_sat, V² = u_ac² + w_ac² (la composante latérale v_ac est ignorée) ;
- direction n̂ = (w_ac, 0, −u_ac)/V, perpendiculaire à (u_ac, w_ac) : en nage avant avec α > 0
  (nez haut ⇔ w > 0 en FRD), F_z < 0, la portance tire vers le haut du corps ;
- moment r_ac × F ; M_y = x_ac·F_z : de rappel (M_y < 0 pour un nez haut) si x_ac > 0.
Nul si V = 0 (aucun atan2(0, 0)).

Limite connue (non traitée, la spec prescrit atan2) : en marche arrière (u_ac < 0), |α| > 90°
est saturé à ±alpha_max et le signe bascule quand w_ac change de signe.
"""
import math

import numpy as np


def body_lift(nu: np.ndarray, cfg: dict) -> np.ndarray:
    """Torseur de portance (6) [F; M] en FRD au CdM, pour ν = [u, v, w, p, q, r]."""
    x_ac = cfg["lift.x_ac"]
    u, w = nu[0], nu[2]
    q = nu[4]
    # ω × r_ac avec r_ac = (−x_ac, 0, 0) : (0, −r·x_ac, q·x_ac) ; seules x et z servent
    u_ac = u
    w_ac = w + q * x_ac
    V2 = u_ac * u_ac + w_ac * w_ac
    out = np.zeros(6)
    if V2 == 0.0:
        return out
    V = math.sqrt(V2)
    a_max = cfg["lift.alpha_max"]
    alpha = min(max(math.atan2(w_ac, u_ac), -a_max), a_max)
    L = 0.5 * cfg["env.rho"] * cfg["lift.S_ref"] * cfg["lift.C_La"] * V2 * alpha
    Fx = L * w_ac / V
    Fz = -L * u_ac / V
    out[0] = Fx
    out[2] = Fz
    # r_ac × F, r_ac = (−x_ac, 0, 0), F = (Fx, 0, Fz) : (0, x_ac·Fz, 0)
    out[4] = x_ac * Fz
    return out
