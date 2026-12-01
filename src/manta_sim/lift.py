"""Portance corps + ailes dans le plan x-z (spec décision 10B et ses précisions), quasi stationnaire.

Torseur en FRD au centre de masse :
- point d'application r_ac = [−x_ac, 0, 0], x_ac = position du CENTRE DE SURFACE de la forme en
  plan derrière le CdM (x_ac > 0 : derrière). Pourquoi le centre de surface et non le quart de
  corde : en théorie de la plaque mince, la portance placée au quart de corde contient déjà le
  moment potentiel (moment de Munk) ; ce moment est ici porté par la masse ajoutée
  (body_accel, (m_a,w − m_a,u)·u·w), il ne faut pas le compter deux fois ;
- vitesse locale v_ac = v + ω × r_ac (son terme q·x_ac sur w_ac amortit le tangage si x_ac > 0) ;
- incidence α = atan(w_ac/u_ac) (et non atan2) : α ∈ [−90°, 90°], la plaque est symétrique
  avant/arrière ; en pilonnement pur (u_ac = 0), α = ±90° ;
- loi de plaque plane : L = ½·ρ·S_ref·C_Lα·V²·sin α·cos α, V² = u_ac² + w_ac² (la composante
  latérale v_ac est ignorée). Identique à C_Lα·α aux petits angles, nulle à 90° (pas de force
  d'avance parasite en pilonnement pur), sans coude (pas de saturation) ;
- direction n̂ = (w_ac, 0, −u_ac)/V, perpendiculaire à (u_ac, w_ac). Comme sin α·cos α = u·w/V²,
  F = ½·ρ·S_ref·C_Lα·u_ac·w_ac·(w_ac, 0, −u_ac)/V, donc F_z = −½ρS·C_Lα·u²·w/V s'oppose à w dans
  les deux sens de marche (amortissement du pilonnement, marche arrière comprise) ;
- moment r_ac × F = (0, x_ac·F_z, 0) : de rappel (M_y < 0 pour un nez haut, w > 0) si x_ac > 0.
Nul si V = 0.
"""
import math

import numpy as np


def body_lift(nu: np.ndarray, cfg: dict) -> np.ndarray:
    """Torseur de portance (6) [F; M] en FRD au CdM, pour ν = [u, v, w, p, q, r]."""
    x_ac = cfg["lift.x_ac"]
    # ω × r_ac avec r_ac = (−x_ac, 0, 0) : (0, −r·x_ac, q·x_ac) ; seules x et z servent
    u_ac = nu[0]
    w_ac = nu[2] + nu[4] * x_ac
    V2 = u_ac * u_ac + w_ac * w_ac
    out = np.zeros(6)
    if V2 == 0.0:
        return out
    V = math.sqrt(V2)
    if u_ac == 0.0:
        sc = 0.0  # pilonnement pur : α = ±90°, sin α·cos α = 0 exactement (cos(π/2) ≠ 0 en flottant)
    else:
        alpha = math.atan(w_ac / u_ac)
        sc = math.sin(alpha) * math.cos(alpha)
    L = 0.5 * cfg["env.rho"] * cfg["lift.S_ref"] * cfg["lift.C_La"] * V2 * sc
    Fz = -L * u_ac / V
    out[0] = L * w_ac / V
    out[2] = Fz
    # r_ac × F, r_ac = (−x_ac, 0, 0), F = (Fx, 0, Fz) : (0, x_ac·Fz, 0)
    out[4] = x_ac * Fz
    return out
