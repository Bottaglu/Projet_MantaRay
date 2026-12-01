"""Stabilité linéarisée autour de la croisière et z_g minimal (critère de conception du lest).

Méthode (aucune hypothèse physique ajoutée au simulateur) :
 1. forces MOYENNES des ailes (hydro_wrench + body_lift, tangage parasite exclu : moyenne nulle) ;
 2. équilibre de croisière (u, w, θ) à q = 0, v = p = r = φ = 0 : u̇ = ẇ = q̇ = 0 ;
 3. jacobienne numérique de [u, v, w, p, q, r, φ, θ] (ψ et la position ne rétroagissent pas) ;
 4. séparation longitudinal (u, w, q, θ) / latéral (v, p, r, φ) et valeurs propres ;
 5. balayage de body.z_g : plus petit z_g rendant le mode longitudinal stable (Re λ < 0).
Le z_g n'agit que sur le tangage et le roulis : aucun rappel hydrostatique n'existe en lacet.

Usage : .venv/bin/python scripts/stability_zg.py

Résultats (2026-12-01, HEAD 115ebb7, m = 1,86 kg Bianchi 2023 §2, z_g nominal 5 mm) :
 - tangage stable dès z_g = 0 pour tous les cas de la plage, SAUF zw_max (Z_ẇ = 18,9 kg, borne
   pessimiste) : z_g ≥ 11,8 mm à 20°/1 Hz (u = 0,40 m/s), > 50 mm à 45°/0,75 Hz (u = 0,75 m/s) ;
 - lacet (divergence, valeur propre réelle > 0) : +0,14 s⁻¹ à 20°/1 Hz, +1,93 s⁻¹ à 45°/0,75 Hz,
   stable à 0,5 Hz ; inchangé avec z_g = 20 mm ; disparaît si Y_v̇ = X_u̇ (moment de Munk en lacet nul)
   → la cause est le moment de Munk (Y_v̇ − X_u̇)·u·v ; un lest bas ne peut pas la corriger.
"""
import math

import numpy as np

from manta_sim.actuation import Commands, apply_servo_limits, fin_setpoints
from manta_sim.body import body_accel, body_params_from_config
from manta_sim.frames import quat_from_euler
from manta_sim.lift import body_lift
from manta_sim.propulsion import hydro_wrench, laws_from_config
from manta_sim.validation import CASES, case_config

DEG = math.pi / 180
LON, LAT = [0, 2, 4, 7], [1, 3, 5, 6]  # indices dans [u, v, w, p, q, r, φ, θ]


def make_deriv(cfg, cmd):
    p = body_params_from_config(cfg)
    laws = laws_from_config(cfg)
    omega = 2 * math.pi * cmd.f
    fs = apply_servo_limits(fin_setpoints(cmd), omega, cfg)

    def deriv(s):
        nu, (phi, theta) = s[:6], s[6:]
        q = quat_from_euler(phi, theta, 0.0)
        tau = hydro_wrench(fs, omega, nu, laws, cfg) + body_lift(nu, cfg)
        nu_dot = body_accel(nu, q, tau, p)
        pp, qq, rr = nu[3:]
        phi_dot = pp + (qq * math.sin(phi) + rr * math.cos(phi)) * math.tan(theta)
        theta_dot = qq * math.cos(phi) - rr * math.sin(phi)
        return np.concatenate([nu_dot, [phi_dot, theta_dot]])
    return deriv


def trim(deriv, u0=0.3, tol=1e-10, it=50):
    """Newton (jacobienne numérique) sur (u, w, θ) : u̇ = ẇ = q̇ = 0."""
    def eqs(z):
        d = deriv(np.array([z[0], 0, z[1], 0, 0, 0, 0, z[2]]))
        return np.array([d[0], d[2], d[4]])
    z = np.array([u0, 0.0, 0.0])
    for _ in range(it):
        F = eqs(z)
        if np.max(np.abs(F)) < tol:
            return np.array([z[0], 0, z[1], 0, 0, 0, 0, z[2]])
        J = np.column_stack([(eqs(z + e) - eqs(z - e)) / 2e-7 for e in np.eye(3) * 1e-7])
        z = z - np.linalg.lstsq(J, F, rcond=None)[0]  # z_g = 0 : θ sans effet (singulier)
    raise RuntimeError(f"pas d'équilibre (résidu {np.max(np.abs(F)):.2e})")


def jacobian(deriv, s0, h=1e-6):
    J = np.zeros((8, 8))
    for i in range(8):
        e = np.zeros(8)
        e[i] = h
        J[:, i] = (deriv(s0 + e) - deriv(s0 - e)) / (2 * h)
    return J


def analyse(cfg, cmd):
    deriv = make_deriv(cfg, cmd)
    s0 = trim(deriv)
    J = jacobian(deriv, s0)
    lon = np.linalg.eigvals(J[np.ix_(LON, LON)])
    lat = np.linalg.eigvals(J[np.ix_(LAT, LAT)])
    return s0, lon, lat


def zg_min(case, cmd, hi=0.05):
    """Plus petit z_g (m) rendant le longitudinal stable ; None si instable jusqu'à `hi`."""
    def unstable(zg):
        return analyse(case_config(case, {"body.z_g": zg}), cmd)[1].real.max() > 1e-9
    if not unstable(0.0):
        return 0.0
    if unstable(hi):
        return None
    lo = 0.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if unstable(mid) else (lo, mid)
    return hi


def main():
    cmds = {"20° 1 Hz": Commands(A_m=20 * DEG, f=1.0), "20° 0,5 Hz": Commands(A_m=20 * DEG, f=0.5),
            "45° 0,75 Hz": Commands(A_m=45 * DEG, f=0.75)}
    for name, cmd in cmds.items():
        print(f"\n=== Croisière {name} ===")
        print(f"{'cas':12s} {'u (m/s)':>8s} {'θ (°)':>7s} {'max Re lon':>11s} {'max Re lat':>11s}"
              f" {'z_g min (mm)':>13s}")
        for case in CASES:
            cfg = case_config(case)
            s0, lon, lat = analyse(cfg, cmd)
            zg = zg_min(case, cmd)
            zg_txt = "> 50" if zg is None else f"{zg * 1000:.1f}"
            print(f"{case:12s} {s0[0]:8.3f} {s0[7] / DEG:7.2f} {lon.real.max():11.3f}"
                  f" {lat.real.max():11.3f} {zg_txt:>13s}")
        cfg = case_config("nominal")
        _, lon, lat = analyse(cfg, cmd)
        print("  nominal, valeurs propres lon :", np.round(lon, 3))
        print("  nominal, valeurs propres lat :", np.round(lat, 3))


if __name__ == "__main__":
    main()
