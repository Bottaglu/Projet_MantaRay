"""Calage PROVISOIRE de k_x, k_yz, k_le, c_pitch, drag_quad.r sur Bianchi 2023 §3.2 (voir manta_sim.validation).

Affiche les valeurs calées et le bloc YAML à reporter dans config/manta.yaml.
Ordre : c_pitch d'abord (le lacet en dépend à peine), puis drag_quad.r avec c_pitch calé.
c_pitch est calé AVEC la portance et l'incidence caudale (Tasks 9-10) : la valeur d'avant est périmée.
Usage : python scripts/calibrate.py   (~8 min : 2 dichotomies de c_pitch en parallèle, ~4 min,
puis la dichotomie de drag_quad.r, ~3 min)
"""
from concurrent.futures import ProcessPoolExecutor

from manta_sim.config import load_config
from manta_sim.validation import (
    CASES, DEG, K_YZ_RATIO, PITCH_AMP_REF, YAW_REF, calibrate_c_pitch, calibrate_yaw_damping,
    case_config, k_x_analytic, yaw_rate,
)


def _c_pitch(case_and_extra):
    case, extra = case_and_extra
    return calibrate_c_pitch(case, extra)


def main():
    # 1. k_x analytique (nominal : traînée et b du YAML).
    cfg = load_config()
    k_x = k_x_analytic(cfg)
    k_yz = K_YZ_RATIO * k_x
    nominal = {"propulsion.k_x": k_x, "propulsion.k_yz": k_yz, "propulsion.k_le": 0.0}
    corners = {c: case_config(c)["propulsion.k_x"] for c in CASES[1:]}
    print(f"k_x nominal (b = {cfg['propulsion.b']:g}) = {k_x:.6g}")
    for c, v in corners.items():
        print(f"  coin {c:12s} k_x = {v:.6g}")
    k_x_lo, k_x_hi = min([k_x, *corners.values()]), max([k_x, *corners.values()])

    # 2. c_pitch par dichotomie, nominal et coin traînée max (b = 2 ; b n'agit pas sur le
    #    moment parasite, seulement sur la vitesse via k_x). Coin traînée min exclu : à 1 Hz le
    #    tangage y est instable (oscillation lente ≈ 0,125 Hz qui croît, même avec c_pitch ≈ 0),
    #    l'amplitude n'est pas monotone en c_pitch et la dichotomie n'a pas de sens.
    jobs = {"nominal": ("nominal", nominal), "b2_drag_max": ("b2_drag_max", {})}
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        c_res = dict(zip(jobs, pool.map(_c_pitch, jobs.values())))
    for name, (c, amp) in c_res.items():
        print(f"c_pitch {name:12s} = {c:.6g} N.m.s2 (demi-crête-à-crête {amp / DEG:.2f}°, "
              f"cible {PITCH_AMP_REF / DEG:g}°)")
    c_pitch = c_res["nominal"][0]
    c_lo = min(c for c, _ in c_res.values())
    # Borne haute : 2× la valeur calée couvre la lecture « 16° = amplitude » de la fig. 11.
    c_hi = max(2 * c_pitch, *(c for c, _ in c_res.values()))

    # 3. drag_quad.r : dichotomie sur le cas Bianchi « still », c_pitch calé, au nominal seulement
    #    (aux coins, drag_quad.r est lui-même le paramètre mis à sa borne).
    cfg = load_config(overrides={"propulsion.c_pitch": c_pitch})
    d_r = calibrate_yaw_damping(cfg)
    r_got = yaw_rate({**cfg, "body.drag_quad.r": d_r})
    print(f"drag_quad.r = {d_r:.6g} kg.m2 (r = {r_got:.4f} rad/s, cible {YAW_REF:g})")

    print("\n# --- à reporter dans config/manta.yaml (section propulsion) ---")
    print(f"k_x: {k_x:.6g}  incertitude: [{k_x_lo:.6g}, {k_x_hi:.6g}]")
    print(f"k_yz: {k_yz:.6g}  incertitude: [0, {k_x:.6g}]")
    print(f"k_le: 0  incertitude: [0, {k_x:.6g}]")
    print(f"c_pitch: {c_pitch:.6g}  incertitude: [{c_lo:.6g}, {c_hi:.6g}]")
    print(f"body.drag_quad.r: {d_r:.6g}  incertitude: [{d_r / 2:.6g}, {2 * d_r:.6g}]")


if __name__ == "__main__":
    main()
