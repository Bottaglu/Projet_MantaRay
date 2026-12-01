"""Calage PROVISOIRE de k_x, k_yz, k_le, c_pitch sur Bianchi 2023 §3.2 (voir manta_sim.validation).

Affiche les valeurs calées et le bloc YAML à reporter dans config/manta.yaml.
Usage : python scripts/calibrate.py   (~2 min : 2 dichotomies de c_pitch en parallèle)
"""
from concurrent.futures import ProcessPoolExecutor

from manta_sim.config import load_config
from manta_sim.validation import (
    CASES, DEG, K_YZ_RATIO, PITCH_AMP_REF, calibrate_c_pitch, case_config, k_x_analytic,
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

    print("\n# --- à reporter dans config/manta.yaml (section propulsion) ---")
    print(f"k_x: {k_x:.6g}  incertitude: [{k_x_lo:.6g}, {k_x_hi:.6g}]")
    print(f"k_yz: {k_yz:.6g}  incertitude: [0, {k_x:.6g}]")
    print(f"k_le: 0  incertitude: [0, {k_x:.6g}]")
    print(f"c_pitch: {c_pitch:.6g}  incertitude: [{c_lo:.6g}, {c_hi:.6g}]")


if __name__ == "__main__":
    main()
