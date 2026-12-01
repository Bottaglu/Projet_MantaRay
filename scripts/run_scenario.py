"""Lance un scénario en boucle ouverte et trace vitesse, profondeur, angles d'Euler et commandes.

Usage : python scripts/run_scenario.py <nom> [--case nominal|b2_drag_min|...] [--t-end 20]
                                              [--save figure.png]
Scénarios : voir SCENARIOS (nage droite, virage, montée/plongée par α_m ou θ_m, roulis par α_d).
Les manœuvres démarrent à t = T_START, après une phase de nage droite (A = 20°, f = 1 Hz).
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from manta_sim.actuation import Commands
from manta_sim.sim import OpenLoop, simulate
from manta_sim.validation import CASES, DEG, case_config

T_START = 10.0
CRUISE = dict(A_m=20 * DEG, f=1.0)
SCENARIOS = {
    "droit_1hz": ("nage droite A = 20°, f = 1 Hz", {}),
    "droit_05hz": ("nage droite A = 20°, f = 0,5 Hz", dict(f=0.5)),
    "virage": ("virage A_d = −20° (aile gauche plus forte → droite)", dict(A_d=-20 * DEG)),
    "plongee_alpha": ("α_m = +22,5°", dict(alpha_m=22.5 * DEG)),
    "montee_alpha": ("α_m = −22,5°", dict(alpha_m=-22.5 * DEG)),
    "plongee_theta": ("θ_m = +22,5°", dict(theta_m=22.5 * DEG)),
    "roulis": ("α_d = +22,5°", dict(alpha_d=22.5 * DEG)),
}


def schedule_for(name):
    _, extra = SCENARIOS[name]
    cruise = Commands(**CRUISE)
    if name.startswith("droit"):
        cmd = Commands(**{**CRUISE, **extra})
        return lambda t: cmd
    man = Commands(**{**CRUISE, **extra})
    return lambda t: cruise if t < T_START else man


def plot(log, title):
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(9, 10))
    ax[0].plot(log.t, log.nu[:, 0], label="u")
    ax[0].plot(log.t, log.nu[:, 1], label="v")
    ax[0].plot(log.t, log.nu[:, 2], label="w")
    ax[0].set_ylabel("vitesse corps [m/s]")
    ax[1].plot(log.t, log.pos[:, 2])
    ax[1].invert_yaxis()
    ax[1].set_ylabel("profondeur z NED [m]")
    for i, lab in enumerate(("roulis", "tangage", "lacet")):
        ax[2].plot(log.t, np.degrees(log.euler[:, i]), label=lab)
    ax[2].set_ylabel("Euler [°]")
    for i, lab in enumerate(("A_m", "A_d", "α_m", "α_d", "θ_m", "θ_d")):
        if np.any(log.commands[:, i]):
            ax[3].plot(log.t, np.degrees(log.commands[:, i]), label=lab)
    ax[3].set_ylabel("commandes [°]")
    ax[3].set_xlabel("t [s]")
    for a in (ax[0], ax[2], ax[3]):
        a.legend(loc="upper right")
    for a in ax:
        a.grid(True)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", choices=sorted(SCENARIOS))
    ap.add_argument("--case", default="nominal", choices=CASES)
    ap.add_argument("--t-end", type=float, default=20.0)
    ap.add_argument("--save", help="enregistre la figure au lieu de l'afficher")
    args = ap.parse_args()

    log = simulate(case_config(args.case), OpenLoop(schedule_for(args.name)), args.t_end)
    w = log.t >= log.t[-1] - 4.0
    print(f"u moyen (4 dernières s) = {log.nu[w, 0].mean():.3f} m/s ; "
          f"tangage {np.degrees(log.euler[w, 1].min()):.1f}…{np.degrees(log.euler[w, 1].max()):.1f}° ; "
          f"r moyen = {log.nu[w, 5].mean():.3f} rad/s ; profondeur finale = {log.pos[-1, 2]:.3f} m")
    fig = plot(log, f"{SCENARIOS[args.name][0]} — cas {args.case}")
    if args.save:
        fig.savefig(args.save, dpi=120)
    else:
        plt.show()


if __name__ == "__main__":
    main()
