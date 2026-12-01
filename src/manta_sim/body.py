"""Dynamique 6 DDL du corps rigide immergé (Fossen 2011, §3 et §6).

nu = [u, v, w, p, q, r] dans le repère corps FRD, origine au centre de masse.
Équation : M nu_dot = tau - C_RB(nu) nu - C_A(nu) nu - D(nu) nu - g(q).
"""
from dataclasses import dataclass

import numpy as np

from .frames import quat_to_rot

_AXES = ("u", "v", "w", "p", "q", "r")


def skew(v) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


@dataclass
class BodyParams:
    M: np.ndarray        # M_RB + M_A (6x6)
    M_RB: np.ndarray
    M_A: np.ndarray      # diagonale, valeurs positives
    D_lin: np.ndarray    # (6,)
    D_quad: np.ndarray   # (6,)
    W: float             # poids m*g
    B: float             # poussée d'Archimède
    r_b: np.ndarray      # CdP par rapport au CdM, FRD
    include_damping: bool = True


def body_params_from_config(cfg) -> BodyParams:
    m = cfg["body.mass"]
    M_RB = np.diag([m, m, m, cfg["body.inertia.xx"], cfg["body.inertia.yy"], cfg["body.inertia.zz"]])
    M_A = np.diag([cfg[f"body.added_mass.{a}"] for a in _AXES])
    W = m * cfg["env.g"]
    return BodyParams(
        M=M_RB + M_A,
        M_RB=M_RB,
        M_A=M_A,
        D_lin=np.array([cfg[f"body.drag_lin.{a}"] for a in _AXES]),
        D_quad=np.array([cfg[f"body.drag_quad.{a}"] for a in _AXES]),
        W=W,
        B=cfg["body.buoyancy_ratio"] * W,
        r_b=np.array([0.0, 0.0, -cfg["body.z_g"]]),
    )


def coriolis_rigid_body(nu, p: BodyParams) -> np.ndarray:
    """C_RB (origine au CdM) : [[0, -m S(v)], [-m S(v), -S(I w)]]."""
    m = p.M_RB[0, 0]
    I = p.M_RB[3:, 3:]
    C = np.zeros((6, 6))
    C[:3, 3:] = -m * skew(nu[:3])
    C[3:, :3] = -m * skew(nu[:3])
    C[3:, 3:] = -skew(I @ nu[3:])
    return C


def coriolis_added(nu, p: BodyParams) -> np.ndarray:
    """C_A pour masse ajoutée diagonale (Fossen 2011 éq. 6.43), antisymétrique."""
    a1 = p.M_A[:3, :3] @ nu[:3]
    a2 = p.M_A[3:, 3:] @ nu[3:]
    C = np.zeros((6, 6))
    C[:3, 3:] = -skew(a1)
    C[3:, :3] = -skew(a1)
    C[3:, 3:] = -skew(a2)
    return C


def damping_matrix(nu, p: BodyParams) -> np.ndarray:
    """D(nu) = diag(D_lin + D_quad |nu|) ; nulle si include_damping est faux."""
    if not p.include_damping:
        return np.zeros((6, 6))
    return np.diag(p.D_lin + p.D_quad * np.abs(nu))


def restoring(q, p: BodyParams) -> np.ndarray:
    """g(q) (Fossen 2011 éq. 4.6), r_g = 0 ; poids et poussée exprimés dans le repère corps."""
    R = quat_to_rot(q)
    f_g = R.T @ np.array([0.0, 0.0, p.W])
    f_b = -R.T @ np.array([0.0, 0.0, p.B])
    return -np.concatenate([f_g + f_b, np.cross(p.r_b, f_b)])


def body_accel(nu, q, tau, p: BodyParams) -> np.ndarray:
    nu = np.asarray(nu, dtype=float)
    rhs = (
        np.asarray(tau, dtype=float)
        - (coriolis_rigid_body(nu, p) + coriolis_added(nu, p) + damping_matrix(nu, p)) @ nu
        - restoring(q, p)
    )
    return np.linalg.solve(p.M, rhs)


def kinetic_energy(nu, p: BodyParams) -> float:
    nu = np.asarray(nu, dtype=float)
    return float(0.5 * nu @ p.M @ nu)
