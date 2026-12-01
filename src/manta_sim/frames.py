"""Repères et quaternions.

Monde : NED (x nord, y est, z bas). Corps : FRD (x avant, y droite, z bas).
Quaternion [w, x, y, z] unitaire, rotation corps -> monde. Angles en radians.
Euler : convention aérospatiale ZYX (lacet, tangage, roulis).
"""
import numpy as np


def quat_mul(q, p):
    w1, x1, y1, z1 = q
    w2, x2, y2, z2 = p
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_normalize(q):
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def quat_to_rot(q):
    """Matrice de rotation corps -> monde."""
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_from_euler(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def quat_to_euler(q):
    """(roll, pitch, yaw). Singulier à pitch = +-90 deg."""
    w, x, y, z = quat_normalize(q)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def quat_derivative(q, omega_body):
    """dq/dt = 1/2 q (x) [0, omega], omega exprimé dans le repère corps."""
    return 0.5 * quat_mul(q, np.concatenate([[0.0], omega_body]))


_PAPER_TO_BODY = np.array([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])


def paper_to_body(wrench_paper):
    """Torseur [Fx, Fy, Fz, Tx, Ty, Tz] du repère de l'article vers FRD.

    Lu (Scudeletti 2026, PDF p. 5-7) : p. 6, les repères de nageoire ont X vers
    l'avant et Y vers l'extérieur, donc Z opposés ; un mouvement vers le haut
    d'une nageoire gauche est une rotation positive (alpha1, theta1), à droite
    négative. Fig. 6 : au centre de masse, F_pz (bleu) pointe vers le haut ;
    les axes x/y du corps ne sont pas légendés lisiblement. Fig. 4(b) : z_i vers
    le haut dans le plan YZ de la nageoire.
    Conclusion : repère de l'article = FLU (X avant, Y gauche, Z haut), d'où
    diag(1, -1, -1, 1, -1, -1) vers FRD. Cette matrice est une involution.

    ATTENTION, non résolu : avec l'éq. (6), T_z = +a_p[f_x(A1) - f_x(A2)] et
    nageoire 1 = gauche, un Z haut (FLU) donne une aile gauche plus forte qui
    fait tourner à GAUCHE, alors que physiquement elle fait tourner à droite.
    Signe de Z (ou côté de la nageoire 1) à trancher par le propriétaire du modèle.
    """
    return _PAPER_TO_BODY * np.asarray(wrench_paper, dtype=float)
