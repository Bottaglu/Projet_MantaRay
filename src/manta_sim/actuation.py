"""Interface de commande (Scudeletti 2026, éq. (7)), oscillateur et limites servos."""
import math
from dataclasses import dataclass


@dataclass
class Commands:
    A_m: float = 0.0
    A_d: float = 0.0
    alpha_m: float = 0.0
    alpha_d: float = 0.0
    theta_m: float = 0.0
    theta_d: float = 0.0
    f: float = 0.0  # Hz


@dataclass
class FinState:
    A1: float
    A2: float
    alpha_u1: float
    alpha_u2: float
    theta1: float
    theta2: float


def fin_setpoints(cmd: Commands) -> FinState:
    """Éq. (7) de Scudeletti 2026 (signes de l'article)."""
    return FinState(
        A1=cmd.A_m - cmd.A_d / 2,
        A2=-(cmd.A_m + cmd.A_d / 2),
        alpha_u1=cmd.alpha_m - cmd.alpha_d / 2,
        alpha_u2=-(cmd.alpha_m + cmd.alpha_d / 2),
        theta1=cmd.theta_m + cmd.theta_d / 2,
        theta2=-(cmd.theta_m - cmd.theta_d / 2),
    )


def _clip(x: float, lim: float) -> float:
    return max(-lim, min(lim, x))


def apply_servo_limits(fs: FinState, omega: float, cfg: dict) -> FinState:
    """Écrête offsets et θ ; limite l'amplitude par vitesse servo et butée."""
    if omega < 0:
        raise ValueError(f"fréquence négative non admise (ω = {omega} rad/s)")
    max_angle = cfg["servo.max_angle"]
    max_rate = cfg["servo.max_rate"]
    max_theta = cfg["caudal.max_angle"]

    def amp(A: float, a_u: float) -> float:
        lim = max(max_angle - abs(a_u), 0.0)
        if omega > 0:
            lim = min(lim, max_rate / omega)
        return math.copysign(min(abs(A), lim), A)

    au1 = _clip(fs.alpha_u1, max_angle)
    au2 = _clip(fs.alpha_u2, max_angle)
    return FinState(
        A1=amp(fs.A1, au1),
        A2=amp(fs.A2, au2),
        alpha_u1=au1,
        alpha_u2=au2,
        theta1=_clip(fs.theta1, max_theta),
        theta2=_clip(fs.theta2, max_theta),
    )


class Oscillator:
    """Phase continue du battement, intégrée à fréquence variable."""

    def __init__(self) -> None:
        self.phase = 0.0

    def step(self, f: float, dt: float) -> float:
        self.phase = (self.phase + 2 * math.pi * f * dt) % (2 * math.pi)
        return self.phase


def fin_angles(fs: FinState, phase: float) -> tuple[float, float]:
    s = math.sin(phase)
    return fs.A1 * s + fs.alpha_u1, fs.A2 * s + fs.alpha_u2
