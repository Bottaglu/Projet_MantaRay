"""Boucle de simulation RK4 multi-cadence (corps rigide 6 DDL, NED / FRD).

Ordre d'un pas (t = k·dt) :
 1. si t tombe sur une période du contrôleur : commandes = controller.update(t, dernières mesures) ;
 2. fin_setpoints + apply_servo_limits ; phase par Oscillator (f, ω = 2πf) ;
 3. τ(t, ν) = hydro_wrench (état des ailerons figé sur le pas, ν de l'étage RK4 : les
    gouvernes dépendent de l'état, décision 10A) + body_lift(ν) (portance corps + ailes,
    décision 10B, elle aussi fonction de ν) + moment de tangage parasite, tous évalués à
    chaque sous-instant RK4 (phase correspondante pour le moment parasite) ;
 4. rk4_step sur [pos_dot = R(q)·ν_lin, q_dot, ν_dot] ;
 5. renormalisation de q ;
 6. échantillonnage des capteurs dont la période tombe sur t+dt ;
 7. garde-fou d'attitude (sim.guard_tilt) : au premier dépassement en roulis ou tangage,
    AttitudeGuardWarning + Log.guard ; si sim.guard_stop, arrêt et Log tronqué.
Les capteurs sont aussi échantillonnés à t = 0, pour que le contrôleur ait une mesure initiale.
"""
import copy
import warnings
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from manta_sim.actuation import Commands, Oscillator, apply_servo_limits, fin_setpoints
from manta_sim.body import BodyParams, body_accel, body_params_from_config
from manta_sim.frames import quat_derivative, quat_normalize, quat_to_euler, quat_to_rot
from manta_sim.lift import body_lift
from manta_sim.propulsion import hydro_wrench, laws_from_config, pitch_disturbance
from manta_sim.sensors import Imu, PressureSensor, SensorReadings


class AttitudeGuardWarning(UserWarning):
    """|roulis| ou |tangage| a dépassé sim.guard_tilt : hors du domaine de validité du modèle."""


@dataclass
class State:
    pos: np.ndarray  # (3) NED, m
    q: np.ndarray    # (4) [w,x,y,z], corps -> monde
    nu: np.ndarray   # (6) vitesses corps FRD [u,v,w,p,q,r]

    def to_vector(self) -> np.ndarray:
        return np.concatenate([self.pos, self.q, self.nu])

    @classmethod
    def from_vector(cls, x) -> "State":
        x = np.asarray(x, dtype=float)
        return cls(pos=x[0:3].copy(), q=x[3:7].copy(), nu=x[7:13].copy())


class Controller(Protocol):
    rate_hz: float

    def update(self, t: float, meas: SensorReadings) -> Commands: ...


class OpenLoop:
    """Contrôleur en boucle ouverte : commandes = schedule(t), rafraîchies à rate_hz."""

    def __init__(self, schedule: Callable[[float], Commands], rate_hz: float = 50.0):
        self.schedule = schedule
        self.rate_hz = rate_hz

    def update(self, t: float, meas: SensorReadings) -> Commands:
        return self.schedule(t)


def rk4_step(fun: Callable[[float, np.ndarray], np.ndarray], t: float, x: np.ndarray, dt: float):
    k1 = fun(t, x)
    k2 = fun(t + dt / 2, x + dt / 2 * k1)
    k3 = fun(t + dt / 2, x + dt / 2 * k2)
    k4 = fun(t + dt, x + dt * k3)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@dataclass
class Log:
    """Une ligne par instant t_k = k·dt (k = 0..N). `commands` : [A_m, A_d, α_m, α_d, θ_m, θ_d, f]
    actives sur le pas k (la dernière ligne répète l'avant-dernière). `sensors` : une entrée par
    instant d'échantillonnage d'au moins un capteur (copie des dernières mesures, champ t = instant).
    `q` : quaternion (après renormalisation). `fins` : état effectif des ailerons après
    apply_servo_limits, [A1, A2, α_u1, α_u2, θ1, θ2] (la dernière ligne répète l'avant-dernière).
    `guard` : (t, roulis, tangage) au premier dépassement de sim.guard_tilt, None sinon."""
    t: np.ndarray
    pos: np.ndarray
    euler: np.ndarray
    nu: np.ndarray
    commands: np.ndarray
    sensors: list = field(default_factory=list)
    q: np.ndarray | None = None
    fins: np.ndarray | None = None
    guard: tuple[float, float, float] | None = None


def _steps_per_period(rate_hz: float, dt: float, name: str) -> int:
    n = 1.0 / (rate_hz * dt)
    if n < 1 - 1e-9 or abs(n - round(n)) > 1e-9:
        raise ValueError(f"{name} : période 1/{rate_hz} Hz non multiple entier de sim.dt = {dt}")
    return int(round(n))


def simulate(cfg: dict, controller: Controller, t_end: float, x0: State | None = None,
             seed: int = 0, body_params: BodyParams | None = None) -> Log:
    """Simule t_end secondes. `body_params` (optionnel) remplace body_params_from_config(cfg),
    p. ex. pour tester sans dissipation (include_damping=False)."""
    dt = cfg["sim.dt"]
    n_ctrl = _steps_per_period(controller.rate_hz, dt, "contrôleur")
    rng = np.random.default_rng(seed)
    imu = Imu(cfg, rng)
    baro = PressureSensor(cfg, rng)
    n_imu = _steps_per_period(imu.rate_hz, dt, "IMU")
    n_baro = _steps_per_period(baro.rate_hz, dt, "baromètre")

    p = body_params if body_params is not None else body_params_from_config(cfg)
    laws = laws_from_config(cfg)
    if x0 is None:
        x0 = State(np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(6))
    x = x0.to_vector()
    osc = Oscillator()
    n_steps = int(round(t_end / dt))

    def tau_fun(fs, a_eff, omega, phase0, t0):
        """τ(t, ν) : ailerons (fs, ω) constants sur le pas, ν = celui de l'étage RK4."""
        def tau_at(t, nu):
            tau = hydro_wrench(fs, omega, nu, laws, cfg) + body_lift(nu, cfg)
            tau[4] += pitch_disturbance(a_eff, omega, phase0 + omega * (t - t0), cfg)
            return tau
        return tau_at

    def deriv_factory(tau_at):
        def fun(t, x):
            q, nu = x[3:7], x[7:13]
            return np.concatenate([quat_to_rot(q) @ nu[:3], quat_derivative(q, nu[3:]),
                                   body_accel(nu, q, tau_at(t, nu), p)])
        return fun

    meas = SensorReadings(0.0, None, None, None, None, None)
    sensors_log: list[SensorReadings] = []

    def sample(k, tau_at, t0):
        t = k * dt
        sampled = False
        if k % n_imu == 0:
            q, nu = x[3:7], x[7:13]
            nu_dot = body_accel(nu, q, tau_at(t, nu), p)
            meas.gyro, meas.accel, meas.mag, meas.quat = imu.sample(q, nu, nu_dot)
            sampled = True
        if k % n_baro == 0:
            meas.pressure = baro.sample(x[2])
            sampled = True
        if sampled:
            meas.t = t
            sensors_log.append(SensorReadings(meas.t, meas.gyro, meas.accel, meas.mag,
                                              meas.quat, meas.pressure))

    t_arr = np.arange(n_steps + 1) * dt
    X = np.empty((n_steps + 1, 13))
    cmds = np.zeros((n_steps + 1, 7))
    fins = np.zeros((n_steps + 1, 6))
    cmd = Commands()
    # mesure initiale : commandes nulles (ailes immobiles), gouvernes actives avec ν0
    sample(0, tau_fun(apply_servo_limits(fin_setpoints(cmd), 0.0, cfg), 0.0, 0.0, 0.0, 0.0),
           0.0)

    tilt_max = cfg["sim.guard_tilt"]
    guard = None

    def check_guard(k):
        """Vrai s'il faut arrêter (premier dépassement et sim.guard_stop)."""
        nonlocal guard
        if guard is not None:
            return False
        roll, pitch, _ = quat_to_euler(x[3:7])
        if max(abs(roll), abs(pitch)) < tilt_max:
            return False
        guard = (k * dt, float(roll), float(pitch))
        warnings.warn(AttitudeGuardWarning(
            f"t = {k * dt:.3f} s : roulis {np.degrees(roll):.1f}°, tangage {np.degrees(pitch):.1f}° "
            f"(seuil {np.degrees(tilt_max):.0f}°) : hors du domaine de validité du modèle"),
            stacklevel=2)
        return bool(cfg["sim.guard_stop"])

    n_last = n_steps
    stop = check_guard(0)
    if stop:
        n_last = 0
    for k in range(n_steps if not stop else 0):
        t = k * dt
        X[k] = x
        if k % n_ctrl == 0:
            cmd = controller.update(t, copy.deepcopy(meas))
        cmds[k] = [cmd.A_m, cmd.A_d, cmd.alpha_m, cmd.alpha_d, cmd.theta_m, cmd.theta_d, cmd.f]
        omega = 2 * np.pi * cmd.f
        fs = apply_servo_limits(fin_setpoints(cmd), omega, cfg)
        fins[k] = [fs.A1, fs.A2, fs.alpha_u1, fs.alpha_u2, fs.theta1, fs.theta2]
        a_eff = (abs(fs.A1) + abs(fs.A2)) / 2  # R4
        phase0 = osc.phase
        osc.step(cmd.f, dt)
        tau_at = tau_fun(fs, a_eff, omega, phase0, t)
        x = rk4_step(deriv_factory(tau_at), t, x, dt)
        x[3:7] = quat_normalize(x[3:7])
        sample(k + 1, tau_at, t)
        if check_guard(k + 1):
            n_last = k + 1
            break
    X[n_last] = x
    cmds[n_last] = cmds[max(n_last - 1, 0)]
    fins[n_last] = fins[max(n_last - 1, 0)]
    sl = slice(0, n_last + 1)
    X, t_arr, cmds, fins = X[sl], t_arr[sl], cmds[sl], fins[sl]

    return Log(t=t_arr, pos=X[:, 0:3], euler=np.array([quat_to_euler(q) for q in X[:, 3:7]]),
               nu=X[:, 7:13], commands=cmds, sensors=sensors_log, q=X[:, 3:7].copy(), fins=fins,
               guard=guard)
