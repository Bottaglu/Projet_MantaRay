"""Capteurs simulés : IMU BNO055 et capteur de pression MS5837-30BA.

Repères : monde NED, corps FRD (voir frames.py). Quaternion scalaire en premier, corps -> monde.
Les paramètres viennent de la section `sensors` de la config (sources et réserves dans le YAML).
"""
from dataclasses import dataclass

import numpy as np

from manta_sim.frames import quat_from_euler, quat_mul, quat_to_rot


@dataclass
class SensorReadings:
    """Dernières mesures. Un champ est None si le capteur n'a jamais été échantillonné."""
    t: float
    gyro: np.ndarray | None
    accel: np.ndarray | None
    mag: np.ndarray | None
    quat: np.ndarray | None
    pressure: float | None  # Pa


class Imu:
    """BNO055 : gyro, accéléromètre (force spécifique), magnétomètre optionnel, orientation fusionnée."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.rate_hz = cfg["sensors.imu_rate"]
        self.g = cfg["env.g"]
        self.rng = rng
        bw = np.sqrt(self.rate_hz / 2.0)  # bande passante de bruit = Nyquist
        self.gyro_sigma = cfg["sensors.gyro_noise_density"] * bw
        self.accel_sigma = cfg["sensors.accel_noise_density"] * bw
        self.quat_sigma = cfg["sensors.quat_noise_std"]
        self.mag_on = bool(cfg["sensors.mag_on"] >= 0.5)
        self.mag_sigma = cfg["sensors.mag_noise_std"]
        self.mag_earth = np.array([cfg["sensors.mag_earth_n"], 0.0, cfg["sensors.mag_earth_d"]])
        # biais tiré une fois (même si désactivé, pour garder le flux du rng identique)
        bias = rng.uniform(-1.0, 1.0, 3) * cfg["sensors.gyro_bias_max"]
        self.gyro_bias = bias if cfg["sensors.bias_on"] >= 0.5 else np.zeros(3)

    def sample(self, q, nu, nu_dot):
        """Retourne (gyro, accel, mag|None, quat). nu = [v(3), omega(3)] corps, nu_dot sa dérivée."""
        q = np.asarray(q, float)
        nu = np.asarray(nu, float)
        nu_dot = np.asarray(nu_dot, float)
        R = quat_to_rot(q)  # corps -> monde
        v, w = nu[:3], nu[3:]
        # accélération inertielle exprimée dans le monde : R (v_dot + w x v)
        a_world = R @ (nu_dot[:3] + np.cross(w, v))
        g_world = np.array([0.0, 0.0, self.g])
        accel = R.T @ (a_world - g_world) + self.rng.normal(0, self.accel_sigma, 3)
        gyro = w + self.gyro_bias + self.rng.normal(0, self.gyro_sigma, 3)
        dq = quat_from_euler(*self.rng.normal(0, self.quat_sigma, 3))
        quat = quat_mul(q, dq)
        quat = quat / np.linalg.norm(quat)
        mag = None
        if self.mag_on:
            mag = R.T @ self.mag_earth + self.rng.normal(0, self.mag_sigma, 3)
        return gyro, accel, mag, quat


class PressureSensor:
    """MS5837-30BA : pression absolue = p_atm + rho g profondeur + biais + bruit."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.rate_hz = cfg["sensors.baro_rate"]
        self.p_atm = cfg["env.p_atm"]
        self.rho = cfg["env.rho"]
        self.g = cfg["env.g"]
        self.sigma = cfg["sensors.baro_noise_std"]
        self.rng = rng
        # biais tiré une fois par run (même si désactivé, pour garder le flux du rng identique)
        bias = rng.uniform(-1.0, 1.0) * cfg["sensors.baro_bias_max"]
        self.bias = float(bias) if cfg["sensors.bias_on"] >= 0.5 else 0.0

    def sample(self, depth: float) -> float:
        return float(self.p_atm + self.rho * self.g * depth + self.bias + self.rng.normal(0, self.sigma))
