import numpy as np
import pytest

from manta_sim.config import load_config
from manta_sim.frames import quat_from_euler
from manta_sim.sensors import Imu, PressureSensor, SensorReadings

Q0 = np.array([1.0, 0, 0, 0])
Z6 = np.zeros(6)


def _cfg(**o):
    return load_config(overrides=o)


def test_accel_at_rest_reads_minus_g():
    cfg = _cfg(**{"sensors.bias_on": 0})
    imu = Imu(cfg, np.random.default_rng(1))
    n = 10000
    a = np.array([imu.sample(Q0, Z6, Z6)[1] for _ in range(n)])
    sigma = cfg["sensors.accel_noise_density"] * np.sqrt(imu.rate_hz / 2)
    assert np.allclose(a.mean(axis=0), [0, 0, -cfg["env.g"]], atol=4 * sigma / np.sqrt(n))


def test_gyro_noise_std_matches_config():
    cfg = _cfg(**{"sensors.bias_on": 0})
    imu = Imu(cfg, np.random.default_rng(2))
    g = np.array([imu.sample(Q0, Z6, Z6)[0] for _ in range(20000)])
    sigma = cfg["sensors.gyro_noise_density"] * np.sqrt(imu.rate_hz / 2)
    assert g.std(axis=0) == pytest.approx([sigma] * 3, rel=0.05)


def test_gyro_bias_drawn_once():
    cfg = _cfg(**{"sensors.gyro_noise_density": 1e-9})
    imu = Imu(cfg, np.random.default_rng(3))
    g = np.array([imu.sample(Q0, Z6, Z6)[0] for _ in range(50)])
    assert np.allclose(g.std(axis=0), 0, atol=1e-6)
    assert np.all(np.abs(g.mean(axis=0)) <= cfg["sensors.gyro_bias_max"])
    assert np.abs(g.mean(axis=0)).max() > 0


def test_accel_includes_centripetal_and_linear():
    cfg = _cfg(**{"sensors.bias_on": 0, "sensors.accel_noise_density": 1e-9})
    imu = Imu(cfg, np.random.default_rng(0))
    nu = np.array([1.0, 0, 0, 0, 0, 0.5])  # u=1, r=0.5
    nu_dot = np.array([0.2, 0, 0, 0, 0, 0])
    a = imu.sample(Q0, nu, nu_dot)[1]
    # a = nu_dot_lin + w x v = [0.2, 0.5, 0] ; f = a - g
    assert a == pytest.approx([0.2, 0.5, -cfg["env.g"]], abs=1e-4)


def test_pressure_depth_one_meter():
    cfg = _cfg(**{"sensors.bias_on": 0})
    ps = PressureSensor(cfg, np.random.default_rng(4))
    p = np.array([ps.sample(1.0) for _ in range(5000)])
    expected = cfg["env.p_atm"] + cfg["env.rho"] * cfg["env.g"]
    assert p.mean() == pytest.approx(expected, abs=4 * cfg["sensors.baro_noise_std"] / np.sqrt(5000))


def test_seeded_reproducible():
    cfg = _cfg(**{"sensors.mag_on": 1})
    r = []
    for _ in range(2):
        imu = Imu(cfg, np.random.default_rng(7))
        ps = PressureSensor(cfg, np.random.default_rng(7))
        r.append((imu.sample(Q0, Z6, Z6), ps.sample(2.0)))
    for x, y in zip(r[0][0], r[1][0]):
        assert np.array_equal(x, y)
    assert r[0][1] == r[1][1]


def test_mag_disabled_returns_none():
    imu = Imu(_cfg(), np.random.default_rng(0))
    assert imu.sample(Q0, Z6, Z6)[2] is None


def test_mag_enabled_rotated_to_body():
    cfg = _cfg(**{"sensors.mag_on": 1, "sensors.mag_noise_std": 1e-12})
    imu = Imu(cfg, np.random.default_rng(0))
    # cap 90° : le nord monde est à gauche du corps (y_corps = -nord)... x_corps = est
    q = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    m = imu.sample(q, Z6, Z6)[2]
    assert m == pytest.approx([0.0, -cfg["sensors.mag_earth_n"], cfg["sensors.mag_earth_d"]], abs=1e-9)


def test_readings_dataclass_allows_none():
    r = SensorReadings(t=0.0, gyro=None, accel=None, mag=None, quat=None, pressure=None)
    assert r.pressure is None


def test_accel_tilted_pitch_90():
    # nez en haut (tangage +90 deg) : x_corps = -z_monde ; force specifique = -R^T g = [+g, 0, 0]
    cfg = _cfg(**{"sensors.bias_on": 0})
    imu = Imu(cfg, np.random.default_rng(5))
    q = quat_from_euler(0.0, np.pi / 2, 0.0)
    n = 5000
    a = np.array([imu.sample(q, Z6, Z6)[1] for _ in range(n)]).mean(axis=0)
    sigma = cfg["sensors.accel_noise_density"] * np.sqrt(imu.rate_hz / 2)
    assert np.allclose(a, [cfg["env.g"], 0, 0], atol=4 * sigma / np.sqrt(n) + 1e-3)


def test_baro_bias_drawn_once_and_bounded():
    cfg = _cfg(**{"sensors.baro_noise_std": 1e-9})
    ps = PressureSensor(cfg, np.random.default_rng(5))
    p = np.array([ps.sample(0.0) for _ in range(20)])
    assert np.ptp(p) < 1e-6  # même biais à chaque échantillon
    bias = p[0] - cfg["env.p_atm"]
    assert bias != 0.0 and abs(bias) <= cfg["sensors.baro_bias_max"]


def test_baro_bias_off_gives_no_bias():
    cfg = _cfg(**{"sensors.bias_on": 0, "sensors.baro_noise_std": 1e-9})
    ps = PressureSensor(cfg, np.random.default_rng(5))
    assert ps.sample(0.0) == pytest.approx(cfg["env.p_atm"], abs=1e-6)
