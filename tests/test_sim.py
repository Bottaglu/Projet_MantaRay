import numpy as np
import pytest

from manta_sim.actuation import Commands
from manta_sim.body import body_params_from_config, kinetic_energy
from manta_sim.config import load_config
from manta_sim.frames import quat_from_euler
from manta_sim.sim import AttitudeGuardWarning, Log, OpenLoop, State, rk4_step, simulate

ZERO = Commands()


def idle():
    return OpenLoop(lambda t: ZERO)


def free_cfg(**ov):
    base = {"body.z_g": 0.0, "body.buoyancy_ratio": 1.0}
    base.update(ov)
    return load_config(overrides=base)


def no_damping(cfg):
    p = body_params_from_config(cfg)
    p.include_damping = False
    return p


def random_state(seed=1):
    rng = np.random.default_rng(seed)
    return State(pos=np.zeros(3), q=quat_from_euler(0.1, -0.2, 0.3),
                 nu=rng.uniform(-0.3, 0.3, 6))


def test_state_roundtrip():
    s = random_state()
    s2 = State.from_vector(s.to_vector())
    assert np.allclose(s2.to_vector(), s.to_vector())


def test_rk4_exponential():
    x = rk4_step(lambda t, x: -x, 0.0, np.array([1.0]), 0.1)
    assert x[0] == pytest.approx(np.exp(-0.1), abs=1e-7)


# Gouvernes à incidence effective (décision 10A) : même à θ = 0 elles amortissent w et q
# (dissipation). Le test d'énergie porte sur le corps seul : gouvernes coupées.
NO_FINS = {"caudal.c_d": 0.0}
# Portance corps + ailes (décision 10B) : force non conservative (pas de potentiel), coupée aussi.
NO_LIFT = {"lift.C_La": 0.0}


def test_energy_conserved_without_dissipation():
    cfg = free_cfg(**{"sensors.imu_rate": 10, "sensors.baro_rate": 10}, **NO_FINS, **NO_LIFT)
    p = no_damping(cfg)
    x0 = random_state()
    log = simulate(cfg, idle(), 10.0, x0=x0, body_params=p)
    e0 = kinetic_energy(x0.nu, p)
    e = np.array([kinetic_energy(n, p) for n in log.nu])
    assert np.max(np.abs(e - e0)) / e0 < 1e-6


@pytest.mark.parametrize("cmd", [ZERO, Commands(theta_m=0.2, theta_d=0.1)],
                         ids=["theta0", "theta_nonzero"])
def test_rk4_fourth_order(cmd):
    """Gouvernes actives (c_d > 0) : leur torseur dépend de ν, il doit être réévalué à chaque
    étage RK4 pour garder l'ordre 4 (tenu constant sur le pas, le rapport tombe à ≈ 2).
    Portance active (loi sin α·cos α sans coude) : elle dépend aussi de ν, même exigence.
    dt = 0,025 s : la portance raidit le système et, à dt = 0,05 s, on est encore hors du régime
    asymptotique (rapports 11,3 → 13,4 → 14,6 pour dt = 0,05 → 0,025 → 0,0125, référence dt/64)."""
    x0 = random_state()

    def final(dt):
        cfg = free_cfg(**{"sim.dt": dt, "sensors.imu_rate": 5, "sensors.baro_rate": 5})
        assert cfg["caudal.c_d"] > 0 and cfg["lift.C_La"] > 0
        log = simulate(cfg, OpenLoop(lambda t: cmd, rate_hz=10.0), 2.0, x0=x0,
                       body_params=no_damping(cfg))
        return np.concatenate([log.pos[-1], log.euler[-1], log.nu[-1]])

    dt = 0.025
    ref = final(dt / 16)
    e1 = np.linalg.norm(final(dt) - ref)
    e2 = np.linalg.norm(final(dt / 2) - ref)
    assert 12 < e1 / e2 < 20


def test_lift_applied_in_simulation():
    """Glissade nez haut (w > 0) : la portance (décision 10B) pousse vers le haut du corps."""
    x0 = State(pos=np.zeros(3), q=np.array([1.0, 0, 0, 0]),
               nu=np.array([0.3, 0, 0.02, 0, 0, 0]))
    dz = {}
    for name, ov in (("on", {}), ("off", NO_LIFT)):
        cfg = free_cfg(**{"sensors.imu_rate": 10, "sensors.baro_rate": 10}, **ov)
        dz[name] = simulate(cfg, idle(), 0.5, x0=x0).pos[-1, 2]
    assert dz["on"] < dz["off"] - 1e-3  # NED : z plus petit = plus haut


@pytest.mark.slow
def test_quaternion_norm_long_run():
    cfg = load_config()
    cmd = Commands(A_m=0.3, A_d=0.1, f=1.0)
    log = simulate(cfg, OpenLoop(lambda t: cmd), 600.0)
    assert np.max(np.abs(np.linalg.norm(log.q, axis=1) - 1)) < 1e-9


def test_neutral_robot_stays_at_depth():
    cfg = load_config(overrides={"body.buoyancy_ratio": 1.0})
    log = simulate(cfg, idle(), 20.0)
    assert np.max(np.abs(log.pos - log.pos[0])) < 1e-3


def test_buoyancy_equilibrium_pitch():
    cfg = load_config(overrides={"body.buoyancy_ratio": 1.0})
    x0 = State(pos=np.zeros(3), q=quat_from_euler(0, np.radians(10), 0), nu=np.zeros(6))
    log = simulate(cfg, idle(), 60.0, x0=x0)
    assert abs(log.euler[-1, 1]) < abs(log.euler[0, 1]) / 5


def test_incompatible_rate_raises():
    cfg = load_config(overrides={"sensors.imu_rate": 30})
    with pytest.raises(ValueError):
        simulate(cfg, idle(), 0.1)
    with pytest.raises(ValueError):
        simulate(load_config(), OpenLoop(lambda t: ZERO, rate_hz=30.0), 0.1)


def test_controller_called_at_rate():
    calls = []

    class Spy:
        rate_hz = 50.0

        def update(self, t, meas):
            calls.append(t)
            return ZERO

    simulate(load_config(), Spy(), 1.0)
    assert len(calls) == 50
    assert calls[1] - calls[0] == pytest.approx(0.02)


def test_log_shapes():
    log = simulate(load_config(), idle(), 0.5)
    n = len(log.t)
    assert log.pos.shape == (n, 3) and log.euler.shape == (n, 3)
    assert log.nu.shape == (n, 6) and log.commands.shape == (n, 7)
    assert len(log.sensors) > 0


def test_surge_after_yaw_90_moves_east():
    """pos_dot = R(q)·ν : cap 90° (est), avance u > 0 → la position NED croît selon y (est)."""
    cfg = free_cfg()
    x0 = State(pos=np.zeros(3), q=quat_from_euler(0, 0, np.pi / 2),
               nu=np.array([0.2, 0, 0, 0, 0, 0]))
    log = simulate(cfg, idle(), 0.5, x0=x0, body_params=no_damping(cfg))
    assert log.pos[-1, 1] == pytest.approx(0.1, rel=1e-6)
    assert np.allclose(log.pos[-1, [0, 2]], 0.0, atol=1e-9)


def test_sensor_sample_counts_over_one_second():
    """Échantillonnage aux pas k multiples de la période, k = 0 inclus : sur [0, 1 s[ puis
    l'instant t = 1 s lui-même (k = N) → rate_hz + 1 échantillons par capteur sur 1 s simulée."""
    cfg = load_config()
    log = simulate(cfg, idle(), 1.0)
    # chaque entrée est une copie des dernières mesures : un changement de valeur = un échantillon
    expected = {
        "imu": int(cfg["sensors.imu_rate"]) + 1,
        "baro": int(cfg["sensors.baro_rate"]) + 1,
    }
    imu_changes = 1 + sum(not np.array_equal(a.gyro, b.gyro)
                          for a, b in zip(log.sensors, log.sensors[1:]))
    baro_changes = 1 + sum(a.pressure != b.pressure for a, b in zip(log.sensors, log.sensors[1:]))
    assert imu_changes == expected["imu"]
    assert baro_changes == expected["baro"]


def test_log_fins_shows_servo_saturation():
    cfg = load_config()
    cmd = Commands(A_m=np.radians(55), f=3.0)  # 55° à 3 Hz : au-delà de la vitesse servo
    log = simulate(cfg, OpenLoop(lambda t: cmd), 0.5)
    assert log.fins.shape == (len(log.t), 6)
    assert np.all(np.abs(log.fins[:, 0]) < abs(cmd.A_m))
    assert np.all(np.abs(log.fins[:, 1]) < abs(cmd.A_m))


def test_controller_gets_a_copy_of_measurements():
    seen = []

    class Keeper:
        rate_hz = 50.0

        def update(self, t, meas):
            seen.append((meas, meas.t, None if meas.pressure is None else meas.pressure))
            return ZERO

    simulate(load_config(), Keeper(), 0.5)
    assert len({id(m) for m, _, _ in seen}) == len(seen)  # un objet distinct par appel
    for m, t_at_call, p_at_call in seen:
        assert m.t == t_at_call and m.pressure == p_at_call  # inchangé après coup


# --- Garde-fou d'attitude (domaine de validité, option A) ---------------------------------------

def tilted(pitch_deg=0.0, roll_deg=0.0):
    return State(pos=np.zeros(3), q=quat_from_euler(np.radians(roll_deg), np.radians(pitch_deg), 0),
                 nu=np.zeros(6))


def test_guard_silent_in_nominal_run(recwarn):
    log = simulate(load_config(), OpenLoop(lambda t: Commands(A_m=np.radians(20), f=1.0)), 3.0)
    assert log.guard is None
    assert not [w for w in recwarn if issubclass(w.category, AttitudeGuardWarning)]


@pytest.mark.parametrize("pitch, roll", [(40, 0), (0, -40)])
def test_guard_warns_once_beyond_threshold(pitch, roll):
    with pytest.warns(AttitudeGuardWarning) as rec:
        log = simulate(load_config(), idle(), 0.5, x0=tilted(pitch, roll))
    assert len([w for w in rec if issubclass(w.category, AttitudeGuardWarning)]) == 1
    t, r, p = log.guard
    assert t == 0.0 and abs(np.degrees(p) - pitch) < 1e-6 and abs(np.degrees(r) - roll) < 1e-6
    assert len(log.t) == 501  # mode avertissement : la simulation continue


def test_guard_stop_truncates_log():
    cfg = load_config(overrides={"sim.guard_stop": 1})
    with pytest.warns(AttitudeGuardWarning):
        log = simulate(cfg, idle(), 0.5, x0=tilted(40))
    assert log.guard[0] == 0.0 and len(log.t) == 1
    assert log.pos.shape == (1, 3) and log.commands.shape == (1, 7) and log.fins.shape == (1, 6)


def test_guard_threshold_from_config():
    cfg = load_config(overrides={"sim.guard_tilt": np.radians(50)})
    log = simulate(cfg, idle(), 0.2, x0=tilted(40))
    assert log.guard is None
