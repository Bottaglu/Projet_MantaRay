import math

import pytest

from manta_sim.actuation import (
    Commands,
    FinState,
    Oscillator,
    apply_servo_limits,
    fin_angles,
    fin_setpoints,
)

CFG = {
    "servo.max_angle": math.radians(60),
    "servo.max_rate": math.radians(300),
    "caudal.max_angle": math.radians(30),
}


def test_eq7_symmetric():
    fs = fin_setpoints(Commands(A_m=0.3))
    assert fs.A1 == pytest.approx(0.3)
    assert fs.A2 == pytest.approx(-0.3)
    assert fs.alpha_u1 == 0 and fs.alpha_u2 == 0
    assert fs.theta1 == 0 and fs.theta2 == 0


def test_eq7_differential():
    fs = fin_setpoints(Commands(A_m=0.3, A_d=0.1))
    assert fs.A1 == pytest.approx(0.25)
    assert fs.A2 == pytest.approx(-0.35)


def test_eq7_offsets():
    fs = fin_setpoints(Commands(alpha_m=0.2, alpha_d=0.1))
    assert fs.alpha_u1 == pytest.approx(0.15)
    assert fs.alpha_u2 == pytest.approx(-0.25)


def test_eq7_caudal():
    fs = fin_setpoints(Commands(theta_m=0.2))
    assert fs.theta1 == pytest.approx(0.2)
    assert fs.theta2 == pytest.approx(-0.2)


def test_rate_limit():
    fs = FinState(A1=math.radians(50), A2=0, alpha_u1=0, alpha_u2=0, theta1=0, theta2=0)
    out = apply_servo_limits(fs, 2 * math.pi * 2.0, CFG)
    assert math.degrees(abs(out.A1)) == pytest.approx(300 / (2 * math.pi * 2), rel=1e-9)


def test_stroke_never_exceeds_stop():
    fs = FinState(math.radians(50), 0, math.radians(30), 0, 0, 0)
    out = apply_servo_limits(fs, 0.0, CFG)
    assert abs(out.A1) + abs(out.alpha_u1) <= math.radians(60) + 1e-12


def test_offset_and_theta_clipped():
    fs = FinState(0, 0, math.radians(80), -math.radians(80), math.radians(45), -math.radians(45))
    out = apply_servo_limits(fs, 0.0, CFG)
    assert out.alpha_u1 == pytest.approx(math.radians(60))
    assert out.alpha_u2 == pytest.approx(-math.radians(60))
    assert out.theta1 == pytest.approx(math.radians(30))
    assert out.theta2 == pytest.approx(-math.radians(30))


def test_negative_amplitude_sign_kept():
    fs = FinState(0, -math.radians(50), 0, 0, 0, 0)
    out = apply_servo_limits(fs, 2 * math.pi * 2.0, CFG)
    assert out.A2 < 0


def test_fin_angles():
    fs = FinState(0.2, -0.2, 0.1, -0.1, 0, 0)
    a1, a2 = fin_angles(fs, math.pi / 2)
    assert a1 == pytest.approx(0.3)
    assert a2 == pytest.approx(-0.3)


def test_oscillator_phase_continuous():
    osc = Oscillator()
    dt = 0.01
    prev = 0.0
    for k in range(400):
        f = 0.5 if k < 200 else 1.0
        p = osc.step(f, dt)
        jump = (p - prev) % (2 * math.pi)
        assert jump <= 2 * math.pi * 1.0 * dt + 1e-12
        prev = p


def test_negative_frequency_rejected():
    with pytest.raises(ValueError):
        apply_servo_limits(FinState(0.1, -0.1, 0.0, 0.0, 0.0, 0.0), -1.0, CFG)
