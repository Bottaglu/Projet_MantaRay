import numpy as np
import pytest
import yaml

from manta_sim.config import DEFAULT_PATH, bounds, load_config


def _leaves(node, prefix=""):
    if isinstance(node, dict) and "valeur" not in node:
        for k, v in node.items():
            yield from _leaves(v, f"{prefix}{k}.")
    else:
        yield prefix.rstrip("."), node


def test_deg_converted_to_rad():
    assert load_config()["servo.max_angle"] == pytest.approx(np.deg2rad(60))
    assert load_config()["servo.max_rate"] == pytest.approx(np.deg2rad(300))


def test_every_entry_is_sourced():
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    leaves = list(_leaves(raw))
    assert len(leaves) > 30
    for name, leaf in leaves:
        assert isinstance(leaf, dict), f"{name}: feuille non conforme"
        for field in ("valeur", "unite", "incertitude", "source"):
            assert field in leaf, f"{name}: champ {field} manquant"
        assert str(leaf["source"]).strip(), f"{name}: source vide"


def test_value_outside_bounds_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(
        "x:\n  valeur: 5\n  unite: m\n  incertitude: [0, 1]\n  source: test\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_config(p)


def test_missing_field_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("x:\n  valeur: 5\n  unite: m\n  source: test\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)


def test_overrides_applied():
    assert load_config(overrides={"propulsion.b": 3.0})["propulsion.b"] == 3.0


def test_bounds_in_si():
    lo, hi = bounds()["servo.max_rate"]
    assert (lo, hi) == pytest.approx((np.deg2rad(300), np.deg2rad(353)))


def test_unknown_override_rejected():
    with pytest.raises(KeyError):
        load_config(overrides={"propulsion.zzz": 1.0})


def test_scalar_incertitude_rejected_with_key_name(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("xx:\n  valeur: 5\n  unite: m\n  incertitude: 5\n  source: test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="xx"):
        load_config(p)


def test_inverted_incertitude_rejected_with_key_name(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("yy:\n  valeur: 5\n  unite: m\n  incertitude: [10, 0]\n  source: test\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="yy"):
        load_config(p)


def test_lift_planform_without_caudal_panels():
    """Task 12 : S_ref sans les panneaux arrière (0,0857 m², pixels fig. 7), x_ac = −0,018 m,
    C_Lα de Helmbold recalculé (AR = b²/S_ref)."""
    cfg = load_config()
    assert cfg["lift.S_ref"] == pytest.approx(0.0857)
    assert cfg["lift.x_ac"] == pytest.approx(-0.018)
    AR = 0.62 ** 2 / cfg["lift.S_ref"]
    assert cfg["lift.C_La"] == pytest.approx(np.pi * AR / (1 + np.sqrt(1 + (AR / 2) ** 2)), abs=0.01)


def test_yaw_damping_linear_tied_to_quadratic_and_physical_range():
    """Task 12 : drag_lin.r = drag_quad.r·ω_ref (0,5 rad/s) au nominal et aux bornes ; la plage de
    drag_quad.r est la plage physique [0,10 ; 0,30] kg.m2 (théorie des tranches)."""
    cfg, bnd = load_config(), bounds()
    assert bnd["body.drag_quad.r"] == pytest.approx((0.10, 0.30))
    assert 0.10 <= cfg["body.drag_quad.r"] <= 0.30
    assert cfg["body.drag_lin.r"] == pytest.approx(0.5 * cfg["body.drag_quad.r"])
    assert bnd["body.drag_lin.r"] == pytest.approx(tuple(0.5 * x for x in bnd["body.drag_quad.r"]))
