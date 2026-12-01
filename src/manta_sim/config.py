"""Chargement de la configuration sourcée (config/manta.yaml).

Chaque feuille du YAML porte : valeur, unite, incertitude [min, max], source.
Les angles sont en degrés dans le YAML et convertis en radians ici ; le reste est pris tel quel (SI).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "manta.yaml"

_FIELDS = ("valeur", "unite", "incertitude", "source")
_FACTORS = {"deg": np.pi / 180.0, "deg/s": np.pi / 180.0}


def _flatten(node, prefix=""):
    if isinstance(node, dict) and "valeur" not in node:
        for key, child in node.items():
            yield from _flatten(child, f"{prefix}{key}.")
    else:
        yield prefix.rstrip("."), node


def _read(path) -> dict[str, tuple[float, tuple[float, float]]]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    out = {}
    for name, leaf in _flatten(raw):
        if not isinstance(leaf, dict) or any(k not in leaf for k in _FIELDS):
            raise ValueError(f"{name}: les 4 champs {_FIELDS} sont requis")
        if not str(leaf["source"]).strip():
            raise ValueError(f"{name}: source vide")
        inc = leaf["incertitude"]
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"{name}: incertitude doit être [min, max]")
        k = _FACTORS.get(leaf["unite"], 1.0)
        value, lo, hi = float(leaf["valeur"]) * k, float(inc[0]) * k, float(inc[1]) * k
        if lo > hi:
            raise ValueError(f"{name}: incertitude {list(inc)} avec min > max")
        if not lo - 1e-12 <= value <= hi + 1e-12:
            raise ValueError(f"{name}: valeur {leaf['valeur']} hors de l'incertitude {list(inc)}")
        out[name] = (value, (lo, hi))
    return out


def load_config(path: str | Path = DEFAULT_PATH,
                overrides: dict[str, float] | None = None) -> dict[str, float]:
    """Dictionnaire plat {clé à points: valeur SI}. `overrides` est déjà en SI."""
    cfg = {name: v for name, (v, _) in _read(path).items()}
    for name, value in (overrides or {}).items():
        if name not in cfg:
            raise KeyError(f"paramètre inconnu : {name}")
        cfg[name] = float(value)
    return cfg


def bounds(path: str | Path = DEFAULT_PATH) -> dict[str, tuple[float, float]]:
    """Bornes d'incertitude en SI."""
    return {name: b for name, (_, b) in _read(path).items()}
