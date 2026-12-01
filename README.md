# MANTA — simulateur 6 DDL d'une raie manta robotisée

Simulateur de la dynamique d'une raie manta robotisée à ailes pectorales souples, développé dans le
cadre d'un projet de robotique sous-marine à l'ENSTA Bretagne (2e année, filière ROB). Il sert de
**robot virtuel** pour mettre au point l'estimation et la régulation avant les essais en bassin.

- Corps rigide 6 degrés de liberté (Fossen 2011) : masse ajoutée, Coriolis, traînée, flottabilité.
- Deux ailes pectorales souples (un servo chacune) et deux gouvernes caudales, modélisées comme des
  « propulseurs généralisés » quasi stationnaires (Scudeletti 2026, éq. (1)–(7)).
- Capteurs simulés : IMU BNO055 et capteur de pression MS5837 (bruit, biais, cadences réelles).
- Interface identique à celle du robot : le régulateur reçoit des mesures et renvoie les commandes
  `A_m, A_d, α_m, α_d, θ_m, θ_d, f`.
- Paramètres réunis dans un fichier de configuration unique, chacun avec sa source et son incertitude.
- Validation qualitative contre les essais publiés (Bianchi 2023), rejouée sur toute la plage
  d'incertitude des coefficients.

## Démarrage rapide

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python scripts/run_scenario.py droit_1hz          # nage droite, tracés
.venv/bin/pytest -m "not slow"                              # tests rapides (~2 min)
```

```python
import numpy as np
from manta_sim.config import load_config
from manta_sim.actuation import Commands
from manta_sim.sim import simulate, OpenLoop

log = simulate(load_config(), OpenLoop(lambda t: Commands(A_m=np.radians(20), f=1.0)), t_end=20.0)
print(log.nu[-1, 0], "m/s")   # vitesse d'avance finale
```

## Documentation

[`docs/simulateur.md`](docs/simulateur.md) : utilisation, conventions, modèle physique détaillé,
calage, validation, limites connues et description du code.

## Organisation

```
config/manta.yaml     paramètres physiques sourcés
src/manta_sim/        bibliothèque (repères, actionneurs, dynamique, propulsion, portance, capteurs, boucle)
scripts/              scénarios, calage, analyse de stabilité
tests/                tests unitaires et validation qualitative (pytest -m slow)
```

## État

V1 : modèle complet, coefficients **provisoires** calés sur la littérature, en attente des mesures
sur le prototype (voir `docs/simulateur.md` §8). Le régulateur sera développé séparément.

## Références

- T. I. Fossen, *Handbook of Marine Craft Hydrodynamics and Motion Control*, Wiley, 2011.
- Bianchi et al., robot raie mourine à ailes souples, Politecnico di Milano, 2023.
- Scudeletti et al., commande du robot Maui, Politecnico di Milano, 2026.
- Thèses Politecnico di Milano : Tealdi 2021, Claudio 2021, Maffi 2022.
