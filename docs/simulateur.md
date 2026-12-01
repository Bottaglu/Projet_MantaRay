# Simulateur MANTA — rapport de fonctionnement (V1)

> État au 2026-12-01, branche `simulateur-v1`. Spécification complète :
> `docs/superpowers/specs/2026-12-01-simulateur-manta-design.md` (décisions numérotées citées ici).

---

## 1. En bref

Le simulateur est un **robot virtuel** : il remplace le vrai robot et le bassin, pour faire tourner
le futur code embarqué (estimation, régulation) avant les essais.

- **Ce qu'il simule** : le corps rigide à 6 degrés de liberté (position, attitude, vitesses), les deux
  ailes pectorales (un servo chacune) et les deux gouvernes caudales (un servo chacune), vues comme des
  « propulseurs généralisés » qui produisent des forces moyennes ; l'IMU BNO055 et le capteur de
  pression MS5837.
- **Son interface est celle du vrai robot** : en entrée du régulateur, les mesures capteurs ; en sortie,
  les 7 commandes de l'éq. (7) de Scudeletti 2026 : `A_m, A_d, α_m, α_d, θ_m, θ_d, f`. Le même code de
  régulateur doit pouvoir passer du simulateur au robot sans modification.
- **Ce qu'il n'est pas** : un modèle fluide de l'aile souple. Les forces des ailes sont des lois
  empiriques moyennées sur un battement (**quasi stationnaire**). Les coefficients sont **provisoires**,
  calés sur les essais publiés de Bianchi 2023 (§3.2), à recaler sur nos mesures.
- **Pas de régulateur dedans** : le simulateur ne stabilise rien lui-même. Tout asservissement relève du
  futur régulateur (décision de Lucien).

---

## 2. Utilisation

### 2.1 Installation

```bash
cd Manta_Sim
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"        # numpy, pyyaml, matplotlib (+ pytest)
```

### 2.2 Lancer un scénario tout prêt (boucle ouverte + tracés)

```bash
.venv/bin/python scripts/run_scenario.py droit_1hz
.venv/bin/python scripts/run_scenario.py virage --t-end 30 --save virage.png
.venv/bin/python scripts/run_scenario.py plongee_theta --case zw_max
```

Scénarios : `droit_1hz`, `droit_05hz`, `virage` (A_d = −20°), `plongee_alpha` / `montee_alpha`
(α_m = ±22,5°), `plongee_theta` (θ_m = +22,5°), `roulis` (α_d = +22,5°). Les manœuvres démarrent à
t = 10 s après une nage droite (A = 20°, f = 1 Hz). `--case` choisit un jeu de paramètres de la plage
d'incertitude (§5.2). La figure montre vitesses, profondeur, angles d'Euler et commandes.

### 2.3 Utiliser le simulateur depuis Python (cas normal pour tester un régulateur)

```python
import numpy as np
from manta_sim.config import load_config
from manta_sim.actuation import Commands
from manta_sim.sim import simulate, OpenLoop, State
from manta_sim.frames import quat_from_euler

cfg = load_config()                                   # config/manta.yaml, valeurs en SI
# cfg = load_config(overrides={"body.z_g": 0.01})     # surcharge (TOUJOURS en SI : radians, m…)

# a) boucle ouverte : commandes = fonction du temps
ctrl = OpenLoop(lambda t: Commands(A_m=np.radians(20), f=1.0), rate_hz=50)

# b) ou un régulateur à soi : il suffit d'un attribut rate_hz et d'une méthode update
class MonRegulateur:
    rate_hz = 50.0                                     # doit diviser 1/sim.dt (1000 Hz)
    def update(self, t, meas):                         # meas : SensorReadings (copie)
        # meas.gyro (rad/s, FRD), meas.accel (m/s², force spécifique), meas.quat (BNO055 fusionné),
        # meas.pressure (Pa absolus), meas.mag (None si désactivé), meas.t
        return Commands(A_m=np.radians(20), f=1.0)

x0 = State(pos=np.zeros(3), q=quat_from_euler(0, 0, 0), nu=np.zeros(6))   # optionnel
log = simulate(cfg, MonRegulateur(), t_end=20.0, x0=x0, seed=0)
```

Le `Log` renvoyé contient, une ligne par pas de 1 ms :

| champ | contenu |
|---|---|
| `t` | temps (s) |
| `pos` | position NED (m) ; `pos[:, 2]` = profondeur |
| `euler` | (roulis, tangage, lacet) en rad |
| `q` | quaternion [w, x, y, z] corps → monde |
| `nu` | [u, v, w, p, q, r] dans le repère corps FRD |
| `commands` | les 7 commandes actives à chaque pas |
| `fins` | état réel des servos après saturation [A1, A2, α_u1, α_u2, θ1, θ2] |
| `sensors` | liste des `SensorReadings`, une par instant d'échantillonnage |
| `guard` | `None`, ou (t, roulis, tangage) au premier dépassement du garde-fou |

`seed` fixe le tirage du bruit et des biais capteurs (même seed = même run, utile pour comparer deux
régulateurs).

### 2.4 Garde-fou d'attitude

Si |roulis| ou |tangage| dépasse `sim.guard_tilt` (30°), `simulate` émet un `AttitudeGuardWarning`
et remplit `log.guard`. Avec `sim.guard_stop = 1`, la simulation s'arrête et le log est tronqué.
Au-delà de 30° le modèle n'est plus validé (§6). Le cap n'est pas borné.

### 2.5 Tests et outils

```bash
.venv/bin/pytest -m "not slow"                 # suite rapide : 115 tests, ~2 min
.venv/bin/pytest -m slow tests/test_validation.py   # validation qualitative : ~7 min
.venv/bin/python scripts/calibrate.py          # recalcule les coefficients provisoires
.venv/bin/python scripts/stability_zg.py       # stabilité linéarisée en croisière, z_g minimal
```

---

## 3. Conventions

- **Unités SI, angles en radians dans le code** ; degrés seulement dans le YAML (convertis au chargement)
  et à l'affichage.
- **Repère monde NED** (x nord, y est, z vers le bas : la profondeur est positive).
- **Repère corps FRD** (x avant, y droite, z bas), origine au **centre de masse** (CdM).
- **Quaternion** [w, x, y, z], rotation corps → monde ; Euler ZYX (lacet, tangage, roulis).
- Les articles Polimi utilisent un repère **FLU** (x avant, y gauche, z haut) : les forces des ailes sont
  calculées dans ce repère pour rester fidèles aux équations, puis converties (`paper_to_body`).
- **Une seule config** `config/manta.yaml` : chaque paramètre a `valeur`, `unite`, `incertitude [min, max]`
  et `source` (article + section, datasheet, ou « ESTIMATION » avec le calcul en commentaire).
  `load_config` refuse un paramètre sans source ou hors de sa plage d'incertitude.

---

## 4. Ce que calcule le simulateur, en détail

### 4.1 Équation du mouvement (`body.py`)

Corps rigide immergé, formulation de Fossen (2011) :

```
M ν̇ = τ − C_RB(ν)ν − C_A(ν)ν − D(ν)ν − g(q)
```

| terme | sens physique | modèle |
|---|---|---|
| `M = M_RB + M_A` | masse + inertie du robot, plus la **masse ajoutée** (l'eau entraînée) | diagonales ; M_A estimée par les formes de Lamb (ellipsoïde aplati, disque) |
| `C_RB`, `C_A` | termes de Coriolis/centrifuges du corps et de l'eau | C_A produit le **moment de Munk** : un corps plat en incidence tend à se mettre en travers |
| `D(ν)` | traînée | linéaire + quadratique par axe, `D_lin + D_quad·|ν|` |
| `g(q)` | poids et poussée d'Archimède | flottabilité neutre ; CdC 5 mm au-dessus du CdM (`z_g`) → couple de redressement en roulis/tangage |
| `τ` | efforts des ailes, gouvernes et portance | §4.2 à §4.4 |

L'attitude est intégrée par quaternion (`q̇ = ½ q ⊗ [0, ω]`), donc sans blocage de cardan.

### 4.2 Ailes et gouvernes (`actuation.py`, `propulsion.py`)

**Interface (éq. 7 de Scudeletti 2026)** — `fin_setpoints` transforme les 7 commandes en consignes par
servo : aile 1 (gauche) amplitude `A_m − A_d/2`, offset `α_m − α_d/2` ; aile 2 (droite) l'opposé avec
`+A_d/2` ; gouvernes `θ_m ± θ_d/2`. `A_d` fait tourner (une aile bat plus fort), `α_m`/`θ_m` agissent sur
le tangage, `α_d`/`θ_d` sur le roulis.

**Limites des servos** (`apply_servo_limits`) : butée ±60° (offset compris), vitesse max 300°/s
(Maffi 2022) qui plafonne l'amplitude à `A ≤ 300°/s ÷ ω`, gouvernes ±40°. Le `Log.fins` montre la
consigne effectivement appliquée.

**Forces des ailes = « propulseurs généralisés »** (structure des éq. (1)–(6) de Scudeletti 2026) :
chaque aile produit, en moyenne sur un battement,

- une poussée `f_x = k_x·A^a·ω^b` ;
- une force `f_yz = k_yz·A^a·ω^b`, orientée par l'offset α (latérale si α = 0, verticale sinon) ;
- un couple de bord d'attaque `f_le = k_le·A^a·ω^b` (k_le = 0 faute de données).

Les lois sont des `PowerLaw` **interchangeables** : on pourra les remplacer par une table mesurée sans
toucher au reste. a = b = 2 (spec §5.4). Les moments sont recalculés par `r × F` au point d'application
de chaque aile (décision 8 : l'article est incohérent entre ses éq. 4 et 6) ; la force latérale est
appliquée au CdM (décision 8, 2e point).

**Gouvernes caudales** : plaques planes. Force normale `N = c_d·V|V|·sin α_eff`, où l'incidence effective
α_eff combine l'angle θ du servo **et** l'écoulement local (vitesse du robot + rotation) au point de
poussée de la gouverne (décision 10A). C'est ce terme d'incidence qui en fait un **empennage
stabilisateur** : sans lui, le robot culbutait.

**Tangage parasite** (`pitch_disturbance`) : moment sinusoïdal à la fréquence de battement,
`c_pitch·A·ω²·sin(phase)`, qui reproduit l'oscillation de tangage observée par Bianchi (≈ 16° crête à
crête à 1 Hz). Désactivable (`propulsion.pitch_disturbance_on = 0`).

### 4.3 Portance du corps et des ailes (`lift.py`)

Le corps et les ailes forment une aile plate de 0,086 m². En incidence α (plan x-z), elle produit
`L = ½ρ·S_ref·C_Lα·V²·sin α·cos α` (loi de plaque plane, C_Lα = 4,08 /rad par la formule de Helmbold),
appliquée au centre de surface (estimé 1,8 cm devant le CdM, plage ±5 cm faute de CAO) et évaluée avec
la vitesse locale en ce point (rotation comprise). Le moment de Munk n'y est pas recompté (il est déjà dans `C_A`). Pas de portance latérale :
le robot n'a pas de dérive verticale.

### 4.4 Capteurs (`sensors.py`)

| capteur | cadence | ce qui est simulé |
|---|---|---|
| BNO055 gyro | 100 Hz | vraie vitesse angulaire + bruit blanc + biais de démarrage (±1°/s) |
| BNO055 accéléromètre | 100 Hz | force spécifique (accélération − gravité, dans le repère corps) + bruit |
| BNO055 quaternion fusionné | 100 Hz | vraie attitude + bruit 1° par axe |
| BNO055 magnétomètre | désactivé | inutilisable près des servos (Bianchi 2023) ; activable |
| MS5837 pression | 50 Hz | p_atm + ρgz + biais de démarrage (±2 mbar) + bruit (0,2 mbar) |

Pas de dérive thermique, de saturation ni de perturbation magnétique (choix V1).

### 4.5 Boucle de simulation (`sim.py`)

Intégration **RK4 à pas fixe** de 1 ms, écrite à la main, **multi-cadence** :

```
pour chaque pas k (t = k·1 ms) :
  1. si t est un instant du régulateur (ex. 50 Hz) : commandes ← regulateur.update(t, mesures)
  2. consignes servos (éq. 7) + saturations ; phase du battement avancée (Oscillator)
  3. τ(t, ν) = ailes + gouvernes + portance + tangage parasite
     (recalculé à chacun des 4 étages du RK4, car il dépend de la vitesse)
  4. pas RK4 sur l'état [position, quaternion, ν]   ; renormalisation du quaternion
  5. échantillonnage des capteurs dont c'est l'instant (IMU 100 Hz, pression 50 Hz)
  6. garde-fou d'attitude
```

Le régulateur ne voit **que** les mesures capteurs, jamais l'état vrai : comme sur le robot.
Pourquoi RK4 maison plutôt que `solve_ivp` : les commandes et capteurs tombent à des instants fixes,
le pas fixe reproduit le fonctionnement temps réel et rend chaque run déterministe.

---

## 5. Calage et validation

### 5.1 Coefficients provisoires (`validation.py`, `scripts/calibrate.py`)

| coefficient | méthode | valeur |
|---|---|---|
| `k_x` (poussée) | analytique : à A = 20°, f = 1 Hz, poussée = traînée à u = 0,4 m/s (Bianchi §3.2) | 0,0495 |
| `k_yz` | sans donnée : 0,3·k_x | 0,0148 |
| `k_le` | sans donnée | 0 |
| `c_pitch` | dichotomie sur la simulation : 8° de demi-amplitude à 1 Hz (Bianchi fig. 11) | 0,0111 |
| `drag_quad.r` (lacet) | dichotomie : 0,36 rad/s pour une seule aile qui bat (Bianchi « still »), borné par un calcul physique [0,10 ; 0,30] | 0,169 |

Toutes les autres valeurs (masse ajoutée, traînées, portance) sont des **estimations** documentées dans
le YAML avec leur calcul.

### 5.2 Validation sur une plage, pas sur un point

Les coefficients étant incertains, la validation (`tests/test_validation.py`) est rejouée sur **9 jeux
de paramètres** : nominal, traînée min/max avec b = 2 ou 3, position de la portance min/max, masse ajoutée
verticale min/max. Elle vérifie qualitativement les essais publiés : vitesse croissante avec f,
tangage parasite à la fréquence de battement, virage par A_d, effet faible de α_m, effets dominants du
tableau 4 de Scudeletti, ordre de grandeur des vitesses de lacet.

**Résultat : 105 critères tenus, 16 écarts connus, aucune culbute.** Les écarts sont des `xfail`
stricts : chacun porte sa raison chiffrée, et le test casse s'il se met à passer (on ne peut pas
masquer un changement). Ce sont les limites connues du modèle (§6).

---

## 6. Domaine de validité et limites connues

| limite | effet | cause | quand la lever |
|---|---|---|---|
| **Lacet instable en croisière rapide** | une petite perturbation de cap diverge : en ≈ 7 s à 20°/1 Hz, en ≈ 0,5 s à 45°/0,75 Hz ; stable à 0,5 Hz | moment de Munk en lacet, aucun rappel (pas de dérive) ; un lest bas n'y change rien (`scripts/stability_zg.py`) | régulateur de cap (prévu) ; vérifier en bassin |
| Tangage stable | stable sans lest bas, sauf avec la masse ajoutée verticale la plus pessimiste | incidence des gouvernes (empennage) et portance | position réelle du CdM (CAO) |
| **Amplitude du tangage parasite** | croît légèrement avec f, alors que Bianchi la voit décroître | loi c·A·ω² trop simple | mesures de tangage en bassin à plusieurs f |
| **Virage « ailes en opposition »** | lacet nul | k_le = 0 (aucune donnée) | essai en bassin |
| Virage « une aile à moitié » | lacet ×2,65 trop fort | lacet non stationnaire chez Bianchi, non modélisé | essai en bassin |
| Roulis par α_d sur 4 s | le lacet finit par dominer (la 1re seconde est correcte) | dérive latérale + instabilité en lacet | idem lacet |
| Forces moyennes | pas de dynamique intra-battement autre que le tangage parasite | choix quasi stationnaire | si le régulateur doit agir à l'échelle du battement |
| Au-delà de 30° de roulis/tangage | non validé | portance linéarisée, coefficients calés en nage droite | garde-fou §2.4 |

---

## 7. Le code, fichier par fichier

```
config/manta.yaml        tous les paramètres physiques, sourcés, calculs d'estimation en commentaire
src/manta_sim/
  config.py      (62 l.)  lecture du YAML → dict plat {"body.mass": 1.86, …} en SI ; overrides ; bornes
  frames.py      (81 l.)  quaternions, rotation, Euler, conversion repère article (FLU) → FRD
  actuation.py   (82 l.)  Commands (7 commandes), éq. (7) → FinState, saturations servos, Oscillator
  body.py        (98 l.)  matrices M, C_RB, C_A, D, g(q) et body_accel (l'équation de Fossen)
  propulsion.py (177 l.)  lois PowerLaw, torseur ailes + gouvernes (repère article), tangage parasite
  lift.py        (48 l.)  portance corps + ailes
  sensors.py     (78 l.)  BNO055 et MS5837
  sim.py        (214 l.)  State, Controller, OpenLoop, rk4_step, Log, simulate (la boucle)
  validation.py (183 l.)  jeux de paramètres de la plage, scénarios, fonctions de calage
scripts/
  run_scenario.py         scénario en boucle ouverte + tracés
  calibrate.py            recalcul des coefficients provisoires
  stability_zg.py         linéarisation autour de la croisière, valeurs propres, z_g minimal
tests/                    un fichier de tests par module + test_validation.py (lent)
```

### Comment les modules s'enchaînent

```
            config/manta.yaml
                   │ load_config
                   ▼
   ┌──────────── cfg (dict SI) ─────────────────────────────────────┐
   │                                                                │
Régulateur ──Commands──► actuation.fin_setpoints ─► apply_servo_limits ─► FinState
   ▲                                                                │
   │                                         propulsion.hydro_wrench(FinState, ω, ν)
   │                                       + lift.body_lift(ν) + pitch_disturbance
   │                                                                │ τ
   │                                         body.body_accel(ν, q, τ) = ν̇
   │                                                                │
   │                                         sim.rk4_step → nouvel état (pos, q, ν)
   │                                                                │
   └──── SensorReadings ◄── sensors.Imu / PressureSensor ◄──────────┘
```

### Points de lecture conseillés

1. **`sim.simulate`** : la boucle, c'est le cœur. Les fonctions internes `tau_fun` (calcule τ),
   `deriv_factory` (dérivée de l'état pour le RK4), `sample` (capteurs) et `check_guard`.
2. **`body.body_accel`** : 6 lignes, l'équation de Fossen telle quelle.
3. **`propulsion.paper_wrench`** : boucle sur les deux ailes (poussée, force latérale/verticale,
   moments `r × F`), puis sur les deux gouvernes (vitesse locale, incidence effective, force normale).
4. **`config/manta.yaml`** : chaque estimation y est justifiée par son calcul, c'est la pièce à montrer
   pour défendre les ordres de grandeur.

### Choix de conception à savoir défendre

- **Forces moyennes plutôt que modèle d'aile souple** : la déformation passive de l'aile est inconnue
  tant qu'elle n'est pas fabriquée ; une loi `k·A^a·ω^b` à 3 coefficients s'identifie avec quelques
  essais en bassin (vitesse établie, décélération ailes arrêtées).
- **Interface identique au robot** : le régulateur développé ici sera porté tel quel.
- **Validation sur une plage** : un simulateur calé sur des coefficients inconnus ne prouve rien sur un
  seul jeu ; on vérifie que les conclusions tiennent sur toute la plage plausible.
- **Écarts assumés et chiffrés** (xfail stricts) plutôt que coefficients retouchés pour faire passer
  les tests.

---

## 8. Quand on aura le vrai robot : quoi mettre à jour

| mesure | paramètres concernés |
|---|---|
| masse, position du CdM (CAO), volume | `body.mass`, `body.z_g`, `body.buoyancy_ratio`, inerties |
| dimensions finales, surface en plan | `body.length/width/thickness`, `lift.S_ref`, `lift.x_ac`, `geometry.*` |
| servos choisis | `servo.max_angle`, `servo.max_rate`, `caudal.max_angle` |
| vitesse établie à plusieurs (A, f) | `propulsion.k_x`, `a`, `b` (vérifier b ∈ [2 ; 3]) |
| décélération ailes arrêtées | `body.drag_lin.u`, `body.drag_quad.u` |
| tangage à plusieurs f | `propulsion.c_pitch` et la forme de la loi |
| virages (une aile, ailes opposées) | `body.drag_quad.r`, `propulsion.k_le` |
| datasheets reçues | section `sensors` (valeurs marquées « à vérifier ») |

Après chaque mise à jour : `scripts/calibrate.py`, puis la suite rapide et la validation lente.
