# Projet DQN - Highway Autonomous Driving 

Agent DQN pour la conduite autonome sur autoroute (environnement `highway-v0`). L'agent apprend à éviter les collisions, maintenir une vitesse élevée et effectuer des dépassements intelligents.

## Fichiers

```
├── agent.py          # DQN (réseau Q, replay buffer)
├── environment.py    # Environnement Highway + récompense custom
├── train.py          # Entraînement
├── evaluate.py       # Évaluation + graphiques
└── v0_highway_dqn.pth  # Modèle entraîné
```

## Méthode

**Architecture** : MLP 3 couches (25 → 128 → 128 → 5)
- Entrée : 25 features (positions/vitesses de 5 véhicules)
- Sortie : Q-values pour 5 actions (gauche, idle, droite, accélérer, freiner)

**Techniques** :
- Experience Replay (100k transitions)
- Target Network (update chaque 2000 steps)
- ε-greedy (1.0 → 0.05)
- Huber Loss + Gradient Clipping

**Fonction de récompense** :
```python
reward = 0.5 + vitesse*0.3          # Base + vitesse
reward -= danger_ratio              # Pénalité proximité
reward += 2.5 si dépassement_ok     # Bonus dépassement
reward = -25 si crash               # Forte pénalité
```

## Installation

```bash
pip install torch gymnasium highway-env matplotlib numpy
```

## Utilisation

### Entraîner (~30-60 min)
```bash
python train.py
```

Génère `v0_highway_dqn.pth` après 500 épisodes.

### Évaluer
```bash
python evaluate.py
```

Affiche les stats sur 1000 épisodes et génère `evaluation_results.png` (6 graphiques). Propose une visualisation interactive en bonus.

## Résultats attendus

- Taux de réussite : 50/60%
- Score moyen : 158
- Comportements : dépassements à gauche, freinage d'urgence, accélération en voie libre



---
Mouhcine Maimouni
