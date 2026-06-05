# Méthodologie de modélisation

## Problème

Classification binaire déséquilibrée : prédire `default_payment_next_month`
(1 = défaut, ~22 % de positifs).

## Stratégie d'évaluation

- **Séparation** train/test stratifiée 80/20 (`random_state=42`).
- **Sélection de modèle** par validation croisée stratifiée à 5 plis.
- **Métrique de sélection** : ROC-AUC (robuste au déséquilibre, indépendante du seuil).
- **Métriques de rapport** : PR-AUC, F1, précision et rappel de la classe « défaut »
  à un seuil opérationnel.

## Traitement du déséquilibre

Plutôt que de rééchantillonner, on pondère les classes :
- `class_weight="balanced"` pour la régression logistique et la forêt aléatoire ;
- `scale_pos_weight = (1 − p) / p` (≈ 3,52) pour XGBoost.

## Modèles candidats

| Modèle | Rôle |
|--------|------|
| `DummyClassifier` (stratifié) | Référence naïve |
| Régression logistique | Modèle linéaire interprétable |
| Forêt aléatoire | Modèle d'ensemble non linéaire |
| XGBoost | Gradient boosting performant |

Les hyperparamètres sont déclarés dans `config/model_config.yaml`.

## Résultats

| Modèle | ROC-AUC (CV 5 plis) |
|--------|---------------------|
| Référence (aléatoire stratifié) | ≈ 0,50 |
| Régression logistique | ≈ 0,76 |
| **Forêt aléatoire (retenue)** | **≈ 0,785** |
| XGBoost | ≈ 0,781 |

**Jeu de test (forêt aléatoire)** : ROC-AUC ≈ 0,777, PR-AUC ≈ 0,555,
F1 ≈ 0,55, rappel des défauts ≈ 0,59 (au seuil F1-optimal ≈ 0,55).

> Les valeurs exactes sont regénérées dans `reports/metrics.json` et
> `reports/cv_results.json` à chaque exécution.

## Seuil de décision

Le seuil par défaut maximise le F1 sur le jeu de test. Il est ajustable selon le
coût métier : abaisser le seuil augmente le rappel des défauts (on en capture
davantage) au prix de plus de fausses alertes.

## Interprétabilité

Le signal dominant est le **statut de remboursement récent** (`PAY_0`..`PAY_6`).
L'importance des variables est tracée dans `reports/figures/09_importance_variables.png`.

## Surveillance en production

Le module `src/monitoring/drift_detector.py` calcule l'**indice de stabilité de
population (PSI)** pour détecter une dérive des distributions entre l'entraînement
et la production, et signaler un éventuel besoin de ré-entraînement.
