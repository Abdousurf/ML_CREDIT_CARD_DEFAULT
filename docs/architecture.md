# Architecture du projet

Ce document décrit l'organisation du code et le flux de bout en bout.

## Vue d'ensemble

```
Données brutes (UCI)
        │  src/data/data_loader.py
        ▼
Validation des données (Great Expectations)         ← échec si schéma/bornes KO
        │  src/data/validation.py
        ▼
Nettoyage + variables dérivées (sans état)
        │  src/features/feature_engineering.py
        ▼
Séparation train/test stratifiée
        │  src/data/preprocessor.py
        ▼
Pipeline scikit-learn (préprocesseur + modèle)      ← model_config.yaml
        │  src/models/train.py  (suivi + enregistrement MLflow)
        ▼
Sélection par validation croisée → meilleur modèle
        │  models/best_model.joblib + Model Registry MLflow (alias « champion »)
        ▼
Évaluation (ROC, PR, matrice de confusion)
        │  src/models/evaluate.py → reports/ + métriques test dans MLflow
        ▼
   ┌────────────┬─────────────────┬────────────────────┬──────────────────┐
   ▼            ▼                 ▼                    ▼                  ▼
 Inférence    API REST        Tableau de bord     Surveillance     Versions modèles
 predict.py   api/main.py     app/ (Streamlit)    monitoring/      (MLflow Registry)

Orchestration : run_pipeline.py (local) ou Airflow (dags/, en conteneur Docker).
```

## Principes de conception

- **Source de vérité unique** : tous les paramètres vivent dans `config/*.yaml`
  et sont exposés par `src/config.py`. Aucune valeur magique dispersée dans le code.
- **Absence de fuite de données** : les transformations avec état (imputation,
  mise à l'échelle, encodage) sont encapsulées dans un `Pipeline` ajusté
  uniquement sur les données d'entraînement. Les transformations sans état
  (nettoyage, variables dérivées ligne à ligne) peuvent être appliquées en amont.
- **Modèle autonome** : le fichier `best_model.joblib` contient le préprocesseur
  *et* le classifieur, si bien que l'inférence ne requiert aucun prétraitement manuel.
- **Séparation des responsabilités** : la logique métier vit dans `src/`, les
  points d'entrée (scripts, API, tableau de bord, notebooks) ne font qu'orchestrer.

## Couches applicatives

| Couche | Dossier | Rôle |
|--------|---------|------|
| Données | `src/data/` | Acquisition, validation (GE), prétraitement, séparation |
| Caractéristiques | `src/features/` | Nettoyage et variables dérivées |
| Modèles | `src/models/` | Entraînement, évaluation, inférence |
| Suivi / versionning | `src/tracking/` | MLflow : runs, métriques, Model Registry |
| Surveillance | `src/monitoring/` | Détection de dérive (PSI) |
| Visualisation | `src/visualization/` | Figures EDA |
| Utilitaires | `src/utils/` | Journalisation |
| API | `api/` | Service REST (FastAPI) |
| Tableau de bord | `app/` | Interface Streamlit |
| Orchestration | `run_pipeline.py`, `dags/` (Airflow), `scripts/` | Points d'entrée CLI & DAG |
