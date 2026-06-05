<div align="center">

# 💳 Prédiction de défaut de paiement par carte de crédit

**Pipeline de machine learning de bout en bout** — du téléchargement des données
jusqu'au tableau de bord interactif et à l'API de scoring.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Conteneurisé-2496ED?logo=docker&logoColor=white)
![Licence](https://img.shields.io/badge/Licence-MIT-green)

</div>

---

## 📌 Présentation

Ce projet prédit si un client de carte de crédit **fera défaut sur son prochain
paiement mensuel**, à partir du jeu de données public
[UCI « Default of Credit Card Clients »](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
(30 000 clients taïwanais, 2005 ; 23 variables ; cible binaire).

Il illustre une **structure de projet ML moderne et industrialisable** : code
modulaire, configuration externalisée, tests, conteneurisation, intégration
continue, API REST et **tableau de bord Streamlit** pour la visualisation des
résultats. Les pratiques **MLOps** sont également couvertes :

- 🧪 **Validation des données** à l'ingestion avec **Great Expectations** (le
  pipeline échoue si le schéma ou les bornes métier ne sont pas respectés) ;
- 🗂️ **Versionning des modèles** avec **MLflow** (suivi des runs + Model Registry,
  alias `champion`), consultable dans une page Streamlit dédiée ;
- 🛠️ **Orchestration** du pipeline avec **Apache Airflow** (DAG en conteneur Docker).

## 🎯 Résultats

| Modèle | ROC-AUC (validation croisée 5 plis) |
|--------|-------------------------------------|
| Référence (aléatoire stratifié) | ≈ 0,50 |
| Régression logistique | ≈ 0,76 |
| **Forêt aléatoire (retenue)** | **≈ 0,785** |
| XGBoost | ≈ 0,781 |

**Jeu de test :** ROC-AUC ≈ **0,777**, PR-AUC ≈ **0,555**, F1 ≈ **0,55**,
rappel des défauts ≈ **0,59**.

> 📈 Signal dominant : le **statut de remboursement récent** (`PAY_0`). Un mois de
> retard fait passer le taux de défaut d'environ 13 % à 34 %.

## 🗂️ Structure du projet

```
ML_CREDIT_CARD_DEFAULT/
│
├── data/                       # Données (brutes, traitées, externes) — versionné via .gitkeep
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/                  # Notebooks d'analyse
│   ├── 01_exploration.ipynb
│   ├── 02_ingenierie_caracteristiques.ipynb
│   └── 03_modelisation.ipynb
│
├── src/                        # Code source (logique métier)
│   ├── config.py               # Charge config/*.yaml, expose chemins & constantes
│   ├── data/
│   │   ├── data_loader.py       # Téléchargement / chargement
│   │   ├── validation.py        # Validation Great Expectations des données brutes
│   │   └── preprocessor.py     # Préprocesseur sklearn + séparation train/test
│   ├── features/
│   │   └── feature_engineering.py  # Nettoyage + variables dérivées (sans état)
│   ├── models/
│   │   ├── train.py            # Entraînement + sélection + enregistrement MLflow
│   │   ├── evaluate.py         # Métriques + figures + suivi MLflow
│   │   └── predict.py          # Inférence
│   ├── tracking/
│   │   └── mlflow_utils.py     # Suivi & Model Registry MLflow
│   ├── monitoring/
│   │   └── drift_detector.py   # Détection de dérive (PSI)
│   ├── visualization/
│   │   └── eda.py              # Figures d'analyse exploratoire
│   └── utils/
│       └── logger.py           # Journalisation partagée
│
├── api/                        # API REST FastAPI
│   ├── main.py
│   └── schemas.py              # Modèles Pydantic
│
├── app/                        # Tableau de bord Streamlit
│   ├── Presentation_du_projet.py  # Page d'entrée (README + documentation)
│   ├── commun.py               # Utilitaires partagés
│   └── pages/                  # Tableau de bord, Exploration, Performance, Prédiction, Surveillance, Versions des modèles
│
├── dags/                       # DAG Airflow (orchestration en conteneur)
│   └── credit_default_pipeline.py
│
├── docker/                     # Image Airflow (extension de l'image officielle)
│   └── airflow.Dockerfile
│
├── tests/                      # Tests (pytest)
│   ├── test_data.py
│   ├── test_models.py
│   └── test_api.py
│
├── scripts/                    # Points d'entrée CLI
│   ├── train.py
│   ├── evaluate.py
│   └── deploy.py
│
├── config/                     # Configuration externalisée
│   ├── config.yaml
│   └── model_config.yaml
│
├── docs/                       # Documentation détaillée
├── models/                     # Modèles sauvegardés (.joblib)
├── reports/                    # Métriques (JSON) + figures
├── logs/                       # Journaux d'exécution
│
├── .github/workflows/          # Intégration continue
│   └── ml-pipeline.yml
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── setup.py
├── pyproject.toml
└── run_pipeline.py             # Orchestrateur de bout en bout
```

## 🚀 Démarrage rapide

```bash
# 1. Environnement
python -m venv venv
venv\Scripts\activate            # Windows  (source venv/bin/activate sinon)
pip install -r requirements.txt

# 2. Pipeline complet (téléchargement → EDA → prétraitement → entraînement → évaluation)
python run_pipeline.py

# 3. Tableau de bord interactif
streamlit run app/Presentation_du_projet.py

# 4. API REST
uvicorn api.main:app --reload    # http://localhost:8000/docs

# 5. Interface MLflow (suivi des runs et versions de modèles)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
```

## 🗂️ Versionning des modèles (MLflow)

À chaque entraînement, `src/models/train.py` journalise un run par modèle
candidat (hyperparamètres + ROC-AUC en validation croisée) et **enregistre le
meilleur modèle** dans le *Model Registry* (backend SQLite `mlflow.db`), désigné
par l'alias `champion`. `src/models/evaluate.py` y rattache ensuite les métriques
du jeu de test. La page Streamlit **« Versions des modèles »** liste toutes les
versions et leurs caractéristiques.

## 🧪 Validation des données (Great Expectations)

`src/data/validation.py` applique une suite d'attentes aux données brutes
(présence des colonnes, cible binaire ∈ {0, 1}, âge et limite de crédit dans des
bornes plausibles). Cette validation est une **étape du pipeline** : en cas de
violation, l'exécution s'arrête avant le prétraitement.

```bash
python -m src.data.validation     # code retour 0 = OK, 1 = échec
```

## 🛠️ Orchestration (Apache Airflow)

Le DAG `dags/credit_default_pipeline.py` orchestre les mêmes étapes que
`run_pipeline.py`, une tâche par étape. Airflow n'ayant pas de support Windows
natif, il s'exécute **en conteneur** :

```bash
docker compose up airflow --build      # interface Airflow → http://localhost:8080
```

## 🖥️ Tableau de bord Streamlit

Une interface multi-pages pour explorer et exploiter le modèle. La page d'entrée
est la **Présentation** ; le **Tableau de bord** offre une synthèse et des liens
directs vers chaque section :

| Page | Contenu |
|------|---------|
| 📖 **Présentation du projet** | *(page d'entrée)* README et documentation (architecture, données, guide, modélisation) |
| 🏠 **Tableau de bord** | Synthèse des performances, méthodologie et navigation vers les sections |
| 🔍 **Exploration** | Distributions, segments, corrélations interactives |
| 📈 **Performance** | Courbes ROC/PR, matrice de confusion, comparaison des modèles |
| 🎯 **Prédiction** | Formulaire de scoring d'un client en temps réel (jauge de risque) |
| 📡 **Surveillance** | Détection de dérive des données (PSI) |
| 🗂️ **Versions des modèles** | Versions enregistrées dans MLflow, hyperparamètres et métriques |

## 🐳 Docker

```bash
docker compose up --build
# API             → http://localhost:8000
# Tableau de bord → http://localhost:8501
# Airflow         → http://localhost:8080
```

## 🧪 Tests

```bash
pytest
```

## 🧠 Méthodologie

- **Sans fuite de données** : les transformations avec état (imputation, mise à
  l'échelle, encodage) vivent dans un `Pipeline` scikit-learn ajusté uniquement
  sur le pli d'entraînement. L'ingénierie de caractéristiques est sans état.
- **Déséquilibre** (~22 %) traité par pondération des classes, sans rééchantillonnage.
- **Sélection** par validation croisée stratifiée à 5 plis sur la ROC-AUC.
- **Seuil** choisi pour maximiser le F1 ; ajustable selon le coût métier.
- **Configuration externalisée** dans `config/*.yaml`.

## 📚 Documentation

- [Architecture](docs/architecture.md) — organisation et flux du projet
- [Dictionnaire des données](docs/dictionnaire_donnees.md) — variables et particularités
- [Guide d'utilisation](docs/guide_utilisation.md) — toutes les commandes
- [Méthodologie de modélisation](docs/modelisation.md) — choix et résultats

## ⚖️ Avertissement

Projet de démonstration sur des **données publiques** à des fins pédagogiques.
Il ne constitue **pas** un outil de décision d'octroi de crédit.

## 📄 Licence

Distribué sous licence MIT.
