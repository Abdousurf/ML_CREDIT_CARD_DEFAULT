# Guide d'utilisation

## 1. Installation

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
# (optionnel) installation du package en mode développement
pip install -e .
```

## 2. Exécuter le pipeline complet

```bash
python run_pipeline.py
```

Enchaîne : téléchargement → EDA → prétraitement → entraînement → évaluation.
Chaque étape est idempotente (le téléchargement est ignoré si un cache existe).

### Étapes individuelles

```bash
python -m src.data.data_loader      # télécharge data/raw/credit_card_default.csv
python -m src.visualization.eda     # figures + reports/eda_summary.txt
python -m src.data.preprocessor     # crée data/processed/{train,test}.csv
python scripts/train.py             # entraîne et sauvegarde le meilleur modèle
python scripts/evaluate.py          # métriques + figures d'évaluation
```

## 3. Scorer de nouveaux clients

```bash
# Démonstration sur 10 lignes échantillonnées
python -m src.models.predict --demo

# Sur un fichier CSV (23 variables brutes)
python -m src.models.predict --input clients.csv --output predictions.csv
```

## 4. Lancer le tableau de bord Streamlit

```bash
streamlit run app/Presentation_du_projet.py
```

Ouvre une interface multi-pages : présentation du projet, exploration,
performance, prédiction interactive, surveillance de la dérive et versions
des modèles.

## 5. Lancer l'API REST

```bash
uvicorn api.main:app --reload
```

Documentation interactive : http://localhost:8000/docs

Exemple de requête :

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"LIMIT_BAL":20000,"SEX":2,"EDUCATION":2,"MARRIAGE":1,"AGE":35,
       "PAY_0":0,"PAY_2":0,"PAY_3":0,"PAY_4":0,"PAY_5":0,"PAY_6":0,
       "BILL_AMT1":3913,"BILL_AMT2":3102,"BILL_AMT3":689,"BILL_AMT4":0,"BILL_AMT5":0,"BILL_AMT6":0,
       "PAY_AMT1":0,"PAY_AMT2":689,"PAY_AMT3":0,"PAY_AMT4":0,"PAY_AMT5":0,"PAY_AMT6":0}'
```

## 6. Tests

```bash
pytest
```

## 7. Docker

```bash
# Construire et lancer l'API + le tableau de bord
docker compose up --build
# API        → http://localhost:8000
# Tableau de bord → http://localhost:8501
```

## 8. Déploiement (empaquetage du modèle)

```bash
python scripts/deploy.py --min-roc-auc 0.75
# Crée une archive dans dist/ si la qualité minimale est atteinte.
```

## Personnalisation

- Modifiez `config/config.yaml` pour les chemins et paramètres de données.
- Modifiez `config/model_config.yaml` pour activer/désactiver des modèles ou
  ajuster leurs hyperparamètres — sans toucher au code.
