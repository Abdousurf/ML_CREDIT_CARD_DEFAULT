"""API FastAPI de scoring du risque de défaut de carte de crédit.

Expose des points de terminaison REST pour scorer un client ou un lot de clients
à partir du modèle entraîné. Lancement :

    uvicorn api.main:app --reload

Documentation interactive disponible sur http://localhost:8000/docs
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import (
    get_swagger_ui_html,
    get_swagger_ui_oauth2_redirect_html,
)
from fastapi.staticfiles import StaticFiles

# Permet d'importer ``src`` quel que soit le dossier d'exécution.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Assets Swagger UI embarqués (docs interactives fonctionnelles hors-ligne).
STATIC_DIR = Path(__file__).resolve().parent / "static"

from api.schemas import (  # noqa: E402
    Client,
    ReponseLot,
    ReponsePrediction,
    ReponseSante,
)
from src import config  # noqa: E402
from src.models.predict import charger_modele, scorer, seuil_par_defaut  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("api")

app = FastAPI(
    title="API — Prédiction de défaut de carte de crédit",
    description=(
        "Score le risque de défaut de paiement d'un client à partir d'un modèle "
        "de machine learning entraîné sur le jeu de données UCI."
    ),
    version=config.CONFIG["projet"]["version"],
    # Docs par défaut désactivées : Swagger UI est servi localement (voir ci-dessous)
    # pour éviter la page blanche quand le CDN jsdelivr est inaccessible (hors-ligne / pare-feu).
    docs_url=None,
    redoc_url=None,
)

# Sert les fichiers Swagger UI embarqués dans ``api/static/``.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/docs", include_in_schema=False)
def documentation_swagger():
    """Page Swagger UI servie depuis les assets locaux (sans dépendance CDN)."""
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} — Swagger UI",
        oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
        swagger_js_url="/static/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui.css",
    )


@app.get(app.swagger_ui_oauth2_redirect_url, include_in_schema=False)
def redirection_oauth2_swagger():
    """Redirection OAuth2 attendue par Swagger UI."""
    return get_swagger_ui_oauth2_redirect_html()


def _niveau_risque(proba: float) -> str:
    """Traduit une probabilité en niveau de risque lisible."""
    if proba < 0.30:
        return "faible"
    if proba < 0.60:
        return "modéré"
    return "élevé"


def _scorer_clients(clients: list[Client]) -> list[ReponsePrediction]:
    """Score une liste de clients et renvoie les réponses formatées."""
    if not config.BEST_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Modèle indisponible. Lancez l'entraînement (scripts/train.py).",
        )
    df = pd.DataFrame([c.model_dump() for c in clients])
    seuil = seuil_par_defaut()
    resultat = scorer(df, seuil)
    return [
        ReponsePrediction(
            probabilite_defaut=float(row.probabilite_defaut),
            defaut_predit=int(row.defaut_predit),
            seuil=seuil,
            niveau_risque=_niveau_risque(float(row.probabilite_defaut)),
        )
        for row in resultat.itertuples()
    ]


@app.get("/", tags=["Général"])
def racine() -> dict:
    """Message d'accueil de l'API."""
    return {
        "message": "API de prédiction de défaut de carte de crédit",
        "documentation": "/docs",
        "sante": "/health",
    }


@app.get("/health", response_model=ReponseSante, tags=["Général"])
def sante() -> ReponseSante:
    """Vérifie l'état de l'API et la disponibilité du modèle."""
    modele_present = config.BEST_MODEL_PATH.exists()
    return ReponseSante(
        statut="ok",
        modele_charge=modele_present,
        version=config.CONFIG["projet"]["version"],
    )


@app.post("/predict", response_model=ReponsePrediction, tags=["Prédiction"])
def predire(client: Client) -> ReponsePrediction:
    """Score un client unique."""
    logger.info("Requête de scoring pour un client.")
    return _scorer_clients([client])[0]


@app.post("/predict/batch", response_model=ReponseLot, tags=["Prédiction"])
def predire_lot(clients: list[Client]) -> ReponseLot:
    """Score un lot de clients."""
    logger.info("Requête de scoring pour %d clients.", len(clients))
    predictions = _scorer_clients(clients)
    return ReponseLot(predictions=predictions, nombre=len(predictions))


@app.on_event("startup")
def _precharger_modele() -> None:
    """Précharge le modèle au démarrage si disponible."""
    if config.BEST_MODEL_PATH.exists():
        charger_modele()
        logger.info("Modèle préchargé au démarrage.")
    else:
        logger.warning("Aucun modèle disponible au démarrage.")
