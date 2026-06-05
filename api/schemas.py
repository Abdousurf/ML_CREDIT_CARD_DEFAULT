"""Schémas Pydantic de l'API de scoring.

Définit la structure des requêtes (variables brutes d'un client) et des réponses
(probabilité et étiquette de défaut).
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class Client(BaseModel):
    """Variables brutes d'un client de carte de crédit (jeu UCI id=350)."""

    LIMIT_BAL: float = Field(..., description="Montant du crédit accordé (NT$)", examples=[20000])
    SEX: int = Field(..., ge=1, le=2, description="1 = homme, 2 = femme", examples=[2])
    EDUCATION: int = Field(..., description="1=master, 2=université, 3=lycée, 4=autres", examples=[2])
    MARRIAGE: int = Field(..., description="1=marié, 2=célibataire, 3=autres", examples=[1])
    AGE: int = Field(..., ge=18, le=100, description="Âge en années", examples=[35])

    PAY_0: int = Field(..., description="Statut de remboursement septembre (-2..9)", examples=[0])
    PAY_2: int = Field(..., description="Statut de remboursement août", examples=[0])
    PAY_3: int = Field(..., description="Statut de remboursement juillet", examples=[0])
    PAY_4: int = Field(..., description="Statut de remboursement juin", examples=[0])
    PAY_5: int = Field(..., description="Statut de remboursement mai", examples=[0])
    PAY_6: int = Field(..., description="Statut de remboursement avril", examples=[0])

    BILL_AMT1: float = Field(..., description="Montant facturé septembre (NT$)", examples=[3913])
    BILL_AMT2: float = Field(..., description="Montant facturé août", examples=[3102])
    BILL_AMT3: float = Field(..., description="Montant facturé juillet", examples=[689])
    BILL_AMT4: float = Field(..., description="Montant facturé juin", examples=[0])
    BILL_AMT5: float = Field(..., description="Montant facturé mai", examples=[0])
    BILL_AMT6: float = Field(..., description="Montant facturé avril", examples=[0])

    PAY_AMT1: float = Field(..., description="Paiement précédent septembre (NT$)", examples=[0])
    PAY_AMT2: float = Field(..., description="Paiement précédent août", examples=[689])
    PAY_AMT3: float = Field(..., description="Paiement précédent juillet", examples=[0])
    PAY_AMT4: float = Field(..., description="Paiement précédent juin", examples=[0])
    PAY_AMT5: float = Field(..., description="Paiement précédent mai", examples=[0])
    PAY_AMT6: float = Field(..., description="Paiement précédent avril", examples=[0])


class ReponsePrediction(BaseModel):
    """Réponse de scoring pour un client."""

    probabilite_defaut: float = Field(..., description="Probabilité de défaut (0 à 1)")
    defaut_predit: int = Field(..., description="1 = défaut prédit, 0 = sinon")
    seuil: float = Field(..., description="Seuil de décision appliqué")
    niveau_risque: str = Field(..., description="faible / modéré / élevé")


class ReponseLot(BaseModel):
    """Réponse de scoring pour un lot de clients."""

    predictions: list[ReponsePrediction]
    nombre: int


class ReponseSante(BaseModel):
    """Réponse du point de contrôle de santé."""

    statut: str
    modele_charge: bool
    version: str
