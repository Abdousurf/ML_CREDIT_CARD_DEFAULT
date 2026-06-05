"""Installation du package en mode développement : ``pip install -e .``"""
from pathlib import Path

from setuptools import find_packages, setup

RACINE = Path(__file__).parent
requirements = (RACINE / "requirements.txt").read_text(encoding="utf-8").splitlines()
requirements = [r.strip() for r in requirements if r.strip() and not r.startswith("#")]

setup(
    name="credit-default-prediction",
    version="1.0.0",
    description="Pipeline ML de prédiction de défaut de paiement par carte de crédit",
    author="Projet ML — Défaut de crédit",
    packages=find_packages(include=["src", "src.*", "api", "api.*"]),
    python_requires=">=3.10",
    install_requires=requirements,
    include_package_data=True,
)
