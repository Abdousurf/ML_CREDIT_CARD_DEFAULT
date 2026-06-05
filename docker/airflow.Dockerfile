# =============================================================================
# Image Airflow — orchestration du pipeline de défaut de crédit
# =============================================================================
# Étend l'image officielle Airflow avec les dépendances du projet, afin que les
# tâches (TaskFlow) puissent importer `src` et exécuter le pipeline en conteneur.
# Airflow n'ayant pas de support Windows natif, c'est la voie d'exécution prévue.
FROM apache/airflow:2.10.5-python3.11

# Dépendances runtime des TÂCHES seulement (image mince, sans streamlit/fastapi/…).
# mlflow conserve la version du projet ; seules cryptography & cffi sont plafonnées
# (cf. airflow-requirements.txt) pour rester compatibles avec les providers
# préinstallés dans l'image Airflow — ce qui supprime les conflits de dépendances.
COPY docker/airflow-requirements.txt /tmp/airflow-requirements.txt
RUN pip install --no-cache-dir -r /tmp/airflow-requirements.txt
