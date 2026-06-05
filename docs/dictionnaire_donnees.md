# Dictionnaire des données

Jeu de données **UCI — Default of Credit Card Clients** (id = 350) : 30 000
titulaires de cartes de crédit à Taïwan, observés en 2005. 23 variables
explicatives + 1 cible.

## Variables d'origine

| Variable | Type | Description |
|----------|------|-------------|
| `LIMIT_BAL` | numérique | Montant du crédit accordé (NT$), individuel + famille |
| `SEX` | catégorielle | 1 = homme, 2 = femme |
| `EDUCATION` | catégorielle | 1 = master, 2 = université, 3 = lycée, 4 = autres (0, 5, 6 = inconnus) |
| `MARRIAGE` | catégorielle | 1 = marié(e), 2 = célibataire, 3 = autres (0 = inconnu) |
| `AGE` | numérique | Âge en années |
| `PAY_0` | ordinale | Statut de remboursement en **septembre** (-2 à 9) |
| `PAY_2`..`PAY_6` | ordinale | Statut de remboursement août → avril |
| `BILL_AMT1`..`BILL_AMT6` | numérique | Montant facturé septembre → avril (NT$) |
| `PAY_AMT1`..`PAY_AMT6` | numérique | Paiement précédent septembre → avril (NT$) |
| `default_payment_next_month` | binaire | **Cible** : 1 = défaut, 0 = aucun défaut |

### Échelle du statut de remboursement (`PAY_*`)

| Valeur | Signification |
|--------|---------------|
| -2 | Aucun crédit consommé |
| -1 | Payé intégralement |
| 0 | Paiement minimal / à jour |
| 1 à 9 | Nombre de mois de retard |

## Variables dérivées (ingénierie de caractéristiques)

Créées par `src/features/feature_engineering.py`, sans état (ligne à ligne) :

| Variable | Calcul |
|----------|--------|
| `montant_facture_moyen` | Moyenne des `BILL_AMT1..6` |
| `montant_paye_moyen` | Moyenne des `PAY_AMT1..6` |
| `montant_paye_total` | Somme des `PAY_AMT1..6` |
| `taux_utilisation_credit` | `montant_facture_moyen / LIMIT_BAL` |
| `nb_mois_retard` | Nombre de `PAY_*` strictement positifs |
| `retard_max` | Maximum des `PAY_*` |
| `ratio_paiement_facture` | Σ paiements / Σ factures |

## Particularités et nettoyage

- `EDUCATION` contient des codes non documentés **0, 5, 6** → repliés dans **4** (autres).
- `MARRIAGE` contient le code **0** → replié dans **3** (autres).
- `BILL_AMT*` peut être **négatif** (solde créditeur / trop-perçu) — conservé tel quel.
- Aucune valeur manquante ni doublon dans le jeu d'origine, mais un imputeur est
  conservé dans le pipeline pour la robustesse sur de nouvelles données.

## Faits saillants de l'EDA

- Cible déséquilibrée : **77,9 % aucun défaut / 22,1 % défaut**.
- `PAY_0` est le **prédicteur le plus fort** (corrélation ≈ 0,33). Un mois de retard
  fait passer le taux de défaut d'environ 13 % à 34 %, deux mois à ≈ 69 %.
- `LIMIT_BAL` est négativement corrélé au défaut (-0,15) : limite plus élevée ⇒ moins de défaut.
