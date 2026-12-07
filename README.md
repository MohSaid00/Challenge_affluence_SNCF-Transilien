# Anticipez l'affluence en gare : SNCF-Transilien

![CI](https://github.com/MohSaid00/Challenge_affluence_SNCF-Transilien/actions/workflows/ci.yml/badge.svg)

Prévision du nombre de validations par jour et par gare ([ENS Challenge Data](https://challengedata.ens.fr/participants/challenges/149/)),
de janvier à juin 2023, à partir de l'historique 2015-2022. Le projet utilise **LightGBM** et le livre avec un suivi
MLflow, une API FastAPI, une application Streamlit, des tests, une CI GitHub Actions et Docker.

![Réel vs prédiction](docs/prediction_check.png)

## Résultats

Modèle entraîné avant 2022, évalué sur 2022 qu'il n'a jamais vu :

| Mesure | Valeur |
|---|---|
| Erreur ligne à ligne, pondérée par le volume (WAPE) | **17,9 %** |
| Même erreur pour la copie de l'an dernier (référence simple) | 28,5 % |
| Erreur sur le total du réseau, jour par jour | **10,2 %** |

Le Covid de 2020 et les grèves de 2023 ne sont pas prévisibles à partir de l'historique. Les grèves de 2023
connues à l'avance (calendrier public) sont fournies au modèle comme information externe.

## Méthode

- LightGBM en log, perte L1, entraîné sur les jours normaux : prévision réaliste du niveau de chaque gare.
- Variables sûres pour l'horizon : calendrier (fériés, vacances, ponts) et informations vieilles d'au moins
  364 jours (même jour de la semaine l'an dernier, tendance annuelle, niveau de la gare), plus l'état de la
  gare au début du semestre. Les lags courts seraient vides sur les 181 jours du test : ils sont exclus.
- Un test vérifie qu'aucune variable ne dépend des valeurs futures de `y`.

## Le piège de la MAPE : un même modèle, trois scores

Le classement du site utilise la MAPE ligne par ligne. Quelques jours où une gare tombe à 5-30 validations
(contre des centaines ou des milliers d'habitude) dominent l'erreur : surestimer est puni sans limite,
sous-estimer est plafonné à 100 %. Un modèle qui prévoit correctement le trafic est donc mal classé, et ce qui
est bien classé ne prévoit plus le trafic. Les trois chiffres du projet illustrent ce compromis :

| Soumission | Score public (MAPE × 100, plus bas = mieux) | Prévoit le trafic réel ? |
|---|---|---|
| Prévision réaliste, sans plafond | 216,6 | oui |
| **Prévision réaliste, plafonnée à 120 et réduite les jours de grève** (`python -m sncf.train`) | **88,6** | oui, plafonnée |
| Mode classement : objectif MAPE, prévisions ×0,75 (`python -m sncf.leaderboard`) | 86,6 | non (environ 1 % du trafic) |

Pour comparaison, le modèle d'origine du dépôt (LightGBM à objectif MAPE) obtenait 92,3.

- **Le projet** est la deuxième ligne : le plafond (`MAX_PRED = 120`) et la réduction des jours de grève
  rapprochent le score de celui des meilleurs, sans renoncer à une vraie prévision. L'API renvoie les deux valeurs :
  la prévision réaliste (`forecast`) et la valeur soumise (`submitted`).
- **Le mode classement** gagne deux points de plus mais ne sert qu'à illustrer ce que la métrique récompense.

Les scores sont ceux du classement public ; le classement privé, calculé sur une autre partie du test, peut différer.

## Utilisation

```
pip install -e ".[serve,app,dev]"
python -m sncf.train                       # entraîne, valide, écrit artifacts/ et logue dans MLflow
python -m sncf.leaderboard                 # mode classement : artifacts/submission_leaderboard.csv (86,57 sur le site)
python scripts/plot.py                     # image réel vs prédiction -> docs/
mlflow ui --backend-store-uri sqlite:///mlflow.db
uvicorn main:app --app-dir api             # API : http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py         # application
python scripts/export_powerbi.py           # tables pour Power BI -> reports/
pytest -q && ruff check .
```

Les données du challenge vont dans `data/` (`x_train.csv`, `y_train.csv`, `x_test.csv`, `sample_submission.csv`),
elles ne sont pas dans le dépôt. `scripts/make_synthetic_data.py` génère un jeu factice pour les tests et la CI.

## Docker

Après `python -m sncf.train` (qui crée `artifacts/`), l'API et l'application se lancent avec une commande :

```
docker compose up --build
```

- API : http://localhost:8000/docs (`/health`, `/stations`, `/predict`)
- Application : http://localhost:8501

`artifacts/` est monté en lecture seule dans les conteneurs : les images ne contiennent que le code.
La CI construit aussi les deux images à chaque envoi.

## Structure

```
src/sncf/           config, data, features, model, metrics, plots, predictor, train, leaderboard
api/                API FastAPI (/health, /stations, /predict)
app/                application Streamlit
scripts/            tracé, export Power BI, données synthétiques
tests/              features sans fuite, plafond et jours de grève, pipeline complet + API
Dockerfile          image de l'API
Dockerfile.app      image de l'application Streamlit
docker-compose.yml  lance les deux services
```