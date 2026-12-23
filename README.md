# Olist – prédiction du non-respect du délai de livraison

**Mini-projet final ML3 — IA Institut, B2**
Rayid Dissou & Ethan de Freitas

## Question
À partir des informations disponibles au moment de l'achat, peut-on estimer le risque qu'une commande **ne soit pas livrée à la date annoncée** ? La prédiction aiderait une équipe logistique ou de relation client à choisir les commandes à surveiller en premier.

La cible vaut 1 si la livraison est enregistrée après le jour prévu, ou si aucune livraison n'est enregistrée malgré une échéance passée. Une absence de date peut refléter un défaut de collecte : la cible est une approximation.

## Résultat
| Jeu | Modèle | Average precision |
|---|---|---|
| Validation (3 plis) | Régression logistique | 0,1445 |
| Validation (3 plis) | Baseline naïve | 0,0909 |
| Test final | Régression logistique | 0,0848 |
| Test final | Baseline naïve | 0,0503 |

Le modèle classe mieux que la référence, mais son rappel (13,1 %) ne permet pas une alerte autonome.

## Source et licence
- [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), version 2, archive téléchargée le 8 décembre 2026.
- Licence annoncée : [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- SHA-256 : `967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784`.

Les données brutes ne sont pas dans le dépôt : `src.download` les récupère et vérifie l'empreinte. Si le téléchargement est bloqué, récupérer la version 2 sur Kaggle et la placer sous `data/olist.zip`.

## Installation et exécution
Python 3.12 ou 3.13, sans GPU. Depuis la racine du dépôt, dans cet ordre :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.download
python -m unittest discover -s tests -v
python -m src.run --jobs 2
python -m src.report
```

Durée indicative : une à quelques minutes pour `src.run` selon la machine, hors installation et téléchargement (45 Mo). Utiliser `--jobs 1` si la mémoire est limitée. L'exécution régénère `results/` et le rapport.

## Protocole
- Développement : achats et échéances avant le 1er juin 2018. Test : achats de juin à août 2018.
- Validation croisée : 3 plis chronologiques expansifs, avec purge selon la date où la cible est connue.
- Modèles : DummyClassifier, régression logistique, GaussianNB, HistGradientBoosting.
- Réglage : GridSearchCV sur la logistique (10 configurations) et le boosting (8).
- Seuil et variables choisis sans les labels du test.
- SHAP global sur la validation du pli 3; quatre cas individuels sur le test après gel.

## Arborescence
| Chemin | Contenu |
|---|---|
| `src/` | téléchargement, données, entraînement et SHAP, rapport |
| `tests/` | tests de cohérence du protocole |
| `docs/data_card.md` | fiche du jeu de données |
| `docs/audit.md` | audit et constats |
| `docs/traceability.md` | dictionnaire des variables et jointures |
| `docs/journal_transformations.md` | règles, lignes concernées |
| `docs/decision_enrichissement.md` | décision et journal d'enrichissement |
| `docs/declaration_ia_contributions.md` | usage d'assistants IA, répartition |
| `docs/soutenance.md` | trame de soutenance |
| `results/results.csv` | scores de validation et de test |
| `results/hyperparameter_search.csv`, `tuning_before_after.csv` | recherche et comparaison avant/après |
| `results/splits.csv.gz` | rôle de chaque commande dans les plis et le test |
| `results/model.joblib` | pipeline final sauvegardé |
| `results/figures/` | figures |
| `report/rapport_olist_ml3.pdf` | rapport de 8 pages et annexes |
