# Journal des transformations

L'archive brute reste immuable et vérifiée par SHA-256. Les effectifs sont recalculés à chaque exécution dans `results/exclusions.json`.

## Commandes
| Ordre | Règle | Lignes retirées | Restantes |
|---|---|---|---|
| 0 | Table `orders` brute | – | 99 441 |
| 1 | Sans article documenté | 775 | 98 666 |
| 2 | Délai promis négatif ou absent | 0 | 98 666 |
| 3 | Hors fenêtres : achat avant le 1er juin 2018 mais échéance après | 4 335 | 94 331 |
| 4 | Hors fenêtres : achat après août 2018 ou échéance à partir du 1er octobre 2018 | 51 | 94 280 |
| 5 | Cible ambiguë (livrée sans date, ou date antérieure à l'achat) | 8 (2 développement, 6 test) | 94 272 |

Résultat : 75 443 commandes de développement et 18 829 de test.

## Géolocalisation
| Étape | Lignes |
|---|---|
| Brut | 1 000 163 |
| Après suppression de 261 831 doublons exacts | 738 332 |
| Après enveloppe du Brésil (27 lignes retirées) | 738 305 |
| Après médiane par préfixe postal | 19 011 préfixes |

## Valeurs contrôlées et conservées
- Prix nuls ou négatifs : 0.
- Fret nul : 383 articles, livraison gratuite plausible.
- Poids produit nul : 4 produits, anomalie signalée mais non corrigée.

## Transformations ajustées dans chaque pli
Imputation médiane et indicateurs de manquants, standardisation, catégorie « inconnu », one-hot avec regroupement des catégories de moins de 100 occurrences. Elles sont dans le `Pipeline` scikit-learn.

## Expériences
Graine 42. Voir `results/hyperparameter_search.csv`, `results/tuning_before_after.csv`, `results/folds.json` et `results/splits.csv.gz`.

La grille de la régression logistique a été élargie (C et `class_weight`) après une première évaluation sur le test, pour satisfaire l'énoncé. La configuration retenue et les scores de test sont restés les mêmes.
