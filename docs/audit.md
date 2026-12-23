# Audit et décisions

## Provenance
Source : Olist, Brazilian E-Commerce Public Dataset, Kaggle, version 2. Licence annoncée CC BY-NC-SA 4.0; projet éducatif non commercial. Archive vérifiée par SHA-256 dans `src/data.py`. Les neuf tables sont auditées automatiquement dans `results/audit.json`.

## Unité d'analyse et cible
La commande (`order_id`) est l'unité. La cible 1 signifie absence de livraison enregistrée à la fin du jour promis. Une commande livrée le même jour est à temps, quel que soit l'horaire. La cible 0 correspond à une livraison enregistrée au plus tard ce jour. Les commandes annulées/non livrées, avec panier documenté et échéance mature, contribuent à la classe 1; ce n'est pas une prédiction du retard conditionnel aux seules commandes livrées. Les cas contradictoires (date antérieure à l'achat ou statut livré sans date) sont exclus.

La population étudiée n'est pas l'intégralité de la clientèle : seules les commandes avec au moins un article renseigné sont modélisées. Une commande sans panier dans la base peut correspondre à un événement opérationnel particulier. Le biais de sélection doit être documenté.

## Qualité
- 99 441 lignes de commandes, clé unique.
- 261 831 doublons exacts dans la géolocalisation : déduplication, restriction à une enveloppe géographique plausible du Brésil et médiane par préfixe postal.
- 112 650 lignes d'articles pour 99 441 commandes : agrégation préalable, pas d'explosion cartésienne.
- 2 965 dates de livraison absentes : distinguer les données ambiguës des non-livraisons plausibles.
- 610 produits sans catégorie; deux lignes sans dimensions/poids. Imputation médiane des numériques et catégorie "inconnu", ajustées sur chaque train.
- La présence des catalogues et leurs caractéristiques historiques est supposée stable au moment de la commande; la source ne fournit pas de versions horodatées des fiches.

## Constats principaux
| Constat | Risque | Décision | Conséquence |
|---|---|---|---|
| 2 965 dates de livraison absentes | confondre non-livraison et défaut de collecte | cible 1 si l'échéance est passée, exclusion si statut livré sans date | 8 lignes ambiguës exclues, bruit résiduel sur la cible |
| 775 commandes sans panier | biais de sélection | exclusion avant modélisation | conclusions limitées aux paniers documentés |
| Colonnes post-achat (statut, expédition, avis) | fuite de cible | liste blanche de variables et test unitaire | score plus bas mais utilisable à l'achat |
| 261 831 doublons de géolocalisation | médianes biaisées, explosion de jointure | déduplication, enveloppe, une ligne par préfixe | nombre de lignes inchangé après jointure |
| Prévalence de 5,1 % à 12,3 % selon le pli | score trop optimiste avec un tirage aléatoire | découpage chronologique avec purge | écarts-types élevés, seuil fragile |
| Fiches et délais sans historique | valeurs modifiées après l'achat | hypothèse de stabilité déclarée | limite non vérifiable |

Le détail chiffré avant/après est dans `journal_transformations.md`.

## Fuite de données
Liste blanche stricte de variables. Jamais de statut final, date réelle, date d'expédition, avis client, date d'approbation, limite d'expédition interne, identifiant brut ou historique qui inclurait des observations futures. Les paiements sont écartés par prudence sur leur horodatage et leur éventuelle modification après la commande. La date estimée est considérée comme celle annoncée au moment de l'achat; source sans journal de versions, hypothèse à discuter.

Pour chaque pli, train : achat et échéance avant sa date de coupure; validation : achat dans la fenêtre et échéance achevée avant sa fin. On sélectionne uniquement des échéances mûres (par une date connue au départ, jamais par la durée réelle de livraison). Test final : achat du 1er juin au 31 août 2018, date promise avant le 1er octobre 2018. La livraison la plus tardive enregistrée dans la source est datée du 17 octobre 2018; la maturité au 1er octobre est une marge conservatrice, pas une garantie de complétude de collecte.

La jointure géographique et le calcul des features n'utilisent pas de statistiques de cible. Le preprocessing ajustable est encapsulé dans les pipelines de validation croisée. Le test est étiqueté seulement après sélection des modèles et du seuil.

## Enrichissement
Pas de source externe : comparabilité, licence et reproductibilité. Enrichissement interne via tables géographiques, distance à vol d'oiseau de Haversine (ce n'est pas une distance routière), puis agrégation par panier. Comparaison de la variante avec/sans distances sur les mêmes plis et avec les mêmes hyperparamètres; sélection sur AP. Le délai estimé est une variable forte mais ne révèle pas la date réelle.

## Limites
Données anciennes, marché brésilien, trois mois de test (juin à août 2018), absence de transporteur et de traces de capacité logistique. Pas de causalité des contributions SHAP. Une classe positive peut inclure des annulations ou des échecs de collecte, et non seulement du retard logistique. La stabilité SHAP est évaluée conditionnellement au modèle final, non à tous les réentraînements possibles.
