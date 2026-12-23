# Traçabilité des données et des variables

Source unique : https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
Licence annoncée : https://creativecommons.org/licenses/by-nc-sa/4.0/
Archive originale, SHA-256 : `967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784`.

## Jointures et agrégations

| Table | Clé | Traitement | Utilisation |
|---|---|---|---|
| orders | order_id | dates et identification client | achat, délai promis, cible exclusivement |
| customers | customer_id | jointure many-to-one | État, préfixe postal |
| order_items | order_id, order_item_id | enrichissement produit/vendeur puis agrégation | prix, quantité, fret, distance |
| sellers | seller_id | jointure many-to-one | État, préfixe postal |
| products | product_id | jointure many-to-one | catégorie, poids, dimensions et fiche |
| geolocation | préfixe postal | doublons supprimés, enveloppe lat/lon, médianes | coordonnées approximatives |
| order_payments | order_id | audit uniquement | exclue par prudence |
| order_reviews | order_id | audit uniquement | exclue, post-achat |
| category_name_translation | category | audit uniquement | non indispensable |

## Dictionnaire des features

| Feature(s) | Source | Transformation |
|---|---|---|
| promised_days | orders | délai en jours calendaires, échéance - date d'achat |
| purchase_month_sin/cos | orders | encodage cyclique du mois |
| purchase_weekday, purchase_hour | orders | jour de semaine et heure locale du timestamp source |
| item_count, product_count, seller_count | items | nb lignes, produits distincts, vendeurs distincts par commande |
| total_price, mean_item_price, max_item_price | items | agrégats de prix (BRL) |
| total_freight, freight_price_ratio | items | somme du fret (BRL), fret/prix si prix non nul |
| total_weight_g, total_volume_cm3 | items/products | sommes de poids et volume brut des articles |
| mean_product_photos, mean_description_len | products | moyennes des champs catalogue |
| customer_state, main_seller_state | customers/sellers | État du client, État du premier vendeur selon order_item_id |
| main_category | products | catégorie du premier article |
| same_state_share | customers/sellers | proportion d'articles dont vendeur et client dans le même État |
| distance_mean_km, distance_max_km | geo | Haversine entre centroïdes approximatifs de préfixes, agrégés par article |
| distance_missing_share | geo | proportion de distances inconnues par commande |

Cible : `target = 1` si absence de livraison enregistrée ou jour réel strictement après échéance; `0` sinon. Elle n'est jamais une feature.

Imputation, indicateurs de valeurs manquantes, standardisation, one-hot et rare categories (<100 occurrences dans le train du pli) sont ajustés dans le pipeline. Les catégories inconnues au test sont ignorées par OneHotEncoder. Le regroupement par préfixes est une transformation statique de la table de géolocalisation (pas d'information d'issue). Les variables de fiche produit et délais annoncés peuvent avoir été mises à jour dans la source, sans horodatage disponible.

## Reproductibilité
Graine 42; dates de coupure codées dans `src/data.py`; métriques, plis, résultats de GridSearch, hyperparamètres et version logicielle dans `results/`. Les métriques sont calculées sur probabilités et, pour les métriques de décision, sur seuil F1 déterminé sur validation seulement. Les données brutes sont exclues du dépôt et vérifiées par empreinte.
