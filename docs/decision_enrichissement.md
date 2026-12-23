# Décision d'enrichissement

**Retenu** : trois variables de distance construites à partir des tables géographiques d'Olist.
**Écarté** : météo et jours fériés externes. Ils ajouteraient une source, une licence et des jointures par date et lieu à contrôler.

## Journal
| Élément | Valeur |
|---|---|
| Variables | `distance_mean_km`, `distance_max_km`, `distance_missing_share` |
| Justification | un trajet plus long peut augmenter le risque de retard |
| Formule | Haversine entre médianes des coordonnées par préfixe postal, puis agrégation par commande |
| Source, version | table `geolocation` d'Olist, version 2, récupérée le 8 décembre 2026 |
| Clé de jointure | préfixe postal du client et du vendeur |
| Contrôles | une ligne par préfixe, jointures `many_to_one`, nombre de lignes inchangé |
| Taux de correspondance | clients 99,7 %, vendeurs 99,8 % |
| Disponibilité à la prédiction | oui, adresses connues à l'achat |

## Effet mesuré
Mêmes commandes, mêmes plis, même modèle (logistique, C = 0,03) :

| Version | Pli 1 | Pli 2 | Pli 3 | AP moyenne |
|---|---|---|---|---|
| Sans distances | 0,0752 | 0,1329 | 0,2124 | 0,1402 |
| Avec distances | 0,0772 | 0,1368 | 0,2196 | 0,1445 |

Le gain (+0,0044) est petit mais présent sur chaque pli. Coût : trois colonnes et une jointure géographique, aucune ligne perdue.
