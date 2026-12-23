# Data card – Olist

| Élément | Description |
|---|---|
| Nom | Brazilian E-Commerce Public Dataset by Olist |
| URL | https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce |
| Organisme source | Olist, publié sur Kaggle (compte `olistbr`) |
| Version | 2 |
| Date de récupération | 8 décembre 2026 |
| Licence annoncée | CC BY-NC-SA 4.0, usage non commercial |
| Empreinte SHA-256 | `967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784` |
| Contenu | 9 tables CSV, 99 441 commandes, septembre 2016 à octobre 2018 |

## Usage dans ce projet
- **Observation** : une commande avec au moins un article documenté.
- **Population** : commandes passées sur des places de marché brésiliennes via Olist. Elle ne représente ni tout le e-commerce brésilien, ni le marché actuel.
- **Cible** : 1 si la commande n'est pas livrée à la fin du jour promis, 0 sinon.
- **Moment de prédiction** : l'achat.
- **Variables** : voir `traceability.md`.
- **Effectifs** : 75 443 commandes de développement (9,8 % positives), 18 829 de test (5,0 % positives).

## Limites connues
- 2 965 dates de livraison absentes, sans cause précisée.
- Coordonnées approximatives, par préfixe postal.
- Pas d'historique des fiches produits ni des délais annoncés.
- Pas d'information sur le transporteur.

## Usages déconseillés
Décision automatique sur une commande ou un vendeur, et usage commercial (licence).
