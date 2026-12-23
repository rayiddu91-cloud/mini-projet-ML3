# Soutenance ML3 – 8 minutes de présentation + 4 minutes de questions

Le texte est une trame à s'approprier; ne pas apprendre mécaniquement les chiffres. Chaque membre doit comprendre le code, les hypothèses et les limites.

## Plan de 8 diapositives (8 minutes)

| Temps | Intervenant | Diapo | Message |
|---|---|---|---|
| 0:00–0:50 | Rayid | 1. Problématique | classer le risque dès la commande |
| 0:50–1:40 | Rayid | 2. Données et audit | 9 tables, 99 441 commandes; cible et périmètre |
| 1:40–2:35 | Rayid | 3. Features et fuite | jointures, agrégations, distances; variables interdites |
| 2:35–4:00 | Rayid | 4. Validation et modèles | temporalité, baseline, 3 familles, 2 GridSearch, AP |
| 4:00–5:10 | Ethan | 5. Résultat final | AP 0,0848 vs 0,0503, rappel faible |
| 5:10–6:10 | Ethan | 6. SHAP global | saisonnalité, délai promis, géographie |
| 6:10–7:15 | Ethan | 7. SHAP local et stabilité | quatre cas, robustesse |
| 7:15–8:00 | Ethan | 8. Limites et conclusion | signal utile, pas d'usage autonome |

## Script oral proposé

### Rayid (4 minutes)

**1. Introduction.** Dans le e-commerce, l'enjeu n'est pas seulement de livrer vite, mais de respecter la date promise au client. Nous avons donc posé la question : peut-on estimer, dès l'achat, le risque qu'une commande ne soit pas livrée avant la fin du jour annoncé ? Il s'agit d'une classification binaire. Nous voulons non seulement mesurer le score, mais comprendre les facteurs associés au risque.

**2. Données.** Nous utilisons le jeu public Olist issu de marketplaces brésiliennes entre 2016 et 2018. Il contient neuf tables, près de 100 000 commandes et plus d'un million de lignes géographiques. Nous avons défini une observation comme une commande, et non un article. Nous distinguons les livraisons à temps de celles enregistrées après l'échéance ou non enregistrées. Les commandes sans contenu de panier ou avec une date incohérente sont exclues. Le développement final comprend 75 443 observations dont 9,8 % positives. C'est une cible déséquilibrée.

**3. Construction.** Pour construire les features, nous avons relié les tables clients, vendeurs, articles, produits et géolocalisation. Nous avons agrégé les articles au niveau commande, puis calculé les distances approximatives à partir des préfixes postaux. Nous avons dédupliqué les données géographiques et calculé la médiane des coordonnées. Nous n'avons pas introduit de source externe pour préserver la reproductibilité. Nous avons interdit les dates de livraison effective, les statuts, la date d'expédition ou encore les avis postérieurs. Le modèle reçoit uniquement les informations supposées disponibles au moment de l'achat.

**4. Protocole.** Nous avons effectué une validation croisée sur trois périodes chronologiques. Nous avons également purgé les observations dont la cible n'était pas encore connue à la date de début de chaque validation. Les transformations ajustables sont encapsulées dans les pipelines. Le test est réservé aux commandes de juin à août 2018. Nous avons choisi l'average precision, car l'accuracy est trompeuse quand la majorité des commandes arrivent à temps. Nous comparons une baseline naïve, une régression logistique, un Naive Bayes gaussien et un gradient boosting. Les deux modèles réglés sont la logistique et le boosting. Les distances sont également comparées par ablation.

### Ethan (4 minutes)

**5. Résultats.** La régression logistique arrive en tête avec une AP moyenne de 0,1445 contre 0,1411 pour le boosting et 0,0909 pour le naïf. L'écart est toutefois faible. Le seuil de décision est choisi sur validation, pas sur le test. L'AP finale vaut 0,0848 contre 0,0503 pour la baseline : le modèle classe mieux les commandes à risque. Mais le rappel est faible : il détecte seulement 124 des 948 positives et génère 961 fausses alertes. La prévalence a diminué de 9,8 % à 5,0 %, ce qui illustre un changement temporel à ne pas sous-estimer.

**6. SHAP global.** L'idée de Shapley : la part d'une variable est ce qu'elle ajoute en moyenne quand elle rejoint les autres. Nous utilisons LinearExplainer, adapté à la logistique, et les contributions sont en log-odds. L'analyse porte sur 500 commandes de validation du pli 3, que le modèle expliqué n'a jamais vues. Le mois, l'État du client et le délai promis dominent. Nous avons comparé avec la permutation : quatre variables sur cinq sont communes, mais le mois y compte beaucoup moins. C'est une variable suspecte, car le modèle a vu à peine plus d'une année. Rien de cela ne prouve une cause.

**7. SHAP local.** Nous avons pris quatre commandes de test : un vrai positif, un faux négatif, un faux positif et un cas au ras du seuil. Pour le vrai positif, le délai court et Rio de Janeiro augmentent le risque. Le faux négatif échappe au modèle : trajet court, même État. Le faux positif est un trajet de plus de 2 200 km, arrivé à temps. Le quatrième cas dépasse le seuil d'un écart infime. Nous avons vérifié que référence plus contributions redonne exactement la sortie. Enfin, deux moitiés de l'échantillon donnent un classement stable : Spearman 0,977 et 9 variables communes sur 10.

**8. Conclusion.** Le modèle apporte une information de classement par rapport au naïf, mais il ne peut pas être utilisé seul comme un système automatique d'alerte. Les données datent de 2016-2018, ne décrivent pas le transporteur et peuvent manquer d'information sur les annulations. Le résultat principal est donc une analyse rigoureuse, reproductible et explicable, pas un score artificiellement optimisé. La prochaine étape serait de recueillir de nouvelles périodes de données pour recalibrer le seuil et tester sa robustesse.

## Questions probables du professeur

- **Pourquoi AP et pas accuracy ?** La prévalence positive n'est que de 5,03 % au test; prédire toujours 0 donne 94,97 % d'accuracy et ne détecte aucun risque. L'AP évalue le classement de la classe minoritaire; la baseline constante a une AP égale à la prévalence du test.
- **Pourquoi une séparation temporelle plutôt qu'aléatoire ?** Pour simuler une prévision future, éviter d'apprendre les conditions logistiques à partir des observations postérieures et détecter les dérives.
- **Pourquoi purger les échéances ?** Un label ne peut être connu qu'à échéance passée. Une commande passée avant la coupure peut avoir une date promise après cette coupure.
- **Pourquoi le statut final est-il exclu ?** Il dépend du résultat à prédire; son utilisation comme feature entraînerait une fuite majeure.
- **Pourquoi exclure les commandes sans panier ?** Les features nécessaires ne sont pas disponibles. Le biais de sélection potentiel est documenté; le résultat porte sur les commandes dont le panier est renseigné.
- **Pourquoi la logistique plutôt que le boosting ?** L'AP moyenne de validation est légèrement supérieure. La différence est faible au regard des écarts-types, nous ne prétendons pas établir une supériorité générale.
- **Pourquoi un seuil de 0,1283 ?** Il maximise F1 sur les prédictions de validation agrégées. Il n'est pas réajusté après évaluation sur le test.
- **Qu'est-ce que SHAP ?** Une décomposition additive de la sortie du modèle par rapport à une référence. Ici les contributions sont en log-odds; la sigmoïde donne la probabilité.
- **Comment avez-vous testé la robustesse ?** Deux moitiés de 250 commandes de validation (Spearman 0,977, 9 variables communes sur 10), puis comparaison avec l'importance par permutation (Spearman 0,70). Cela ne teste pas la stabilité sous réentraînement.
- **Quelle utilité malgré le faible rappel ?** Le modèle classe mieux qu'un score constant, mais doit être considéré comme exploratoire. Une calibration et un seuil adaptés au coût des alertes nécessiteraient de nouvelles données de validation, pas un nouvel ajustement sur ce test.
- **Quels hyperparamètres avez-vous réglés ?** Logistique : C et class_weight, 10 configurations, gain de 0,002 d'AP. Boosting : feuilles, itérations et L2, 8 configurations, gain de 0,013.
- **Pourquoi balanced n'est-il pas retenu ?** L'AP dépend du classement, pas du niveau des probabilités. Repondérer change surtout ce niveau; l'AP n'y gagne pas ici.
- **Pourquoi le rappel est-il si faible ?** Le seuil vient de la validation, où les retards sont plus fréquents. Sur le test d'été, le mois abaisse tous les scores, donc peu de commandes dépassent le seuil.
- **Avez-vous utilisé une IA ?** Oui, ChatGPT et Claude. Les usages sont déclarés dans l'annexe D et dans `docs/declaration_ia_contributions.md`.
