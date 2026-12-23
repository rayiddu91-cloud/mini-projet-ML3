"""Rapport PDF reproductible (8 pages et annexes), construit depuis les résultats mesurés."""
import json, html
from pathlib import Path
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.utils import ImageReader
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import reportlab
FONTDIR=Path(reportlab.__file__).resolve().parent / "fonts"
pdfmetrics.registerFont(TTFont("Vera", str(FONTDIR/"Vera.ttf")))
pdfmetrics.registerFont(TTFont("Vera-Bold", str(FONTDIR/"VeraBd.ttf")))
pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="Vera-Bold", italic="Vera", boldItalic="Vera-Bold")

ROOT=Path(__file__).resolve().parents[1]; R=ROOT/"results"; F=R/"figures"; OUT=ROOT/"report/rapport_olist_ml3.pdf"
def rd(n): return json.loads((R/n).read_text())
a=rd("audit.json"); m=rd("metrics_test.json"); e=rd("enrichment.json"); folds=rd("folds.json")
rob=rd("shap_robustness.json"); cases=rd("shap_cases.json"); meta=rd("run_metadata.json")
cv=pd.read_csv(R/"metrics_cv.csv"); sg=pd.read_csv(R/"shap_global.csv"); subs=pd.read_csv(R/"subgroups.csv")
x_=rd("exclusions.json"); tun=pd.read_csv(R/"tuning_before_after.csv"); hs=pd.read_csv(R/"hyperparameter_search.csv"); vs=pd.read_csv(R/"shap_vs_permutation.csv")
t=m["test"]; b=m["test_baseline"]
W,H=A4
M=47; CW=W-2*M; NAVY=colors.HexColor("#16394C"); TEAL=colors.HexColor("#087D82"); INK=colors.HexColor("#21313A"); MUTED=colors.HexColor("#4B636F"); LINE=colors.HexColor("#D9E4E8"); SOFT=colors.HexColor("#EFF6F5"); RED=colors.HexColor("#A64036")
OUT.parent.mkdir(exist_ok=True)
c=canvas.Canvas(str(OUT),pagesize=A4)
c.setTitle("Olist – Prédiction du non-respect du délai de livraison")
c.setAuthor("Rayid Dissou et Ethan de Freitas")
page=0; y=0
def num(n): return f"{round(float(n)):,}".replace(",","\u00a0")
def dec(v,n=3): return f"{float(v):.{n}f}".replace(".",",")
def pct(v,n=1): return dec(float(v)*100,n)+"\u00a0%"
def label(text,x,yy,size=10,color=MUTED,font="Vera"):
    c.setFont(font,size);c.setFillColor(color);c.drawString(x,yy,str(text))
def start(section,title,subtitle=None):
    global page,y
    page+=1
    c.setFillColor(NAVY); c.rect(0,H-12,W,12,fill=1,stroke=0)
    label("ML3   /   OLIST",M,H-40,10,TEAL,"Vera-Bold")
    c.setFillColor(MUTED);c.setFont("Vera",9);c.drawRightString(W-M,H-40,section.upper())
    c.setStrokeColor(LINE);c.line(M,H-51,W-M,H-51)
    y=H-71
    para(title,size=20,leading=24,color=NAVY,bold=True,space=9)
    if subtitle:para(subtitle,size=10.5,leading=14,color=MUTED,space=12)
def end():
    if y<55: raise RuntimeError(f"Page {page}: débordement à y={y:.1f}")
    c.setStrokeColor(LINE);c.line(M,44,W-M,44)
    label("IA Institut  /  Mini-projet ML3  /  Décembre 2026",M,29,8,MUTED)
    c.setFont("Vera-Bold",9);c.setFillColor(TEAL);c.drawRightString(W-M,29,f"{page:02d} / 08" if page<=8 else f"Annexe {chr(56+page)}")
    c.showPage()
def para(txt,size=10.3,leading=13.8,color=INK,bold=False,space=8):
    global y
    p=Paragraph(txt,ParagraphStyle("p",fontName="Vera-Bold" if bold else "Vera",fontSize=size,leading=leading,textColor=color,alignment=TA_LEFT,allowWidows=0,allowOrphans=0))
    _,h=p.wrap(CW,1000); p.drawOn(c,M,y-h); y-=h+space
def heading(txt):
    global y
    y-=3; para(txt,12.6,16,NAVY,True,5)
def table(rows,widths=None,fontsize=9.3,space=12):
    global y
    st=ParagraphStyle("cell",fontName="Vera",fontSize=fontsize,leading=fontsize+2.6,textColor=INK)
    hs=ParagraphStyle("head",parent=st,fontName="Vera-Bold",textColor=colors.white)
    arr=[[Paragraph(html.escape(str(z)),hs if i==0 else st) for z in row] for i,row in enumerate(rows)]
    tw=widths or [CW/len(rows[0])]*len(rows[0])
    tb=Table(arr,colWidths=tw,hAlign="LEFT")
    tb.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),NAVY),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,SOFT]),("TEXTCOLOR",(0,0),(-1,0),colors.white),("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),("LINEBELOW",(0,-1),(-1,-1),.5,LINE)]))
    _,h=tb.wrap(CW,1000);tb.drawOn(c,M,y-h);y-=h+space
def img(filename,height,width=CW,caption=None):
    global y
    p=F/filename; im=ImageReader(str(p)); iw,ih=im.getSize()
    fac=min(width/iw,height/ih); ww,hh=iw*fac,ih*fac
    c.drawImage(im,M+(CW-ww)/2,y-hh,ww,hh,mask="auto");y-=hh+4
    if caption:para(caption,8.5,11,MUTED,False,9)
def two_images(f1,f2,height=180):
    global y
    for i,f in enumerate((f1,f2)):
        im=ImageReader(str(F/f));iw,ih=im.getSize();w=(CW-8)/2;fac=min(w/iw,height/ih);ww,hh=iw*fac,ih*fac
        c.drawImage(im,M+i*(w+8)+(w-ww)/2,y-hh,ww,hh,mask="auto")
    y-=height+7
def kpis(items):
    global y
    gap=9; boxw=(CW-gap*(len(items)-1))/len(items); h=59
    for i,(big,small) in enumerate(items):
        x=M+i*(boxw+gap);c.setFillColor(SOFT);c.roundRect(x,y-h,boxw,h,7,fill=1,stroke=0)
        label(big,x+10,y-24,18,TEAL,"Vera-Bold");label(small,x+10,y-43,9,MUTED)
    y-=h+12
def callout(txt):
    global y
    p=Paragraph(txt,ParagraphStyle("call",fontName="Vera",fontSize=10.5,leading=14,textColor=NAVY))
    _,h=p.wrap(CW-24,1000);c.setFillColor(SOFT);c.roundRect(M,y-h-20,CW,h+20,5,fill=1,stroke=0)
    c.setFillColor(TEAL);c.rect(M,y-h-20,4,h+20,fill=1,stroke=0)
    p.drawOn(c,M+12,y-h-10);y-=h+30

def case_text(k):
    x=k["context"]; up=[z["feature"] for z in k["top_contributions"] if z["shap"]>0][:2]; dn=[z["feature"] for z in k["top_contributions"] if z["shap"]<0][:2]
    return up,dn
CASE={"VP":"Vrai positif","FN":"Faux négatif","FP":"Faux positif","SEUIL":"Proche du seuil"}
def sg_(v,n=3): return ("+" if v>0 else "")+dec(v,n)
bya={r.model:r for r in tun.itertuples()}; LR=bya["Régression logistique"]; GB=bya["Gradient boosting"]

start("01 • cadrage","Prédire le non-respect du délai de livraison en e-commerce")
para("Rayid Dissou &amp; Ethan de Freitas",11.5,16,NAVY,True)
para("IA Institut • B2 • Mini-projet final ML3 • rendu du 23 décembre 2026",10,14,MUTED)
heading("Résumé")
para("Les retards et les non-livraisons affectent la satisfaction client et l'organisation des opérations. Cette étude évalue la possibilité d'identifier les commandes à risque à partir des informations disponibles au moment de l'achat, à l'aide de la base publique Olist (Brésil, 2016-2018). Le protocole compare une référence naïve et trois familles de modèles, en validation chronologique, puis explique le modèle sélectionné avec SHAP.")
kpis([(num(a["orders_unique"]),"Commandes brutes"),(num(m["n_train"]),"Développement"),(num(m["n_test"]),"Test final")])
heading("Problématique")
callout("<b>Peut-on classer de manière utile les commandes selon leur risque de ne pas être livrées avant la fin du jour annoncé, sans utiliser d'information postérieure à la commande ?</b>")
heading("Usage visé et moment de prédiction")
para("La prédiction est faite à la validation de la commande. Elle s'adresserait à une équipe logistique ou de relation client, pour choisir quelles commandes surveiller en premier ou quels clients prévenir. La capacité de suivi étant limitée, la qualité du classement compte plus que l'exactitude globale : la métrique principale, fixée avant l'optimisation, est l'average precision (AP).")
heading("Résultat principal")
para(f"La {m['selected_model'].lower()} est sélectionnée par validation croisée sur les données de développement. Sur le test final, son AP atteint <b>{dec(t['average_precision'],4)}</b>, contre {dec(b['average_precision'],4)} pour la référence naïve, soit un facteur {dec(t['average_precision']/b['average_precision'],2)}. Toutefois, au seuil retenu avant le test, le rappel n'est que de {pct(t['recall'])}. Le modèle offre un signal de classement, mais reste insuffisant comme système automatique d'alerte unique.")
heading("Plan de l'étude")
para("2. Audit et cible • 3. Construction des données et protocole • 4. Comparaison et optimisation • 5. Évaluation et erreurs • 6. SHAP global • 7. Dépendance et cas individuels • 8. Limites et conclusion • Annexes A à D.",10,14)
end()

start("02 • audit","Source, qualité et cible","Données réelles, unité d'analyse : une commande.")
para("La source est le jeu Brazilian E-Commerce Public Dataset by Olist [1], version 2, récupéré le 8 décembre 2026 sous licence annoncée CC BY-NC-SA 4.0 [2]. L'archive est vérifiée par empreinte SHA-256.")
rows=[["Table","Observations","Constat principal"]]
notes={"orders":f"Clé unique, {num(a['raw_tables']['orders']['missing']['order_delivered_customer_date'])} dates de livraison absentes","customers":"Clé client unique par commande","order_items":"Plusieurs articles possibles par commande","geolocation":f"{num(a['raw_tables']['geolocation']['exact_duplicates'])} lignes identiques","products":f"{a['raw_tables']['products']['missing']['product_category_name']} catégories absentes","sellers":"Coordonnées approximatives par code postal","order_payments":"Non retenue : temporalité du paiement","order_reviews":"Non retenue : information post-achat"}
for key in notes: rows.append([key,num(a["raw_tables"][key]["rows"]),notes[key]])
table(rows,[125,84,CW-209],8.5,8)
heading("Définition et périmètre")
para("La cible vaut 1 lorsque la livraison enregistrée est postérieure au jour promis ou qu'aucune livraison n'est enregistrée alors que l'échéance est passée; elle vaut 0 sinon. Une commande livrée le jour prévu est à temps. Les commandes livrées sans date et les dates contradictoires sont ambiguës, donc exclues.",space=6)
table([["Étape","Lignes retirées","Lignes restantes"],["Commandes brutes","–",num(x_["orders_raw"])],["Sans panier documenté",num(x_["orders_without_items"]),num(x_["orders_eligible"])],["Hors fenêtres temporelles",num(x_["outside_windows"]),num(x_["development_pre_label"]+x_["test_pre_label"])],["Cible ambiguë",f"{x_['development_ambiguous']+x_['test_ambiguous']} ({x_['development_ambiguous']} dév., {x_['test_ambiguous']} test)",f"{num(x_['development_final']+x_['test_final'])} ({num(x_['development_final'])} + {num(x_['test_final'])})"]],[190,140,CW-330],8.5,8)
img("target_distribution.png",120,caption=f"Figure 1. Répartition du développement : {num(a['development_positive'])} positives sur {num(a['development_rows'])} ({pct(a['development_prevalence'])}).")
para("Une absence de livraison enregistrée peut refléter un défaut de collecte. La cible inclut les annulations éligibles : elle ne représente pas uniquement le retard. Les six constats d'audit (risque, décision, conséquence) figurent en annexe A.",9.2,12,MUTED)
end()

start("03 • méthodologie","Features et séparation temporelle","Un protocole qui respecte le moment de la prédiction.")
heading("Construction de la matrice de données")
para("Les articles sont enrichis à partir des produits, des vendeurs, des clients et de la géolocalisation. Les jointures sont validées many-to-one, puis chaque panier est agrégé en une ligne. Les coordonnées sont dédupliquées, filtrées géographiquement et agrégées par médiane du préfixe postal; la distance à vol d'oiseau est calculée avec Haversine.")
table([["Groupe","Exemples"],["Commande","Délai promis, mois cyclique, jour, heure"],["Panier","Quantités, prix, fret, poids, volume, nombre de vendeurs"],["Contexte","Catégorie principale, États du client/vendeur, part intra-État"],["Géographie","Distance moyenne / maximale, part inconnue"]],[126,CW-126])
heading("Décision d'enrichissement")
para(f"Piste retenue : des distances calculées à partir des tables géographiques d'Olist (préfixes appariés : {pct(x_['customer_zip_match_rate'],1)} des clients, {pct(x_['seller_zip_match_rate'],1)} des vendeurs). À plis et modèle identiques, l'AP passe de {dec(e['ap_without_distances'],4)} à {dec(e['ap_with_distances'],4)} ({sg_(e['ap_with_distances']-e['ap_without_distances'],4)}), avec un gain sur chacun des trois plis et sans perte de lignes. Piste écartée : météo et jours fériés externes, pour préserver la traçabilité et la simplicité de reproduction.")
heading("Validation chronologique avec maturité de la cible")
table([["Pli","Entraînement","Validation","Prévalence val."]]+[[str(i["fold"]),num(i["train_n"]),num(i["validation_n"]),pct(i["validation_prevalence"])] for i in folds],[60,135,135,CW-330])
para("Les fenêtres sont expansives. Une commande d'entraînement n'est utilisée que si son échéance précède le début de la validation, et les échéances de validation sont mûres avant la fin de leur fenêtre. Le test est formé des commandes de juin à août 2018 dont le délai annoncé est antérieur au 1er octobre 2018. Imputation, indicateurs, standardisation et one-hot sont ajustés dans chaque pli par un Pipeline. L'affectation de chaque commande est conservée dans results/splits.csv.gz.")
callout("<b>Protection contre la fuite :</b> ni statut final, ni date réelle, ni expédition, ni avis, ni date d'approbation, ni identifiants bruts parmi les variables. Hypothèse : délai annoncé et fiches catalogue reflètent l'état au moment de l'achat.")
end()

start("04 • modèles","Comparaison et recherche d'hyperparamètres","Métrique principale : average precision (AP).")
para("Avec une classe positive minoritaire, l'accuracy favorise une prédiction toujours négative. L'AP résume la courbe précision-rappel et valorise le classement correct des cas rares.",space=6)
table([["Modèle","Principe et adéquation"],["Baseline naïve","Score constant égal à la prévalence du train (DummyClassifier, prior) : plancher d'AP."],["Régression logistique","Somme pondérée des variables convertie en probabilité. Rapide et lisible, mais sans interactions."],["Naive Bayes gaussien","Règle de Bayes avec variables supposées indépendantes et gaussiennes : hypothèse violée ici (prix et distances corrélés)."],["Gradient boosting","Arbres ajoutés un à un pour corriger les erreurs précédentes : capte seuils et interactions."]],[128,CW-128],8.6,8)
rows=[["Modèle","AP moyenne","Écart-type","ROC-AUC moy."]]+[[r.model,dec(r.mean_ap,4),dec(r.std_ap,4),dec(r.mean_roc_auc,4)] for r in cv.itertuples()]
table(rows,[184,107,95,CW-386],8.8,8)
heading("Optimisation")
bl=json.loads(LR.best_parameters); bg=json.loads(GB.best_parameters)
para(f"Deux GridSearchCV, guidés par l'AP sur les mêmes plis. <b>Logistique</b> ({LR.n_configurations} configurations) : C de 0,003 à 3, échelle quasi logarithmique autour du défaut 1 pour tester une régularisation plus ou moins forte; class_weight aucun ou balanced, car la cible est rare. <b>Boosting</b> ({GB.n_configurations} configurations, taux d'apprentissage 0,08) : 15 ou 31 feuilles, 100 ou 160 itérations, L2 0 ou 1, pour doser complexité et surapprentissage. Retenus : C={str(bl['model__C']).replace('.',',')}, class_weight={'aucun' if bl['model__class_weight'] is None else bl['model__class_weight']}; {bg['model__max_leaf_nodes']} feuilles, {bg['model__max_iter']} itérations, L2={int(bg['model__l2_regularization'])}.",space=7)
table([["Modèle","AP par défaut","AP réglée","Gain","Temps d'ajustement"]]+[[r.model,dec(r.ap_default,4),dec(r.ap_tuned,4),sg_(r.delta,4),dec(r.search_fit_time_s,0)+" s"] for r in tun.itertuples()],[150,90,80,70,CW-390],8.8,8)
para("Le réglage apporte peu à la logistique et davantage au boosting, dont la version par défaut, plus complexe, généralise moins bien. Le meilleur score de recherche sert à sélectionner, pas à estimer la généralisation.",space=7)
heading("Sélection")
para("L'écart logistique/boosting est faible face à la variabilité des plis : le choix applique la métrique convenue et ne prouve pas une supériorité universelle. Le seuil est fixé sur les prédictions de validation agrégées, en maximisant le F1. Le détail des configurations figure en annexe B.")
end()

start("05 • évaluation","Évaluation finale et analyse des erreurs","Un résultat utile pour le classement, mais une alerte encore fragile.")
kpis([(dec(t["average_precision"],4),"AP du modèle"),(dec(b["average_precision"],4),"AP naïve"),(dec(t["roc_auc"],3),"ROC-AUC")])
rows=[["Métrique","Modèle retenu","Naïf"],["Log-loss / Brier",dec(t["log_loss"],4)+" / "+dec(t["brier"],4),dec(b["log_loss"],4)+" / "+dec(b["brier"],4)],["Accuracy",pct(t["accuracy"]),pct(b["accuracy"])],["Balanced accuracy",dec(t["balanced_accuracy"],3),dec(b["balanced_accuracy"],3)],["Macro-F1",dec(t["macro_f1"],3),dec(b["macro_f1"],3)]]
for lab,s in [("Hors délai (1) : précision / rappel / F1",""),("À temps (0) : précision / rappel / F1","_class0")]:
    rows.append([lab]+[f"{pct(q['precision'+s])} / {pct(q['recall'+s])} / {dec(q['f1'+s],3)}" for q in (t,b)])
table(rows,[215,(CW-215)/2,(CW-215)/2],8.8)
two_images("test_pr.png","confusion.png",146)
para(f"Figures 2-3. Courbe précision-rappel et matrice de confusion (seuil {pct(m['threshold'],2)} choisi sur validation).",8.7,11,MUTED)
heading("Interprétation")
S=lambda s:subs[(subs.feature=="customer_state")&(subs.group==s)].iloc[0]
para(f"Le test contient {num(m['test_positive'])} positives sur {num(m['n_test'])}, soit {pct(m['test_prevalence'],2)}, contre {pct(m['train_prevalence'],2)} dans le développement. {num(t['tp'])} sont détectées, {num(t['fn'])} manquées; {num(t['fp'])} alertes sont injustifiées. L'accuracy est plus faible que celle de la baseline, ce qui était attendu en privilégiant la recherche des cas rares.")
para(f"Les erreurs ne sont pas réparties uniformément. São Paulo ({num(S('SP').n)} commandes) a un taux de faux négatifs de {pct(S('SP').false_negative_rate)}, le Minas Gerais ({num(S('MG').n)}) de {pct(S('MG').false_negative_rate)}, contre {pct(S('RJ').false_negative_rate)} à Rio de Janeiro ({num(S('RJ').n)}). Un seuil unique revient donc presque à ne jamais alerter dans les États dont les scores sont bas. Lecture descriptive, sans causalité.")
para("Note de transparence : la grille logistique a été élargie (C et class_weight) après une première évaluation sur le test, pour satisfaire l'énoncé. La configuration retenue est restée la même et les scores de test sont inchangés.",9.2,12,MUTED)
end()

start("06 • SHAP global","Quels facteurs expliquent le modèle ?","Analyse sur la validation du pli 3, avec un modèle qui ne l'a jamais vue.")
para("<b>L'idée de Shapley.</b> Les variables sont vues comme des joueurs qui produisent ensemble un score. La part d'une variable est ce qu'elle ajoute quand elle rejoint un groupe, moyennée sur tous les groupes possibles. On obtient : score = valeur de référence + somme des contributions.",space=6)
para("<b>En pratique.</b> LinearExplainer [3] est exact pour un modèle linéaire à variables supposées indépendantes : contribution = coefficient × (valeur – moyenne du fond). Le score expliqué est le log-odds de la classe 1 (hors délai). Le fond compte 100 commandes tirées du train (graine 42) et l'analyse porte sur 500 commandes de validation. Les colonnes one-hot d'une même variable sont regroupées par somme signée.",space=8)
tt=vs.head(7)
table([["Variable d'origine","Moyenne |SHAP| (log-odds)","Baisse d'AP par permutation"]]+[[r.feature,dec(r.mean_abs_shap_grouped,3),sg_(r.permutation_ap_mean,4)] for r in tt.itertuples()],[170,150,CW-320],8.6,8)
img("shap_beeswarm.png",190,caption="Figure 4. Contributions individuelles sur 500 commandes de validation; pour une colonne one-hot, une valeur élevée signifie que la catégorie est présente.")
heading("Interprétation et robustesse")
para(f"<b>Accord.</b> Sur deux moitiés disjointes de 250 commandes, Spearman = {dec(rob['spearman_active_features'],3)} et {rob['top10_overlap']} variables sur 10 sont communes. SHAP et permutation partagent {len(rob['top5_shap_permutation_common'])} variables sur 5 en tête (Spearman = {dec(rob['spearman_shap_permutation'],2)}).",space=6)
sin=vs[vs.feature=="purchase_month_sin"].iloc[0]; cosv=vs[vs.feature=="purchase_month_cos"].iloc[0]; st=vs[vs.feature=="customer_state"].iloc[0]
para(f"<b>Divergence.</b> Le mois (cosinus) domine selon SHAP, mais le permuter coûte peu ({sg_(cosv.permutation_ap_mean,4)}), et permuter le sinus améliore même l'AP ({sg_(-sin.permutation_ap_mean,4)}). L'État du client est la variable la plus utile au classement ({sg_(st.permutation_ap_mean,4)}). Le mois est une variable suspecte : le train du pli 3 couvre à peine plus d'une année, donc la saison y sert de proxy à la période.")
end()

start("07 • SHAP local","Dépendance et cas individuels","Cas de test après gel du modèle : score médian de chaque catégorie, puis cas le plus proche du seuil. Waterfalls en annexe C.")
img("shap_dependence.png",116,caption="Figure 5. Contribution du délai promis (validation, pli 3). La relation est une droite car le modèle est linéaire : plus le délai annoncé est court, plus le score augmente.")
heading("Quatre commandes réelles")
rows=[["Cas","Score","Cible / préd.","Contexte","Trois contributions principales"]]
for k in cases:
    x=k["context"]; rows.append([CASE[k["case"]],pct(k["probability"],2),f"{k['target']} / {k['prediction']}",f"{x['main_seller_state']} vers {x['customer_state']}, {num(x['distance_mean_km'])} km, {x['promised_days']} j promis, {dec(x['total_price'],2)} BRL"," ; ".join(f"{z['feature']} {sg_(z['shap'],2)}" for z in k["top_contributions"][:3])])
table(rows,[74,48,52,142,CW-316],8.2,8)
for k in cases:
    up,dn=case_text(k)
    tail={"VP":"Le risque est signalé à raison, malgré la saison qui l'abaisse.","FN":"Le retard échappe au modèle : trajet et saison jugés sûrs. Il manque sans doute une cause absente des données, comme le transporteur.","FP":"Le profil lointain est jugé risqué, mais la commande arrive à temps.","SEUIL":f"À {dec(abs(k['probability']-m['threshold'])*100,4)} point de pourcentage du seuil, l'alerte tient à presque rien : un écart infime inverserait la décision."}[k["case"]]
    para(f"<b>{CASE[k['case']]}.</b> Hausse : {', '.join(up)}. Baisse : {', '.join(dn)}. {tail}",9.7,12.8,INK,False,5)
k=cases[0]; assert max(z['residual_log_odds'] for z in cases)<1e-12
callout(f"<b>Vérification numérique (vrai positif), en log-odds :</b> référence {dec(k['base_value'],4)} + contributions {sg_(k['sum_shap'],4)} = {dec(k['base_value']+k['sum_shap'],4)}; sortie du modèle {dec(k['model_log_odds'],4)}; écart résiduel inférieur à 1e-12, soit {pct(k['reconstructed_probability'],2)} en probabilité.")
para("Les quatre commandes, passées de juin à août, reçoivent une contribution négative du mois. Cet abaissement général des scores aide à comprendre le faible rappel au seuil fixé sur la validation.",9.7,12.8)
end()

start("08 • discussion","Limites, conclusion et traçabilité","Le score n'est pas le seul critère de réussite.")
heading("Limites")
para("<b>1. Validité de la cible.</b> Un statut sans livraison enregistrée peut être lié à une annulation ou à une absence de suivi. L'exclusion des paniers non documentés crée un périmètre spécifique. Le délai annoncé est supposé celui de l'achat.")
para("<b>2. Dérive et représentativité.</b> Le marché brésilien de 2016-2018 diffère du marché actuel. La prévalence positive chute du développement au test et varie fortement entre les plis : la stabilité temporelle est un enjeu central.")
para("<b>3. Limites du modèle.</b> Le modèle linéaire ne capte pas les interactions et manque de variables logistiques (transporteur, capacité, météo). Le seuil optimisé sur la validation manque la majorité des retards du test. Le recalibrer sur une nouvelle période serait préférable à tout ajustement après observation du test.")
para("<b>4. Limites de l'explicabilité.</b> SHAP explique le score appris et non les causes du retard. Des variables corrélées (distances moyenne et maximale, État et délai) se partagent l'attribution, et un autre fond de référence déplacerait les contributions.")
heading("Conclusion")
para(f"La réponse est nuancée : le modèle classe les commandes à risque mieux que le hasard (AP {dec(t['average_precision'],4)} contre {dec(b['average_precision'],4)}), mais sa qualité ne suffit pas pour une décision autonome. Pistes réalistes : seuil par État ou selon la capacité de suivi, plusieurs années de données pour distinguer saison et tendance, ajout du transporteur.")
heading("Reproductibilité, outils et contributions")
para(f"Python {meta['python']}, scikit-learn {meta['packages']['scikit-learn']}, SHAP {meta['packages']['shap']}; graine 42. Le dépôt fournit scripts, dépendances, audit, journaux, résultats et tests unitaires. Les données brutes ne sont pas redistribuées. L'usage d'assistants IA (ChatGPT, Claude) et la répartition du travail sont déclarés en annexe D.")
heading("Références")
para('[1] Olist (2018). Brazilian E-Commerce Public Dataset by Olist. Kaggle. <link href="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce" color="#087D82">kaggle.com/datasets/olistbr/brazilian-ecommerce</link> (consulté le 8 décembre 2026).',9.2,12)
para('[2] Creative Commons. Attribution-NonCommercial-ShareAlike 4.0 International. <link href="https://creativecommons.org/licenses/by-nc-sa/4.0/" color="#087D82">creativecommons.org/licenses/by-nc-sa/4.0/</link>.',9.2,12)
para('[3] Lundberg, S. M., &amp; Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems, 30. <link href="https://arxiv.org/abs/1705.07874" color="#087D82">arXiv:1705.07874</link>.',9.2,12)
end()
assert page==8

start("Annexe A","Constats d'audit et nettoyage")
table([["Constat","Risque","Décision","Conséquence"],
["Dates de livraison absentes ("+num(a['raw_tables']['orders']['missing']['order_delivered_customer_date'])+")","Confondre non-livraison et défaut de collecte","Cible 1 si échéance passée; exclusion si statut livré sans date",""+str(x_['development_ambiguous']+x_['test_ambiguous'])+" lignes ambiguës exclues; bruit résiduel sur la cible"],
["Commandes sans panier ("+num(x_['orders_without_items'])+")","Biais de sélection","Exclusion avant modélisation","Conclusions limitées aux paniers documentés"],
["Colonnes post-achat (statut, expédition, avis)","Fuite de cible","Liste blanche de variables et test unitaire","Score plus bas, mais utilisable à l'achat"],
["Doublons de géolocalisation ("+num(a['raw_tables']['geolocation']['exact_duplicates'])+")","Médianes biaisées, explosion de jointure","Déduplication, enveloppe Brésil, une ligne par préfixe","Jointures sans changement du nombre de lignes"],
["Prévalence variable (5,1 % à 12,3 % selon le pli)","Score trop optimiste avec un tirage aléatoire","Découpage chronologique avec purge","Écarts-types élevés, seuil fragile"],
["Fiches produits et délais sans historique","Valeurs modifiées après l'achat","Hypothèse de stabilité déclarée","Limite non vérifiable avec cette source"]],[118,112,138,CW-368],8.3)
heading("Contrôles avant et après nettoyage")
table([["Contrôle","Avant","Après"],["Lignes de géolocalisation",num(x_["geo_raw"]),f"{num(x_['geo_after_dedup'])} sans doublon, {num(x_['geo_after_envelope'])} dans l'enveloppe, {num(x_['geo_prefixes'])} préfixes"],["Commandes",num(x_["orders_raw"]),f"{num(x_['development_final'])} développement et {num(x_['test_final'])} test"],["Catégorie produit manquante",f"{a['raw_tables']['products']['missing']['product_category_name']} produits",f"{num(a['development_feature_missing']['main_category'])} commandes de développement, codées inconnu"],["Distance manquante","–",f"{a['development_feature_missing']['distance_mean_km']} commandes de développement, imputées par la médiane du train"],["Prix nuls ou négatifs",str(x_["price_non_positive"]),"Aucune correction"],["Fret nul",str(x_["freight_zero"])+" articles","Conservés : livraison gratuite plausible"],["Poids produit nul",str(x_["product_weight_zero"])+" produits","Conservés : effet négligeable, anomalie signalée"]],[145,95,CW-240],8.5)
end()

start("Annexe B","Recherche d'hyperparamètres","AP moyenne, écart-type entre plis et temps moyen d'ajustement par pli.")
def fmt(p): return ", ".join(f"{k.replace('model__','')}={'aucun' if v is None else str(v).replace('.',',')}" for k,v in json.loads(p).items())
table([["Modèle","Paramètres","AP","Écart-type","Temps"]]+[[r.model.replace("Régression ","").capitalize(),fmt(r.params),dec(r.mean_ap,4),dec(r.std_ap,4),dec(r.mean_fit_time_s,2)+" s"] for r in hs.sort_values(["model","rank"],ascending=[False,True]).itertuples()],[92,CW-272,56,66,58],7.8)
img("cv_comparison.png",150,caption="Figure B1. AP moyenne et écart-type sur les trois plis; cette dispersion n'est pas un intervalle de confiance.")
end()

start("Annexe C","Waterfalls et importance globale")
for i in (0,2):
    two_images(f"shap_case_{i+1}.png",f"shap_case_{i+2}.png",175)
    para(f"Figures C{i+1}-C{i+2}. {CASE[cases[i]['case']]} (gauche) et {CASE[cases[i+1]['case']].lower()} (droite), en log-odds.",8.5,11,MUTED)
img("shap_global.png",215,caption="Figure C5. Moyenne des valeurs absolues SHAP par colonne transformée, 500 commandes de validation du pli 3.")
end()

start("Annexe D","Assistants IA et répartition du travail")
heading("Déclaration d'usage d'assistants IA")
table([["Outil","Usage"],["ChatGPT (OpenAI)","Aide à l'écriture du code du projet."],["Claude (Anthropic)","Relecture par rapport à l'énoncé, puis compléments : grille logistique élargie, comparaison avant/après réglage, métriques par classe, SHAP sur validation, cas proche du seuil, fiches de données, mise à jour de ce rapport et de la trame de soutenance."]],[130,CW-130],9)
para("Le binôme reste responsable des calculs, du code et des explications.")
heading("Répartition des responsabilités")
table([["Membre","Parties dont il est référent"],["Rayid Dissou","Cadrage, audit et cible, construction des variables, protocole temporel, modèles et réglage (sections 1 à 4)."],["Ethan de Freitas","Évaluation et erreurs, SHAP global et local, robustesse, limites et conclusion (sections 5 à 8)."]],[130,CW-130],9)
para("Chaque membre doit pouvoir expliquer l'ensemble du code, les choix de validation et une prédiction SHAP.")
end()
c.save()
print("PDF généré :",OUT)
