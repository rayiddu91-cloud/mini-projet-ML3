"""Audit → CV temporelle → sélection → test final → SHAP."""
import os
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("MKL_NUM_THREADS","2")
import argparse, json, warnings, time, platform, importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.base import clone
from sklearn.metrics import (average_precision_score,roc_auc_score,log_loss,brier_score_loss,
    precision_score,recall_score,f1_score,accuracy_score,balanced_accuracy_score,confusion_matrix,precision_recall_curve,roc_curve)
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr
import joblib
from .data import *

COLORS=["#167c80","#2d526e","#ab6836","#8c96a1"]
def dump(p,data):
    Path(p).write_text(json.dumps(data,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
def prep(features):
    cat=[c for c in features if c in CATEGORICAL]; num=[c for c in features if c not in cat]
    return ColumnTransformer([
        ("num",Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler())]),num),
        ("cat",Pipeline([("impute",SimpleImputer(strategy="constant",fill_value="inconnu")),("onehot",OneHotEncoder(handle_unknown="ignore",min_frequency=100,sparse_output=False))]),cat),
    ],sparse_threshold=0,verbose_feature_names_out=False)
def pipeline(model,feature_columns): return Pipeline([("prep",prep(feature_columns)),("model",model)])
def metrics(y,p,thr):
    pred=(p>=thr).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"average_precision":float(average_precision_score(y,p)),"roc_auc":float(roc_auc_score(y,p)),
            "log_loss":float(log_loss(y,p,labels=[0,1])),"brier":float(brier_score_loss(y,p)),
            "accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),
            "precision_class0":float(precision_score(y,pred,pos_label=0,zero_division=0)),
            "recall_class0":float(recall_score(y,pred,pos_label=0,zero_division=0)),"f1_class0":float(f1_score(y,pred,pos_label=0,zero_division=0)),
            "macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
def choose_threshold(y,p):
    pr,re,t=precision_recall_curve(y,p)
    f=np.divide(2*pr[:-1]*re[:-1],pr[:-1]+re[:-1],out=np.zeros_like(t),where=(pr[:-1]+re[:-1])>0)
    return float(t[np.argmax(f)])
def plot_save(fig,path):
    fig.tight_layout(); fig.savefig(path,dpi=160,bbox_inches="tight",facecolor="white"); plt.close(fig)

def original_name(col):
    """Variable d'origine d'une colonne transformée (one-hot, indicateur de manquant)."""
    for c in CATEGORICAL:
        if col.startswith(c+"_"): return c
    return col.replace("missingindicator_","")

def make_explainer(model,train,features):
    """Explainer et fond de 100 lignes tirées du train du modèle expliqué (graine 42)."""
    import shap
    pp=model.named_steps["prep"]; estimator=model.named_steps["model"]
    names=pp.get_feature_names_out()
    background=pp.transform(train[features].sample(n=min(100,len(train)),random_state=SEED))
    if isinstance(estimator,LogisticRegression): exp=shap.LinearExplainer(estimator,background)
    elif isinstance(estimator,HistGradientBoostingClassifier): exp=shap.TreeExplainer(estimator,background,feature_perturbation="interventional",model_output="raw")
    else: raise NotImplementedError("Explainer log-odds non prévu pour ce modèle")
    def compute(rows):
        arr=pp.transform(rows[features]); r=exp(arr)
        raw=arr.copy(); scaler=pp.named_transformers_["num"].named_steps["scale"]; nn=len(scaler.mean_)
        raw[:,:nn]=raw[:,:nn]*scaler.scale_+scaler.mean_   # libellés dans l'unité d'origine
        return shap.Explanation(values=r.values,base_values=r.base_values,data=raw,feature_names=names)
    return compute,names

def explain_global(model,train,valid,y_valid,features,out):
    """SHAP global sur la VALIDATION du pli 3, avec le pipeline ajusté sur le seul train du pli 3."""
    import shap
    compute,names=make_explainer(model,train,features)
    rng=np.random.default_rng(SEED)
    rows=valid.iloc[rng.choice(len(valid),size=min(500,len(valid)),replace=False)]
    sv=compute(rows); V=np.asarray(sv.values); half=len(rows)//2
    imp=np.abs(V).mean(axis=0); ix=np.argsort(imp)[::-1]
    pd.DataFrame({"feature":names[ix],"mean_abs_shap":imp[ix]}).to_csv(out/"shap_global.csv",index=False)
    # Regroupement : somme SIGNÉE des colonnes d'une même variable, puis moyenne des valeurs absolues.
    owner=np.array([original_name(n) for n in names])
    grouped=pd.Series({f:float(np.abs(V[:,owner==f].sum(axis=1)).mean()) for f in features})
    pi=permutation_importance(model,valid[features],y_valid,scoring="average_precision",n_repeats=5,random_state=SEED,n_jobs=1)
    table=pd.DataFrame({"feature":features,"mean_abs_shap_grouped":grouped.loc[features].to_numpy(),"permutation_ap_mean":pi.importances_mean,"permutation_ap_std":pi.importances_std}).sort_values("mean_abs_shap_grouped",ascending=False)
    table.to_csv(out/"shap_vs_permutation.csv",index=False)
    a=np.abs(V[:half]).mean(axis=0); b=np.abs(V[half:]).mean(axis=0); active=(a>1e-10)|(b>1e-10)
    top=lambda v:set(np.argsort(v)[-10:])
    ts=set(table.feature.head(5)); tp=set(table.sort_values("permutation_ap_mean",ascending=False).feature.head(5))
    stability={"unit":"log-odds","sample":"validation du pli 3, modèle ajusté sur le train du pli 3","n_global":len(rows),"n_subset_a":half,"n_subset_b":len(rows)-half,
        "spearman_active_features":float(spearmanr(a[active],b[active]).statistic),"top10_overlap":len(top(a)&top(b)),"background_n":min(100,len(train)),
        "spearman_shap_permutation":float(spearmanr(table.mean_abs_shap_grouped,table.permutation_ap_mean).statistic),
        "top5_shap_permutation_common":sorted(ts&tp),"top5_shap_only":sorted(ts-tp),"top5_permutation_only":sorted(tp-ts)}
    dump(out/"shap_robustness.json",stability)
    shap.plots.beeswarm(sv,max_display=12,show=False,plot_size=(8,5))
    plt.title("SHAP – 12 variables principales (validation, pli 3)",fontsize=12); plt.tight_layout(); plt.savefig(out/"figures/shap_beeswarm.png",dpi=160,bbox_inches="tight"); plt.close("all")
    fig,ax=plt.subplots(figsize=(7.6,4.5)); ids=ix[:10][::-1]; ax.barh(names[ids],imp[ids],color=COLORS[0]); ax.set_xlabel("Moyenne |SHAP| (log-odds)"); ax.set_title("Importance globale SHAP (validation, pli 3)")
    plot_save(fig,out/"figures/shap_global.png")
    k=list(names).index("promised_days"); near=rows.same_state_share.to_numpy()>=.5
    fig,ax=plt.subplots(figsize=(7.6,2.8))
    for mask,lab,col in [(near,"Vendeur majoritairement dans l'État du client",COLORS[0]),(~near,"Autre État",COLORS[2])]:
        ax.scatter(sv.data[mask,k],V[mask,k],s=14,alpha=.6,color=col,label=lab)
    ax.axhline(0,color=COLORS[3],lw=.8); ax.set(xlabel="Délai promis (jours)",ylabel="Contribution SHAP (log-odds)",title="Dépendance SHAP – délai promis (validation, pli 3)"); ax.legend(fontsize=8)
    plot_save(fig,out/"figures/shap_dependence.png")
    return stability

def pick_median(idx,p,ids):
    """Médiane basse, départage par order_id : choix identique d'une machine à l'autre."""
    order=sorted(idx,key=lambda i:(round(float(p[i]),6),ids[i])); return order[(len(order)-1)//2]

def explain_cases(model,dev,test,y,p,threshold,features,out):
    """Diagnostic final après gel : quatre cas du test."""
    import shap
    compute,names=make_explainer(model,dev,features); pred=p>=threshold; ids=test.order_id.to_numpy(); chosen=[]
    for key,mask in [("VP",(y==1)&pred),("FN",(y==1)&~pred),("FP",(y==0)&pred)]:
        idx=np.flatnonzero(mask)
        if not len(idx): raise RuntimeError(f"Aucun cas {key}")
        chosen.append((key,pick_median(idx,p,ids)))
    taken={j for _,j in chosen}
    chosen.append(("SEUIL",min((i for i in range(len(p)) if i not in taken),key=lambda i:(round(abs(float(p[i])-threshold),9),ids[i]))))
    cases=[]
    for n,(key,j) in enumerate(chosen,1):
        ex=compute(test.iloc[[j]])[0]; base=float(ex.base_values); total=float(np.sum(ex.values)); margin=float(model.decision_function(test[features].iloc[[j]])[0])
        top=np.argsort(np.abs(ex.values))[::-1][:6]
        cases.append({"case":key,"order_id":str(ids[j]),"target":int(y[j]),"probability":float(p[j]),"prediction":int(pred[j]),
            "base_value":base,"sum_shap":total,"model_log_odds":margin,"residual_log_odds":abs(base+total-margin),"reconstructed_probability":float(1/(1+np.exp(-(base+total)))),
            "context":{k:(None if pd.isna(test.iloc[j][k]) else test.iloc[j][k]) for k in ["purchase","promised_days","item_count","total_price","total_freight","customer_state","main_seller_state","main_category","same_state_share","distance_mean_km"]},
            "top_contributions":[{"feature":str(names[k]),"shap":float(ex.values[k]),"value":float(ex.data[k])} for k in top]})
        shap.plots.waterfall(ex,max_display=10,show=False); plt.title(f"Cas {key} – probabilité {p[j]:.1%}",fontsize=11); plt.tight_layout(); plt.savefig(out/f"figures/shap_case_{n}.png",dpi=160,bbox_inches="tight"); plt.close("all")
    dump(out/"shap_cases.json",cases); return cases

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/olist.zip"); ap.add_argument("--out",default="results");ap.add_argument("--jobs",type=int,default=2); args=ap.parse_args()
    out=Path(args.out); (out/"figures").mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    start=time.time()
    tables,h=load_raw(args.data)
    all_frame=make_features(tables); d0,t0=partitions(all_frame)
    dev=attach_labels(d0,tables["orders"])
    audit_info=audit(tables,h,all_frame,dev,t0); dump(out/"audit.json",audit_info)
    folds=temporal_cv(dev); dfolds=[]
    for n,(tr,va) in enumerate(folds,1):
        dfolds.append({"fold":n,"train_n":len(tr),"validation_n":len(va),"train_prevalence":float(dev.iloc[tr].target.mean()),"validation_prevalence":float(dev.iloc[va].target.mean()),"train_latest_label_deadline":str(dev.iloc[tr].deadline.max().date()),"validation_start":str(dev.iloc[va].purchase.min().date()),"validation_end":str(dev.iloc[va].purchase.max().date())})
    dump(out/"folds.json",dfolds)
    print("Audit terminé",len(dev),"lignes développement",len(t0),"candidats test",flush=True)
    features=ALL_FEATURES; X=dev[features]; y=dev.target.to_numpy()
    models={
      "Baseline naïve":(DummyClassifier(strategy="prior"),None),
      "Régression logistique":(LogisticRegression(max_iter=1000,random_state=SEED),{"model__C":[0.003,0.03,0.3,1.0,3.0],"model__class_weight":[None,"balanced"]}),
      "Naive Bayes gaussien":(GaussianNB(),None),
      "Gradient boosting":(HistGradientBoostingClassifier(random_state=SEED,early_stopping=False,learning_rate=.08),{"model__max_leaf_nodes":[15,31],"model__max_iter":[100,160],"model__l2_regularization":[0.0,1.0]})
    }
    scoring={"ap":"average_precision","roc_auc":"roc_auc","neg_log_loss":"neg_log_loss"}
    rows=[]; fitted={}; search_rows=[]; tuning=[]
    for name,(m,grid) in models.items():
        pipe=pipeline(m,features)
        if grid:
            s=GridSearchCV(pipe,grid,scoring=scoring,refit="ap",cv=folds,n_jobs=args.jobs,error_score="raise")
            s.fit(X,y); k=s.best_index_; est=s.best_estimator_
            r=s.cv_results_; vals={f:float(r[f"mean_test_{f}"][k]) for f in scoring}; std=float(r["std_test_ap"][k]); best=s.best_params_
            scores=[float(r[f"split{i}_test_ap"][k]) for i in range(len(folds))]
            for j,par in enumerate(r["params"]):
                search_rows.append({"model":name,"params":json.dumps(par),"mean_ap":float(r["mean_test_ap"][j]),"std_ap":float(r["std_test_ap"][j]),
                    **{f"fold_{i+1}_ap":float(r[f"split{i}_test_ap"][j]) for i in range(len(folds))},"mean_fit_time_s":round(float(r["mean_fit_time"][j]),3),"mean_score_time_s":round(float(r["mean_score_time"][j]),3),"rank":int(r["rank_test_ap"][j])})
            # Avant réglage : valeurs par défaut de scikit-learn, mêmes plis.
            default=LogisticRegression(max_iter=1000,random_state=SEED) if name=="Régression logistique" else HistGradientBoostingClassifier(random_state=SEED,early_stopping=False)
            d=cross_validate(pipeline(default,features),X,y,scoring="average_precision",cv=folds,n_jobs=args.jobs,error_score="raise")["test_score"]
            tuning.append({"model":name,"ap_default":float(d.mean()),"ap_tuned":vals["ap"],"delta":vals["ap"]-float(d.mean()),**{f"delta_fold_{i+1}":scores[i]-float(d[i]) for i in range(len(folds))},"n_configurations":len(r["params"]),"search_fit_time_s":round(float((r["mean_fit_time"]*len(folds)).sum()),1),"best_parameters":json.dumps(best)})
        else:
            r=cross_validate(pipe,X,y,scoring=scoring,cv=folds,n_jobs=args.jobs,error_score="raise")
            vals={f:float(np.mean(r[f"test_{f}"])) for f in scoring}; std=float(np.std(r["test_ap"]));scores=list(map(float,r["test_ap"])); best={}
            est=pipe
        rows.append({"model":name,"mean_ap":vals["ap"],"std_ap":std,"mean_roc_auc":vals["roc_auc"],"mean_log_loss":-vals["neg_log_loss"],"fold_1_ap":scores[0],"fold_2_ap":scores[1],"fold_3_ap":scores[2],"best_parameters":json.dumps(best)})
        fitted[name]=est
        print(name,round(vals["ap"],4),best,flush=True)
    cv=pd.DataFrame(rows).sort_values("mean_ap",ascending=False)
    cv.to_csv(out/"metrics_cv.csv",index=False); pd.DataFrame(search_rows).to_csv(out/"hyperparameter_search.csv",index=False); pd.DataFrame(tuning).to_csv(out/"tuning_before_after.csv",index=False)
    winner=cv[cv.model!="Baseline naïve"].iloc[0].model
    model=clone(fitted[winner])
    # Ablation interne: même modèle et paramètres, comparaison sans les 3 features géographiques.
    base_features=BASE_NUM+CATEGORICAL
    base_pipe=pipeline(clone(model.named_steps["model"]),base_features)
    bs=cross_validate(base_pipe,dev[base_features],y,scoring=scoring,cv=folds,n_jobs=args.jobs,error_score="raise")
    geo=float(cv.loc[cv.model==winner,"mean_ap"].iloc[0]); base=float(np.mean(bs["test_ap"]))
    if base>geo:
        features=base_features; model=base_pipe
    dump(out/"enrichment.json",{"selected_model":winner,"ap_with_distances":geo,"ap_without_distances":base,
                               "fold_ap_with":[float(cv.loc[cv.model==winner,f"fold_{i+1}_ap"].iloc[0]) for i in range(len(folds))],"fold_ap_without":list(map(float,bs["test_ap"])),
                               "selected_variant":"with_distances" if features==ALL_FEATURES else "without_distances",
                               "external_enrichment":False,"note":"Même configuration; ablation sur les plis temporels, poids égal par pli."})
    X=dev[features]
    # Seuil déterminé seulement sur prédictions de validation; AP n'utilise pas le seuil.
    py=[]; pp=[]
    for tr,va in folds:
        est=clone(model).fit(X.iloc[tr],y[tr]); py.append(y[va]); pp.append(est.predict_proba(X.iloc[va])[:,1])
    vy=np.concatenate(py); vp=np.concatenate(pp)
    threshold=choose_threshold(vy,vp)
    fold3_model=est   # dernier pli : train jusqu'à fin 2017, validation janvier-mai 2018
    fitted_final=clone(model).fit(X,y)
    # À partir de ce point seulement: instanciation des labels du test et évaluation.
    test=attach_labels(t0,tables["orders"]); yt=test.target.to_numpy()
    probs=fitted_final.predict_proba(test[features])[:,1]
    naive=np.full(len(test),float(y.mean()))
    stats={"selected_model":winner,"features":features,"n_train":len(dev),"n_test":len(test),"train_prevalence":float(y.mean()),"test_prevalence":float(yt.mean()),"test_positive":int(yt.sum()),"threshold":threshold,"threshold_selection":"max F1 sur prédictions de validation chronologique agrégées",
           "validation_threshold_metrics":metrics(vy,vp,threshold),"test":metrics(yt,probs,threshold),"test_baseline":metrics(yt,naive,0.5)}
    dump(out/"metrics_test.json",stats); print("Test final",stats["test"],flush=True)
    summary=[{"stage":"validation croisée","model":r.model,"average_precision":r.mean_ap,"ap_std":r.std_ap,"roc_auc":r.mean_roc_auc} for r in cv.itertuples()]
    keep=["average_precision","roc_auc","accuracy","balanced_accuracy","macro_f1","precision","recall","f1","precision_class0","recall_class0","f1_class0"]
    summary+=[{"stage":"test final","model":n,**{k:stats[q][k] for k in keep}} for n,q in [(winner,"test"),("Baseline naïve","test_baseline")]]
    pd.DataFrame(summary).to_csv(out/"results.csv",index=False)
    # Identifiants des splits : une ligne par commande, rôle dans chaque pli et dans le découpage final.
    sp=pd.concat([dev[["order_id"]].assign(split="developpement"),test[["order_id"]].assign(split="test")],ignore_index=True)
    for n,(tr,va) in enumerate(folds,1):
        role=np.full(len(sp),"",dtype=object); role[tr]="train"; role[va]="validation"; sp[f"pli_{n}"]=role
    sp.to_csv(out/"splits.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    dump(out/"exclusions.json",exclusions(tables,all_frame,d0,t0,dev,test))
    joblib.dump(fitted_final,out/"model.joblib",compress=3)
    subgroup=test.assign(target=yt,prediction=(probs>=threshold).astype(int),probability=probs)
    subs=[]
    for k in ["customer_state","main_category"]:
        for value,g in subgroup.groupby(k):
            if len(g)<100:continue
            subs.append({"feature":k,"group":value,"n":len(g),"positive_rate":g.target.mean(),"false_negative_rate":float(((g.target==1)&(g.prediction==0)).sum()/max(1,g.target.sum())),"ap":average_precision_score(g.target,g.probability) if g.target.nunique()==2 else None})
    pd.DataFrame(subs).sort_values(["feature","n"],ascending=[True,False]).to_csv(out/"subgroups.csv",index=False)
    # Figures audit, comparaison et test.
    fig,ax=plt.subplots(figsize=(7,3.6))
    counts=dev.target.value_counts().sort_index(); ax.bar(["À temps","Non livré à temps"],counts.values,color=[COLORS[0],COLORS[2]])
    ax.set_ylabel("Commandes");ax.set_title("Distribution de la cible — développement")
    for i,v in enumerate(counts):ax.text(i,v+350,f"{v:,}".replace(","," "),ha="center")
    ax.set_ylim(0,max(counts)*1.15);plot_save(fig,out/"figures/target_distribution.png")
    fig,ax=plt.subplots(figsize=(7,3.8))
    z=cv.iloc[::-1];ax.barh(z.model,z.mean_ap,xerr=z.std_ap,color=COLORS[0]);ax.set_xlabel("Average precision (moyenne ± écart-type)");ax.set_title("Comparaison temporelle (3 plis)");ax.set_xlim(0,max(z.mean_ap+z.std_ap)*1.2);plot_save(fig,out/"figures/cv_comparison.png")
    fig,ax=plt.subplots(figsize=(6.4,4))
    pre,rec,_=precision_recall_curve(yt,probs);ax.plot(rec,pre,color=COLORS[0],label=f"{winner} (AP={stats['test']['average_precision']:.3f})");ax.axhline(yt.mean(),ls="--",color=COLORS[2],label="Naïve");ax.set(xlabel="Rappel",ylabel="Précision",ylim=(0,1.03),xlim=(0,1),title="Courbe précision-rappel — test final");ax.legend(loc="upper right");plot_save(fig,out/"figures/test_pr.png")
    fig,ax=plt.subplots(figsize=(4.8,3.8)); cm=confusion_matrix(yt,probs>=threshold,labels=[0,1]); im=ax.imshow(cm,cmap="Blues");ax.set_xticks([0,1],["À temps","Hors délai"]);ax.set_yticks([0,1],["À temps","Hors délai"]);ax.set(xlabel="Prédit",ylabel="Observé",title="Matrice de confusion — test")
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "#243047",fontsize=13)
    plot_save(fig,out/"figures/confusion.png")
    tr,va=folds[-1]
    stability=explain_global(fold3_model,dev.iloc[tr],dev.iloc[va],y[va],features,out)
    cases=explain_cases(fitted_final,dev,test,yt,probs,threshold,features,out)
    dump(out/"run_metadata.json",{"seed":SEED,"python":platform.python_version(),"packages":{x:importlib.metadata.version(x) for x in ["numpy","pandas","scikit-learn","scipy","matplotlib","shap","joblib"]},"runtime_seconds":round(time.time()-start,1),"dataset_sha256":h,"test_after_selection":True})
    print("SHAP terminé",stability,"cases",[(c["case"],c["probability"]) for c in cases],flush=True)
if __name__=="__main__":main()
