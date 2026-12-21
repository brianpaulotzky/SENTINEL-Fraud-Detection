import json, os, time
import numpy as np
from sklearn.datasets import fetch_openml, make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, precision_recall_curve, confusion_matrix, roc_curve, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, DMatrix
from sklearn.neural_network import MLPRegressor
from lightgbm import LGBMClassifier

if os.getenv("SENTINEL_SYNTHETIC")=="1":
    X,y=make_classification(n_samples=30000,n_features=20,n_informative=10,weights=[.98,.02],random_state=42)
    source="Synthetic classification smoke test"
else:
    ds=fetch_openml(data_id=1597,as_frame=True)
    frame=ds.data.copy()
    frame.columns=[str(c).strip().lower() for c in frame.columns]
    y=ds.target.loc[frame.index].astype(int).to_numpy()
    X=frame.drop(columns=["time"],errors="ignore").astype(float).to_numpy()
    source="OpenML 1597: anonymized European credit card transactions, 2013"
n=len(y)
Xtr,Xrest,yt,yrest=train_test_split(X,y,test_size=.4,stratify=y,random_state=42)
Xv,Xte,yv,ye=train_test_split(Xrest,yrest,test_size=.5,stratify=yrest,random_state=42)
a=len(yt)
b=a+len(yv)
ratio=float((yt==0).sum()/max(1,(yt==1).sum()))
models={"logistic":make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=1000)), "random_forest":RandomForestClassifier(n_estimators=100,max_depth=16,class_weight="balanced",random_state=42,n_jobs=2), "isolation_forest":IsolationForest(random_state=42,contamination=.02,n_jobs=2), "xgboost":XGBClassifier(n_estimators=150,max_depth=5,scale_pos_weight=ratio,random_state=42,n_jobs=2), "lightgbm":LGBMClassifier(n_estimators=150,scale_pos_weight=ratio,random_state=42,n_jobs=2,verbosity=-1)}
out={"dataset":source,"split":"60/20/20 stratified random split; temporal validation unavailable","train_rows":a,"validation_rows":b-a,"test_rows":n-b,"test_prevalence":float(ye.mean()),"models":{}}
models["autoencoder"]=MLPRegressor(hidden_layer_sizes=(16,6,16),max_iter=35,early_stopping=True,random_state=42)
for name,model in models.items():
    fit_start=time.perf_counter()
    if name=="autoencoder":
        scaler=StandardScaler().fit(Xtr[yt==0])
        normal=scaler.transform(Xtr[yt==0])
        model.fit(normal,normal)
        score=lambda x:np.mean((scaler.transform(x)-model.predict(scaler.transform(x)))**2,axis=1)
    elif name=="isolation_forest":
        model.fit(Xtr[yt==0])
        score=lambda x:-model.decision_function(x)
    else:
        model.fit(Xtr,yt)
        score=lambda x:model.predict_proba(x)[:,1]
    fit_seconds=time.perf_counter()-fit_start
    vs=score(Xv)
    p,r,t=precision_recall_curve(yv,vs)
    threshold=float(t[np.argmax(2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12))])
    start=time.perf_counter()
    scores=score(Xte)
    latency=(time.perf_counter()-start)*1000/len(Xte)
    pred=scores>=threshold
    out["models"][name]={"average_precision":round(average_precision_score(ye,scores),4),"roc_auc":round(roc_auc_score(ye,scores),4),"precision":round(precision_score(ye,pred,zero_division=0),4),"recall":round(recall_score(ye,pred),4),"validation_f1_threshold":threshold,"confusion_matrix":confusion_matrix(ye,pred,labels=[0,1]).tolist()}
    entry=out["models"][name]
    def sampled_curve(x,y):
        idx=np.unique(np.linspace(0,len(x)-1,min(200,len(x))).astype(int))
        return [[float(x[i]),float(y[i])] for i in idx]
    pp,rr,_=precision_recall_curve(ye,scores)
    fp,tp,_=roc_curve(ye,scores)
    entry["fit_seconds"]=fit_seconds
    entry["pr_curve"]=sampled_curve(rr,pp)
    entry["roc_curve"]=sampled_curve(fp,tp)
    entry["batch_ms_per_row"]=latency
    entry["threshold_scenarios"]=[]
    for cutoff in np.unique(np.quantile(vs,np.linspace(.8,.9999,80))):
        tn,fp,fn,tp=confusion_matrix(ye,scores>=cutoff,labels=[0,1]).ravel()
        entry["threshold_scenarios"].append({"threshold":float(cutoff),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)})
    entry["sample_predictions"]=[{"score":float(scores[i]),"actual":int(ye[i]),"flagged":bool(pred[i])} for i in np.r_[np.flatnonzero(ye==1)[:10],np.flatnonzero(ye==0)[:20]]]
    cal_idx,policy_idx=train_test_split(np.arange(len(yv)),test_size=.5,stratify=yv,random_state=42)
    calibrator=IsotonicRegression(out_of_bounds="clip").fit(vs[cal_idx],yv[cal_idx])
    calibrated=calibrator.predict(scores)
    entry["brier_calibrated"]=float(brier_score_loss(ye,calibrated))
    entry["calibration_bins"]=[]
    for lo in np.linspace(0,.9,10):
        mask=(calibrated>=lo)&(calibrated<(lo+.1) if lo<.89 else calibrated<=1)
        if mask.any():
            entry["calibration_bins"].append({"predicted":float(calibrated[mask].mean()),"observed":float(ye[mask].mean()),"count":int(mask.sum())})
    policy_scores=vs[policy_idx]
    policy_y=yv[policy_idx]
    candidates=np.r_[np.unique(np.quantile(policy_scores,np.linspace(0,1,201))),np.nextafter(policy_scores.max(),np.inf)]
    def cost_at(cut):
        tn,fp,fn,tp=confusion_matrix(policy_y,policy_scores>=cut,labels=[0,1]).ravel()
        return 500*fn+10*fp
    cost_cut=float(min(candidates,key=cost_at))
    tn,fp,fn,tp=confusion_matrix(ye,scores>=cost_cut,labels=[0,1]).ravel()
    entry["cost_policy"]={"threshold":cost_cut,"miss_cost":500,"false_alert_cost":10,"test_cost":int(500*fn+10*fp),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
    if name not in ("isolation_forest","autoencoder"):
        entry["brier_uncalibrated"]=float(brier_score_loss(ye,scores))
        imp_idx=np.r_[np.flatnonzero(yv==1),np.random.default_rng(42).choice(np.flatnonzero(yv==0),size=min(5000,int((yv==0).sum())),replace=False)]
        imp=permutation_importance(model,Xv[imp_idx],yv[imp_idx],scoring="average_precision",n_repeats=2,random_state=42,n_jobs=1)
        labels=list(frame.drop(columns=["time"],errors="ignore").columns) if os.getenv("SENTINEL_SYNTHETIC")!="1" else ["feature_"+str(i) for i in range(X.shape[1])]
        entry["permutation_importance"]=[{"feature":labels[i],"ap_drop":float(imp.importances_mean[i])} for i in np.argsort(imp.importances_mean)[::-1][:10]]
    if name=="xgboost":
        idx=np.r_[np.flatnonzero(ye==1)[:10],np.flatnonzero(ye==0)[:20]]
        contrib=model.get_booster().predict(DMatrix(Xte[idx]),pred_contribs=True)
        for sample,row in zip(entry["sample_predictions"],contrib):
            sample["shap"]={"base_log_odds":float(row[-1]),"contributions":[{"feature":labels[i],"log_odds":float(row[i])} for i in np.argsort(np.abs(row[:-1]))[::-1][:8]]}
with open("metrics.json","w") as f: json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
