import json, os
import numpy as np
from sklearn.datasets import fetch_openml, make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, precision_recall_curve, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

if os.getenv("SENTINEL_SYNTHETIC")=="1":
    X,y=make_classification(n_samples=30000,n_features=20,n_informative=10,weights=[.98,.02],random_state=42)
    source="Synthetic classification smoke test"
else:
    ds=fetch_openml(data_id=1597,as_frame=True)
    frame=ds.data.copy()
    frame.columns=[str(c).strip().lower() for c in frame.columns]
    if "time" not in frame.columns:
        raise ValueError(f"Expected time feature; received {list(frame.columns)}")
    frame=frame.sort_values("time",kind="stable")
    y=ds.target.loc[frame.index].astype(int).to_numpy()
    X=frame.drop(columns=["time"]).astype(float).to_numpy()
    source="OpenML 1597: anonymized European credit card transactions, 2013"
n=len(y)
a,b=int(n*.6),int(n*.8)
Xtr,Xv,Xte=X[:a],X[a:b],X[b:]
yt,yv,ye=y[:a],y[a:b],y[b:]
ratio=float((yt==0).sum()/max(1,(yt==1).sum()))
models={"logistic":make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=1000)), "random_forest":RandomForestClassifier(n_estimators=100,max_depth=16,class_weight="balanced",random_state=42,n_jobs=2), "isolation_forest":IsolationForest(random_state=42,contamination=.02,n_jobs=2), "xgboost":XGBClassifier(n_estimators=150,max_depth=5,scale_pos_weight=ratio,random_state=42,n_jobs=2), "lightgbm":LGBMClassifier(n_estimators=150,scale_pos_weight=ratio,random_state=42,n_jobs=2,verbosity=-1)}
out={"dataset":source,"split":"60/20/20 chronological for public dataset; ordered synthetic split for smoke test","train_rows":a,"validation_rows":b-a,"test_rows":n-b,"test_prevalence":float(ye.mean()),"models":{}}
for name,model in models.items():
    if name=="isolation_forest":
        model.fit(Xtr[yt==0])
        score=lambda x:-model.decision_function(x)
    else:
        model.fit(Xtr,yt)
        score=lambda x:model.predict_proba(x)[:,1]
    p,r,t=precision_recall_curve(yv,score(Xv))
    threshold=float(t[np.argmax(2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12))])
    scores=score(Xte)
    pred=scores>=threshold
    out["models"][name]={"average_precision":round(average_precision_score(ye,scores),4),"roc_auc":round(roc_auc_score(ye,scores),4),"precision":round(precision_score(ye,pred,zero_division=0),4),"recall":round(recall_score(ye,pred),4),"validation_f1_threshold":threshold,"confusion_matrix":confusion_matrix(ye,pred,labels=[0,1]).tolist()}
with open("metrics.json","w") as f: json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
