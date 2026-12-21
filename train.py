import json
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X,y=make_classification(n_samples=30000,n_features=20,n_informative=10,weights=[.98,.02],random_state=42)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
models={"logistic":make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=1000)), "random_forest":RandomForestClassifier(n_estimators=150,class_weight="balanced",random_state=42,n_jobs=-1), "isolation_forest":IsolationForest(random_state=42,contamination=.02)}
out={"dataset":"Synthetic sklearn classification; not real financial transactions","test_rows":len(yte),"test_prevalence":float(yte.mean()),"models":{}}
for name,model in models.items():
    if name=="isolation_forest":
        model.fit(Xtr[ytr==0])
        scores=-model.decision_function(Xte)
        pred=model.predict(Xte)==-1
    else:
        model.fit(Xtr,ytr)
        scores=model.predict_proba(Xte)[:,1]
        pred=scores>=.5
    out["models"][name]={"average_precision":round(average_precision_score(yte,scores),4),"roc_auc":round(roc_auc_score(yte,scores),4),"precision":round(precision_score(yte,pred,zero_division=0),4),"recall":round(recall_score(yte,pred),4)}
with open("metrics.json","w") as f: json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
