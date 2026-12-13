import sys, time, pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0,'/tmp/work')
import data
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from joblib import Parallel, delayed
import shap

def make_prep(X):
    cat=[c for c in X.columns if X[c].dtype==object or str(X[c].dtype) in ('str','string','category')]
    num=[c for c in X.columns if c not in cat]
    pre=ColumnTransformer([
        ('num',Pipeline([('imp',SimpleImputer(strategy='median')),('sc',StandardScaler())]),num),
        ('cat',Pipeline([('imp',SimpleImputer(strategy='constant',fill_value='missing')),('oh',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)])
    return pre,num,cat

def make_model(name,strategy,ratio,seed):
    cw = strategy=='cw'
    if name=='LR': return LogisticRegression(max_iter=3000,class_weight='balanced' if cw else None)
    if name=='RF': return RandomForestClassifier(n_estimators=500,min_samples_leaf=2,class_weight='balanced_subsample' if cw else None,random_state=seed,n_jobs=1)
    if name=='XGB': return XGBClassifier(n_estimators=400,learning_rate=0.05,max_depth=4,subsample=0.8,colsample_bytree=0.8,scale_pos_weight=ratio if cw else 1.0,random_state=seed,n_jobs=1,eval_metric='logloss',verbosity=0)
    if name=='LGBM': return LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=31,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,class_weight='balanced' if cw else None,random_state=seed,n_jobs=1,verbose=-1)
    if name=='CatBoost': return CatBoostClassifier(iterations=500,learning_rate=0.05,depth=6,auto_class_weights='Balanced' if cw else None,random_seed=seed,verbose=0,thread_count=1)
    if name=='MLP': return MLPClassifier(hidden_layer_sizes=(64,32),alpha=1e-3,early_stopping=True,max_iter=500,random_state=seed)

MODELS=['LR','RF','XGB','LGBM','CatBoost','MLP']
STRATS=['none','cw','smote']
SHAP_MODELS=['LR','RF','XGB','LGBM','CatBoost']

def run_fold(dname,X,y,fold,tr,te,seed):
    pre,num,cat=make_prep(X)
    Xtr=pre.fit_transform(X.iloc[tr]); Xte=pre.transform(X.iloc[te])
    fn=pre.get_feature_names_out()
    # map transformed feature -> original column
    orig=[]
    for f in fn:
        k,rest=f.split('__',1)
        if k=='num': orig.append(rest)
        else:
            m=[c for c in cat if rest.startswith(c+'_')]; orig.append(max(m,key=len))
    ytr=y[tr]; ratio=(ytr==0).sum()/(ytr==1).sum()
    out=[]
    rng=np.random.RandomState(seed)
    shap_idx=rng.choice(len(te),size=min(500,len(te)),replace=False)
    for st in STRATS:
        if st=='smote':
            Xf,yf=SMOTE(random_state=seed,k_neighbors=5).fit_resample(Xtr,ytr)
        else: Xf,yf=Xtr,ytr
        for m in MODELS:
            if m=='MLP' and st=='cw': continue
            t0=time.time()
            mdl=make_model(m,st,ratio,seed).fit(Xf,yf)
            p=mdl.predict_proba(Xte)[:,1]
            rec={'dataset':dname,'fold':fold,'strategy':st,'model':m,'test_idx':te,'proba':p,'fit_s':time.time()-t0}
            if st=='cw' and m in SHAP_MODELS:
                Xs=Xte[shap_idx]
                if m=='LR':
                    sv=shap.LinearExplainer(mdl,Xtr).shap_values(Xs)
                else:
                    ex=shap.TreeExplainer(mdl)
                    sv=ex.shap_values(Xs)
                    if isinstance(sv,list): sv=sv[1]
                    sv=np.asarray(sv)
                    if sv.ndim==3: sv=sv[:,:,1]
                imp=pd.Series(np.abs(sv).mean(0),index=orig).groupby(level=0).sum()
                # signed: mean shap per original column sum
                rec['shap_imp']=imp
            out.append(rec)
    return out

if __name__=='__main__':
    which=sys.argv[1:] or list(data.LOADERS)
    for dname in which:
        X,y,sens=data.LOADERS[dname]()
        rskf=RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=42)
        splits=list(rskf.split(X,y))
        t0=time.time()
        res=Parallel(n_jobs=4)(delayed(run_fold)(dname,X,y,i,tr,te,1000+i) for i,(tr,te) in enumerate(splits))
        res=[r for fr in res for r in fr]
        pickle.dump({'res':res,'y':y,'sens':sens},open(f'/tmp/work/main_{dname}.pkl','wb'))
        print(dname,'done',round(time.time()-t0),'s',flush=True)
