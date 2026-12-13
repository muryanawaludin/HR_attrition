# RQ: leakage audit, calibration + cost-sensitive threshold, fairness (+unawareness)
import sys, pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0,'/tmp/work')
import data
from run_main import make_prep, make_model
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
from joblib import Parallel, delayed
SENS_COLS={'IBM':['Gender','Age'],'JobChange':['gender'],'HRD':['Sex','Age','RaceDesc','HispanicLatino']}
def fold_job(d,X,y,i,tr,te,model,Xsm,ysm,trs,tes):
    seed=1000+i; out={}
    pre,_,_=make_prep(X); Xtr=pre.fit_transform(X.iloc[tr]); Xte=pre.transform(X.iloc[te]); ytr=y[tr]
    ratio=(ytr==0).sum()/(ytr==1).sum()
    # 1. calibrated vs uncalibrated (cw config)
    base=make_model(model,'cw',ratio,seed).fit(Xtr,ytr); out['uncal']=base.predict_proba(Xte)[:,1]
    meth='isotonic' if len(tr)>5000 else 'sigmoid'
    cal=CalibratedClassifierCV(make_model(model,'cw',ratio,seed),method=meth,cv=3).fit(Xtr,ytr); out['cal']=cal.predict_proba(Xte)[:,1]
    # unweighted + calibrated (no imbalance correction) for reference
    cal0=CalibratedClassifierCV(make_model(model,'none',ratio,seed),method=meth,cv=3).fit(Xtr,ytr); out['cal_none']=cal0.predict_proba(Xte)[:,1]
    # 2. unawareness: drop sensitive cols
    Xu=X.drop(columns=SENS_COLS[d]); preu,_,_=make_prep(Xu)
    Xtru=preu.fit_transform(Xu.iloc[tr]); Xteu=preu.transform(Xu.iloc[te])
    calu=CalibratedClassifierCV(make_model(model,'cw',ratio,seed),method=meth,cv=3).fit(Xtru,ytr); out['cal_unaware']=calu.predict_proba(Xteu)[:,1]
    # 3. leakage: SMOTE applied to whole dataset before CV (wrong)
    for m in ['RF','LGBM']:
        mdl=make_model(m,'none',ratio,seed).fit(Xsm[trs],ysm[trs]); out['leak_'+m]=(tes,mdl.predict_proba(Xsm[tes])[:,1])
    out['test_idx']=te
    return out
if __name__=='__main__':
    best=dict(a.split('=') for a in sys.argv[1:])
    for d,model in best.items():
        X,y,sens=data.LOADERS[d]()
        rskf=RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=42); splits=list(rskf.split(X,y))
        pre,_,_=make_prep(X); Xall=pre.fit_transform(X)
        Xsm,ysm=SMOTE(random_state=0).fit_resample(Xall,y)
        sp2=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=42).split(Xsm,ysm))
        tr_sm=[a for a,b in sp2]; te_sm=[b for a,b in sp2]
        res=Parallel(n_jobs=4)(delayed(fold_job)(d,X,y,i,tr,te,model,Xsm,ysm,tr_sm[i],te_sm[i]) for i,(tr,te) in enumerate(splits))
        pickle.dump({'res':res,'y':y,'ysm':ysm,'sens':sens,'model':model,'n_orig':len(y)},open(f'/tmp/work/extra_{d}.pkl','wb'))
        print(d,'extra done',flush=True)
