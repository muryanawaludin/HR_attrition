import pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, brier_score_loss
def ece(y,p,b=10):
    bins=np.linspace(0,1,b+1); idx=np.clip(np.digitize(p,bins)-1,0,b-1); e=0
    for k in range(b):
        m=idx==k
        if m.any(): e+=m.mean()*abs(y[m].mean()-p[m].mean())
    return e
OUT='/tmp/work/out/'
main=pd.read_csv(OUT+'fold_metrics.csv')
leak=[];cal=[];cost=[];fair=[]
for d in ['IBM','JobChange','HRD']:
    E=pickle.load(open(f'/tmp/work/extra_{d}.pkl','rb')); y=E['y']; ysm=E['ysm']; sens=E['sens']
    for i,r in enumerate(E['res']):
        te=r['test_idx']; yt=y[te]
        # leakage
        for m in ['RF','LGBM']:
            tes,p=r['leak_'+m]; yy=ysm[tes]
            leak.append(dict(dataset=d,model=m,protocol='SMOTE before CV (leaky)',fold=i,ROC_AUC=roc_auc_score(yy,p),PR_AUC=average_precision_score(yy,p),F1=f1_score(yy,p>=.5),Accuracy=accuracy_score(yy,p>=.5)))
        # calibration
        for k in ['uncal','cal','cal_none','cal_unaware']:
            p=r[k]; cal.append(dict(dataset=d,variant=k,fold=i,ROC_AUC=roc_auc_score(yt,p),PR_AUC=average_precision_score(yt,p),Brier=brier_score_loss(yt,p),ECE=ece(yt,p)))
        # cost
        for ratio in [2,5,10]:
            ts=1/(1+ratio)
            for k,thr in [('uncal',0.5),('uncal',ts),('cal',0.5),('cal',ts),('cal_none',ts)]:
                p=r[k]; yh=p>=thr; fn=((yh==0)&(yt==1)).sum(); fp=((yh==1)&(yt==0)).sum()
                cost.append(dict(dataset=d,ratio=ratio,variant=f'{k}@{"0.5" if thr==0.5 else "t*"}',fold=i,cost=(ratio*fn+fp)/len(yt),flagged=yh.mean(),recall=(yh&(yt==1)).sum()/(yt==1).sum()))
        # fairness at ratio 5 threshold
        ts=1/6
        for k in ['cal','cal_unaware']:
            yh=r[k]>=ts
            for att,g in sens.items():
                gt=g[te]
                groups=[x for x in np.unique(gt) if x!='Other/Unknown']
                tpr={};fpr={};sel={}
                for x in groups:
                    mk=gt==x
                    tpr[x]=(yh[mk]&(yt[mk]==1)).sum()/max((yt[mk]==1).sum(),1)
                    fpr[x]=(yh[mk]&(yt[mk]==0)).sum()/max((yt[mk]==0).sum(),1)
                    sel[x]=yh[mk].mean()
                a,b=groups
                fair.append(dict(dataset=d,attr=att,variant=k,fold=i,groups=f'{a} vs {b}',TPR_a=tpr[a],TPR_b=tpr[b],EOD=tpr[a]-tpr[b],FPR_diff=fpr[a]-fpr[b],DPD=sel[a]-sel[b]))
pd.set_option('display.width',220)
L=pd.DataFrame(leak); L.to_csv(OUT+'leak.csv',index=False)
proper=main[(main.strategy=='smote')&(main.model.isin(['RF','LGBM']))].copy()
# accuracy for proper protocol from main pickles
import pickle as pk
acc=[]
for d in ['IBM','JobChange','HRD']:
    R=pk.load(open(f'/tmp/work/main_{d}.pkl','rb'))
    for r in R['res']:
        if r['strategy']=='smote' and r['model'] in ['RF','LGBM']:
            acc.append(dict(dataset=d,model=r['model'],fold=r['fold'],Accuracy=accuracy_score(R['y'][r['test_idx']],r['proba']>=.5)))
proper=proper.merge(pd.DataFrame(acc),on=['dataset','model','fold']); proper['protocol']='SMOTE inside training folds'
LL=pd.concat([L,proper[L.columns]])
print(LL.groupby(['dataset','model','protocol'])[['ROC_AUC','PR_AUC','F1','Accuracy']].agg(['mean','std']).round(3))
LL.to_csv(OUT+'leak_all.csv',index=False)
C=pd.DataFrame(cal); C.to_csv(OUT+'calib.csv',index=False); print(C.groupby(['dataset','variant'])[['ROC_AUC','PR_AUC','Brier','ECE']].agg(['mean','std']).round(3))
K=pd.DataFrame(cost); K.to_csv(OUT+'cost.csv',index=False); print(K.groupby(['dataset','ratio','variant'])[['cost','flagged','recall']].mean().round(3))
F=pd.DataFrame(fair); F.to_csv(OUT+'fair.csv',index=False); print(F.groupby(['dataset','attr','groups','variant'])[['TPR_a','TPR_b','EOD','FPR_diff','DPD']].agg(['mean','std']).round(3))
