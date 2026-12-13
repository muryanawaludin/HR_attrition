import sys, pickle, itertools, numpy as np, pandas as pd
sys.path.insert(0,'/tmp/work'); import data
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef, balanced_accuracy_score, brier_score_loss
from scipy.stats import kendalltau, friedmanchisquare, t as tdist, spearmanr
import scikit_posthocs as sp
OUT='/tmp/work/out/'; import os; os.makedirs(OUT,exist_ok=True)
def ece(y,p,b=10):
    bins=np.linspace(0,1,b+1); idx=np.clip(np.digitize(p,bins)-1,0,b-1); e=0
    for k in range(b):
        m=idx==k
        if m.any(): e+=m.mean()*abs(y[m].mean()-p[m].mean())
    return e
if __name__!="__main__": pass
rows=[]; shap_rows={}
for d in ['IBM','JobChange','HRD']:
    R=pickle.load(open(f'/tmp/work/main_{d}.pkl','rb')); y=R['y']
    for r in R['res']:
        yt=y[r['test_idx']]; p=r['proba']; yh=(p>=0.5).astype(int)
        rows.append(dict(dataset=d,fold=r['fold'],strategy=r['strategy'],model=r['model'],
          ROC_AUC=roc_auc_score(yt,p),PR_AUC=average_precision_score(yt,p),F1=f1_score(yt,yh),MCC=matthews_corrcoef(yt,yh),
          BalAcc=balanced_accuracy_score(yt,yh),Brier=brier_score_loss(yt,p),ECE=ece(yt,p)))
        if 'shap_imp' in r: shap_rows.setdefault((d,r['model']),[]).append(r['shap_imp'])
M=pd.DataFrame(rows); M.to_csv(OUT+'fold_metrics.csv',index=False)
met=['ROC_AUC','PR_AUC','F1','MCC','BalAcc','Brier','ECE']
S=M.groupby(['dataset','strategy','model'])[met].agg(['mean','std']).round(3)
S.to_csv(OUT+'summary_all.csv'); 
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
print(M.groupby(['dataset','strategy','model'])[met].mean().round(3))
# strategy effect averaged over models
print('\nStrategy effect (mean over models)'); print(M.groupby(['dataset','strategy'])[met].mean().round(3))
# main config: cw for all except MLP (smote)
main=M[((M.strategy=='cw')&(M.model!='MLP'))|((M.strategy=='smote')&(M.model=='MLP'))]
main.to_csv(OUT+'main_fold.csv',index=False)
def nb_ttest(a,b,n_tr,n_te,k=15):
    d=a-b; m=d.mean(); v=d.var(ddof=1); tt=m/np.sqrt((1/k+n_te/n_tr)*v) if v>0 else np.inf
    return m, 2*tdist.sf(abs(tt),k-1)
stats=[]
for d,g in main.groupby('dataset'):
    piv=g.pivot(index='fold',columns='model',values='PR_AUC')
    fr=friedmanchisquare(*[piv[c] for c in piv]); 
    ranks=piv.rank(axis=1,ascending=False).mean().sort_values()
    best=ranks.index[0]; n=len(pickle.load(open(f'/tmp/work/main_{d}.pkl','rb'))['y'])
    print(f'\n{d} Friedman chi2={fr.statistic:.2f} p={fr.pvalue:.2e}; mean ranks', ranks.round(2).to_dict())
    nem=sp.posthoc_nemenyi_friedman(piv.values); nem.index=nem.columns=piv.columns
    print(nem.round(3))
    for c in piv:
        if c==best: continue
        md,p=nb_ttest(piv[best].values,piv[c].values,n*0.8,n*0.2)
        stats.append(dict(dataset=d,best=best,other=c,diff_PR_AUC=round(md,4),p_corrected_t=round(p,4)))
    stats.append(dict(dataset=d,best=best,other='FRIEDMAN',diff_PR_AUC=round(fr.statistic,3),p_corrected_t=fr.pvalue))
pd.DataFrame(stats).to_csv(OUT+'stats.csv',index=False); print(pd.DataFrame(stats))
# SHAP stability
st=[]; meanimp={}
for (d,m),L in shap_rows.items():
    I=pd.concat(L,axis=1).fillna(0); meanimp[(d,m)]=I.mean(1)
    taus=[kendalltau(I.iloc[:,i],I.iloc[:,j])[0] for i,j in itertools.combinations(range(I.shape[1]),2)]
    tops=[set(I.iloc[:,i].nlargest(5).index) for i in range(I.shape[1])]
    jac=[len(a&b)/len(a|b) for a,b in itertools.combinations(tops,2)]
    top1=pd.Series([I.iloc[:,i].idxmax() for i in range(I.shape[1])]).value_counts()
    st.append(dict(dataset=d,model=m,kendall_tau_mean=np.mean(taus),kendall_tau_sd=np.std(taus),jaccard_top5=np.mean(jac),top1_mode=top1.index[0],top1_share=top1.iloc[0]/I.shape[1],n_features=I.shape[0]))
ST=pd.DataFrame(st).round(3); ST.to_csv(OUT+'shap_stability.csv',index=False); print(ST)
# between-model agreement
bm=[]
for d in ['IBM','JobChange','HRD']:
    ms=[m for (dd,m) in meanimp if dd==d]
    for a,b in itertools.combinations(ms,2):
        x=meanimp[(d,a)]; z=meanimp[(d,b)].reindex(x.index).fillna(0)
        bm.append(dict(dataset=d,m1=a,m2=b,tau=kendalltau(x,z)[0],jac5=len(set(x.nlargest(5).index)&set(z.nlargest(5).index))/len(set(x.nlargest(5).index)|set(z.nlargest(5).index))))
BM=pd.DataFrame(bm).round(3); BM.to_csv(OUT+'between_model.csv',index=False); print(BM.groupby('dataset')[['tau','jac5']].agg(['mean','min','max']))
# stability vs performance
perf=main.groupby(['dataset','model'])['PR_AUC'].mean()
ST['PR_AUC']=[perf[(r.dataset,r.model)] for r in ST.itertuples()]
print('Spearman stability vs PR-AUC (pooled 15 pairs):',spearmanr(ST.kendall_tau_mean,ST.PR_AUC))
for d,g in ST.groupby('dataset'): print(d, spearmanr(g.kendall_tau_mean,g.PR_AUC))
ST.to_csv(OUT+'shap_stability.csv',index=False)
# top features per dataset (mean over models of normalized importance)
for d in ['IBM','JobChange','HRD']:
    ms=[m for (dd,m) in meanimp if dd==d]
    N=pd.concat([meanimp[(d,m)]/meanimp[(d,m)].sum() for m in ms],axis=1); N.columns=ms
    N['mean']=N.mean(1); print('\n',d); print(N.sort_values('mean',ascending=False).head(8).round(3))
    N.to_csv(OUT+f'norm_imp_{d}.csv')
    # concept shares
    C=data.CONCEPTS[d]; inv={f:c for c,fs in C.items() for f in fs}
    cs=N.drop(columns='mean').groupby(lambda f: inv[f]).sum()
    cs.to_csv(OUT+f'concept_{d}.csv'); print(cs.round(3))
pickle.dump(meanimp,open(OUT+'meanimp.pkl','wb'))
