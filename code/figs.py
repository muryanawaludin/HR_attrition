import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT='/tmp/work/out/'; FIG='/mnt/project-files/tjit-hr/figures/'
CAT=['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647']
INK='#191919'; INK2='#666666'; GRID='#e7e7e7'; BASE='#c2c2c2'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':BASE,'axes.labelcolor':INK2,'xtick.color':INK2,'ytick.color':INK2,
  'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.6,'axes.axisbelow':True,'savefig.dpi':300})
DS=['IBM','JobChange','HRD']; DSL={'IBM':'IBM HR (n = 1,470)','JobChange':'Job Change (n = 19,158)','HRD':'HRDataset v14 (n = 311)'}
MOD=['LR','RF','XGB','LGBM','CatBoost','MLP']; MC=dict(zip(MOD,CAT))
# F1 framework
fig,ax=plt.subplots(figsize=(7.2,3.0)); ax.axis('off'); ax.set_xlim(-0.05,10); ax.set_ylim(0,4)
boxes=[(0.08,1.5,'Three public\nHR datasets\n(IBM, Job Change,\nHRDataset v14)'),
       (2.15,1.5,'Leakage-controlled\nprotocol:\n5×3 repeated\nstratified CV;\nall fitting\ninside folds'),
       (4.3,1.5,'Six classifiers\n× three imbalance\nstrategies\n(none, class\nweight, SMOTE)')]
for x,y,t in boxes:
    ax.add_patch(FancyBboxPatch((x,y),1.85,1.6,boxstyle='round,pad=0.03,rounding_size=0.08',fc='#eef5fd',ec='#257de0',lw=1)); ax.text(x+0.925,y+0.8,t,ha='center',va='center',fontsize=7.3,color=INK)
lens=[('L1 Discrimination\nPR-AUC, ROC-AUC, MCC;\nFriedman/Nemenyi',3.05),('L2 Explanation stability\nKendall τ, top-5 Jaccard\nwithin and between models',2.25),
      ('L3 Fairness\nEOD, DPD by gender/age;\nunawareness ablation',1.45),('L4 Calibration and cost\nBrier, ECE; Bayes threshold\nt* = 1/(1+r)',0.65)]
for t,y in lens:
    ax.add_patch(FancyBboxPatch((6.75,y-0.35),3.1,0.7,boxstyle='round,pad=0.02,rounding_size=0.06',fc='#fff3ec',ec='#f47230',lw=1)); ax.text(8.3,y,t,ha='center',va='center',fontsize=6.8,color=INK)
    ax.annotate('',xy=(6.72,y),xytext=(6.2,2.3),arrowprops=dict(arrowstyle='->',color=INK2,lw=0.8))
for x0,x1 in [(1.9,2.12),(4.05,4.27)]: ax.annotate('',xy=(x1,2.3),xytext=(x0,2.3),arrowprops=dict(arrowstyle='->',color=INK2,lw=0.8))
ax.text(5,3.75,'Evaluation framework: one protocol, four lenses',ha='center',fontsize=9,color=INK,weight='bold')
fig.savefig(FIG+'Fig1_framework.png',bbox_inches='tight'); plt.close()
# F2 PR-AUC boxplots
M=pd.read_csv(OUT+'main_fold.csv'); prev={'IBM':0.161,'JobChange':0.249,'HRD':0.334}
fig,axs=plt.subplots(1,3,figsize=(7.2,2.6),sharey=False)
for ax,d in zip(axs,DS):
    g=M[M.dataset==d]; data=[g[g.model==m].PR_AUC.values for m in MOD]
    bp=ax.boxplot(data,patch_artist=True,widths=0.55,medianprops=dict(color=INK,lw=1),whiskerprops=dict(color=INK2,lw=0.8),capprops=dict(color=INK2,lw=0.8),flierprops=dict(marker='o',ms=3,mfc=INK2,mec='none'))
    for b,m in zip(bp['boxes'],MOD): b.set_facecolor(MC[m]); b.set_edgecolor('white'); b.set_alpha(0.9)
    ax.axhline(prev[d],color=INK2,ls='--',lw=0.8); ax.text(6.4,prev[d],' no-skill',va='bottom',ha='right',fontsize=6.5,color=INK2)
    ax.set_xticks(range(1,7)); ax.set_xticklabels(MOD,rotation=45,fontsize=7); ax.set_title(DSL[d],fontsize=8.5,color=INK); ax.grid(axis='x',visible=False)
axs[0].set_ylabel('PR-AUC (15 test folds)')
fig.tight_layout(); fig.savefig(FIG+'Fig2_prauc.png',bbox_inches='tight'); plt.close()
# F3 agreement heatmaps
ST=pd.read_csv(OUT+'shap_stability.csv'); BM=pd.read_csv(OUT+'between_model.csv'); SM=['LR','RF','XGB','LGBM','CatBoost']
from matplotlib.colors import LinearSegmentedColormap
cmap=LinearSegmentedColormap.from_list('b',['#f4f9ff','#9dc8f7','#338ced','#1757ac','#0e3d7e'])
fig,axs=plt.subplots(1,3,figsize=(7.6,2.8),gridspec_kw={'wspace':0.08})
for ax,d in zip(axs,DS):
    A=np.zeros((5,5))
    for i,a in enumerate(SM):
        A[i,i]=ST[(ST.dataset==d)&(ST.model==a)].kendall_tau_mean.values[0]
    for r in BM[BM.dataset==d].itertuples():
        i,j=SM.index(r.m1),SM.index(r.m2); A[i,j]=A[j,i]=r.tau
    im=ax.imshow(A,cmap=cmap,vmin=0.2,vmax=1)
    for i in range(5):
        for j in range(5): ax.text(j,i,f'{A[i,j]:.2f}',ha='center',va='center',fontsize=6.5,color='white' if A[i,j]>0.62 else INK,weight='bold' if i==j else 'normal')
    ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(SM,rotation=45,fontsize=7); ax.set_yticklabels(SM if d=='IBM' else ['']*5,fontsize=7); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(DSL[d],fontsize=8.5,color=INK)
cb=fig.colorbar(im,ax=axs,shrink=0.8,pad=0.02); cb.set_label("Kendall's τ",color=INK2); cb.outline.set_visible(False)
fig.savefig(FIG+'Fig4_agreement.png',bbox_inches='tight'); plt.close()
# F4 concept shares
order=['Workload','Compensation','Tenure & career','Satisfaction & engagement','Training & education','Organisational unit/role','Demographics']
fig,ax=plt.subplots(figsize=(7.2,2.3))
for k,d in enumerate(DS):
    c=pd.read_csv(OUT+f'concept_{d}.csv',index_col=0); s=c[['RF','XGB','LGBM','CatBoost']].mean(axis=1).reindex(order).fillna(0)
    left=0
    for j,(name,v) in enumerate(s.items()):
        if v<=0: continue
        ax.barh(k,v,left=left,color=CAT[j],edgecolor='white',linewidth=1.5,height=0.6,label=name if k==0 or name not in ax.get_legend_handles_labels()[1] else None)
        if v>=0.06: ax.text(left+v/2,k,f'{v*100:.0f}%',ha='center',va='center',fontsize=6.5,color='#0b0b0b' if CAT[j] in ('#f2a600',) else 'white')
        left+=v
ax.set_yticks(range(3)); ax.set_yticklabels([DSL[d] for d in DS],fontsize=7.5); ax.invert_yaxis(); ax.set_xlim(0,1); ax.set_xlabel('Share of mean |SHAP| (tree ensembles, averaged)')
h,l=ax.get_legend_handles_labels(); idx=[l.index(o) for o in order if o in l]
ax.legend([h[i] for i in idx],[l[i] for i in idx],ncol=4,fontsize=6.5,frameon=False,loc='upper center',bbox_to_anchor=(0.5,-0.32)); ax.grid(axis='y',visible=False)
fig.savefig(FIG+'Fig5_concepts.png',bbox_inches='tight'); plt.close()
# F5 leakage
L=pd.read_csv(OUT+'leak_all.csv'); G=L.groupby(['dataset','model','protocol']).PR_AUC.mean().unstack()
fig,ax=plt.subplots(figsize=(6.0,2.6)); labs=[]
for k,(idx,r) in enumerate(G.reindex([(d,m) for d in DS for m in ['RF','LGBM']]).iterrows()):
    a=r['SMOTE inside training folds']; b=r['SMOTE before CV (leaky)']
    ax.plot([a,b],[k,k],color=BASE,lw=2,zorder=1)
    ax.scatter(a,k,s=40,color=CAT[0],zorder=2,edgecolor='white',linewidth=1.5,label='SMOTE inside training folds' if k==0 else None)
    ax.scatter(b,k,s=40,color=CAT[1],zorder=2,edgecolor='white',linewidth=1.5,label='SMOTE before CV (leaky)' if k==0 else None)
    ax.text(b+0.012,k,f'+{b-a:.2f}',va='center',fontsize=6.8,color=INK2); labs.append(f'{idx[0]} · {idx[1]}')
ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs,fontsize=7.5); ax.invert_yaxis(); ax.set_xlim(0.4,1.07); ax.set_xlabel('PR-AUC (mean of 15 folds)')
ax.legend(frameon=False,fontsize=7,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=2); ax.grid(axis='y',visible=False)
fig.savefig(FIG+'Fig3_leakage.png',bbox_inches='tight'); plt.close()
# F6 cost
K=pd.read_csv(OUT+'cost.csv'); V=[('uncal@0.5','Class-weighted, t = 0.5'),('uncal@t*','Class-weighted, t*'),('cal@t*','Calibrated, t*'),('cal@0.5','Calibrated, t = 0.5')]
fig,axs=plt.subplots(1,3,figsize=(7.2,2.6))
for ax,d in zip(axs,DS):
    g=K[K.dataset==d].groupby(['variant','ratio']).cost.mean()
    for j,(v,lab) in enumerate(V):
        s=g[v]; ax.plot(s.index,s.values,marker='o',ms=4,lw=2,color=CAT[[0,1,2,3][j]],label=lab)
    ax.set_xticks([2,5,10]); ax.set_xlabel('Cost ratio r = C_FN / C_FP'); ax.set_title(DSL[d],fontsize=8.5,color=INK)
axs[0].set_ylabel('Expected cost per employee\n(units of C_FP)')
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,ncol=4,frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(0.5,0.02))
fig.tight_layout(); fig.savefig(FIG+'Fig6_cost.png',bbox_inches='tight'); plt.close()
print('ok')
