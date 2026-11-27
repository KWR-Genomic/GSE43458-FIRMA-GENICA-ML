"""Figuras del documento (capítulos 5 a 8) a partir de data/firmas y resultados/modelado.
Uso: python src/figuras.py   (desde la raíz del repositorio)"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram
import umap
from pathlib import Path
RAIZ=Path(__file__).resolve().parents[1]
Z=str(RAIZ/'data'/'firmas')+'/'; MOD=str(RAIZ/'resultados'/'modelado')+'/'; O=str(RAIZ/'resultados'/'figuras')+'/'
Path(O).mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
CN,CT='#2E86C1','#C0392B'
part=pd.read_csv(Z+'particion_train_test.csv').set_index('Sample_ID')
tt=pd.read_csv(Z+'limma_topTable_train_genes.csv')
deg=pd.read_excel(Z+'907_DEGs.xlsx',sheet_name='Datos').set_index('Sample_ID')
genes=[c for c in deg.columns if c not in ('Clase','Tarea')]
tr=deg[deg.Tarea=='Entrenamiento']
def esp(x): return f'{x:.1f}'.replace('.',',')

# ---------- PCA inicial (110 muestras, todas las sondas) — requiere pca_inicial.csv del cuaderno 01
import os
if os.path.exists(Z+'pca_inicial.csv'):
    pi=pd.read_csv(Z+'pca_inicial.csv')
    fig,ax=plt.subplots(figsize=(8,5.6),dpi=200)
    for t,c in [('Normal',CN),('Tumor',CT)]:
        m=pi.Tejido==t; ax.scatter(pi.PC1[m],pi.PC2[m],c=c,s=30,alpha=.8,edgecolor='white',lw=.4,label=t)
    ax.set_xlabel(f'PC1 ({esp(pi.Var_PC1[0])} %)'); ax.set_ylabel(f'PC2 ({esp(pi.Var_PC2[0])} %)')
    ax.set_title('PCA inicial — 110 muestras, todas las sondas',fontweight='bold',loc='left'); ax.legend(frameon=False); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(O+'pca_inicial.png'); plt.close()

# ---------- volcano (train)
tt['nlp']=-np.log10(tt['P.Value']); pthr=tt.loc[tt['adj.P.Val']<0.05,'P.Value'].max()
up=(tt.logFC>=1)&(tt['adj.P.Val']<0.05); dn=(tt.logFC<=-1)&(tt['adj.P.Val']<0.05); ns=~(up|dn)
fig,ax=plt.subplots(figsize=(8.5,6.2),dpi=200)
ax.scatter(tt.logFC[ns],tt.nlp[ns],s=4,c='#BDBDBD',alpha=.5,lw=0,label='No significativo')
ax.scatter(tt.logFC[up],tt.nlp[up],s=7,c=CT,alpha=.75,lw=0,label=f'Sobreexpresado en tumor ({up.sum()})')
ax.scatter(tt.logFC[dn],tt.nlp[dn],s=7,c=CN,alpha=.75,lw=0,label=f'Subexpresado en tumor ({dn.sum()})')
for x in (-1,1): ax.axvline(x,ls='--',c='#555',lw=.8)
ax.axhline(-np.log10(pthr),ls='--',c='#555',lw=.8); ax.text(-5.9,-np.log10(pthr)+.5,'FDR = 0,05',fontsize=8.5,color='#444')
lab=['SPP1','SPINK1','MMP12','TMPRSS4','CXCL13','FABP4','SLC6A4','WIF1','TMEM100','AGER','SOSTDC1','SERTM1','C10orf67']
ymax=tt.nlp.max()
pos={'SPP1':(4.6,ymax*0.80),'SPINK1':(3.6,4.5),'MMP12':(3.6,8),'TMPRSS4':(3.9,11.5),'CXCL13':(3.6,15),
     'FABP4':(-5.9,ymax*0.62),'SLC6A4':(-5.9,ymax*0.80),'WIF1':(-5.9,ymax*0.45),'TMEM100':(-5.9,ymax*0.90),'AGER':(-5.9,ymax*0.70),
     'SOSTDC1':(-5.9,ymax*1.0),'SERTM1':(-1.0,ymax*1.04),'C10orf67':(0.2,ymax*0.97)}
for g in lab:
    r=tt[tt.gene==g].iloc[0]; tx,ty=pos[g]
    ax.annotate(g,(r.logFC,r.nlp),xytext=(tx,ty),fontsize=8.3,ha='left',va='center',arrowprops=dict(arrowstyle='-',lw=.5,color='#333'))
ax.set_xlim(-6.1,6.1); ax.set_xlabel(r'$\log_2$(Fold Change)  [Tumor − Normal]'); ax.set_ylabel(r'$-\log_{10}$(p-valor nominal)')
ax.set_title('Gráfico de volcán — entrenamiento (64 tumores vs. 24 normales), nivel de gen',fontsize=11.5,fontweight='bold',loc='left')
ax.legend(loc='upper right',frameon=True,framealpha=.95,fontsize=8.8,markerscale=2.5)
ax.spines[['top','right']].set_visible(False); ax.grid(alpha=.25,lw=.5)
fig.tight_layout(); fig.savefig(O+'volcano.png'); plt.close()

# ---------- p-value histogram
fig,ax=plt.subplots(figsize=(7,4.2),dpi=200)
ax.hist(tt['P.Value'],bins=50,color='#5D6D7E',edgecolor='white',lw=.4)
ax.set_xlabel('p-valor nominal'); ax.set_ylabel('Número de genes')
ax.set_title('Distribución de p-valores (limma, entrenamiento)',fontweight='bold',loc='left')
ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig(O+'phist.png'); plt.close()

# ---------- heatmap top 50 DEGs (train)
top50=tt[tt.regulation!='No significativo'].sort_values('adj.P.Val').head(50).gene.tolist()
X=tr[top50].T; Xz=X.sub(X.mean(axis=1),axis=0).div(X.std(axis=1),axis=0).clip(-2.5,2.5)
gl=linkage(Xz.values,'ward'); sl=linkage(Xz.T.values,'ward')
go=dendrogram(gl,no_plot=True)['leaves']; so=dendrogram(sl,no_plot=True)['leaves']
Xz=Xz.iloc[go,so]
fig=plt.figure(figsize=(11,9),dpi=200)
bx=fig.add_axes([0.13,0.905,0.80,0.02]); bx.imshow([tr.Clase.values[so]],aspect='auto',cmap=matplotlib.colors.ListedColormap([CN,CT])); bx.set_xticks([]); bx.set_yticks([0]); bx.set_yticklabels(['Tejido'],fontsize=8)
ax=fig.add_axes([0.13,0.05,0.80,0.85]); im=ax.imshow(Xz.values,aspect='auto',cmap='RdBu_r',vmin=-2.5,vmax=2.5)
ax.set_yticks(range(len(Xz))); ax.set_yticklabels(Xz.index,fontsize=6.5); ax.set_xticks([]); ax.set_xlabel('Muestras de entrenamiento (n = 88)')
ca=fig.add_axes([0.945,0.3,0.015,0.4]); fig.colorbar(im,cax=ca).set_label('Puntaje Z',fontsize=8)
fig.legend(handles=[Patch(color=CN,label='Normal'),Patch(color=CT,label='Tumor')],loc='upper center',ncol=2,frameon=False,fontsize=9,bbox_to_anchor=(0.53,0.985))
fig.savefig(O+'heatmap.png'); plt.close()

# ---------- PCA + UMAP DEGs (train)
Xs=(tr[genes]-tr[genes].mean())/tr[genes].std()
p=PCA(2).fit(Xs); P=p.transform(Xs); vr=p.explained_variance_ratio_*100
U=umap.UMAP(n_neighbors=15,min_dist=0.1,random_state=42).fit_transform(Xs)
fig,axes=plt.subplots(1,2,figsize=(12,5),dpi=200)
for ax,M,tit,xl,yl in [(axes[0],P,'PCA',f'PC1 ({esp(vr[0])} %)',f'PC2 ({esp(vr[1])} %)'),(axes[1],U,'UMAP (n_neighbors = 15)','UMAP 1','UMAP 2')]:
    for cl,c,n in [(0,CN,'Normal'),(1,CT,'Tumor')]:
        m=tr.Clase.values==cl; ax.scatter(M[m,0],M[m,1],c=c,s=26,alpha=.8,edgecolor='white',lw=.4,label=n)
    ax.set_title(tit,fontweight='bold',loc='left'); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=.25); ax.legend(frameon=False)
fig.suptitle('Proyecciones de las 88 muestras de entrenamiento sobre los 907 DEGs',fontweight='bold',x=0.01,ha='left')
fig.tight_layout(); fig.savefig(O+'pca_umap_degs.png'); plt.close()
print('PCA DEGs var',vr)

# ---------- RFE curve + importance
rc=pd.read_csv(Z+'rfe_curva.csv'); rc=rc[rc.Variables<=200]
fig,ax=plt.subplots(figsize=(8,4.3),dpi=200)
ax.errorbar(rc.Variables,rc.Accuracy,yerr=rc.AccuracySD,fmt='-o',c='#1F618D',ecolor='#AAB7B8',capsize=3,ms=5)
b=rc.loc[rc.Accuracy.idxmax()]; ax.plot(b.Variables,b.Accuracy,'o',ms=11,mfc='none',mec=CT,mew=2)
ax.annotate(f'Óptimo: {int(b.Variables)} genes\n(exactitud {b.Accuracy:.3f})'.replace('.',','),(b.Variables,b.Accuracy),xytext=(45,0.93),fontsize=8.5,arrowprops=dict(arrowstyle='-',lw=.6))
ax.set_xscale('log'); ax.set_xticks(rc.Variables); ax.set_xticklabels(rc.Variables.astype(int)); ax.set_ylim(0.85,1.03)
ax.set_xlabel('Número de genes (escala logarítmica)'); ax.set_ylabel('Exactitud (CV-5) ± DE')
ax.set_title('Eliminación recursiva de características (RFE, Random Forest)',fontweight='bold',loc='left'); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(O+'rfe_curve.png'); plt.close()
imp=pd.read_csv(Z+'rfe_importancia.csv').sort_values('Importancia')
fig,ax=plt.subplots(figsize=(7.5,5),dpi=200); ax.barh(imp.Gen,imp.Importancia,color='#5499C7')
ax.set_xlabel('Importancia (disminución media de la exactitud)'); ax.set_title('Importancia de los 15 genes de RFE',fontweight='bold',loc='left')
ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig(O+'rfe_imp.png'); plt.close()

# ---------- Forward / Backward curves
fh=pd.read_csv(Z+'forward_historia.csv'); bh=pd.read_csv(Z+'backward_historia.csv')
fig,axes=plt.subplots(1,2,figsize=(12,4.4),dpi=200)
ax=axes[0]; ax.plot(fh.Paso,fh.AUC,'-o',c='#B03A2E')
for x,g in zip(fh.Paso,fh.Gen): ax.annotate(('' if x==1 else '+')+g,(x,1),xytext=(0,-16),textcoords='offset points',ha='center',fontsize=8.5)
ax.set_ylim(0.99,1.003); ax.set_xticks(fh.Paso); ax.set_xlabel('Número de genes incorporados'); ax.set_ylabel('AUC (CV-5, entrenamiento)')
ax.text(1.1,0.9925,'SOSTDC1 solo alcanza AUC = 1,0;\nlos pasos 2 a 5 se deben al mínimo\nde cinco genes fijado por diseño',fontsize=8.3,color='#555')
ax.set_title('Selección Forward',fontweight='bold'); ax.grid(alpha=.3)
ax=axes[1]; ax.plot(bh.Genes_restantes,bh.AUC,'-o',c='#566573'); ax.invert_xaxis()
for x,g,y in zip(bh.Genes_restantes,bh.Gen_eliminado,bh.AUC):
    if g!='(ninguno)': ax.annotate('−'+g,(x,y),xytext=(0,9 if y>=1 else -14),textcoords='offset points',ha='center',fontsize=6.8,rotation=55 if y>=1 else 0)
ax.set_ylim(0.99,1.006); ax.set_xticks(bh.Genes_restantes); ax.set_xlabel('Genes restantes'); ax.set_ylabel('AUC (CV-5, entrenamiento)')
ax.set_title('Eliminación Backward (desde los 15 genes de RFE)',fontweight='bold'); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(O+'fwd_bwd.png'); plt.close()

# ---------- PCA train RFE15 + kmeans assignment (from R)
rfe=pd.read_excel(Z+'5_Genes_RFE.xlsx',sheet_name='Datos').set_index('Sample_ID')
rg=[c for c in rfe.columns if c not in ('Clase','Tarea')]
rt=rfe[rfe.Tarea=='Entrenamiento']
inter=set(pd.read_csv(Z+'tumores_intermedios_kmeans.csv').Sample_ID)
Xr=(rt[rg]-rt[rg].mean())/rt[rg].std(); pr=PCA(2).fit(Xr); Pr=pr.transform(Xr)
if Pr[rt.Clase.values==1,0].mean()<0: Pr[:,0]*=-1
vr2=pr.explained_variance_ratio_*100
fig,ax=plt.subplots(figsize=(8,5.6),dpi=200)
cl_norm=np.array([(c==0) or (i in inter) for c,i in zip(rt.Clase.values,rt.index)])
for cl,c,n in [(0,CN,'Normal'),(1,CT,'Tumor')]:
    for kk,mk,kn in [(True,'s','grupo 1'),(False,'o','grupo 2')]:
        m=(rt.Clase.values==cl)&(cl_norm==kk)
        if m.sum(): ax.scatter(Pr[m,0],Pr[m,1],c=c,marker=mk,s=40,alpha=.85,edgecolor='black' if (cl==1 and kk) else 'white',lw=.8 if (cl==1 and kk) else .4,label=f'{n} — k-means {kn}')
ax.set_xlabel(f'PC1 ({esp(vr2[0])} %)'); ax.set_ylabel(f'PC2 ({esp(vr2[1])} %)')
ax.set_title('PCA de entrenamiento con los 15 genes de RFE y grupos de k-means',fontweight='bold',loc='left'); ax.grid(alpha=.25); ax.legend(frameon=False,fontsize=8.5)
fig.tight_layout(); fig.savefig(O+'pca_km.png'); plt.close(); print('PCA RFE var',vr2)

# ---------- dendrogram train RFE15
L=linkage(Xr.values,'ward')
fig=plt.figure(figsize=(12,5.2),dpi=200); ax=fig.add_axes([0.10,0.24,0.88,0.68])
dn=dendrogram(L,no_labels=True,color_threshold=0,above_threshold_color='#444',ax=ax)
ax.set_ylabel('Distancia (Ward)'); ax.set_title('Agrupamiento jerárquico — entrenamiento (n = 88), 15 genes de RFE',fontweight='bold',loc='left')
for s in ['top','right']: ax.spines[s].set_visible(False)
order=dn['leaves']; cls=rt.Clase.values[order]; ids=rt.index.values[order]
for y0,vals,cm,lb in [(0.15,list(cls),[CN,CT],'Tejido'),(0.09,[1 if i in inter else 0 for i in ids],['#FFFFFF','#000000'],'Intermedio')]:
    b2=fig.add_axes([0.10,y0,0.88,0.05]); b2.imshow([vals],aspect='auto',cmap=matplotlib.colors.ListedColormap(cm)); b2.set_xticks([]); b2.set_yticks([0]); b2.set_yticklabels([lb])
fig.legend(handles=[Patch(color=CN,label='Normal'),Patch(color=CT,label='Tumor'),Patch(color='#000',label='Tumor de perfil intermedio (k-means)')],loc='lower center',ncol=3,frameon=False,fontsize=9)
fig.savefig(O+'dendro.png'); plt.close()
print('intermedios en dendro posiciones',[k for k,i in enumerate(ids) if i in inter], 'normales', [k for k,c in enumerate(cls) if c==0][:2],[k for k,c in enumerate(cls) if c==0][-2:])

# ---------- boxplots Forward + Backward genes (110)
fw=pd.read_excel(Z+'5_Genes_ForwardSelection.xlsx',sheet_name='Datos').set_index('Sample_ID')
bw=pd.read_excel(Z+'3_Genes_BackwardElimination.xlsx',sheet_name='Datos').set_index('Sample_ID')
fg=[c for c in fw.columns if c not in ('Clase','Tarea')]; bg=[c for c in bw.columns if c not in ('Clase','Tarea')]
D=fw.join(bw[bg])
mark={'GSM1062806':('#7B1FA2','s','GSM1062806 (normal)'),'GSM1062810':('#F57C00','D','GSM1062810 (normal)'),'GSM1062800':('#000000','^','GSM1062800 (tumor)')}
gl8=fg+bg
fig,axes=plt.subplots(2,4,figsize=(13,7),dpi=200); rng=np.random.default_rng(1)
for ax,g in zip(axes.ravel(),gl8):
    for k,(cl,c) in enumerate([(0,CN),(1,CT)]):
        v=D.loc[D.Clase==cl,g]; bp=ax.boxplot(v,positions=[k],widths=.55,patch_artist=True,showfliers=False)
        for bb in bp['boxes']: bb.set(facecolor=c,alpha=.25,edgecolor=c)
        for el in ['whiskers','caps','medians']:
            for xx in bp[el]: xx.set(color=c)
        ax.scatter(k+rng.uniform(-.18,.18,len(v)),v,s=7,c=c,alpha=.55,lw=0)
    for sid,(c,mk,lb) in mark.items():
        ax.scatter(int(D.loc[sid,'Clase']),D.loc[sid,g],s=55,c=c,marker=mk,edgecolor='white',lw=.8,zorder=5,label=lb)
    ax.set_xticks([0,1]); ax.set_xticklabels(['Normal','Tumor']); ax.grid(axis='y',alpha=.3)
    ax.set_title(f"{g}\n({'Forward' if g in fg else 'Backward'})",fontsize=10,fontweight='bold')
axes[0,0].set_ylabel('Expresión (log2)'); axes[1,0].set_ylabel('Expresión (log2)')
h,l=axes[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,0.05,1,1)); fig.savefig(O+'boxplots.png'); plt.close()

# ---------- plano Forward vs RFE
def score(df,g):
    t=df.Tarea=='Entrenamiento'; mu,sd=df.loc[t,g].mean(),df.loc[t,g].std(); Zs=(df[g]-mu)/sd
    pp=PCA(1).fit(Zs[t]); s=pp.transform(Zs)[:,0]
    if s[df.Clase.values==1].mean()<0: s=-s
    return pd.Series(s,index=df.index),pp.explained_variance_ratio_[0]
sF,vF=score(fw,fg); sR,vR=score(rfe,rg)
S=pd.DataFrame({'sR':sR,'sF':sF}).join(fw[['Clase','Tarea']])
r_all=np.corrcoef(S.sR,S.sF)[0,1]; r_n=np.corrcoef(S[S.Clase==0].sR,S[S.Clase==0].sF)[0,1]; r_t=np.corrcoef(S[S.Clase==1].sR,S[S.Clase==1].sF)[0,1]
print('plano r',r_all,r_n,r_t,'var',vF,vR); print(S.loc[['GSM1062806','GSM1062810','GSM1062800']].round(2))
fig,ax=plt.subplots(figsize=(8.2,6.6),dpi=200)
for cl,c,n in [(0,CN,'Normal'),(1,CT,'Tumor')]:
    for pt,mk in [('Entrenamiento','o'),('Prueba','^')]:
        s=S[(S.Clase==cl)&(S.Tarea==pt)]
        ax.scatter(s.sR,s.sF,c=c,marker=mk,s=34 if pt=='Entrenamiento' else 60,alpha=.75 if pt=='Entrenamiento' else .95,edgecolor='white' if pt=='Entrenamiento' else 'black',lw=.5,label=f'{n} — {pt.lower()}')
for sid in ['GSM1062806','GSM1062810','GSM1062800']:
    x,y=S.loc[sid,['sR','sF']]; ax.annotate(sid,(x,y),xytext=(x+0.9,y+0.6),fontsize=8.5,arrowprops=dict(arrowstyle='-',lw=.6))
ax.axhline(0,c='#999',lw=.6,ls=':'); ax.axvline(0,c='#999',lw=.6,ls=':')
ax.set_xlabel(f'Puntaje de la firma RFE (PC1, {esp(vR*100)} % de varianza)\n← perfil normal     perfil tumoral →')
ax.set_ylabel(f'Puntaje de la firma Forward (PC1, {esp(vF*100)} % de varianza)\n← perfil normal     perfil tumoral →')
ax.set_title('Las 110 muestras en el plano de las dos firmas',fontweight='bold',loc='left'); ax.legend(frameon=True,framealpha=.9,fontsize=8.5,loc='lower right'); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(O+'plano.png'); plt.close()
pd.Series({'r_all':r_all,'r_norm':r_n,'r_tum':r_t,'vF':vF,'vR':vR}).to_csv(O+'plano_stats.csv')

# ---------- smoking logFC scatter
nf=pd.read_csv(Z+'nofumadores_logFC.csv')
fig,ax=plt.subplots(figsize=(6.8,6.2),dpi=200)
o=nf[~nf.DEG_todos]; d=nf[nf.DEG_todos]
ax.scatter(o.logFC_todos,o.logFC_nofumadores,s=3,c='#C8C8C8',alpha=.5,lw=0,label='Resto de genes')
ax.scatter(d.logFC_todos,d.logFC_nofumadores,s=8,c='#1F618D',alpha=.7,lw=0,label='DEGs (todas las muestras de entrenamiento)')
lim=[-5,5]; ax.plot(lim,lim,'--',c='#555',lw=.8)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel('log2FC — todas las muestras de entrenamiento\n(64 tumores vs. 24 normales)'); ax.set_ylabel('log2FC — solo no fumadores\n(30 tumores vs. 24 normales)')
r_d=np.corrcoef(d.logFC_todos,d.logFC_nofumadores)[0,1]; ms=(np.sign(d.logFC_todos)==np.sign(d.logFC_nofumadores)).mean()
ax.text(-4.8,4.2,f'r (DEGs) = {r_d:.3f}\nmismo signo: {100*ms:.1f} %'.replace('.',','),fontsize=9)
ax.set_title('Efecto del tabaquismo sobre la expresión diferencial',fontweight='bold',loc='left',fontsize=10.5); ax.legend(frameon=False,fontsize=8.5,loc='lower right'); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(O+'tabaco.png'); plt.close()

# ---------- forest 12 models
d=pd.concat([pd.read_csv(MOD+f'test_{k}.csv').assign(Firma=k) for k in ['Forward','Backward','RFE']],ignore_index=True)
d['lab']=d.Firma+' · '+d.Modelo.str.replace('Red Neuronal','Red neuronal')
col={'RFE':'#7F8C8D','Forward':'#C0392B','Backward':'#2E86C1'}
plt.rcParams['font.size']=11
fig,axes=plt.subplots(1,3,figsize=(10.5,5.8),dpi=200,sharey=True); y=np.arange(len(d))[::-1]
for ax,(m,lo,hi,tit) in zip(axes,[('Test_Accuracy','Acc_IC_inf','Acc_IC_sup','Exactitud'),('Test_Sensibilidad','Sens_IC_inf','Sens_IC_sup','Sensibilidad (16 tumores)'),('Test_Especificidad','Esp_IC_inf','Esp_IC_sup','Especificidad (6 normales)')]):
    for yi,(_,r) in zip(y,d.iterrows()):
        ax.plot([r[lo],r[hi]],[yi,yi],c=col[r.Firma],lw=2,alpha=.8); ax.plot(r[m],yi,'o',c=col[r.Firma],ms=6)
    ax.set_xlim(0,1.02); ax.set_xticks([0,.25,.5,.75,1]); ax.set_xticklabels(['0','0,25','0,5','0,75','1']); ax.set_title(tit,fontweight='bold',fontsize=10.5); ax.grid(axis='x',alpha=.3)
    for bb in (3.5,7.5): ax.axhline(bb,c='#ccc',lw=.8)
axes[0].set_yticks(y); axes[0].set_yticklabels(d.lab); axes[1].set_xlabel('Valor en prueba con IC 95 % (Clopper-Pearson)')
fig.suptitle('Desempeño en el conjunto de prueba (n = 22) de los 12 modelos',fontweight='bold',x=0.02,ha='left')
fig.tight_layout(); fig.savefig(O+'forest.png'); plt.close()
print('done')
