"""Diagrama del flujo del proyecto según CRISP-DM (Figura 1 del documento)."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(10,12.5),dpi=200); ax.set_xlim(0,10); ax.set_ylim(0,12.5); ax.axis('off')
fases=[('1. Comprensión\ndel negocio','#1B4F72',[
  'Detección temprana de adenocarcinoma pulmonar (LUAD)',
  'Criterios de éxito: AUC > 0,85; sensibilidad y especificidad > 80 %; 5 a 20 genes']),
 ('2. Comprensión\nde los datos','#21618C',[
  'GSE43458 · GPL6244 (Affymetrix HuGene 1.0 ST) · 33 252 sondas',
  '110 muestras: 80 LUAD (40 fumadores, 40 no fumadores) + 30 normales',
  'Exploración: PCA inicial, valores atípicos, metadatos clínicos']),
 ('3. Preparación\nde los datos','#2874A6',[
  'Partición estratificada 80/20 antes de toda selección: 88 entrenamiento / 22 prueba',
  'Sonda → gen: máximo IQR en entrenamiento → 18 865 genes',
  'limma solo en entrenamiento (|log2FC| ≥ 1; FDR < 0,05) → 907 DEGs',
  'Selección: RFE (15 genes) · Forward (5 genes) · Backward (3 genes)',
  'Exploración no supervisada y análisis complementario en no fumadores']),
 ('4. Modelado','#2E86C1',[
  'SVM, Random Forest, XGBoost y red neuronal (MLP) por firma = 12 modelos',
  'GridSearchCV (CV-5); desempate: AUC → exactitud balanceada → log-loss']),
 ('5. Evaluación','#3498DB',[
  'Conjunto de prueba aislado (16 tumores, 6 normales) con IC 95 % de Clopper-Pearson',
  'Errores por muestra, estratificación por tabaquismo, interpretación biológica',
  'Modelo final: firma Forward + Random Forest (AUC 0,990)',
  'Validación externa en GSE75037 y GSE32863 (AUC 0,976 y 0,972)']),
 ('6. Despliegue','#85C1E9',[
  'Prototipo demostrativo en Streamlit con la firma Forward'])]
y=12.2
for i,(t,c,items) in enumerate(fases):
    h=0.42*len(items)+0.35
    y0=y-h
    ax.add_patch(FancyBboxPatch((0.1,y0),2.3,h,boxstyle='round,pad=0.02,rounding_size=0.12',fc=c,ec='none'))
    ax.text(1.25,y0+h/2,t,ha='center',va='center',color='white' if i<5 else '#1B2631',fontsize=11,fontweight='bold')
    ax.add_patch(FancyBboxPatch((2.6,y0),7.3,h,boxstyle='round,pad=0.02,rounding_size=0.12',fc='#F4F6F7',ec=c,lw=1.4,ls='-'))
    for k,it in enumerate(items):
        ax.text(2.8,y0+h-0.33-0.42*k,'• '+it,ha='left',va='center',fontsize=9,color='#1B2631')
    if i<5:
        ax.annotate('',xy=(1.25,y0-0.33),xytext=(1.25,y0-0.03),arrowprops=dict(arrowstyle='-|>',color='#566573',lw=1.5))
    y=y0-0.38
from pathlib import Path
O=Path(__file__).resolve().parents[1]/'resultados'/'figuras'; O.mkdir(parents=True,exist_ok=True)
fig.savefig(O/'flujo_crisp_dm.png',bbox_inches='tight')
