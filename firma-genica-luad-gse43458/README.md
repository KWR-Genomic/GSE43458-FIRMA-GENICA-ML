# Firma génica para la detección de adenocarcinoma pulmonar (GSE43458)

Código del proyecto aplicado **«Identificación de una firma génica predictiva para la detección temprana del cáncer de pulmón mediante análisis transcriptómico y modelos de aprendizaje automático»**, Maestría en Ciencia de Datos, Pontificia Universidad Javeriana Cali (2026).

**Autores:** Edgar Orlando Ruiz Osorio, Seidy Katerine González Martínez y Kevin Andrés Rivera Rivera.
**Director:** Diego Luis Linares Ospina.

El proyecto sigue la metodología CRISP-DM. A partir del conjunto público GSE43458 (Affymetrix HuGene 1.0 ST; 80 adenocarcinomas y 30 tejidos pulmonares normales) se identificaron genes diferencialmente expresados, se seleccionaron tres firmas génicas y se entrenaron cuatro algoritmos de clasificación con cada una. El modelo final se evaluó en un conjunto de prueba aislado y en dos cohortes externas.

## Resultados principales

| | Resultado |
|---|---|
| Partición | 88 muestras de entrenamiento (64 tumores, 24 normales) y 22 de prueba (16 tumores, 6 normales), separadas antes de cualquier análisis supervisado |
| Expresión diferencial (limma, solo entrenamiento) | 907 genes (\|log2FC\| ≥ 1 y FDR < 0,05) |
| Firmas | RFE: 15 genes · Forward: 5 genes (SOSTDC1, SPP1, WIF1, SCGB1A1, FABP4) · Backward: 3 genes |
| Modelo final | Firma Forward + Random Forest |
| Prueba (n = 22) | AUC 0,990; sensibilidad 1,000 (16/16); especificidad 0,667 (4/6) |
| Validación externa (modelo congelado) | AUC 0,976 en GSE75037 y 0,972 en GSE32863 |

## Estructura del repositorio

```
├── notebooks/
│   ├── 01_preparacion_y_seleccion_de_firmas.ipynb   R (vía rpy2 en Colab): partición, sonda→gen, limma, RFE/Forward/Backward, tabaquismo, exploración
│   ├── 02_modelado_y_evaluacion.ipynb                Python: 4 algoritmos × 3 firmas, GridSearchCV, evaluación en prueba
│   └── 03_validacion_externa.ipynb                   Python: modelo final en GSE75037 y GSE32863
├── src/
│   ├── modelado.py          lógica del cuaderno 02 (también se puede ejecutar como script)
│   ├── figuras.py           figuras de los capítulos 5 a 8 del documento
│   └── flujo_crisp_dm.py    diagrama del flujo del proyecto (Figura 1)
├── data/
│   └── firmas/              salidas del cuaderno 01: Excel de las firmas, partición, resultados de limma, etc.
├── resultados/
│   ├── modelado/            métricas en prueba, errores, tabaquismo, curvas ROC, matrices de confusión y modelo final
│   ├── validacion_externa/  tablas y figuras de la validación externa
│   └── figuras/             figuras del documento
└── app/                     prototipo demostrativo (Streamlit)
```

## Cómo reproducir los resultados

Los cuadernos están pensados para **Google Colab** y se ejecutan en orden. Al iniciar, cada uno clona este repositorio si no se está ejecutando desde él (antes de usarlos, reemplace `<usuario>` en la variable `REPO_URL` de la primera celda de código).

1. **`01_preparacion_y_seleccion_de_firmas.ipynb`** (R). Descarga GSE43458 desde GEO y genera todos los archivos de `data/firmas/`. La primera ejecución tarda entre 10 y 20 minutos por la instalación de los paquetes de Bioconductor. Las salidas ya están incluidas en el repositorio, así que puede omitirse para reproducir solo el modelado.
2. **`02_modelado_y_evaluacion.ipynb`** (Python). Ajusta y evalúa los 12 modelos y guarda el modelo final. Equivale a ejecutar `python src/modelado.py` desde la raíz.
3. **`03_validacion_externa.ipynb`** (Python). Descarga las cohortes GSE75037 y GSE32863 desde GEO y evalúa el modelo final en tres variantes: congelado, calibrado con normales de referencia y re-entrenado.
4. **Figuras:** `python src/flujo_crisp_dm.py` y `python src/figuras.py`. La figura del PCA inicial requiere `data/firmas/pca_inicial.csv`, que genera el cuaderno 01.

En local:

```bash
pip install -r requirements.txt
python src/modelado.py
python src/figuras.py
```

El cuaderno 01 requiere R (4.4 o superior) con `GEOquery`, `limma`, `Biobase`, `AnnotationDbi` y `hugene10sttranscriptcluster.db` (Bioconductor), y `caret`, `randomForest`, `ROCR` y `cluster` (CRAN). Las versiones usadas están en `data/firmas/versiones_R.txt`.

### Verificación

Al ejecutar los cuadernos deben obtenerse estos valores (los cuadernos verifican automáticamente los marcados con ✓):

| Paso | Valor esperado |
|---|---|
| Partición (cuaderno 01) | ✓ 88 de entrenamiento y las mismas 22 muestras de prueba |
| Sonda → gen | 18.865 genes únicos |
| limma | 907 DEGs (235 sobreexpresados, 672 subexpresados) |
| Firmas | RFE 15 genes; Forward: SOSTDC1, SPP1, WIF1, SCGB1A1, FABP4; Backward: SERTM1, CAV2, TRHDE |
| PCA inicial | PC1 23,6 % y PC2 9,9 % de varianza |
| 12 modelos en prueba (cuaderno 02) | AUC de la Tabla 28 del documento (p. ej., RFE 0,979 en los cuatro algoritmos; Backward + RF 0,896) |
| Modelo final en prueba (cuaderno 02) | AUC 0,990; 16/16 tumores y 4/6 normales |
| Validación externa (cuaderno 03) | ✓ reproduce el AUC de prueba; AUC 0,976 (GSE75037) y 0,972 (GSE32863) |

## Correspondencia con el documento

| Sección del documento | Código | Salidas |
|---|---|---|
| 5. Comprensión de los datos (PCA inicial, muestras atípicas) | cuaderno 01, secciones 2 y 12 | `data/firmas/pca_inicial.csv`, `outliers_exploratorio.csv` |
| 6.1 Partición | cuaderno 01, sección 3 | `particion_train_test.csv` |
| 6.2 De sondas a genes | cuaderno 01, sección 4 | `mapeo_sondas_genes.csv`, `resumen_colapso_sonda_gen.csv` |
| 6.3 Expresión diferencial | cuaderno 01, sección 5 | `limma_topTable_train_genes.csv`, `907_DEGs.xlsx` |
| 6.4 Selección de características | cuaderno 01, secciones 6 a 8 | `rfe_curva.csv`, `forward_historia.csv`, `backward_historia.csv`, Excel de las firmas |
| 6.5 Exploración no supervisada | cuaderno 01, sección 12 | `pca_kmeans_resumen.csv`, `tumores_intermedios_kmeans.csv` |
| 6.6 Tabaquismo | cuaderno 01, sección 11 | `nofumadores_*.csv`, `tabaquismo_tumores_genes_firmas.csv` |
| 7. Modelado | cuaderno 02 / `src/modelado.py` | `resultados/modelado/comparativa_*.xlsx` |
| 8.1–8.4 Evaluación en prueba | cuaderno 02 | `test_*.csv`, `errores_test_*.csv`, `tabaquismo_test_*.csv` |
| 8.6 Validación externa | cuaderno 03 | `resultados/validacion_externa/` |
| Figuras de los capítulos 1 y 5 a 8 | `src/flujo_crisp_dm.py`, `src/figuras.py` | `resultados/figuras/` |

## Notas metodológicas

- El conjunto de prueba se separó antes del análisis de expresión diferencial y no intervino en la selección de genes ni en el ajuste de los modelos.
- La expresión diferencial y la selección de genes se hicieron con todo el conjunto de entrenamiento antes de la validación cruzada, por lo que las métricas de validación cruzada están sesgadas al alza (sección 7.5 del documento). Las conclusiones sobre el desempeño se basan en el conjunto de prueba y en la validación externa. Repetir la selección dentro de cada pliegue (validación cruzada anidada) queda como trabajo futuro.
- **Versión de scikit-learn y hiperparámetros.** La ejecución original se hizo en Google Colab con scikit-learn 1.6.1, versión fijada en `requirements.txt` y en la primera celda de los cuadernos 02 y 03. Con esa versión la búsqueda en rejilla elige exactamente las configuraciones de la Tabla 25 y los 12 modelos reproducen la Tabla 28. Con otras versiones el Random Forest puede producir probabilidades distintas con la misma semilla (por ejemplo, con 1.9 el Random Forest de la firma Backward da AUC 0,865 en lugar de 0,896), y como en varias rejillas decenas de combinaciones empatan en AUC y exactitud balanceada, el desempate por log-loss puede elegir otra configuración. Por eso `src/modelado.py` ajusta por defecto cada modelo con la configuración del documento (diccionario `HIPER_DOC`) e informa si la elección local de la rejilla difiere; con `--modo rejilla` usa la elección local. El modelo final (Forward + Random Forest: 500 árboles, `max_depth=3`, criterio de Gini, `class_weight='balanced'`, `random_state=42`) se guarda siempre con la configuración del documento.
- En la validación externa, el umbral de 0,5 fijado en GSE43458 no se transfiere a la plataforma Illumina sin calibración (sección 8.6).
- Para las cohortes externas, la estandarización por gen dentro de cada cohorte no modifica el modelo: el Random Forest solo usa umbrales por variable, y el cuaderno 03 verifica que las probabilidades en la prueba de GSE43458 son idénticas.

## Datos

- **GSE43458** — Kabbout *et al.*, *Clin. Cancer Res.*, 2013. Plataforma GPL6244.
- **GSE75037** — Girard *et al.*, *Clin. Cancer Res.*, 2016. Plataforma GPL6884.
- **GSE32863** — Selamat *et al.*, *Genome Res.*, 2012. Plataforma GPL6884.

Los datos son públicos y se descargan de [GEO](https://www.ncbi.nlm.nih.gov/geo/) desde los cuadernos. Las descargas se guardan en `data/geo/`, que no se incluye en el repositorio.

## Aviso

Este trabajo es una prueba de concepto académica. Ni los modelos ni el prototipo constituyen una herramienta diagnóstica.

## Licencia

[MIT](LICENSE).
