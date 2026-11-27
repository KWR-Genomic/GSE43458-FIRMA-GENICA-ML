"""
Modelado y evaluación de las tres firmas génicas (RFE, Forward y Backward).

Para cada firma se ajustan cuatro algoritmos (SVM, XGBoost, Random Forest y red
neuronal MLP) con GridSearchCV (validación cruzada estratificada de 5 pliegues)
y se evalúan una sola vez en el conjunto de prueba aislado (22 muestras).

Uso desde la raíz del repositorio:
    python src/modelado.py                 # las tres firmas
    python src/modelado.py --firmas Forward
    python src/modelado.py --modo rejilla  # usa la configuración que elija la búsqueda local

Por defecto (--modo documento) se ejecuta la búsqueda en rejilla completa, pero cada
modelo se ajusta con los hiperparámetros reportados en la Tabla 25 del documento
(HIPER_DOC). Motivo: en varias rejillas muchas combinaciones empatan en AUC y en
exactitud balanceada, y el desempate final por log-loss se decide en la cuarta cifra
decimal, que cambia entre versiones de scikit-learn. Fijar la configuración garantiza
que las cifras de prueba coincidan con el documento en cualquier entorno.

Entradas : data/firmas/*.xlsx y data/firmas/tabaquismo.csv (generados por el cuaderno 01).
Salidas  : resultados/modelado/ (tablas, figuras y el modelo final Forward + Random Forest).
"""
from pathlib import Path
import argparse
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, auc, balanced_accuracy_score, confusion_matrix,
                             f1_score, make_scorer, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')   # avisos de convergencia del MLP con solver='sgd'

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / 'data' / 'firmas'
SALIDA = RAIZ / 'resultados' / 'modelado'

# Archivos de entrada de cada firma (nombres generados por el cuaderno 01;
# el de RFE conserva su nombre original aunque contiene 15 genes).
ARCHIVOS = {
    'RFE':      ('base_entrenamiento.xlsx', 'base_prueba.xlsx'),
    'Forward':  ('5_Genes_ForwardSelection - Entrenamiento.xlsx', '5_Genes_ForwardSelection - Prueba.xlsx'),
    'Backward': ('3_Genes_BackwardElimination - Entrenamiento.xlsx', '3_Genes_BackwardElimination - Prueba.xlsx'),
}
SEMILLA = 42

# ------------------------------------------------------------------
# Rejillas de hiperparámetros (sección 7.3 del documento)
# ------------------------------------------------------------------
REJILLAS = {
    'SVM': (SVC(probability=True, class_weight='balanced', random_state=SEMILLA), {
        'modelo__kernel': ['linear', 'rbf', 'poly'],
        'modelo__C': [0.01, 0.1, 1, 10],
        'modelo__gamma': ['scale', 'auto'],
        'modelo__coef0': [0, 1]}),                      # coef0 solo afecta al kernel polinomial
    'XGBoost': (XGBClassifier(objective='binary:logistic', eval_metric='logloss',
                              random_state=SEMILLA, verbosity=0), {
        'modelo__n_estimators': [100, 200, 300],
        'modelo__max_depth': [2, 3, 5],
        'modelo__learning_rate': [0.01, 0.1, 0.3],
        'modelo__subsample': [0.8, 1.0],
        'modelo__colsample_bytree': [0.8, 1.0]}),
    'Random Forest': (RandomForestClassifier(class_weight='balanced', random_state=SEMILLA, n_jobs=-1), {
        'modelo__n_estimators': [100, 200, 300, 500],
        'modelo__max_depth': [None, 3, 5, 10],
        'modelo__min_samples_split': [2, 5, 10],
        'modelo__min_samples_leaf': [1, 2, 4],
        'modelo__criterion': ['gini', 'entropy']}),
    'Red Neuronal': (MLPClassifier(max_iter=2000, random_state=SEMILLA), {
        'modelo__hidden_layer_sizes': [(5,), (10,), (20,), (5, 5), (10, 5)],
        'modelo__activation': ['relu', 'tanh'],
        'modelo__solver': ['adam', 'sgd'],
        'modelo__alpha': [0.0001, 0.001, 0.01],
        'modelo__learning_rate_init': [0.001, 0.01]}),
}

# ------------------------------------------------------------------
# Hiperparámetros seleccionados en la ejecución original (Tabla 25 del documento)
# ------------------------------------------------------------------
HIPER_DOC = {
    'RFE': {
        'SVM': dict(C=1, coef0=0, gamma='auto', kernel='poly'),
        'XGBoost': dict(colsample_bytree=0.8, learning_rate=0.1, max_depth=2, n_estimators=300, subsample=0.8),
        'Random Forest': dict(criterion='entropy', max_depth=None, min_samples_leaf=1, min_samples_split=2,
                              n_estimators=500),
        'Red Neuronal': dict(activation='relu', alpha=0.01, hidden_layer_sizes=(10, 5), learning_rate_init=0.01,
                             solver='adam')},
    'Forward': {
        'SVM': dict(C=10, coef0=0, gamma='scale', kernel='rbf'),
        'XGBoost': dict(colsample_bytree=0.8, learning_rate=0.3, max_depth=2, n_estimators=200, subsample=0.8),
        'Random Forest': dict(criterion='gini', max_depth=3, min_samples_leaf=1, min_samples_split=2,
                              n_estimators=500),
        'Red Neuronal': dict(activation='tanh', alpha=0.0001, hidden_layer_sizes=(5, 5), learning_rate_init=0.01,
                             solver='adam')},
    'Backward': {
        'SVM': dict(C=10, coef0=0, gamma='scale', kernel='rbf'),
        'XGBoost': dict(colsample_bytree=0.8, learning_rate=0.1, max_depth=2, n_estimators=300, subsample=0.8),
        'Random Forest': dict(criterion='gini', max_depth=3, min_samples_leaf=1, min_samples_split=2,
                              n_estimators=100),
        'Red Neuronal': dict(activation='tanh', alpha=0.0001, hidden_layer_sizes=(10, 5), learning_rate_init=0.01,
                             solver='adam')},
}

# Métricas de la búsqueda: AUC como criterio principal y dos desempates
SCORING = {'auc': 'roc_auc', 'bal_acc': 'balanced_accuracy', 'logloss': 'neg_log_loss'}
ESPECIFICIDAD = make_scorer(recall_score, pos_label=0)


def refit_desempate(cv_results):
    """Mayor AUC; si hay empate, mayor exactitud balanceada; si persiste, menor log-loss."""
    r = pd.DataFrame(cv_results)
    orden = r.sort_values(['mean_test_auc', 'mean_test_bal_acc', 'mean_test_logloss'],
                          ascending=[False, False, False], kind='mergesort')
    return int(orden.index[0])


def ic_cp(k, n, a=0.05):
    """Intervalo exacto de Clopper-Pearson para una proporción k/n."""
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def puntaje(modelo, X):
    """Puntaje continuo para el AUC. En el SVM se usa la función de decisión,
    porque las probabilidades de Platt pueden quedar invertidas respecto a ella."""
    if isinstance(modelo.named_steps['modelo'], SVC):
        return modelo.decision_function(X)
    return modelo.predict_proba(X)[:, 1]


def cargar(firma):
    """Lee entrenamiento y prueba de una firma. Los genes se renombran con el prefijo G_."""
    a_train, a_test = ARCHIVOS[firma]
    tr = pd.read_excel(DATOS / a_train, sheet_name='Datos')
    te = pd.read_excel(DATOS / a_test, sheet_name='Datos')
    genes = [c for c in tr.columns if c not in ('Sample_ID', 'Clase')]
    nombres = {g: f'G_{g}' for g in genes}
    X_tr = tr[genes].rename(columns=nombres)
    X_te = te[genes].rename(columns=nombres)
    return X_tr, tr['Clase'], X_te, te['Clase'], te['Sample_ID'].astype(str).values


def _fmt(params):
    return ', '.join(f"{k.replace('modelo__', '')}={v}" for k, v in sorted(params.items()))


def optimizar(firma, nombre, X, y, cv, modo='documento'):
    """GridSearchCV con desempate. En modo 'documento' el modelo final usa HIPER_DOC
    (verificando su posición en la rejilla); en modo 'rejilla' usa la elección local.
    Devuelve el modelo reentrenado con todo el entrenamiento y un resumen en CV."""
    estimador, rejilla = REJILLAS[nombre]
    pipe = Pipeline([('escalador', MinMaxScaler()), ('modelo', estimador)])
    gs = GridSearchCV(pipe, rejilla, scoring=SCORING, refit=refit_desempate, cv=cv, n_jobs=-1)
    gs.fit(X, y)
    r = pd.DataFrame(gs.cv_results_)
    n_emp = int((r['mean_test_auc'] == r['mean_test_auc'].max()).sum())
    elegido_rejilla = _fmt(gs.best_params_)
    if modo == 'documento':
        params = {f'modelo__{k}': v for k, v in HIPER_DOC[firma][nombre].items()}
        mejor = clone(pipe).set_params(**params).fit(X, y)
        # posición de la configuración del documento dentro de la rejilla
        i = next(j for j, pr in enumerate(gs.cv_results_['params']) if pr == params)
        auc_doc = float(r['mean_test_auc'].iloc[i])
        empata = bool(np.isclose(auc_doc, r['mean_test_auc'].max()))
    else:
        params = gs.best_params_
        mejor = gs.best_estimator_
        auc_doc, empata = np.nan, True
    cvr = cross_validate(mejor, X, y, cv=cv, n_jobs=-1,
                         scoring={'auc': 'roc_auc', 'acc': 'accuracy', 'bal_acc': 'balanced_accuracy',
                                  'sens': 'recall', 'esp': ESPECIFICIDAD, 'f1': 'f1'})
    resumen = {'Modelo': nombre,
               'Hiperparámetros': _fmt(params),
               'Elección_rejilla_local': elegido_rejilla,
               'Empates_AUC_max': n_emp, 'Combinaciones': len(r),
               'Config_doc_en_AUC_max': empata}
    for k in ['auc', 'acc', 'bal_acc', 'sens', 'esp', 'f1']:
        resumen[f'CV_{k}'] = cvr[f'test_{k}'].mean()
        resumen[f'CV_{k}_sd'] = cvr[f'test_{k}'].std()
    print(f'  {nombre:13s} | {len(r):3d} combinaciones | empatadas en AUC máximo: {n_emp:3d} | {resumen["Hiperparámetros"]}')
    if modo == 'documento' and elegido_rejilla != resumen['Hiperparámetros']:
        print(f'  {"":13s}   (la rejilla local eligió: {elegido_rejilla}; '
              f'config. del documento {"empatada" if empata else "NO empatada"} en AUC máximo de CV)')
    return mejor, resumen


def evaluar_prueba(firma, modelos, X_te, y_te, ids_te):
    """Métricas en prueba con IC 95 % de Clopper-Pearson y muestras mal clasificadas."""
    filas, errores = [], []
    for nombre, m in modelos.items():
        y_pred = m.predict(X_te)
        s = puntaje(m, X_te)
        tn, fp, fn, tp = confusion_matrix(y_te, y_pred, labels=[0, 1]).ravel()
        n = len(y_te)
        acc_ci, sen_ci, esp_ci = ic_cp(tp + tn, n), ic_cp(tp, tp + fn), ic_cp(tn, tn + fp)
        filas.append({
            'Modelo': nombre, 'Test_AUC': roc_auc_score(y_te, s),
            'Test_Accuracy': (tp + tn) / n, 'Acc_IC_inf': acc_ci[0], 'Acc_IC_sup': acc_ci[1],
            'Test_Sensibilidad': tp / (tp + fn), 'Sens_IC_inf': sen_ci[0], 'Sens_IC_sup': sen_ci[1],
            'Test_Especificidad': tn / (tn + fp), 'Esp_IC_inf': esp_ci[0], 'Esp_IC_sup': esp_ci[1],
            'Test_Precision': precision_score(y_te, y_pred, zero_division=0),
            'Test_F1': f1_score(y_te, y_pred, zero_division=0),
            'Test_BalAcc': balanced_accuracy_score(y_te, y_pred),
            'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn, 'Errores': int(fp + fn)})
        for sid, yr, yp, sc in zip(ids_te, y_te, y_pred, s):
            if yr != yp:
                errores.append({'Firma': firma, 'Modelo': nombre, 'Sample_ID': sid,
                                'Clase_real': 'Tumor' if yr == 1 else 'Normal',
                                'Clase_predicha': 'Tumor' if yp == 1 else 'Normal',
                                'Puntaje': round(float(sc), 4)})
    return pd.DataFrame(filas), pd.DataFrame(errores)


def evaluar_tabaquismo(firma, modelos, X_te, y_te, ids_te):
    """Sensibilidad en tumores de no fumadores frente a fumadores (las 6 normales de prueba son de no fumadores)."""
    tab = pd.read_csv(DATOS / 'tabaquismo.csv').set_index('Sample_ID')['Tabaquismo']
    fum = tab.reindex(ids_te).values
    y = np.asarray(y_te)
    ns = fum == 'Never-smoker'
    tum_ns, tum_fu = (y == 1) & ns, (y == 1) & ~ns
    filas = []
    for nombre, m in modelos.items():
        yp, s = m.predict(X_te), puntaje(m, X_te)
        k_ns, n_ns = int((yp[tum_ns] == 1).sum()), int(tum_ns.sum())
        k_fu, n_fu = int((yp[tum_fu] == 1).sum()), int(tum_fu.sum())
        lo1, hi1 = ic_cp(k_ns, n_ns)
        lo2, hi2 = ic_cp(k_fu, n_fu)
        filas.append({'Firma': firma, 'Modelo': nombre,
                      'AUC_no_fumadores': roc_auc_score(y[ns], s[ns]),
                      'Sens_tumores_no_fumadores': k_ns / n_ns, 'Sens_nf_IC': f'[{lo1:.3f}–{hi1:.3f}]',
                      'Sens_tumores_fumadores': k_fu / n_fu, 'Sens_f_IC': f'[{lo2:.3f}–{hi2:.3f}]',
                      'Errores_no_fumadores': int((yp[ns] != y[ns]).sum())})
    return pd.DataFrame(filas)


def figuras_prueba(firma, modelos, X_te, y_te):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, (nombre, m) in zip(axes, modelos.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_te, m.predict(X_te), labels=[0, 1]),
                               display_labels=['Normal', 'Tumor']).plot(ax=ax, cmap='Blues', colorbar=False)
        ax.set_title(nombre, fontweight='bold')
    fig.suptitle(f'Matrices de confusión en prueba — firma {firma}', fontweight='bold')
    fig.tight_layout(); fig.savefig(SALIDA / f'matrices_confusion_{firma}.png', dpi=200); plt.close(fig)

    fig = plt.figure(figsize=(7, 6))
    for nombre, m in modelos.items():
        fpr, tpr, _ = roc_curve(y_te, puntaje(m, X_te))
        plt.plot(fpr, tpr, label=f'{nombre} (AUC = {auc(fpr, tpr):.3f})'.replace('.', ','))
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlabel('1 − especificidad'); plt.ylabel('Sensibilidad')
    plt.title(f'Curvas ROC en prueba — firma {firma}', fontweight='bold')
    plt.legend(loc='lower right'); plt.tight_layout()
    fig.savefig(SALIDA / f'roc_{firma}.png', dpi=200); plt.close(fig)


def correr_firma(firma, modo='documento'):
    print(f'\n===== Firma {firma} =====')
    X_tr, y_tr, X_te, y_te, ids_te = cargar(firma)
    print(f'  Entrenamiento: {X_tr.shape} | Prueba: {X_te.shape} | Genes: {[c[2:] for c in X_tr.columns]}')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    modelos, resumenes = {}, []
    for nombre in ['SVM', 'XGBoost', 'Random Forest', 'Red Neuronal']:
        modelos[nombre], res = optimizar(firma, nombre, X_tr, y_tr, cv, modo)
        resumenes.append(res)

    # Evaluación única en el conjunto de prueba
    tabla_test, tabla_err = evaluar_prueba(firma, modelos, X_te, y_te, ids_te)
    tabla_fum = evaluar_tabaquismo(firma, modelos, X_te, y_te, ids_te)
    figuras_prueba(firma, modelos, X_te, y_te)
    tabla_test.to_csv(SALIDA / f'test_{firma}.csv', index=False)
    tabla_err.to_csv(SALIDA / f'errores_test_{firma}.csv', index=False)
    tabla_fum.to_csv(SALIDA / f'tabaquismo_test_{firma}.csv', index=False)
    comp = pd.DataFrame(resumenes).merge(tabla_test, on='Modelo')
    comp.insert(0, 'Firma', firma)
    comp.to_excel(SALIDA / f'comparativa_{firma}.xlsx', index=False)

    print(tabla_test[['Modelo', 'Test_AUC', 'Test_Accuracy', 'Test_Sensibilidad', 'Test_Especificidad', 'Errores']]
          .round(3).to_string(index=False))

    # Modelo final del documento: firma Forward + Random Forest
    if firma == 'Forward':
        # siempre con la configuración del documento (500 árboles, max_depth=3, gini)
        final = clone(modelos['Random Forest']).set_params(
            **{f'modelo__{k}': v for k, v in HIPER_DOC['Forward']['Random Forest'].items()}).fit(X_tr, y_tr)
        joblib.dump({'modelo': final, 'genes': [c[2:] for c in X_tr.columns],
                     'nota': 'Pipeline MinMaxScaler + RandomForest; columnas de entrada con prefijo G_'},
                    SALIDA / 'modelo_final_forward_rf.joblib')
        print('  ✓ Modelo final guardado en resultados/modelado/modelo_final_forward_rf.joblib')
    return comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--firmas', nargs='+', default=['RFE', 'Forward', 'Backward'], choices=list(ARCHIVOS))
    ap.add_argument('--modo', default='documento', choices=['documento', 'rejilla'],
                    help='documento: hiperparámetros de la Tabla 25 (por defecto); rejilla: elección local')
    args = ap.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    tablas = [correr_firma(f, args.modo) for f in args.firmas]
    if len(tablas) > 1:
        pd.concat(tablas, ignore_index=True).to_csv(SALIDA / 'resumen_12_modelos.csv', index=False)
        print('\n✓ Resumen de los modelos en resultados/modelado/resumen_12_modelos.csv')


if __name__ == '__main__':
    main()
