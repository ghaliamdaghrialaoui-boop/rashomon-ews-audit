# Validation and test AUC of every model and Rashomon sets
import os, glob, joblib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DATA, ROOT, PIPELINE
os.environ.pop('OULAD_RERUN_MODELS', None)
os.environ['OULAD_PATH'] = DATA
os.environ['OULAD_OUT'] = ROOT
os.environ['OULAD_FIXED_SPLIT'] = os.path.join(ROOT, "profiling")
SCRIPT = PIPELINE
src = open(SCRIPT, encoding='utf-8').read()
exec(src[:src.index("# MAIN")], globals())
import tensorflow as tf

RUNS = {42: dict(models=os.path.join(ROOT, "fixed_split", "models"),
                 split=os.path.join(ROOT, "profiling"),
                 preds=os.path.join(ROOT, "fixed_split", "predictions")),
        43: dict(models=os.path.join(ROOT, "rep_seed43", "fixed_split", "models"),
                 split=os.path.join(ROOT, "rep_seed43", "split"),
                 preds=os.path.join(ROOT, "rep_seed43", "fixed_split", "predictions"))}
OUT = os.path.join(ROOT, "rashomon_validation"); os.makedirs(OUT, exist_ok=True)
EPS, TAU = 0.01, 0.5
NAMES = ['LogReg', 'XGBoost'] + list(DL_BUILDERS.keys())
pd.set_option('display.width', 250)

def predict(m, name, Xs):
    if name in ('LogReg', 'XGBoost'):
        return m.predict_proba(Xs.reshape(len(Xs), -1))[:, 1]
    return np.concatenate([np.asarray(m(Xs[i:i + 2048], training=False)).ravel()
                           for i in range(0, len(Xs), 2048)])

def rashomon(auc):
    best = max(auc.values())
    return sorted(m for m, a in auc.items() if a >= best - EPS)

auc_rows, cmp_rows = [], []
for P in ['B', 'J']:
    for k in [5, 10, 15]:
        H = f"W{k}"
        X, y, ids, _ = build_tensor(k, P)
        for run, d in RUNS.items():
            sp = pd.read_csv(os.path.join(d['split'], f"split_students_{P}.csv"))
            lab = ids.astype({'code_module': str, 'code_presentation': str}).merge(
                sp.astype({'code_module': str, 'code_presentation': str}), on=id_cols, how='left')['split'].values
            va, te = np.where(lab == 'val')[0], np.where(lab == 'test')[0]
            sc_files = glob.glob(os.path.join(d['models'], f"scaler_{P}_{H}_seed*.joblib"))
            if not sc_files:
                print(f"[!] modeles absents : split {run}, {P} {H}"); continue
            tag = os.path.basename(sc_files[0])[len("scaler_"):-len(".joblib")]
            sc = joblib.load(sc_files[0])
            Fn = X.shape[2]
            Xs = sc.transform(X.reshape(-1, Fn)).reshape(X.shape).astype(np.float32)
            p_va, p_te = {}, {}
            for n in NAMES:
                f_ = os.path.join(d['models'], f"{n}_{tag}." + ('joblib' if n in ('LogReg', 'XGBoost') else 'keras'))
                if not os.path.exists(f_):
                    continue
                m = joblib.load(f_) if f_.endswith('joblib') else tf.keras.models.load_model(
                    f_, compile=False, custom_objects={'PositionalEncoding': PositionalEncoding,
                                                       'AttentionPooling': AttentionPooling})
                p_va[n], p_te[n] = predict(m, n, Xs[va]), predict(m, n, Xs[te])
                tf.keras.backend.clear_session()
            auc_va = {n: roc_auc_score(y[va], p) for n, p in p_va.items()}
            auc_te = {n: roc_auc_score(y[te], p) for n, p in p_te.items()}
            saved = pd.read_csv(os.path.join(d['preds'], f"pred_{tag}.csv"))
            chk = ids.iloc[te][id_cols].reset_index(drop=True).astype(str).merge(
                saved.astype({c: str for c in id_cols}), on=id_cols, how='left')
            max_gap = max(np.nanmax(np.abs(chk[f'p_{n}'].values - p_te[n])) for n in p_te if f'p_{n}' in chk)
            for n in p_te:
                auc_rows.append({'split': run, 'Presentation': P, 'Horizon': H, 'model': n,
                                 'AUC_val': round(auc_va[n], 4), 'AUC_test': round(auc_te[n], 4)})
            R_va, R_te = rashomon(auc_va), rashomon(auc_te)
            amb = lambda R: 100 * (pd.DataFrame({n: p_te[n] >= TAU for n in R}).nunique(axis=1) > 1).mean()
            cmp_rows.append({'split': run, 'Presentation': P, 'Horizon': H,
                             'n_val': len(va), 'n_test': len(te),
                             'R_on_test': ','.join(R_te), 'R_on_val': ','.join(R_va),
                             'identical': R_va == R_te,
                             'jaccard_R': round(len(set(R_va) & set(R_te)) / len(set(R_va) | set(R_te)), 2),
                             'ambiguity_test_%_R_test': round(amb(R_te), 1),
                             'ambiguity_test_%_R_val': round(amb(R_va), 1),
                             'max_gap_vs_saved_preds': round(float(max_gap), 5)})
            print(f"split {run} {P} {H} : R_test={R_te} | R_val={R_va}")

A = pd.DataFrame(auc_rows); C = pd.DataFrame(cmp_rows)
A.to_csv(os.path.join(OUT, "auc_val_test_by_model.csv"), index=False)
C.to_csv(os.path.join(OUT, "rashomon_val_vs_test.csv"), index=False)
print("\n===== TABLEAU 3 : AUC de TEST par modele (lignes) et horizon (colonnes) =====")
print(A.pivot_table(index=['split', 'Presentation', 'model'], columns='Horizon', values='AUC_test')
       [['W5', 'W10', 'W15']].round(3).to_string())
print("\n===== ENSEMBLE DE RASHOMON : defini sur la validation vs sur le test =====")
print(C.to_string(index=False))
print(f"\nEnsembles identiques dans {int(C['identical'].sum())}/{len(C)} cas ; "
      f"ecart max avec les predictions sauvegardees = {C['max_gap_vs_saved_preds'].max()} (doit etre ~0)")
print(f"[OK] Resultats dans {OUT}")
