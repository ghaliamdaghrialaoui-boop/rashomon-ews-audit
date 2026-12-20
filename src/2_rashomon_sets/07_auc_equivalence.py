# Paired AUC differences with the best model, non-inferiority, validation predictions
import os, glob, joblib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DATA, ROOT, PIPELINE
SCRIPT = PIPELINE
os.environ.pop('OULAD_RERUN_MODELS', None)
os.environ['OULAD_PATH'] = DATA
os.environ['OULAD_OUT'] = ROOT
os.environ['OULAD_FIXED_SPLIT'] = os.path.join(ROOT, "profiling")
src = open(SCRIPT, encoding='utf-8').read()
exec(src[:src.index("# MAIN")], globals())
import tensorflow as tf

RUNS = {42: dict(models=os.path.join(ROOT, "fixed_split", "models"), split=os.path.join(ROOT, "profiling")),
        43: dict(models=os.path.join(ROOT, "rep_seed43", "fixed_split", "models"),
                 split=os.path.join(ROOT, "rep_seed43", "split"))}
OUT = os.path.join(ROOT, "v3", "auc_equivalence"); os.makedirs(OUT, exist_ok=True)
VALP = os.path.join(ROOT, "v3", "val_predictions"); os.makedirs(VALP, exist_ok=True)
EPS, B = 0.01, 1000
NAMES = ['LogReg', 'XGBoost'] + list(DL_BUILDERS.keys())
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)

def predict(m, name, Xs):
    if name in ('LogReg', 'XGBoost'):
        return m.predict_proba(Xs.reshape(len(Xs), -1))[:, 1]
    return np.concatenate([np.asarray(m(Xs[i:i + 2048], training=False)).ravel() for i in range(0, len(Xs), 2048)])

def cluster_indices(groups):
    u, inv = np.unique(groups, return_inverse=True)
    pos = [np.where(inv == j)[0] for j in range(len(u))]
    return lambda: np.concatenate([pos[j] for j in rng.integers(0, len(u), len(u))])

rows = []
for P in ['B', 'J']:
    for k in [5, 10, 15]:
        H = f"W{k}"
        X, y, ids, _ = build_tensor(k, P)
        for run, d in RUNS.items():
            sp = pd.read_csv(os.path.join(d['split'], f"split_students_{P}.csv"))
            lab = ids.astype({'code_module': str, 'code_presentation': str}).merge(
                sp.astype({'code_module': str, 'code_presentation': str}), on=id_cols, how='left')['split'].values
            va = np.where(lab == 'val')[0]
            sc_files = glob.glob(os.path.join(d['models'], f"scaler_{P}_{H}_seed*.joblib"))
            tag = os.path.basename(sc_files[0])[len("scaler_"):-len(".joblib")]
            sc = joblib.load(sc_files[0])
            Xs = sc.transform(X.reshape(-1, X.shape[2])).reshape(X.shape).astype(np.float32)
            pv = {}
            for n in NAMES:
                f_ = os.path.join(d['models'], f"{n}_{tag}." + ('joblib' if n in ('LogReg', 'XGBoost') else 'keras'))
                if not os.path.exists(f_):
                    continue
                m = joblib.load(f_) if f_.endswith('joblib') else tf.keras.models.load_model(
                    f_, compile=False, custom_objects={'PositionalEncoding': PositionalEncoding, 'AttentionPooling': AttentionPooling})
                pv[n] = predict(m, n, Xs[va]); tf.keras.backend.clear_session()
            yv = y[va]; names = list(pv)
            out = ids.iloc[va][id_cols].astype(str).reset_index(drop=True); out['y_true'] = yv
            for n in names:
                out[f'p_{n}'] = pv[n]
            out.to_csv(os.path.join(VALP, f"pred_val_split{run}_{P}_{H}.csv"), index=False)
            auc = {n: roc_auc_score(yv, pv[n]) for n in names}
            best = max(auc, key=auc.get)
            draw = cluster_indices(ids['id_student'].values[va])
            bs_fixed = {n: [] for n in names}; bs_sel = {n: [] for n in names}
            for _ in range(B):
                i = draw()
                a = {n: roc_auc_score(yv[i], pv[n][i]) for n in names}
                mx = max(a.values())
                for n in names:
                    bs_fixed[n].append(a[n] - a[best]); bs_sel[n].append(a[n] - mx)
            for n in names:
                lf, hf = np.percentile(bs_fixed[n], [2.5, 97.5]); ls, hs = np.percentile(bs_sel[n], [2.5, 97.5])
                rows.append({'split': run, 'Presentation': P, 'Horizon': H, 'n_val': len(va), 'n_val_at_risk': int(yv.sum()),
                             'n_val_students': len(np.unique(ids['id_student'].values[va])),
                             'model': n, 'AUC_val': round(auc[n], 4), 'best_model': best, 'AUC_best': round(auc[best], 4),
                             'diff_vs_best': round(auc[n] - auc[best], 4),
                             'CI95_best_fixed': f"[{lf:.4f}, {hf:.4f}]",
                             'CI95_best_reselected': f"[{ls:.4f}, {hs:.4f}]",
                             'SE_diff': round(float(np.std(bs_fixed[n])), 4),
                             'in_R (diff >= -eps)': auc[n] >= auc[best] - EPS,
                             'not_distinguishable_from_best': bool(lf <= 0 <= hf) if n != best else True,
                             'noninferior_at_eps': bool(lf >= -EPS) if n != best else True})
            print(f"split {run} {P} {H} : n_val = {len(va)}, meilleur = {best} ({auc[best]:.4f})")

T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "auc_equivalence.csv"), index=False)
print("\n===== AUC DE VALIDATION ET DIFFERENCES APPARIEES AVEC LE MEILLEUR MODELE =====")
print(T.drop(columns=['n_val_students']).to_string(index=False))
R = T[T['in_R (diff >= -eps)'] & (T['diff_vs_best'] < 0)]
print(f"\nModeles de R (hors meilleur) : {len(R)}")
print(f"  dont IC (meilleur fixe) contenant 0           : {int(R['not_distinguishable_from_best'].sum())}")
print(f"  dont non inferieurs a la marge eps = {EPS}     : {int(R['noninferior_at_eps'].sum())}")
O = T[~T['in_R (diff >= -eps)']]
print(f"Modeles hors de R : {len(O)}, dont IC contenant 0 : {int(O['not_distinguishable_from_best'].sum())}")
print(f"Erreur standard mediane d'une difference appariee : {T.loc[T['diff_vs_best'] < 0, 'SE_diff'].median():.4f}")
print(f"\n[OK] Resultats dans {OUT}\n     Predictions de validation dans {VALP}")
