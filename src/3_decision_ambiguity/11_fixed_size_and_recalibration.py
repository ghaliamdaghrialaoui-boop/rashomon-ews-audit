# Ambiguity at fixed set size and after Platt recalibration
import os, itertools, joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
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
V2 = os.path.join(ROOT, "v2")
RUNS = {42: dict(models=os.path.join(ROOT, "fixed_split", "models"), split=os.path.join(ROOT, "profiling")),
        43: dict(models=os.path.join(ROOT, "rep_seed43", "fixed_split", "models"),
                 split=os.path.join(ROOT, "rep_seed43", "split"))}
TAU, BUDGET = 0.5, 0.20
pd.set_option('display.width', 250)

def predict(m, name, Xs):
    if name in ('LogReg', 'XGBoost'):
        return m.predict_proba(Xs.reshape(len(Xs), -1))[:, 1]
    return np.concatenate([np.asarray(m(Xs[i:i + 2048], training=False)).ravel() for i in range(0, len(Xs), 2048)])

def ambiguity(p):
    d = p >= TAU
    return 100 * (d.any(axis=1) & ~d.all(axis=1)).mean()

def stable(p):
    n = int(round(BUDGET * len(p)))
    S = [set(np.argsort(-p[:, j], kind='stable')[:n]) for j in range(p.shape[1])]
    return 100 * len(set.intersection(*S)) / len(set.union(*S))

def ece(y, p, bins=10):
    e = np.clip((p * bins).astype(int), 0, bins - 1)
    return sum(abs(y[e == b].mean() - p[e == b].mean()) * (e == b).mean() for b in range(bins) if (e == b).any())

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).reshape(-1, 1)

rows = []
for P in ['B', 'J']:
    for k in [5, 10, 15]:
        H = f"W{k}"
        X, y, ids, _ = build_tensor(k, P)
        for run, cfg in RUNS.items():
            S = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", "rashomon_summary.csv"))
            R = S[(S['Presentation'] == P) & (S['Horizon'] == H)]['models_in_R'].iat[0].split(',')
            sp = pd.read_csv(os.path.join(cfg['split'], f"split_students_{P}.csv"))
            lab = ids.astype({'code_module': str, 'code_presentation': str}).merge(
                sp.astype({'code_module': str, 'code_presentation': str}), on=id_cols, how='left')['split'].values
            va, te = np.where(lab == 'val')[0], np.where(lab == 'test')[0]
            tag = f"{P}_{H}_seed42"
            sc = joblib.load(os.path.join(cfg['models'], f"scaler_{tag}.joblib"))
            Xs = sc.transform(X.reshape(-1, X.shape[2])).reshape(X.shape).astype(np.float32)
            pv, pt, pc = [], [], []
            for n in R:
                f_ = os.path.join(cfg['models'], f"{n}_{tag}." + ('joblib' if n in ('LogReg', 'XGBoost') else 'keras'))
                m = joblib.load(f_) if f_.endswith('joblib') else tf.keras.models.load_model(
                    f_, compile=False, custom_objects={'PositionalEncoding': PositionalEncoding, 'AttentionPooling': AttentionPooling})
                a, b = predict(m, n, Xs[va]), predict(m, n, Xs[te])
                cal = LogisticRegression(C=1e6).fit(logit(a), y[va])
                pv.append(a); pt.append(b); pc.append(cal.predict_proba(logit(b))[:, 1])
                tf.keras.backend.clear_session()
            pt, pc = np.column_stack(pt), np.column_stack(pc); yt = y[te]
            subs = list(itertools.combinations(range(len(R)), 3))
            rows.append({'split': run, 'Presentation': P, 'Horizon': H, 'size_R': len(R),
                         'ambiguity_%': round(ambiguity(pt), 1),
                         'ambiguity_3models_mean_%': round(np.mean([ambiguity(pt[:, list(s)]) for s in subs]), 1),
                         'ambiguity_recalibrated_%': round(ambiguity(pc), 1),
                         'ambiguity_recal_3models_%': round(np.mean([ambiguity(pc[:, list(s)]) for s in subs]), 1),
                         'top20_stable_%': round(stable(pt), 1), 'top20_stable_recal_%': round(stable(pc), 1),
                         'ECE_mean_before': round(ece(yt, pt.mean(1)), 4), 'ECE_mean_after': round(ece(yt, pc.mean(1)), 4)})
            print(rows[-1])

D = pd.DataFrame(rows).sort_values(['split', 'Presentation', 'Horizon'])
D.to_csv(os.path.join(V2, "F_size_and_calibration_checks.csv"), index=False)
print("\n===== AMBIGUITE A TAILLE FIXE ET APRES RECALIBRATION =====")
print(D.to_string(index=False))
print(f"\n[OK] {os.path.join(V2, 'F_size_and_calibration_checks.csv')}")
