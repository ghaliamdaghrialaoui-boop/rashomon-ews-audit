# Sensitivity to the tolerance epsilon and mean-ensemble selection
import os, itertools, joblib, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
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
RUNS = {42: dict(models=os.path.join(ROOT, "fixed_split", "models"), split=os.path.join(ROOT, "profiling"),
                 pred=os.path.join(ROOT, "fixed_split", "predictions")),
        43: dict(models=os.path.join(ROOT, "rep_seed43", "fixed_split", "models"),
                 split=os.path.join(ROOT, "rep_seed43", "split"),
                 pred=os.path.join(ROOT, "rep_seed43", "fixed_split", "predictions"))}
AUCS = pd.read_csv(os.path.join(ROOT, "rashomon_validation", "auc_val_test_by_model.csv"))
K_MAIN, M_AHEAD, TAU, B, BUDGET = 40, 5, 0.5, 1000, 0.20
PAIRS = [(5, 10), (10, 15)]
DONOR_SPLITS = ('val', 'test')
DELTAS = [0.0, 0.05, 0.10, 0.15]
BINS = [0.0, 0.2, 0.3, 0.4, 0.45, 0.5]
OUTD = os.path.join(V2, "reviewer_checks"); os.makedirs(OUTD, exist_ok=True)
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)
F = {c: i for i, c in enumerate(FEATURE_COLS)}
DYN = [i for i, c in enumerate(FEATURE_COLS) if c not in static_cols]
STAT = [F[c] for c in static_cols]

def rederive(X):
    X = X.copy()
    clicks, nsub, avg = X[:, :, F['total_clicks']], X[:, :, F['num_submissions']], X[:, :, F['avg_score']]
    X[:, :, F['cumulative_clicks']] = np.cumsum(clicks, 1)
    X[:, :, F['click_slope']] = expanding_slope(clicks)
    X[:, :, F['cumulative_avg_score']] = np.cumsum(avg * nsub, 1) / np.maximum(np.cumsum(nsub, 1), 1)
    X[:, :, F['score_slope']] = expanding_slope(avg, nsub > 0)
    return X

def summary(Xw):
    nsub = Xw[:, :, F['num_submissions']]
    w = np.maximum(nsub.sum(1), 1e-9)
    return np.column_stack([
        Xw[:, :, F['active_days']].mean(1), Xw[:, :, F['total_clicks']].mean(1), nsub.sum(1),
        np.where(nsub.sum(1) > 0, (Xw[:, :, F['submission_delay']] * nsub).sum(1) / w, 0.0),
        np.where(nsub.sum(1) > 0, (Xw[:, :, F['avg_score']] * nsub).sum(1) / w, 0.0)])

def rash_names(run, P, H):
    R = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", "rashomon_summary.csv"))
    return R[(R['Presentation'] == P) & (R['Horizon'] == H)]['models_in_R'].iat[0].split(',')

def load_models(run, P, H, names=None):
    names = names or rash_names(run, P, H)
    md, tag = RUNS[run]['models'], f"{P}_{H}_seed42"
    sc = joblib.load(os.path.join(md, f"scaler_{tag}.joblib")); ms = {}
    for n in names:
        if n in ('LogReg', 'XGBoost'):
            ms[n] = joblib.load(os.path.join(md, f"{n}_{tag}.joblib"))
        else:
            ms[n] = tf.keras.models.load_model(os.path.join(md, f"{n}_{tag}.keras"), compile=False,
                                               custom_objects={'PositionalEncoding': PositionalEncoding,
                                                               'AttentionPooling': AttentionPooling})
    return sc, ms

def predict_all(sc, ms, X):
    Xs = sc.transform(X.reshape(-1, X.shape[2])).reshape(X.shape).astype(np.float32)
    out = {}
    for n, m in ms.items():
        if n in ('LogReg', 'XGBoost'):
            out[n] = m.predict_proba(Xs.reshape(len(Xs), -1))[:, 1]
        else:
            out[n] = np.concatenate([np.asarray(m(Xs[i:i + 2048], training=False)).ravel()
                                     for i in range(0, len(Xs), 2048)])
    return pd.DataFrame(out)

def ci_mean(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)

TENS = {}
for P in ['B', 'J']:
    for k in [5, 10, 15]:
        X, y, ids, _ = build_tensor(k, P)
        TENS[(P, k)] = {'X': X, 'y': y, 'ids': ids, 'pos': {tuple(r): i for i, r in enumerate(ids[id_cols].values)}}

print("\n########## A. PLANS MONO-MODELE AVEC MARGE ##########")
rowsA, rowsProf = [], []
for run, cfg in RUNS.items():
    for P in ['B', 'J']:
        split = pd.read_csv(os.path.join(cfg['split'], f"split_students_{P}.csv"))
        for k, kt in PAIRS:
            H, Ht = f"W{k}", f"W{kt}"
            print(f"  split {run} {P} : plan a {H}, verifie a {Ht}")
            sc_t, ms_t = load_models(run, P, Ht)
            if 'XGBoost' not in ms_t:
                print("    XGBoost absent de R, configuration ignoree"); continue
            a = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
            pc = [c for c in a.columns if c.startswith('p_')]
            tgt = a[(a[pc] >= TAU).all(axis=1)].reset_index(drop=True)
            Tk, Tt = TENS[(P, k)], TENS[(P, kt)]
            tgt = tgt[[tuple(x) in Tk['pos'] for x in tgt[id_cols].values]].reset_index(drop=True)
            si = np.array([Tk['pos'][tuple(x)] for x in tgt[id_cols].values])
            ids_k = Tk['ids'].merge(split, on=id_cols, how='left')
            cand = np.array([i for i, r in enumerate(ids_k[id_cols].values)
                             if ids_k['split'].iat[i] in DONOR_SPLITS and tuple(r) in Tt['pos']])
            train_idx = np.where(ids_k['split'].values == 'train')[0]
            past_all = Tk['X'][:, :, DYN].reshape(len(Tk['X']), -1)
            nz = StandardScaler().fit(past_all[train_idx])
            fut_all = Tt['X'][[Tt['pos'][tuple(r)] for r in ids_k[id_cols].values[cand]]][:, k:kt]
            sd = summary(fut_all).std(0) + 1e-9
            recs, prof = [], []
            for mod in np.unique(tgt['code_module'].values):
                mm = tgt['code_module'].values == mod
                cm = ids_k['code_module'].values[cand] == mod
                if cm.sum() < 5:
                    continue
                c_idx, c_fut = cand[cm], fut_all[cm]
                nn = NearestNeighbors(n_neighbors=min(K_MAIN + 1, len(c_idx))).fit(nz.transform(past_all[c_idx]))
                _, nb = nn.kneighbors(nz.transform(past_all[si[mm]]))
                for s, nbs in zip(si[mm], nb):
                    nbs = np.array([j for j in nbs if c_idx[j] != s][:K_MAIN])
                    if len(nbs) == 0:
                        continue
                    past = Tk['X'][s]
                    Xcf = np.repeat(np.concatenate([past, np.zeros((kt - k, past.shape[1]), np.float32)])[None], len(nbs), 0)
                    Xcf[:, k:, :] = c_fut[nbs]; Xcf[:, k:, STAT] = past[0, STAT]
                    pr = predict_all(sc_t, ms_t, rederive(Xcf))
                    ref = summary(past[None, max(0, k - M_AHEAD):])[0] * np.array([1, 1, M_AHEAD / min(k, M_AHEAD), 1, 1])
                    cost = (np.abs(summary(Xcf[:, k:]) - ref) / sd).sum(1)
                    names = list(pr.columns); Pm = pr.values
                    px = pr['XGBoost'].values; oth = pr.drop(columns='XGBoost').values
                    rec = {'student': s}
                    for d in DELTAS:
                        ok = px < TAU - d
                        if ok.any():
                            b = np.where(ok)[0][cost[ok].argmin()]
                            rec[f'invalid_{d}'] = float((oth[b] >= TAU).any())
                            rec[f'pxgb_{d}'] = px[b]
                    sym = []
                    for j in range(len(names)):
                        ok = Pm[:, j] < TAU
                        if ok.any():
                            b = np.where(ok)[0][cost[ok].argmin()]
                            sym.append(float((np.delete(Pm[b], j) >= TAU).any()))
                    rec['invalid_symmetric'] = np.mean(sym) if sym else np.nan
                    recs.append(rec)
                    ok = np.where(px < TAU)[0]
                    prof += [(px[b], float((oth[b] >= TAU).any())) for b in ok]
            R_ = pd.DataFrame(recs)
            row = {'split': run, 'Presentation': P, 'Horizon': H, 'students': len(R_)}
            for d in DELTAS:
                if f'invalid_{d}' not in R_:
                    continue
                m_, lo, hi = ci_mean(R_[f'invalid_{d}'])
                row[f'plan_found_delta{d}_%'] = round(100 * R_[f'invalid_{d}'].notna().mean(), 1)
                row[f'invalid_delta{d}_%'] = round(m_, 1)
                row[f'invalid_delta{d}_CI95'] = f"[{lo:.1f}, {hi:.1f}]"
                row[f'median_pXGB_delta{d}'] = round(R_[f'pxgb_{d}'].median(), 3)
            m_, lo, hi = ci_mean(R_['invalid_symmetric'])
            row['invalid_symmetric_%'] = round(m_, 1); row['invalid_symmetric_CI95'] = f"[{lo:.1f}, {hi:.1f}]"
            rowsA.append(row); print(row)
            pf = pd.DataFrame(prof, columns=['pxgb', 'invalid'])
            pf['bin'] = pd.cut(pf['pxgb'], BINS, right=False)
            for bn, g in pf.groupby('bin', observed=True):
                rowsProf.append({'split': run, 'Presentation': P, 'Horizon': H, 'XGBoost_risk': str(bn),
                                 'candidates': len(g), 'invalid_for_another_model_%': round(100 * g['invalid'].mean(), 1)})
TA = pd.DataFrame(rowsA); TA.to_csv(os.path.join(OUTD, "A_single_plan_margin.csv"), index=False)
TP = pd.DataFrame(rowsProf); TP.to_csv(os.path.join(OUTD, "A_invalidity_profile.csv"), index=False)

print("\n########## B. SENSIBILITE A EPSILON ##########")

def amb(p):
    d = p >= TAU
    return (d.any(axis=1) & ~d.all(axis=1)).astype(float)

def stable(p):
    n = int(round(BUDGET * len(p)))
    S = [set(np.argsort(-p[:, j], kind='stable')[:n]) for j in range(p.shape[1])]
    return 100 * len(set.intersection(*S)) / len(set.union(*S))

rowsB = []
for run, cfg in RUNS.items():
    for P in ['B', 'J']:
        for H in ['W5', 'W10', 'W15']:
            a = AUCS[(AUCS['split'] == run) & (AUCS['Presentation'] == P) & (AUCS['Horizon'] == H)]
            d = pd.read_csv(os.path.join(cfg['pred'], f"pred_{P}_{H}_seed42.csv"))
            for eps in [0.005, 0.01, 0.02]:
                R = sorted(a.loc[a['AUC_val'] >= a['AUC_val'].max() - eps, 'model'])
                p = d[[f'p_{m}' for m in R]].values
                v = amb(p); m_, lo, hi = ci_mean(v)
                subs = list(itertools.combinations(range(len(R)), 3))
                rowsB.append({'split': run, 'Presentation': P, 'Horizon': H, 'epsilon': eps, 'size_R': len(R),
                              'models_in_R': ','.join(R), 'ambiguity_%': round(m_, 1), 'CI95': f"[{lo:.1f}, {hi:.1f}]",
                              'ambiguity_3models_%': round(np.mean([100 * amb(p[:, list(s)]).mean() for s in subs]), 1) if subs else np.nan,
                              'top20_stable_%': round(stable(p), 1) if len(R) > 1 else 100.0})
TB = pd.DataFrame(rowsB); TB.to_csv(os.path.join(OUTD, "B_epsilon_sensitivity.csv"), index=False)

print("\n########## C. ENSEMBLE MOYEN APRES RECALIBRATION ##########")

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).reshape(-1, 1)

def topset(s, n):
    return set(np.argsort(-s, kind='stable')[:n])

def jac(a, b):
    return len(a & b) / max(len(a | b), 1)

def J2(p, n):
    q = 2; js = []
    for A in itertools.combinations(range(p.shape[1]), q):
        rest = [i for i in range(p.shape[1]) if i not in A]
        for Bs in itertools.combinations(rest, q):
            if A < Bs:
                js.append(jac(topset(p[:, list(A)].mean(1), n), topset(p[:, list(Bs)].mean(1), n)))
    return np.mean(js) if js else np.nan

rowsC = []
for run, cfg in RUNS.items():
    for P in ['B', 'J']:
        sp = pd.read_csv(os.path.join(cfg['split'], f"split_students_{P}.csv"))
        for k in [5, 10, 15]:
            H = f"W{k}"; T = TENS[(P, k)]
            lab = T['ids'].astype({'code_module': str, 'code_presentation': str}).merge(
                sp.astype({'code_module': str, 'code_presentation': str}), on=id_cols, how='left')['split'].values
            va, te = np.where(lab == 'val')[0], np.where(lab == 'test')[0]
            sc, ms = load_models(run, P, H)
            pv, pt = predict_all(sc, ms, T['X'][va]), predict_all(sc, ms, T['X'][te])
            pc = np.column_stack([LogisticRegression(C=1e6).fit(logit(pv[c].values), T['y'][va])
                                  .predict_proba(logit(pt[c].values))[:, 1] for c in pt.columns])
            pt = pt.values; yt = T['y'][te]; n = int(round(BUDGET * len(te)))
            Sb, Sa = topset(pt.mean(1), n), topset(pc.mean(1), n)
            rowsC.append({'split': run, 'Presentation': P, 'Horizon': H, 'size_R': pt.shape[1],
                          'jaccard_mean_selection_before_after': round(jac(Sb, Sa), 3),
                          'precision_before_%': round(100 * yt[list(Sb)].mean(), 1),
                          'precision_after_%': round(100 * yt[list(Sa)].mean(), 1),
                          'J2_before': round(J2(pt, n), 3), 'J2_after': round(J2(pc, n), 3)})
            print(rowsC[-1]); tf.keras.backend.clear_session()
TC = pd.DataFrame(rowsC); TC.to_csv(os.path.join(OUTD, "C_ensemble_after_recalibration.csv"), index=False)

print("\n===== A. INVALIDITE DES PLANS MONO-MODELE SELON LA MARGE (K = 40) =====")
cols = ['split', 'Presentation', 'Horizon', 'students'] + [c for c in TA.columns if c.startswith(('plan_found', 'invalid_delta')) and not c.endswith('CI95')] + ['invalid_symmetric_%']
print(TA[cols].to_string(index=False))
print("\nIntervalles de confiance :")
print(TA[['split', 'Presentation', 'Horizon'] + [c for c in TA.columns if c.endswith('CI95')]].to_string(index=False))
print("\nRisque XGBoost median du plan choisi :")
print(TA[['split', 'Presentation', 'Horizon'] + [c for c in TA.columns if c.startswith('median')]].to_string(index=False))
print("\n===== A bis. PROFIL : invalidite selon le risque XGBoost du candidat =====")
print(TP.pivot_table(index=['split', 'Presentation', 'Horizon'], columns='XGBoost_risk',
                     values='invalid_for_another_model_%').to_string())
print("\n===== B. SENSIBILITE A EPSILON =====")
print(TB.drop(columns=['models_in_R']).to_string(index=False))
print("\n===== C. ENSEMBLE MOYEN AVANT / APRES RECALIBRATION (top 20 %) =====")
print(TC.to_string(index=False))
print(f"\n[OK] Resultats dans {OUTD}")
