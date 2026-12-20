# Decision ambiguity, selection stability and calibration
import os, itertools, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DATA, ROOT, PIPELINE
RUNS = {42: os.path.join(ROOT, "fixed_split", "predictions"),
        43: os.path.join(ROOT, "rep_seed43", "fixed_split", "predictions")}
AUCS = pd.read_csv(os.path.join(ROOT, "rashomon_validation", "auc_val_test_by_model.csv"))
V2 = os.path.join(ROOT, "v2")
id_cols = ['code_module', 'code_presentation', 'id_student']
EPS, TAU, BUDGET, B = 0.01, 0.5, 0.20, 1000
HORIZONS = ['W5', 'W10', 'W15']
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)

def ci(values_fn, n):
    vals = [values_fn(rng.integers(0, n, n)) for _ in range(B)]
    return np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)

def ece(y, p, bins=10):
    e = np.clip((p * bins).astype(int), 0, bins - 1)
    return sum(abs(y[e == b].mean() - p[e == b].mean()) * (e == b).mean() for b in range(bins) if (e == b).any())

def top_sets(p, n):
    return [set(np.argsort(-p[:, j], kind='stable')[:n]) for j in range(p.shape[1])]

def jac(a, b):
    return len(a & b) / max(len(a | b), 1)

def risk_curve(score, err):
    order = np.lexsort((rng.random(len(score)), score))
    e = err[order]
    return np.cumsum(e) / np.arange(1, len(e) + 1)

def aurc(score, err):
    return risk_curve(score, err).mean()

def err_at(score, err, cov):
    r = risk_curve(score, err)
    return r[max(int(round(cov * len(err))) - 1, 0)]

def combo(d, feats):
    X = d[feats].values; X = (X - X.mean(0)) / (X.std(0) + 1e-12); y = d['err'].values
    out = np.zeros(len(d))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        out[te] = LogisticRegression().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out

def strat_diff(margin, v, err, k=10):
    order = np.argsort(margin, kind='stable'); num = den = 0.0
    for g in np.array_split(order, k):
        hi = v[g] > np.median(v[g])
        if hi.any() and (~hi).any():
            num += len(g) * (err[g][hi].mean() - err[g][~hi].mean()); den += len(g)
    return num / den if den else np.nan

summ, calib, sel, eqm = [], [], [], []
for run, pred_dir in RUNS.items():
    out = os.path.join(V2, f"split{run}", "rashomon"); os.makedirs(out, exist_ok=True)
    pbar_prev = {}
    for P in ['B', 'J']:
        for H in HORIZONS:
            a = AUCS[(AUCS['split'] == run) & (AUCS['Presentation'] == P) & (AUCS['Horizon'] == H)]
            if a.empty:
                continue
            best = a['AUC_val'].max()
            R = sorted(a.loc[a['AUC_val'] >= best - EPS, 'model'])
            d = pd.read_csv(os.path.join(pred_dir, f"pred_{P}_{H}_seed42.csv"))
            p = d[[f'p_{m}' for m in R]].values; y = d['y_true'].values; N = len(d)
            pbar = p.mean(axis=1)
            row = {'split': run, 'Presentation': P, 'Horizon': H, 'n_test': N, 'size_R': len(R),
                   'models_in_R': ','.join(R), 'best_AUC_val': round(best, 4),
                   'AUC_val_range_in_R': round(a.loc[a['model'].isin(R), 'AUC_val'].agg(np.ptp), 4),
                   'AUC_test_range_in_R': round(a.loc[a['model'].isin(R), 'AUC_test'].agg(np.ptp), 4),
                   'XGBoost_in_R': 'XGBoost' in R}
            for t in [0.4, 0.5, 0.6]:
                amb = ((p >= t).any(axis=1) & ~(p >= t).all(axis=1)).astype(float)
                lo, hi = ci(lambda i: amb[i].mean(), N)
                row[f'ambiguity_{t}_%'] = round(100 * amb.mean(), 1)
                if t == TAU:
                    row['ambiguity_0.5_CI95'] = f"[{100 * lo:.1f}, {100 * hi:.1f}]"
            n = int(round(BUDGET * N)); S = top_sets(p, n)
            inter, union = set.intersection(*S), set.union(*S)
            freq = np.zeros(N)
            for s in S:
                freq[list(s)] += 1 / len(S)
            row['top20_stable_share_%'] = round(100 * len(inter) / len(union), 1)
            row['top20_selected_by_>=80%_of_models_among_ever_%'] = round(100 * (freq >= 0.8).sum() / len(union), 1)
            row['top20_mean_f_i_among_ever'] = round(freq[list(union)].mean(), 3)
            for q in range(1, len(R) // 2 + 1):
                js = []
                for A in itertools.combinations(range(len(R)), q):
                    rest = [i for i in range(len(R)) if i not in A]
                    for Bs in itertools.combinations(rest, q):
                        if A < Bs:
                            sa = set(np.argsort(-p[:, list(A)].mean(1), kind='stable')[:n])
                            sb = set(np.argsort(-p[:, list(Bs)].mean(1), kind='stable')[:n])
                            js.append(jac(sa, sb))
                row[f'J_disjoint_q{q}'] = round(np.mean(js), 3)
            summ.append(row)
            for j, m in enumerate(R + ['mean_of_R']):
                pp = pbar if m == 'mean_of_R' else p[:, j]
                calib.append({'split': run, 'Presentation': P, 'Horizon': H, 'model': m,
                              'ECE': round(ece(y, pp), 4), 'Brier': round(brier_score_loss(y, pp), 4),
                              'mean_pred': round(pp.mean(), 3), 'observed_rate': round(y.mean(), 3)})
            keep = d[id_cols + ['y_true'] + [f'p_{m}' for m in R]].copy()
            keep.to_csv(os.path.join(out, f"ambiguity_students_{P}_{H}.csv"), index=False)
            e = pd.DataFrame({c: d[c].astype(str) for c in id_cols})
            e['y_true'] = y; e['pbar'] = pbar; e['U'] = p.std(axis=1)
            e['margin'] = np.abs(pbar - TAU); e['err'] = ((pbar >= TAU).astype(int) != y).astype(int)
            prev = pbar_prev.get((P, HORIZONS[HORIZONS.index(H) - 1])) if H != 'W5' else None
            if prev is not None:
                e = e.merge(prev, on=id_cols, how='inner')
                e['T'] = (e['pbar'] - e['pbar_prev']).abs()
            pbar_prev[(P, H)] = e[id_cols + ['pbar']].rename(columns={'pbar': 'pbar_prev'})
            e = e.reset_index(drop=True); err = e['err'].values; Ne = len(e)
            Sg = {'margin (reference)': -e['margin'].values, 'U disagreement': e['U'].values,
                  'margin+U': combo(e, ['margin', 'U'])}
            if 'T' in e:
                Sg.update({'T instability': e['T'].values, 'margin+T': combo(e, ['margin', 'T']),
                           'margin+U+T': combo(e, ['margin', 'U', 'T'])})
            idx = [rng.integers(0, Ne, Ne) for _ in range(B)]
            ref = np.array([aurc(Sg['margin (reference)'][i], err[i]) for i in idx])
            for name, s in Sg.items():
                r = {'split': run, 'Presentation': P, 'Horizon': H, 'n': Ne, 'error_all_%': round(100 * err.mean(), 1),
                     'signal': name, **{f'err_at_{int(100 * c)}%': round(100 * err_at(s, err, c), 2) for c in (0.7, 0.8, 0.9)},
                     'AURC_x100': round(100 * aurc(s, err), 2)}
                if name != 'margin (reference)':
                    diff = np.array([aurc(s[i], err[i]) for i in idx]) - ref
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    r.update({'dAURC_vs_margin_x100': round(100 * (aurc(s, err) - aurc(Sg['margin (reference)'], err)), 2),
                              'CI95': f"[{100 * lo:.2f}, {100 * hi:.2f}]", 'beats_margin': bool(hi < 0)})
                sel.append(r)
            for v in [x for x in ['U', 'T'] if x in e]:
                mg, vv = e['margin'].values, e[v].values
                vals = [strat_diff(mg[i], vv[i], err[i]) for i in idx]
                lo, hi = np.nanpercentile(vals, [2.5, 97.5])
                eqm.append({'split': run, 'Presentation': P, 'Horizon': H, 'variable': v,
                            'extra_error_at_equal_margin_pts': round(100 * strat_diff(mg, vv, err), 2),
                            'CI95': f"[{100 * lo:.2f}, {100 * hi:.2f}]", 'adds_information': bool(lo > 0)})
    S_run = pd.DataFrame([r for r in summ if r['split'] == run])
    S_run.to_csv(os.path.join(out, "rashomon_summary.csv"), index=False)

S, C, SE, EQ = map(pd.DataFrame, (summ, calib, sel, eqm))
os.makedirs(V2, exist_ok=True)
for name, df in [("A_rashomon_summary.csv", S), ("D_calibration.csv", C),
                 ("E_selective.csv", SE), ("E_equal_margin.csv", EQ)]:
    df.to_csv(os.path.join(V2, name), index=False)
print("===== A-C. ENSEMBLE DE RASHOMON (validation), AMBIGUITE, STABILITE =====")
print(S.drop(columns=['models_in_R']).to_string(index=False))
print("\n===== D. CALIBRATION (ECE, Brier) - moyenne des modeles de R =====")
print(C[C['model'] == 'mean_of_R'].to_string(index=False))
print("\nECE de chaque modele (min - max par horizon) :")
print(C[C['model'] != 'mean_of_R'].groupby(['split', 'Presentation', 'Horizon'])['ECE'].agg(['min', 'max']).to_string())
print("\n===== E. PREDICTION SELECTIVE : bilan =====")
for s in [x for x in SE['signal'].unique() if x != 'margin (reference)']:
    t = SE[SE['signal'] == s]
    print(f"{s:16s} bat la marge dans {int(t['beats_margin'].sum())}/{len(t)} cas (dAURC moyen {t['dAURC_vs_margin_x100'].mean():+.2f})")
for v in EQ['variable'].unique():
    t = EQ[EQ['variable'] == v]
    print(f"{v} ajoute une information a marge egale dans {int(t['adds_information'].sum())}/{len(t)} cas")
print(f"\n[OK] Resultats dans {V2}")
