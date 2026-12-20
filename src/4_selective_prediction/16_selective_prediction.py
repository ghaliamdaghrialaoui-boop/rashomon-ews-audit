# Selective prediction with student-grouped cross-fitting
import os, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DATA, ROOT, PIPELINE
V2 = os.path.join(ROOT, "v2")
OUT = os.path.join(ROOT, "v3", "selective"); os.makedirs(OUT, exist_ok=True)
id_cols = ['code_module', 'code_presentation', 'id_student']
TAU, B, HORIZONS = 0.5, 1000, ['W5', 'W10', 'W15']
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)

def aurc(score, err, tie):
    e = err[np.lexsort((tie, score))]
    return (np.cumsum(e) / np.arange(1, len(e) + 1)).mean()

def combo(d, feats):
    X, y, g = d[feats].values, d['err'].values, d['id_student'].values
    out = np.zeros(len(d))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        out[te] = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out

def strat_diff(margin, v, err, k=10):
    num = den = 0.0
    for g in np.array_split(np.argsort(margin, kind='stable'), k):
        hi = v[g] > np.median(v[g])
        if hi.any() and (~hi).any():
            num += len(g) * (err[g][hi].mean() - err[g][~hi].mean()); den += len(g)
    return num / den if den else np.nan

def cluster_draws(groups):
    u, inv = np.unique(groups, return_inverse=True)
    pos = [np.where(inv == j)[0] for j in range(len(u))]
    return [np.concatenate([pos[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(B)]

rows, reps = [], {}
for run in [42, 43]:
    prev = {}
    for P in ['B', 'J']:
        for H in HORIZONS:
            a = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
            a[id_cols] = a[id_cols].astype(str)
            p = a[[c for c in a.columns if c.startswith('p_')]].values; y = a['y_true'].values
            e = a[id_cols].copy(); e['y'] = y; e['pbar'] = p.mean(1); e['U'] = p.std(1)
            e['margin'] = np.abs(e['pbar'] - TAU); e['err'] = ((e['pbar'] >= TAU).astype(int) != y).astype(int)
            if H != 'W5':
                e = e.merge(prev[(P, HORIZONS[HORIZONS.index(H) - 1])], on=id_cols, how='inner')
                e['T'] = (e['pbar'] - e['pbar_prev']).abs()
            prev[(P, H)] = e[id_cols + ['pbar']].rename(columns={'pbar': 'pbar_prev'})
            e = e.reset_index(drop=True); err = e['err'].values; tie = rng.random(len(e))
            Sg = {'margin': -e['margin'].values, 'U': e['U'].values, 'margin+U': combo(e, ['margin', 'U'])}
            if 'T' in e:
                Sg.update({'T': e['T'].values, 'margin+T': combo(e, ['margin', 'T']), 'margin+U+T': combo(e, ['margin', 'U', 'T'])})
            draws = cluster_draws(e['id_student'].values)
            ref = np.array([aurc(Sg['margin'][i], err[i], tie[i]) for i in draws])
            base = aurc(Sg['margin'], err, tie)
            for name, s in Sg.items():
                if name == 'margin':
                    continue
                dd = np.array([aurc(s[i], err[i], tie[i]) for i in draws]) - ref
                est = aurc(s, err, tie) - base; lo, hi = np.percentile(dd, [2.5, 97.5]); se = dd.std()
                rows.append({'split': run, 'Presentation': P, 'Horizon': H, 'n': len(e), 'students': e['id_student'].nunique(),
                             'comparison': f'{name} - margin (dAURC x100)', 'estimate': round(100 * est, 3),
                             'CI95': f"[{100 * lo:.3f}, {100 * hi:.3f}]", 'SE': round(100 * se, 3),
                             'MDE_80%': round(100 * 2.8 * se, 3), 'significant': bool(hi < 0 or lo > 0)})
                reps.setdefault(f'{name} - margin (dAURC x100)', []).append((est, dd))
            for v in [x for x in ['U', 'T'] if x in e]:
                mg, vv = e['margin'].values, e[v].values
                dd = np.array([strat_diff(mg[i], vv[i], err[i]) for i in draws]); est = strat_diff(mg, vv, err)
                lo, hi = np.nanpercentile(dd, [2.5, 97.5]); se = np.nanstd(dd)
                rows.append({'split': run, 'Presentation': P, 'Horizon': H, 'n': len(e), 'students': e['id_student'].nunique(),
                             'comparison': f'extra error at equal margin, high vs low {v} (points)', 'estimate': round(100 * est, 2),
                             'CI95': f"[{100 * lo:.2f}, {100 * hi:.2f}]", 'SE': round(100 * se, 2),
                             'MDE_80%': round(100 * 2.8 * se, 2), 'significant': bool(lo > 0 or hi < 0)})
                reps.setdefault(f'extra error at equal margin, high vs low {v} (points)', []).append((est, dd))
            print(f"  split {run} {P} {H} : fait")

T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "selective_by_configuration.csv"), index=False)
fam = []
for name, lst in reps.items():
    est = np.mean([x[0] for x in lst]); rep = np.nanmean(np.vstack([x[1] for x in lst]), axis=0)
    lo, hi = np.nanpercentile(rep, [2.5, 97.5]); se = np.nanstd(rep)
    fam.append({'comparison': name, 'configurations': len(lst), 'mean_estimate': round(100 * est, 3),
                'CI95': f"[{100 * lo:.3f}, {100 * hi:.3f}]", 'MDE_80%': round(100 * 2.8 * se, 3),
                'positive_configs': int(sum(x[0] > 0 for x in lst))})
F = pd.DataFrame(fam); F.to_csv(os.path.join(OUT, "selective_family_level.csv"), index=False)
print("\n===== PAR CONFIGURATION =====")
print(T.to_string(index=False))
print("\n===== NIVEAU FAMILLE (moyenne des configurations, IC par bootstrap d'etudiants) =====")
print("Note : les deux splits partagent une partie de leurs etudiants de test ; l'IC poole les traite comme independants.")
print(F.to_string(index=False))
print(f"\n[OK] Resultats dans {OUT}")
