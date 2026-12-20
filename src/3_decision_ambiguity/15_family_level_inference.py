# Family-level inference: Rashomon set versus seeds, and fairness
import os, numpy as np, pandas as pd
from itertools import combinations
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DATA, ROOT, PIPELINE
V2 = os.path.join(ROOT, "v2")
SEEDS = os.path.join(V2, "seed_baseline")
OUT = os.path.join(ROOT, "v3", "inference"); os.makedirs(OUT, exist_ok=True)
id_cols = ['code_module', 'code_presentation', 'id_student']
TAU, B, HORIZONS = 0.5, 1000, ['W5', 'W10', 'W15']
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)

def amb(p):
    f = p >= TAU
    return (f.min(1) != f.max(1)).astype(float)

def amb_sub(p, q=3):
    return np.mean([amb(p[:, list(c)]) for c in combinations(range(p.shape[1]), q)], axis=0)

def cluster_weights(groups):
    u, inv = np.unique(groups, return_inverse=True)
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    return W[:, inv]

def summarize(name, est, rep):
    lo, hi = np.nanpercentile(rep, [2.5, 97.5]); se = np.nanstd(rep)
    return {'comparison': name, 'estimate_pts': round(100 * est, 2), 'CI95': f"[{100 * lo:.2f}, {100 * hi:.2f}]",
            'MDE_80%_pts': round(100 * 2.8 * se, 2), 'significant': bool(lo > 0 or hi < 0)}

rowsA, famA = [], {}
for run in [42, 43]:
    for P in ['B', 'J']:
        for H in HORIZONS:
            a = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
            s = pd.read_csv(os.path.join(SEEDS, f"seed_predictions_split{run}_{P}_{H}.csv"))
            for x in (a, s):
                x[id_cols] = x[id_cols].astype(str)
            pr = [c for c in a.columns if c.startswith('p_')]
            m = s.merge(a[id_cols + pr], on=id_cols, how='inner', validate='one_to_one')
            pR = m[pr].values
            pX = m[[c for c in m.columns if c.startswith('p_XGBoost_seed')]].values
            pG = m[[c for c in m.columns if c.startswith('p_GRU_seed')]].values
            Wt = cluster_weights(m['id_student'].values)
            ind = {'R_full': amb(pR), 'XGB_full': amb(pX), 'GRU_full': amb(pG),
                   'R_3': amb_sub(pR), 'XGB_3': amb_sub(pX), 'GRU_3': amb_sub(pG)}
            for size in ['full', '3']:
                for base in ['XGB', 'GRU']:
                    d = ind[f'R_{size}'] - ind[f'{base}_{size}']
                    rep = (Wt @ d) / Wt.sum(1)
                    r = summarize(f"Rashomon - {base} seeds ({'full size' if size == 'full' else 'equal size, 3 models'})", d.mean(), rep)
                    r.update({'split': run, 'Presentation': P, 'Horizon': H, 'size_R': pR.shape[1], 'seeds': pX.shape[1], 'n': len(m)})
                    rowsA.append(r); famA.setdefault(r['comparison'], []).append((d.mean(), rep))
A = pd.DataFrame(rowsA)
A = A[['split', 'Presentation', 'Horizon', 'size_R', 'seeds', 'n', 'comparison', 'estimate_pts', 'CI95', 'MDE_80%_pts', 'significant']]
A.to_csv(os.path.join(OUT, "A_seeds_paired_differences.csv"), index=False)
FA = pd.DataFrame([{**summarize(k, np.mean([x[0] for x in v]), np.mean([x[1] for x in v], axis=0)),
                    'configurations': len(v), 'significant_configs': int(sum(1 for x in v if np.percentile(x[1], 2.5) > 0))}
                   for k, v in famA.items()])
FA.to_csv(os.path.join(OUT, "A_seeds_family_level.csv"), index=False)

info = pd.read_csv(os.path.join(DATA, "studentInfo.csv")); info[id_cols] = info[id_cols].astype(str)
LOW_IMD = ['0-10%', '10-20', '10-20%', '20-30%', '30-40%', '40-50%']
GROUPS = {'gender': ('F', 'M', lambda d: d['gender'].map({'F': 1, 'M': 0})),
          'disability': ('Y', 'N', lambda d: d['disability'].map({'Y': 1, 'N': 0})),
          'imd_band': ('0-50% (most deprived)', '50-100%', lambda d: np.where(d['imd_band'].isna(), np.nan,
                                                                            d['imd_band'].isin(LOW_IMD).astype(float))),
          'age_band': ('35+', '0-35', lambda d: d['age_band'].map({'0-35': 0, '35-55': 1, '55<=': 1})),
          'highest_education': ('below A level', 'A level or higher', lambda d: d['highest_education'].map(
              {'No Formal quals': 1, 'Lower Than A Level': 1, 'A Level or Equivalent': 0,
               'HE Qualification': 0, 'Post Graduate Qualification': 0}))}

def diff_w(ambv, grp, margin, w, adjust):
    if not adjust:
        w1, w0 = w * (grp == 1), w * (grp == 0)
        return (w1 @ ambv) / max(w1.sum(), 1e-12) - (w0 @ ambv) / max(w0.sum(), 1e-12)
    num = den = 0.0
    for b in np.array_split(np.argsort(margin, kind='stable'), 10):
        w1, w0 = w[b] * (grp[b] == 1), w[b] * (grp[b] == 0)
        if w1.sum() > 0 and w0.sum() > 0:
            num += w[b].sum() * ((w1 @ ambv[b]) / w1.sum() - (w0 @ ambv[b]) / w0.sum()); den += w[b].sum()
    return num / den if den else np.nan

rowsB, famB = [], {}
for run in [42, 43]:
    for P in ['B', 'J']:
        for H in HORIZONS:
            a = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
            a[id_cols] = a[id_cols].astype(str)
            d = a.merge(info, on=id_cols, how='left', validate='one_to_one')
            p = d[[c for c in a.columns if c.startswith('p_')]].values
            ambv = amb(p); margin = np.abs(p.mean(1) - TAU); Wt = cluster_weights(d['id_student'].values)
            for att, (g1, g0, f) in GROUPS.items():
                grp = np.asarray(f(d), dtype=float); ok = ~np.isnan(grp)
                gg, av, mg, W_ = grp[ok], ambv[ok], margin[ok], Wt[:, ok]
                for adjust in [False, True]:
                    est = diff_w(av, gg, mg, np.ones(len(gg)), adjust)
                    rep = np.array([diff_w(av, gg, mg, W_[b], adjust) for b in range(B)])
                    view = 'equal distance to threshold' if adjust else 'raw'
                    r = summarize(f"{att}: {g1} - {g0} ({view})", est, rep)
                    r.update({'split': run, 'Presentation': P, 'Horizon': H, 'n_group': int((gg == 1).sum()),
                              'n_reference': int((gg == 0).sum()), 'n_missing': int((~ok).sum()),
                              'ambiguity_group_%': round(100 * av[gg == 1].mean(), 1),
                              'ambiguity_reference_%': round(100 * av[gg == 0].mean(), 1)})
                    rowsB.append(r); famB.setdefault(r['comparison'], []).append((est, rep))
            print(f"  equite split {run} {P} {H} : fait")
Bt = pd.DataFrame(rowsB)
Bt = Bt[['split', 'Presentation', 'Horizon', 'comparison', 'n_group', 'n_reference', 'n_missing', 'ambiguity_group_%',
         'ambiguity_reference_%', 'estimate_pts', 'CI95', 'MDE_80%_pts', 'significant']]
Bt.to_csv(os.path.join(OUT, "B_fairness_by_configuration.csv"), index=False)
FB = pd.DataFrame([{**summarize(k, np.mean([x[0] for x in v]), np.nanmean([x[1] for x in v], axis=0)),
                    'configurations': len(v)} for k, v in famB.items()])
FB.to_csv(os.path.join(OUT, "B_fairness_family_level.csv"), index=False)

print("===== A. RASHOMON vs GRAINES : par configuration =====")
print(A.to_string(index=False))
print("\n===== A. RASHOMON vs GRAINES : niveau famille (moyenne des 12 configurations) =====")
print(FA.to_string(index=False))
print("\n===== B. EQUITE : effectifs et differences par configuration =====")
print(Bt.to_string(index=False))
print("\n===== B. EQUITE : niveau famille (moyenne des 12 configurations) =====")
print(FB.to_string(index=False))
print("\nNote : les deux splits partagent une partie de leurs etudiants de test ; les IC de niveau famille les traitent comme independants.")
print(f"[OK] Resultats dans {OUT}")
