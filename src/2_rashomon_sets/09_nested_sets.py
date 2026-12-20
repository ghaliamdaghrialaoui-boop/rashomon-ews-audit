# Membership, tolerances and nesting of every set variant; fixed-cutoff extended set
import os, itertools, numpy as np, pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DATA, ROOT, PIPELINE
V2, V3 = os.path.join(ROOT, "v2"), os.path.join(ROOT, "v3")
SEEDDIR = os.path.join(V2, "seed_models")
VALP = os.path.join(V3, "val_predictions")
PRED = {42: os.path.join(ROOT, "fixed_split", "predictions"), 43: os.path.join(ROOT, "rep_seed43", "fixed_split", "predictions")}
AUCS = pd.read_csv(os.path.join(ROOT, "rashomon_validation", "auc_val_test_by_model.csv"))
SEEDAUC = pd.read_csv(os.path.join(SEEDDIR, "seed_val_test_auc.csv"))
OUT = os.path.join(V3, "nested_sets"); os.makedirs(OUT, exist_ok=True)
id_cols = ['code_module', 'code_presentation', 'id_student']
TAU, B, EPS = 0.5, 1000, 0.01
rng = np.random.default_rng(0)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)

def amb(p):
    f = p >= TAU
    return (f.min(1) != f.max(1)).astype(float)

def amb3(p):
    subs = list(itertools.combinations(range(p.shape[1]), 3))
    if not subs:
        return np.full(len(p), np.nan)
    if len(subs) > 400:
        subs = [subs[i] for i in rng.choice(len(subs), 400, replace=False)]
    return np.mean([amb(p[:, list(s)]) for s in subs], axis=0)

def cluster_weights(groups):
    u, inv = np.unique(groups, return_inverse=True)
    return rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)[:, inv]

def ci(W, v):
    rep = (W @ v) / W.sum(1); lo, hi = np.percentile(rep, [2.5, 97.5])
    return f"[{100 * lo:.1f}, {100 * hi:.1f}]", lo, hi

rows, memb = [], []
for run in [42, 43]:
    for P in ['B', 'J']:
        for H in ['W5', 'W10', 'W15']:
            fam = AUCS[(AUCS['split'] == run) & (AUCS['Presentation'] == P) & (AUCS['Horizon'] == H)][['model', 'AUC_val', 'AUC_test']].copy()
            sd = SEEDAUC[(SEEDAUC['split'] == run) & (SEEDAUC['Presentation'] == P) & (SEEDAUC['Horizon'] == H)][['model', 'AUC_val', 'AUC_test']].copy()
            fam['kind'], sd['kind'] = 'family', 'seed copy'
            cand = pd.concat([fam, sd], ignore_index=True)
            v = pd.read_csv(os.path.join(VALP, f"pred_val_split{run}_{P}_{H}.csv"))
            cand['Brier_val'] = [((v[f'p_{m}'] - v['y_true']) ** 2).mean() if f'p_{m}' in v else np.nan for m in cand['model']]
            d = pd.read_csv(os.path.join(PRED[run], f"pred_{P}_{H}_seed42.csv"))
            s = pd.read_csv(os.path.join(SEEDDIR, f"split{run}", f"ext_test_predictions_{P}_{H}.csv"))
            for x in (d, s):
                x[id_cols] = x[id_cols].astype(str)
            sc = [c for c in s.columns if c.startswith('p_') and c not in d.columns]
            m = d.merge(s[id_cols + sc], on=id_cols, how='inner', validate='one_to_one')
            assert len(m) == len(d), f"{run} {P} {H}: etudiants non alignes"
            W = cluster_weights(m['id_student'].values)

            best_fam, best_all = fam['AUC_val'].max(), cand['AUC_val'].max()
            best_test, best_brier = fam['AUC_test'].max(), cand['Brier_val'].min()
            F_, A_ = cand['kind'] == 'family', cand.index == cand.index
            V = {
                'R (main, val AUC, eps 0.01)': (F_ & (cand['AUC_val'] >= best_fam - EPS), 'val AUC', 'best family', EPS, best_fam - EPS),
                'R eps 0.005': (F_ & (cand['AUC_val'] >= best_fam - 0.005), 'val AUC', 'best family', 0.005, best_fam - 0.005),
                'R eps 0.02': (F_ & (cand['AUC_val'] >= best_fam - 0.02), 'val AUC', 'best family', 0.02, best_fam - 0.02),
                'R on test AUC': (F_ & (cand['AUC_test'] >= best_test - EPS), 'test AUC', 'best family (test)', EPS, best_test - EPS),
                'R on val Brier, delta 0.0025': (F_ & (cand['Brier_val'] <= best_brier + 0.0025), 'val Brier', 'best family', 0.0025, best_brier + 0.0025),
                'R on val Brier, delta 0.005': (F_ & (cand['Brier_val'] <= best_brier + 0.005), 'val Brier', 'best family', 0.005, best_brier + 0.005),
                'R+ re-referenced (as in v1)': (A_ & (cand['AUC_val'] >= best_all - EPS), 'val AUC', 'best of 14', EPS, best_all - EPS),
                'R+ fixed cutoff (nested)': (A_ & (cand['AUC_val'] >= best_fam - EPS), 'val AUC', 'best family (fixed)', EPS, best_fam - EPS),
            }
            R0 = set(cand.loc[V['R (main, val AUC, eps 0.01)'][0], 'model'])
            pR = m[[f'p_{n}' for n in sorted(R0)]].values; aR = amb(pR)
            for name, (mask, crit, ref, tol, cut) in V.items():
                S = set(cand.loc[mask, 'model'])
                p = m[[f'p_{n}' for n in sorted(S)]].values
                a = amb(p) if len(S) > 1 else np.zeros(len(m))
                a3 = amb3(p)
                txt, _, _ = ci(W, a)
                dtxt, lo, hi = ci(W, a - aR)
                rows.append({'split': run, 'Presentation': P, 'Horizon': H, 'variant': name, 'criterion': crit,
                             'reference': ref, 'tolerance': tol, 'cutoff': round(cut, 4), 'size': len(S),
                             'contains_R': R0 <= S, 'contained_in_R': S <= R0,
                             'models_added_vs_R': ','.join(sorted(S - R0)) or '-',
                             'models_dropped_vs_R': ','.join(sorted(R0 - S)) or '-',
                             'ambiguity_%': round(100 * a.mean(), 1), 'CI95': txt,
                             'ambiguity_3models_%': round(100 * np.nanmean(a3), 1) if np.isfinite(a3).any() else np.nan,
                             'diff_vs_R_pts': round(100 * (a - aR).mean(), 1), 'diff_CI95': dtxt,
                             'students_less_ambiguous_than_R': int((a < aR).sum()),
                             'lower_bound_guaranteed': R0 <= S})
            for _, c in cand.iterrows():
                memb.append({'split': run, 'Presentation': P, 'Horizon': H, 'model': c['model'], 'kind': c['kind'],
                             'AUC_val': round(c['AUC_val'], 4), 'AUC_test': round(c['AUC_test'], 4),
                             'Brier_val': round(c['Brier_val'], 4) if np.isfinite(c['Brier_val']) else np.nan,
                             **{n: bool(V[n][0][_]) for n in V}})
            print(f"  split {run} {P} {H} : fait")

T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "nested_sets_by_configuration.csv"), index=False)
MB = pd.DataFrame(memb); MB.to_csv(os.path.join(OUT, "membership_matrix.csv"), index=False)

print("\n===== 1. CHAQUE VARIANTE : SEUIL, TAILLE, INCLUSION, AMBIGUITE =====")
print(T[['split', 'Presentation', 'Horizon', 'variant', 'cutoff', 'size', 'contains_R', 'contained_in_R',
         'models_dropped_vs_R', 'ambiguity_%', 'CI95', 'ambiguity_3models_%', 'diff_vs_R_pts', 'diff_CI95',
         'students_less_ambiguous_than_R']].to_string(index=False))

print("\n===== 2. RESUME PAR VARIANTE (12 configurations) =====")
G = T.groupby('variant', sort=False).agg(
    configs=('size', 'size'), size_min=('size', 'min'), size_max=('size', 'max'),
    configs_containing_R=('contains_R', 'sum'), configs_contained_in_R=('contained_in_R', 'sum'),
    ambiguity_min=('ambiguity_%', 'min'), ambiguity_max=('ambiguity_%', 'max'),
    amb3_min=('ambiguity_3models_%', 'min'), amb3_max=('ambiguity_3models_%', 'max'),
    diff_vs_R_mean=('diff_vs_R_pts', 'mean'),
    configs_with_students_less_ambiguous=('students_less_ambiguous_than_R', lambda x: int((x > 0).sum()))).reset_index()
G.to_csv(os.path.join(OUT, "nested_sets_summary.csv"), index=False)
print(G.to_string(index=False))

print("\n===== 3. R+ RE-REFERENCE vs R+ A SEUIL FIXE =====")
X = T[T['variant'].isin(['R+ re-referenced (as in v1)', 'R+ fixed cutoff (nested)'])].pivot_table(
    index=['split', 'Presentation', 'Horizon'], columns='variant', values=['size', 'ambiguity_%', 'diff_vs_R_pts'], aggfunc='first')
print(X.to_string())
print("\nLecture : 'contains_R' = True signifie que la variante contient tous les modeles de R ; l'ambiguite de R est alors\n"
      "une borne inferieure garantie (un etudiant ambigu pour R l'est aussi pour la variante). Sinon, une hausse\n"
      "observee est empirique et ne constitue pas une garantie.")
print(f"[OK] Resultats dans {OUT}")
