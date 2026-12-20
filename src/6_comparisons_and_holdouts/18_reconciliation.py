# Reconciliation versus averaging
import os, itertools, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DATA, ROOT, PIPELINE
V2, V3 = os.path.join(ROOT, "v2"), os.path.join(ROOT, "v3")
VALP = os.path.join(V3, "val_predictions")
OUT = os.path.join(V3, "reconciliation"); os.makedirs(OUT, exist_ok=True)
id_cols = ['code_module', 'code_presentation', 'id_student']
TAU, B, BUDGETS, MAX_IT = 0.5, 1000, [0.10, 0.20, 0.30], 5000
SETTINGS = [(0.05, 0.05), (0.02, 0.02)]
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)

def reconcile_fit_apply(Pv, yv, Pt, eps, alpha):
    Pv, Pt = Pv.copy(), Pt.copy(); K = Pv.shape[1]; pairs = list(itertools.combinations(range(K), 2)); it = 0
    while it < MAX_IT:
        best = None
        for a, b in pairs:
            d = Pv[:, a] - Pv[:, b]; mp, mn = (d > eps).mean(), (d < -eps).mean()
            if mp + mn >= alpha and (best is None or mp + mn > best[0]):
                best = (mp + mn, a, b, 1 if mp >= mn else -1)
        if best is None:
            break
        _, a, b, sg = best
        U = (sg * (Pv[:, a] - Pv[:, b])) > eps
        vs, va, vb = yv[U].mean(), Pv[U, a].mean(), Pv[U, b].mean()
        i, delta = (a, vs - va) if abs(va - vs) >= abs(vb - vs) else (b, vs - vb)
        Ut = (sg * (Pt[:, a] - Pt[:, b])) > eps
        Pv[U, i] = np.clip(Pv[U, i] + delta, 0, 1); Pt[Ut, i] = np.clip(Pt[Ut, i] + delta, 0, 1)
        it += 1
    dis_v = max([((np.abs(Pv[:, a] - Pv[:, b])) > eps).mean() for a, b in pairs], default=0)
    return Pt, it, dis_v

def amb(p):
    f = p >= TAU
    return (f.min(1) != f.max(1)).astype(float)

def ece(y, p, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e

def topn(s, n):
    return np.argsort(-s, kind='stable')[:n]

def jac(a, b):
    a, b = set(a), set(b); return len(a & b) / max(len(a | b), 1)

def set_metrics(P, y, prefix):
    N = len(y); r = {f'{prefix}ambiguity_%': 100 * amb(P).mean(),
                     f'{prefix}AUC_mean_model': np.mean([roc_auc_score(y, P[:, j]) for j in range(P.shape[1])]),
                     f'{prefix}Brier_mean_model': np.mean([((P[:, j] - y) ** 2).mean() for j in range(P.shape[1])]),
                     f'{prefix}ECE_mean_model': np.mean([ece(y, P[:, j]) for j in range(P.shape[1])])}
    for b in BUDGETS:
        n = int(round(b * N)); S = [topn(P[:, j], n) for j in range(P.shape[1])]
        r[f'{prefix}precision@{int(100 * b)}_mean_model'] = 100 * np.mean([y[s].mean() for s in S])
        r[f'{prefix}J1@{int(100 * b)}'] = np.mean([jac(S[i], S[j]) for i, j in itertools.combinations(range(len(S)), 2)])
        r[f'{prefix}selected_by_all@{int(100 * b)}_%'] = 100 * len(set.intersection(*map(set, S))) / len(set.union(*map(set, S)))
    return r

def score_metrics(s, y, prefix):
    N = len(y); r = {f'{prefix}AUC': roc_auc_score(y, s), f'{prefix}Brier': ((s - y) ** 2).mean(), f'{prefix}ECE': ece(y, s)}
    for b in BUDGETS:
        n = int(round(b * N)); S = topn(s, n)
        r[f'{prefix}precision@{int(100 * b)}'] = 100 * y[S].mean(); r[f'{prefix}recall@{int(100 * b)}'] = 100 * y[S].sum() / max(y.sum(), 1)
    return r

def cluster_draws(groups):
    u, inv = np.unique(groups, return_inverse=True)
    pos = [np.where(inv == j)[0] for j in range(len(u))]
    return [np.concatenate([pos[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(B)]

rows, diffs_fam = [], {}
for run in [42, 43]:
    for P in ['B', 'J']:
        for H in ['W5', 'W10', 'W15']:
            a = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
            v = pd.read_csv(os.path.join(VALP, f"pred_val_split{run}_{P}_{H}.csv"))
            pc = [c for c in a.columns if c.startswith('p_')]
            Pt0, yt, Pv0, yv = a[pc].values, a['y_true'].values, v[pc].values, v['y_true'].values
            N = len(yt); n20 = int(round(0.20 * N)); draws = cluster_draws(a['id_student'].values)
            base = {'split': run, 'Presentation': P, 'Horizon': H, 'size_R': len(pc), 'n_test': N, 'n_val': len(yv)}
            avg0 = Pt0.mean(1)
            for eps, alpha in SETTINGS:
                Pt1, it, dis_v = reconcile_fit_apply(Pv0, yv, Pt0, eps, alpha)
                avg1 = Pt1.mean(1)
                r = {**base, 'eps': eps, 'alpha': alpha, 'patches': it, 'val_max_pair_disagreement_after_%': round(100 * dis_v, 1),
                     'test_max_pair_disagreement_before_%': round(100 * max(((np.abs(Pt0[:, i] - Pt0[:, j])) > eps).mean()
                                                                            for i, j in itertools.combinations(range(len(pc)), 2)), 1),
                     'test_max_pair_disagreement_after_%': round(100 * max(((np.abs(Pt1[:, i] - Pt1[:, j])) > eps).mean()
                                                                           for i, j in itertools.combinations(range(len(pc)), 2)), 1)}
                r.update(set_metrics(Pt0, yt, 'orig_')); r.update(set_metrics(Pt1, yt, 'rec_'))
                r.update(score_metrics(avg0, yt, 'avg_')); r.update(score_metrics(avg1, yt, 'avg_rec_'))
                D = {'ambiguity: reconciled - original (pts)': lambda i: 100 * (amb(Pt1[i]).mean() - amb(Pt0[i]).mean()),
                     'AUC: average - reconciled model (mean)': lambda i: roc_auc_score(yt[i], avg0[i]) - np.mean([roc_auc_score(yt[i], Pt1[i, j]) for j in range(len(pc))]),
                     'Brier: average - reconciled model (mean)': lambda i: ((avg0[i] - yt[i]) ** 2).mean() - np.mean(((Pt1[i] - yt[i][:, None]) ** 2).mean(0)),
                     'precision@20: average - reconciled model (pts)': lambda i: 100 * (yt[i][topn(avg0[i], n20)].mean() - np.mean([yt[i][topn(Pt1[i, j], n20)].mean() for j in range(len(pc))])),
                     'AUC: average of reconciled - average': lambda i: roc_auc_score(yt[i], avg1[i]) - roc_auc_score(yt[i], avg0[i]),
                     'precision@20: average of reconciled - average (pts)': lambda i: 100 * (yt[i][topn(avg1[i], n20)].mean() - yt[i][topn(avg0[i], n20)].mean())}
                for name, f in D.items():
                    est = f(np.arange(N)); rep = np.array([f(i) for i in draws]); lo, hi = np.percentile(rep, [2.5, 97.5])
                    r[name] = round(est, 4); r[name + ' CI95'] = f"[{lo:.4f}, {hi:.4f}]"
                    diffs_fam.setdefault((eps, alpha, name), []).append((est, rep))
                rows.append(r)
            print(f"  split {run} {P} {H} : fait ({', '.join(str(x['patches']) for x in rows[-len(SETTINGS):])} corrections)")

T = pd.DataFrame(rows).round(4); T.to_csv(os.path.join(OUT, "reconciliation_by_configuration.csv"), index=False)
fam = []
for (eps, alpha, name), lst in diffs_fam.items():
    est = np.mean([x[0] for x in lst]); rep = np.mean(np.vstack([x[1] for x in lst]), axis=0); lo, hi = np.percentile(rep, [2.5, 97.5])
    fam.append({'eps': eps, 'alpha': alpha, 'comparison': name, 'mean_over_12': round(est, 4), 'CI95': f"[{lo:.4f}, {hi:.4f}]",
                'significant': bool(lo > 0 or hi < 0), 'range': f"{min(x[0] for x in lst):.4f} to {max(x[0] for x in lst):.4f}"})
FA = pd.DataFrame(fam); FA.to_csv(os.path.join(OUT, "reconciliation_family_level.csv"), index=False)

main = T[(T['eps'] == 0.05)]
print("\n===== 1. MULTIPLICITE : modeles d'origine vs reconcilies (eps = alpha = 0.05) =====")
print(main[['split', 'Presentation', 'Horizon', 'size_R', 'patches', 'test_max_pair_disagreement_before_%', 'test_max_pair_disagreement_after_%',
            'orig_ambiguity_%', 'rec_ambiguity_%', 'orig_J1@20', 'rec_J1@20', 'orig_selected_by_all@20_%', 'rec_selected_by_all@20_%']].to_string(index=False))
print("\n===== 2. PERFORMANCE : moyenne vs modele reconcilie vs moyenne des reconcilies (eps = alpha = 0.05) =====")
print(main[['split', 'Presentation', 'Horizon', 'orig_AUC_mean_model', 'rec_AUC_mean_model', 'avg_AUC', 'avg_rec_AUC',
            'orig_Brier_mean_model', 'rec_Brier_mean_model', 'avg_Brier', 'avg_rec_Brier', 'rec_ECE_mean_model', 'avg_ECE',
            'orig_precision@20_mean_model', 'rec_precision@20_mean_model', 'avg_precision@20', 'avg_rec_precision@20']].to_string(index=False))
print("\n===== 3. PRECISION ET STABILITE AUX TROIS BUDGETS (eps = alpha = 0.05) =====")
cols = ['split', 'Presentation', 'Horizon'] + [c for b in [10, 20, 30] for c in
        (f'orig_precision@{b}_mean_model', f'rec_precision@{b}_mean_model', f'avg_precision@{b}', f'orig_J1@{b}', f'rec_J1@{b}')]
print(main[cols].to_string(index=False))
print("\n===== 4. DIFFERENCES APPARIEES : NIVEAU FAMILLE (moyenne des 12 configurations, IC par bootstrap d'etudiants) =====")
print(FA.to_string(index=False))
print("\n===== 5. SENSIBILITE (eps = alpha = 0.02) : ambiguite et AUC =====")
print(T[T['eps'] == 0.02][['split', 'Presentation', 'Horizon', 'patches', 'orig_ambiguity_%', 'rec_ambiguity_%',
                           'rec_AUC_mean_model', 'avg_AUC', 'rec_Brier_mean_model', 'avg_Brier']].to_string(index=False))
print("\nNote : IC conditionnels aux modeles et aux corrections ajustees sur la validation ; les deux splits partagent\n"
      "une partie de leurs etudiants de test, l'IC de niveau famille les traite comme independants.")
print(f"[OK] Resultats dans {OUT}")
