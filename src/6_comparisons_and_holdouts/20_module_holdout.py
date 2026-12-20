# Module hold-out: leave-one-module-out audit
import os, gc, itertools, joblib, numpy as np, pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DATA, ROOT, PIPELINE
SCRIPT = PIPELINE
HORIZONS = [10]
MIN_TEST = 100
os.environ.pop('OULAD_RERUN_MODELS', None)
os.environ['OULAD_PATH'] = DATA
os.environ['OULAD_OUT'] = ROOT
os.environ['OULAD_FIXED_SPLIT'] = os.path.join(ROOT, "profiling")
src = open(SCRIPT, encoding='utf-8').read()
exec(src[:src.index("# MAIN")], globals())
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

OUT = os.path.join(ROOT, "v3", "module_holdout"); MD = os.path.join(OUT, "models")
os.makedirs(MD, exist_ok=True)
SEED, EPS, TAU, B = 42, 0.01, 0.5, 1000
XGB_SEEDS = [42, 43, 44, 45, 46]
NAMES = ['LogReg', 'XGBoost'] + list(DL_BUILDERS.keys())
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)

def make_xgb(spw, seed):
    if HAS_XGB:
        return XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=spw, eval_metric='auc', early_stopping_rounds=30,
                             random_state=seed, n_jobs=-1, verbosity=0)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=400, class_weight='balanced', random_state=seed)

def train_or_load(name, tag, Xtr, ytr, Xva, yva, seed=SEED):
    f_ = os.path.join(MD, f"{name}_{tag}." + ('joblib' if name.startswith(('LogReg', 'XGBoost')) else 'keras'))
    if os.path.exists(f_):
        return joblib.load(f_) if f_.endswith('joblib') else tf.keras.models.load_model(
            f_, compile=False, custom_objects={'PositionalEncoding': PositionalEncoding, 'AttentionPooling': AttentionPooling})
    ftr, fva = Xtr.reshape(len(Xtr), -1), Xva.reshape(len(Xva), -1)
    if name == 'LogReg':
        m = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced').fit(ftr, ytr)
    elif name.startswith('XGBoost'):
        m = make_xgb((ytr == 0).sum() / max((ytr == 1).sum(), 1), seed)
        m.fit(ftr, ytr, eval_set=[(fva, yva)], verbose=False) if HAS_XGB else m.fit(ftr, ytr)
    else:
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
        cls = np.unique(ytr); cw = dict(zip(cls.tolist(), compute_class_weight('balanced', classes=cls, y=ytr).tolist()))
        m = DL_BUILDERS[name](Xtr.shape[1], Xtr.shape[2])
        m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=DL_HPARAMS['epochs'], batch_size=DL_HPARAMS['batch_size'],
              class_weight=cw, verbose=0, callbacks=[EarlyStopping(**DL_HPARAMS['early_stopping']),
                                                     ReduceLROnPlateau(**DL_HPARAMS['reduce_lr'])])
        m.save(f_); return m
    joblib.dump(m, f_); return m

def predict(m, name, Xs):
    if name.startswith(('LogReg', 'XGBoost')):
        return m.predict_proba(Xs.reshape(len(Xs), -1))[:, 1]
    return np.concatenate([np.asarray(m(Xs[i:i + 2048], training=False)).ravel() for i in range(0, len(Xs), 2048)])

def amb(p):
    f = p >= TAU
    return (f.min(1) != f.max(1)).astype(float)

def amb3(p):
    subs = list(itertools.combinations(range(p.shape[1]), 3))
    return np.mean([amb(p[:, list(s)]) for s in subs], axis=0) if subs else np.full(len(p), np.nan)

def cweights(groups):
    u, inv = np.unique(groups, return_inverse=True)
    return rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)[:, inv]

def reps(W, v):
    return (W @ v) / W.sum(1)

def ci_txt(rep, scale=100, d=1):
    lo, hi = np.nanpercentile(rep, [2.5, 97.5]); return f"[{scale * lo:.{d}f}, {scale * hi:.{d}f}]"

def cdraws(groups):
    u, inv = np.unique(groups, return_inverse=True); pos = [np.where(inv == j)[0] for j in range(len(u))]
    return [np.concatenate([pos[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(B)]

def topn(s, n):
    return np.argsort(-s, kind='stable')[:n]

def jac(a, b):
    a, b = set(a), set(b); return len(a & b) / max(len(a | b), 1)

def aurc(score, err, tie):
    e = err[np.lexsort((tie, score))]; return (np.cumsum(e) / np.arange(1, len(e) + 1)).mean()

def combo(X, y, g):
    out = np.zeros(len(y))
    k = min(5, len(np.unique(g)))
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=0).split(X, y, g):
        out[te] = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out

def strat_diff(margin, v, err, k=10):
    num = den = 0.0
    for g in np.array_split(np.argsort(margin, kind='stable'), k):
        hi = v[g] > np.median(v[g])
        if hi.any() and (~hi).any():
            num += len(g) * (err[g][hi].mean() - err[g][~hi].mean()); den += len(g)
    return num / den if den else np.nan

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

print("\n########## VALIDATION HORS MODULE ##########")
rowsA, rowsB, perf, dataset, fam = [], [], [], [], {}
for P in ['B', 'J']:
    for k in HORIZONS:
        H = f"W{k}"
        X, y, ids, _ = build_tensor(k, P)
        mod = ids['code_module'].astype(str).values; stu = ids['id_student'].values
        for M in sorted(np.unique(mod)):
            inM = mod == M
            others = np.where(~inM)[0]
            seen = set(stu[others])
            te = np.where(inM & ~np.isin(stu, list(seen)))[0]
            n_excl = int((inM & np.isin(stu, list(seen))).sum())
            if len(te) < MIN_TEST or len(np.unique(y[te])) < 2:
                print(f"  {P} {H} module {M} : ignore ({len(te)} etudiants de test)")
                dataset.append({'Presentation': P, 'Horizon': H, 'held_out_module': M, 'test': len(te), 'skipped': True})
                continue
            sg = StratifiedGroupKFold(6, shuffle=True, random_state=SEED + 1000)
            _, va_rel = next(sg.split(np.zeros(len(others)), y[others], stu[others]))
            va = others[va_rel]; tr = np.setdiff1d(others, va)
            sc = StandardScaler().fit(X[tr].reshape(-1, X.shape[2]))
            Xs = sc.transform(X.reshape(-1, X.shape[2])).reshape(X.shape).astype(np.float32)
            tag = f"{P}_{H}_without_{M}"
            pv, pt = {}, {}
            for n in NAMES + [f"XGBoost_seed{s}" for s in XGB_SEEDS[1:]]:
                sd = int(n.split('seed')[1]) if 'seed' in n else SEED
                m = train_or_load(n, tag, Xs[tr], y[tr], Xs[va], y[va], seed=sd)
                pv[n], pt[n] = predict(m, n, Xs[va]), predict(m, n, Xs[te])
                if not n.startswith(('LogReg', 'XGBoost')):
                    del m; tf.keras.backend.clear_session(); gc.collect()
            auc_v = {n: roc_auc_score(y[va], pv[n]) for n in NAMES}
            R = [n for n in NAMES if auc_v[n] >= max(auc_v.values()) - EPS]
            yt = y[te]; g = stu[te]; N = len(yt); W = cweights(g)
            out = ids.iloc[te][id_cols].reset_index(drop=True); out['y_true'] = yt
            for n in pt:
                out[f'p_{n}'] = pt[n]
            out.to_csv(os.path.join(OUT, f"test_predictions_{P}_{H}_module_{M}.csv"), index=False)
            dataset.append({'Presentation': P, 'Horizon': H, 'held_out_module': M, 'train': len(tr), 'val': len(va),
                            'test': N, 'excluded_test_students_seen_in_other_modules': n_excl,
                            'at_risk_test_%': round(100 * yt.mean(), 1), 'R': ','.join(R), 'size_R': len(R), 'skipped': False})
            for n in NAMES:
                perf.append({'Presentation': P, 'Horizon': H, 'held_out_module': M, 'model': n, 'in_R': n in R,
                             'AUC_val_other_modules': round(auc_v[n], 4), 'AUC_test_held_out_module': round(roc_auc_score(yt, pt[n]), 4)})
            p = np.column_stack([pt[n] for n in R])
            px = np.column_stack([pt['XGBoost' if s == SEED else f"XGBoost_seed{s}"] for s in XGB_SEEDS])
            a, ax = amb(p), amb(px)
            a3, ax3 = (amb3(p), amb3(px)) if len(R) >= 3 else (np.full(N, np.nan), np.full(N, np.nan))
            pbar = p.mean(1); n20 = int(round(0.2 * N)); S = [topn(p[:, j], n20) for j in range(p.shape[1])]
            pl = LogisticRegression(C=1e6).fit(logit(np.column_stack([pv[n] for n in R]).mean(1))[:, None], y[va])
            pcal = pl.predict_proba(logit(pbar)[:, None])[:, 1]
            ra, rd = reps(W, a), reps(W, a - ax)
            best_test = max(roc_auc_score(yt, pt[n]) for n in NAMES)
            rowsA.append({'Presentation': P, 'Horizon': H, 'held_out_module': M, 'size_R': len(R), 'n_test': N,
                          'AUC_test_range_R': f"{min(roc_auc_score(yt, pt[n]) for n in R):.3f}-{max(roc_auc_score(yt, pt[n]) for n in R):.3f}",
                          'AUC_average': round(roc_auc_score(yt, pbar), 4), 'AUC_best_single_on_test': round(best_test, 4),
                          'best_val_model_is_best_test': max(auc_v, key=auc_v.get) == max(NAMES, key=lambda n: roc_auc_score(yt, pt[n])),
                          'ambiguity_%': round(100 * a.mean(), 1), 'CI95': ci_txt(ra),
                          'ambiguity_3models_%': round(100 * np.nanmean(a3), 1) if len(R) >= 3 else np.nan,
                          'XGB_seeds_ambiguity_%': round(100 * ax.mean(), 1),
                          'R_minus_XGBseeds_pts': round(100 * (a - ax).mean(), 1), 'R_minus_XGBseeds_CI95': ci_txt(rd),
                          'R_minus_XGBseeds_equal_size3_pts': round(100 * np.nanmean(a3 - ax3), 1) if len(R) >= 3 else np.nan,
                          'selected_by_all_top20_%': round(100 * len(set.intersection(*map(set, S))) / max(len(set.union(*map(set, S))), 1), 1),
                          'J1_top20': round(np.mean([jac(S[i], S[j]) for i, j in itertools.combinations(range(len(S)), 2)]), 3) if len(S) > 1 else np.nan,
                          'ECE_average_raw': round(compute_ece(yt, pbar), 3), 'ECE_average_platt': round(compute_ece(yt, pcal), 3)})
            if len(R) > 1:
                fam.setdefault((P, 'ambiguity'), []).append((a.mean(), ra))
                fam.setdefault((P, 'R - XGB seeds'), []).append(((a - ax).mean(), rd))
            if len(R) > 1:
                e_ = pd.DataFrame({'margin': np.abs(pbar - TAU), 'U': p.std(1)})
                err = ((pbar >= TAU).astype(int) != yt).astype(int); tie = rng.random(N)
                Sg = {'margin': -e_['margin'].values, 'U': e_['U'].values,
                      'margin+U': combo(e_[['margin', 'U']].values, err, g)}
                dr = cdraws(g); ref = np.array([aurc(Sg['margin'][i], err[i], tie[i]) for i in dr]); base = aurc(Sg['margin'], err, tie)
                for nme in ['U', 'margin+U']:
                    dd = 100 * (np.array([aurc(Sg[nme][i], err[i], tie[i]) for i in dr]) - ref)
                    est = 100 * (aurc(Sg[nme], err, tie) - base)
                    rowsB.append({'Presentation': P, 'Horizon': H, 'held_out_module': M, 'comparison': f'{nme} - margin (dAURC x100)',
                                  'estimate': round(est, 3), 'CI95': ci_txt(dd, 1, 3), 'significant': bool(np.percentile(dd, 2.5) > 0 or np.percentile(dd, 97.5) < 0)})
                    fam.setdefault((P, f'{nme} - margin (dAURC x100)'), []).append((est / 100, dd / 100))
                mg, vv = e_['margin'].values, e_['U'].values
                dd = 100 * np.array([strat_diff(mg[i], vv[i], err[i]) for i in dr]); est = 100 * strat_diff(mg, vv, err)
                rowsB.append({'Presentation': P, 'Horizon': H, 'held_out_module': M,
                              'comparison': 'extra error at equal margin, high vs low U (pts)', 'estimate': round(est, 2),
                              'CI95': ci_txt(dd, 1, 2), 'significant': bool(np.nanpercentile(dd, 2.5) > 0 or np.nanpercentile(dd, 97.5) < 0)})
                fam.setdefault((P, 'extra error at equal margin, high vs low U'), []).append((est / 100, dd / 100))
            print(f"  {P} {H} sans {M} : n_test = {N}, R = {R}, ambiguite = {100 * a.mean():.1f} %")

DS = pd.DataFrame(dataset); DS.to_csv(os.path.join(OUT, "0_dataset.csv"), index=False)
PF = pd.DataFrame(perf); PF.to_csv(os.path.join(OUT, "A_performance.csv"), index=False)
TA = pd.DataFrame(rowsA); TA.to_csv(os.path.join(OUT, "A_audit_held_out_modules.csv"), index=False)
TB = pd.DataFrame(rowsB); TB.to_csv(os.path.join(OUT, "B_selective_held_out_modules.csv"), index=False)

rowsC = []
for scope in ['B', 'J', 'all']:
    names = sorted({k[1] for k in fam})
    for nm in names:
        lst = [x for (P, n), v in fam.items() if n == nm and (scope == 'all' or P == scope) for x in v]
        if not lst:
            continue
        est = np.mean([x[0] for x in lst]); rep = np.nanmean(np.vstack([x[1] for x in lst]), axis=0)
        lo, hi = np.nanpercentile(rep, [2.5, 97.5])
        rowsC.append({'scope': scope, 'measure': nm, 'held_out_modules': len(lst), 'mean_x100': round(100 * est, 2),
                      'CI95': f"[{100 * lo:.2f}, {100 * hi:.2f}]", 'significant': bool(lo > 0 or hi < 0),
                      'range_x100': f"{100 * min(x[0] for x in lst):.2f} to {100 * max(x[0] for x in lst):.2f}"})
TC = pd.DataFrame(rowsC); TC.to_csv(os.path.join(OUT, "C_family_level.csv"), index=False)

print("\n===== 0. MODULES RETIRES =====")
print(DS.to_string(index=False))
print("\n===== A. AUC SUR LE MODULE RETIRE (par modele) =====")
print(PF.pivot_table(index=['Presentation', 'Horizon', 'held_out_module'], columns='model', values='AUC_test_held_out_module').round(3).to_string())
print("\n===== A. AUDIT SUR LE MODULE RETIRE =====")
print(TA.to_string(index=False))
print("\n===== B. PREDICTION SELECTIVE SUR LE MODULE RETIRE =====")
print(TB.to_string(index=False))
print("\n===== C. NIVEAU FAMILLE (moyenne sur les modules retires, IC par bootstrap d'etudiants) =====")
print(TC.to_string(index=False))
print("\nNote : un seul modele dans R => ambiguite nulle par construction ; ces modules sont exclus du niveau famille.")
print(f"[OK] Resultats dans {OUT}")
