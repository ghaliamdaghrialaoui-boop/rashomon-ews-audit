# Seed baseline: XGBoost and GRU-Only retrained with several seeds
import os, gc, numpy as np, pandas as pd
from itertools import combinations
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

V2 = os.path.join(ROOT, "v2")
SPLIT_DIRS = {42: os.path.join(ROOT, "profiling"), 43: os.path.join(ROOT, "rep_seed43", "split")}
SPLITS = [42, 43]
OUTD = os.path.join(V2, "seed_baseline"); os.makedirs(OUTD, exist_ok=True)
TAU = 0.5

def amb(probs):
    flag = probs >= TAU
    return flag.min(1) != flag.max(1)

def amb_fixed(Pm, q=3):
    if Pm.shape[1] < q:
        return np.nan
    return 100 * np.mean([amb(Pm[:, list(c)]).mean() for c in combinations(range(Pm.shape[1]), q)])

def boot_ci(ind, groups, B=1000, seed=0):
    df = pd.DataFrame({'g': groups, 'v': ind.astype(float)}).groupby('g')['v'].agg(['sum', 'count'])
    s, c = df['sum'].values, df['count'].values
    w = np.random.default_rng(seed).multinomial(len(s), np.full(len(s), 1 / len(s)), size=B)
    vals = (w @ s) / (w @ c)
    return 100 * np.percentile(vals, 2.5), 100 * np.percentile(vals, 97.5)

def boot_diff(i1, i2, groups, B=1000, seed=0):
    df = pd.DataFrame({'g': groups, 'a': i1.astype(float), 'b': i2.astype(float), 'n': 1.0}).groupby('g').sum()
    sa, sb, c = df['a'].values, df['b'].values, df['n'].values
    w = np.random.default_rng(seed).multinomial(len(c), np.full(len(c), 1 / len(c)), size=B)
    d = (w @ sa - w @ sb) / (w @ c)
    return 100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5)

rows = []
for run in SPLITS:
    FIXED_SPLIT_DIR = SPLIT_DIRS[run]
    summ = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", "rashomon_summary.csv"))
    for _, r in summ.sort_values(['Presentation', 'Horizon']).iterrows():
        P, H = r['Presentation'], r['Horizon']
        size_R = len(r['models_in_R'].split(','))
        k = max(5, size_R)
        X, y, ids, _ = build_tensor(int(H[1:]), P)
        tr, va, te = fixed_split(ids, P)
        Xtr, Xva, Xte = (A.astype(np.float32) for A in scale(X[tr], X[va], X[te]))
        g = ids['id_student'].values[te]
        out = ids.iloc[te][id_cols].astype(str).reset_index(drop=True); out['y_true'] = y[te]
        a = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
        a[id_cols] = a[id_cols].astype(str)
        pcols = [c for c in a.columns if c.startswith('p_')]
        assert len(pcols) == size_R, f"{run} {P} {H}: {len(pcols)} colonnes p_ mais |R| = {size_R}"
        mR = out[id_cols].merge(a[id_cols + pcols], on=id_cols, how='left', validate='one_to_one')
        assert len(mR) == len(te) and mR[pcols].notna().all().all(), f"{run} {P} {H}: etudiants non alignes"
        pR = mR[pcols].values
        ambR = amb(pR); ciR = boot_ci(ambR, g)
        spw = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
        px = []
        for s in range(42, 42 + k):
            m = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, scale_pos_weight=spw, eval_metric='auc',
                              early_stopping_rounds=30, random_state=s, n_jobs=-1, verbosity=0)
            m.fit(Xtr.reshape(len(Xtr), -1), y[tr], eval_set=[(Xva.reshape(len(Xva), -1), y[va])], verbose=False)
            px.append(m.predict_proba(Xte.reshape(len(Xte), -1))[:, 1]); out[f'p_XGBoost_seed{s}'] = px[-1]
        print(f"  split {run} {P} {H} : XGBoost ({k} graines) termine")
        cls = np.unique(y[tr])
        cw = dict(zip(cls.tolist(), compute_class_weight('balanced', classes=cls, y=y[tr]).tolist()))
        pg = []
        for s in range(42, 42 + k):
            tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(s)
            m = build_gru_only(X.shape[1], X.shape[2])
            m.fit(Xtr, y[tr], validation_data=(Xva, y[va]), epochs=DL_HPARAMS['epochs'],
                  batch_size=DL_HPARAMS['batch_size'], class_weight=cw, verbose=0,
                  callbacks=[EarlyStopping(**DL_HPARAMS['early_stopping']), ReduceLROnPlateau(**DL_HPARAMS['reduce_lr'])])
            pg.append(m.predict(Xte, verbose=0).ravel()); out[f'p_GRU_seed{s}'] = pg[-1]
            del m; gc.collect()
            print(f"  split {run} {P} {H} : GRU graine {s} terminee")
        out.to_csv(os.path.join(OUTD, f"seed_predictions_split{run}_{P}_{H}.csv"), index=False)
        PX, PG = np.column_stack(px), np.column_stack(pg)
        for nm, M in [('XGBoost', PX), ('GRU', PG)]:
            if np.allclose(M.min(1), M.max(1)):
                print(f"  ATTENTION split {run} {P} {H}: les graines {nm} donnent des predictions identiques")
        ax, ag = amb(PX), amb(PG)
        cx, cg = boot_ci(ax, g), boot_ci(ag, g)
        dx, dg = boot_diff(ambR, ax, g), boot_diff(ambR, ag, g)
        rows.append({'split': run, 'Presentation': P, 'Horizon': H, 'size_R': size_R, 'seeds': k,
                     'Rashomon_%': round(100 * ambR.mean(), 1), 'Rashomon_CI95': f"[{ciR[0]:.1f}, {ciR[1]:.1f}]",
                     'XGB_seeds_%': round(100 * ax.mean(), 1), 'XGB_seeds_CI95': f"[{cx[0]:.1f}, {cx[1]:.1f}]",
                     'GRU_seeds_%': round(100 * ag.mean(), 1), 'GRU_seeds_CI95': f"[{cg[0]:.1f}, {cg[1]:.1f}]",
                     'diff_vs_XGB_pts': round(100 * (ambR.mean() - ax.mean()), 1),
                     'diff_vs_XGB_CI95': f"[{dx[0]:.1f}, {dx[1]:.1f}]", 'diff_sig_XGB': bool(dx[0] > 0),
                     'diff_vs_GRU_pts': round(100 * (ambR.mean() - ag.mean()), 1),
                     'diff_vs_GRU_CI95': f"[{dg[0]:.1f}, {dg[1]:.1f}]", 'diff_sig_GRU': bool(dg[0] > 0),
                     'CI_disjoint_XGB': bool(ciR[0] > cx[1]), 'CI_disjoint_GRU': bool(ciR[0] > cg[1]),
                     'R_3models_%': round(amb_fixed(pR), 1),
                     'XGB_3seeds_%': round(amb_fixed(PX), 1), 'GRU_3seeds_%': round(amb_fixed(PG), 1)})
        print(rows[-1])

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUTD, "seed_baseline_both_splits.csv"), index=False)
pd.set_option('display.width', 250)
print("\n===== AMBIGUITE : RASHOMON SET vs MEME MODELE AVEC AUTRES GRAINES (tau = 0.5) =====")
print(res[['split', 'Presentation', 'Horizon', 'size_R', 'seeds', 'Rashomon_%', 'Rashomon_CI95',
           'XGB_seeds_%', 'XGB_seeds_CI95', 'GRU_seeds_%', 'GRU_seeds_CI95']].to_string(index=False))
print("\n----- Difference appariee (points) et comparaison a 3 modeles -----")
print(res[['split', 'Presentation', 'Horizon', 'diff_vs_XGB_pts', 'diff_vs_XGB_CI95', 'diff_vs_GRU_pts',
           'diff_vs_GRU_CI95', 'R_3models_%', 'XGB_3seeds_%', 'GRU_3seeds_%']].to_string(index=False))
for run in SPLITS:
    t = res[res['split'] == run]
    print(f"\nSplit {run} : difference significative vs XGBoost {int(t['diff_sig_XGB'].sum())}/{len(t)}, "
          f"vs GRU {int(t['diff_sig_GRU'].sum())}/{len(t)} | IC disjoints XGBoost {int(t['CI_disjoint_XGB'].sum())}/{len(t)}, "
          f"GRU {int(t['CI_disjoint_GRU'].sum())}/{len(t)}")
print(f"\n[OK] {os.path.join(OUTD, 'seed_baseline_both_splits.csv')}")
