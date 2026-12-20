# Temporal hold-out: training on 2013, audit on 2014
import os, gc, itertools, joblib, numpy as np, pandas as pd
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
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

OUT = os.path.join(ROOT, "v3", "temporal"); MD = os.path.join(OUT, "models")
os.makedirs(MD, exist_ok=True)
SEED, EPS, TAU, B, K_MAIN, M_AHEAD = 42, 0.01, 0.5, 1000, 40, 5
XGB_SEEDS = [42, 43, 44, 45, 46]
NAMES = ['LogReg', 'XGBoost'] + list(DL_BUILDERS.keys())
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)
F = {c: i for i, c in enumerate(FEATURE_COLS)}
DYN = [i for i, c in enumerate(FEATURE_COLS) if c not in static_cols]
STAT = [F[c] for c in static_cols]
NSUB = F['num_submissions']
LEVERS = ['active_days', 'total_clicks', 'num_submissions', 'submission_delay', 'avg_score']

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

def wci(W, v, scale=100, d=1):
    rep = (W @ v) / W.sum(1); lo, hi = np.percentile(rep, [2.5, 97.5])
    return f"[{scale * lo:.{d}f}, {scale * hi:.{d}f}]"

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

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def rederive(X):
    X = X.copy()
    clicks, nsub, avg = X[:, :, F['total_clicks']], X[:, :, NSUB], X[:, :, F['avg_score']]
    X[:, :, F['cumulative_clicks']] = np.cumsum(clicks, 1)
    X[:, :, F['click_slope']] = expanding_slope(clicks)
    X[:, :, F['cumulative_avg_score']] = np.cumsum(avg * nsub, 1) / np.maximum(np.cumsum(nsub, 1), 1)
    X[:, :, F['score_slope']] = expanding_slope(avg, nsub > 0)
    return X

def summary(Xw):
    nsub = Xw[:, :, NSUB]; w = np.maximum(nsub.sum(1), 1e-9)
    return np.column_stack([Xw[:, :, F['active_days']].mean(1), Xw[:, :, F['total_clicks']].mean(1), nsub.sum(1),
                            np.where(nsub.sum(1) > 0, (Xw[:, :, F['submission_delay']] * nsub).sum(1) / w, 0.0),
                            np.where(nsub.sum(1) > 0, (Xw[:, :, F['avg_score']] * nsub).sum(1) / w, 0.0)])

print("\n########## 0. ENTRAINEMENT SUR 2013, AUDIT SUR 2014 ##########")
D, LAB, dataset = {}, {}, []
for P in ['B', 'J']:
    for k in [5, 10, 15]:
        H = f"W{k}"
        X, y, ids, _ = build_tensor(k, P)
        pres = ids['code_presentation'].astype(str).values; stu = ids['id_student'].values
        old = pres == f"2013{P}"
        if P not in LAB:
            sg = StratifiedGroupKFold(6, shuffle=True, random_state=SEED + 1000)
            o = np.where(old)[0]; _, va_rel = next(sg.split(np.zeros(len(o)), y[o], stu[o]))
            vs = set(stu[o][va_rel]); LAB[P] = {s: ('val' if s in vs else 'train') for s in np.unique(stu[o])}
        lab = np.array([LAB[P].get(s, 'train_new') if old[i] else 'none' for i, s in enumerate(stu)])
        tr, va = np.where(old & (lab == 'train'))[0], np.where(old & (lab == 'val'))[0]
        tr = np.concatenate([tr, np.where(old & (lab == 'train_new'))[0]])
        seen = set(stu[old])
        new = (pres == f"2014{P}")
        te = np.where(new & ~np.isin(stu, list(seen)))[0]
        mods_train = set(ids['code_module'].astype(str).values[old])
        sc = StandardScaler().fit(X[tr].reshape(-1, X.shape[2]))
        Xs = sc.transform(X.reshape(-1, X.shape[2])).reshape(X.shape).astype(np.float32)
        tag = f"{P}_{H}_temporal"
        pv, pt, ms = {}, {}, {}
        for n in NAMES + [f"XGBoost_seed{s}" for s in XGB_SEEDS[1:]]:
            sd = int(n.split('seed')[1]) if 'seed' in n else SEED
            m = train_or_load(n, tag, Xs[tr], y[tr], Xs[va], y[va], seed=sd)
            pv[n], pt[n] = predict(m, n, Xs[va]), predict(m, n, Xs[te])
            if n in NAMES and not n.startswith(('LogReg', 'XGBoost')):
                del m; tf.keras.backend.clear_session(); gc.collect()
            print(f"    {P} {H} {n:<16} AUC val = {roc_auc_score(y[va], pv[n]):.4f}   AUC test 2014 = {roc_auc_score(y[te], pt[n]):.4f}")
        auc_v = {n: roc_auc_score(y[va], pv[n]) for n in NAMES}
        R = [n for n in NAMES if auc_v[n] >= max(auc_v.values()) - EPS]
        D[(P, k)] = dict(X=X, Xs=Xs, y=y, ids=ids, stu=stu, tr=tr, va=va, te=te, old=old, sc=sc, pv=pv, pt=pt, R=R, tag=tag,
                         seen_module=np.isin(ids['code_module'].astype(str).values[te], list(mods_train)))
        out = ids.iloc[te][id_cols].reset_index(drop=True); out['y_true'] = y[te]
        for n in pt:
            out[f'p_{n}'] = pt[n]
        out.to_csv(os.path.join(OUT, f"test2014_predictions_{P}_{H}.csv"), index=False)
        dataset.append({'Presentation': P, 'Horizon': H, 'train_2013': len(tr), 'val_2013': len(va), 'test_2014': len(te),
                        'excluded_2014_already_seen_in_2013': int((new & np.isin(stu, list(seen))).sum()),
                        'at_risk_train_%': round(100 * y[tr].mean(), 1), 'at_risk_test_%': round(100 * y[te].mean(), 1),
                        'test_modules_not_in_2013': ','.join(sorted(set(ids['code_module'].astype(str).values[te]) - mods_train)) or '-',
                        'R': ','.join(R), 'size_R': len(R)})
DS = pd.DataFrame(dataset); DS.to_csv(os.path.join(OUT, "0_dataset.csv"), index=False)
print(DS.to_string(index=False))

print("\n########## A. AUDIT SUR 2014 ##########")
rowsA, perf = [], []
for (P, k), d in D.items():
    H = f"W{k}"; y = d['y'][d['te']]; g = d['stu'][d['te']]; N = len(y); W = cweights(g)
    for n in NAMES:
        perf.append({'Presentation': P, 'Horizon': H, 'model': n, 'in_R': n in d['R'],
                     'AUC_val_2013': round(roc_auc_score(d['y'][d['va']], d['pv'][n]), 4),
                     'AUC_test_2014': round(roc_auc_score(y, d['pt'][n]), 4),
                     'ECE_test_2014': round(compute_ece(y, d['pt'][n]), 4)})
    p = np.column_stack([d['pt'][n] for n in d['R']])
    px = np.column_stack([d['pt']['XGBoost' if s == SEED else f"XGBoost_seed{s}"] for s in XGB_SEEDS])
    a, ax = amb(p), amb(px); a3, ax3 = amb3(p), amb3(px)
    pbar = p.mean(1); n20 = int(round(0.2 * N)); S = [topn(p[:, j], n20) for j in range(p.shape[1])]
    a_ = logit(np.column_stack([d['pv'][n] for n in d['R']]).mean(1))
    pl = LogisticRegression(C=1e6).fit(a_[:, None], d['y'][d['va']]); pcal = pl.predict_proba(logit(pbar)[:, None])[:, 1]
    sm = d['seen_module']
    rowsA.append({'Presentation': P, 'Horizon': H, 'size_R': len(d['R']), 'n_test': N,
                  'AUC_test_range_R': f"{min(roc_auc_score(y, d['pt'][n]) for n in d['R']):.3f}-{max(roc_auc_score(y, d['pt'][n]) for n in d['R']):.3f}",
                  'AUC_average': round(roc_auc_score(y, pbar), 4),
                  'ambiguity_%': round(100 * a.mean(), 1), 'CI95': wci(W, a),
                  'ambiguity_3models_%': round(100 * np.nanmean(a3), 1) if len(d['R']) >= 3 else np.nan,
                  'XGB_seeds_ambiguity_%': round(100 * ax.mean(), 1),
                  'R_minus_XGBseeds_pts': round(100 * (a - ax).mean(), 1), 'R_minus_XGBseeds_CI95': wci(W, a - ax),
                  'R_minus_XGBseeds_equal_size3_pts': round(100 * np.nanmean(a3 - ax3), 1) if len(d['R']) >= 3 else np.nan,
                  'selected_by_all_top20_%': round(100 * len(set.intersection(*map(set, S))) / len(set.union(*map(set, S))), 1),
                  'J1_top20': round(np.mean([jac(S[i], S[j]) for i, j in itertools.combinations(range(len(S)), 2)]), 3) if len(S) > 1 else np.nan,
                  'ECE_average_raw': round(compute_ece(y, pbar), 3), 'ECE_average_platt': round(compute_ece(y, pcal), 3),
                  'ambiguity_modules_seen_%': round(100 * a[sm].mean(), 1) if sm.any() else np.nan,
                  'ambiguity_modules_new_%': round(100 * a[~sm].mean(), 1) if (~sm).any() else np.nan})
PF = pd.DataFrame(perf); PF.to_csv(os.path.join(OUT, "A_performance.csv"), index=False)
TA = pd.DataFrame(rowsA); TA.to_csv(os.path.join(OUT, "A_audit_2014.csv"), index=False)
print(PF.pivot_table(index=['Presentation', 'Horizon'], columns='model', values='AUC_test_2014').round(3).to_string())
print()
print(TA.to_string(index=False))

print("\n########## B. PREDICTION SELECTIVE SUR 2014 ##########")
rowsB, prev = [], {}
for P in ['B', 'J']:
    for k in [5, 10, 15]:
        d = D[(P, k)]; H = f"W{k}"
        p = np.column_stack([d['pt'][n] for n in d['R']]); y = d['y'][d['te']]
        e = d['ids'].iloc[d['te']][id_cols].astype(str).reset_index(drop=True)
        e['pbar'] = p.mean(1); e['U'] = p.std(1); e['margin'] = (e['pbar'] - TAU).abs()
        e['err'] = ((e['pbar'] >= TAU).astype(int) != y).astype(int)
        if k > 5:
            e = e.merge(prev[P], on=id_cols, how='inner'); e['T'] = (e['pbar'] - e['pbar_prev']).abs()
        prev[P] = e[id_cols + ['pbar']].rename(columns={'pbar': 'pbar_prev'})
        e = e.reset_index(drop=True); err = e['err'].values; tie = rng.random(len(e)); gr = e['id_student'].values
        Sg = {'margin': -e['margin'].values, 'U': e['U'].values, 'margin+U': combo(e[['margin', 'U']].values, err, gr)}
        if 'T' in e:
            Sg.update({'T': e['T'].values, 'margin+T': combo(e[['margin', 'T']].values, err, gr),
                       'margin+U+T': combo(e[['margin', 'U', 'T']].values, err, gr)})
        dr = cdraws(gr); ref = np.array([aurc(Sg['margin'][i], err[i], tie[i]) for i in dr]); base = aurc(Sg['margin'], err, tie)
        for nme, s in Sg.items():
            if nme == 'margin':
                continue
            dd = 100 * (np.array([aurc(s[i], err[i], tie[i]) for i in dr]) - ref); lo, hi = np.percentile(dd, [2.5, 97.5])
            rowsB.append({'Presentation': P, 'Horizon': H, 'comparison': f'{nme} - margin (dAURC x100)',
                          'estimate': round(100 * (aurc(s, err, tie) - base), 3), 'CI95': f"[{lo:.3f}, {hi:.3f}]",
                          'significant': bool(lo > 0 or hi < 0)})
        for v in [x for x in ['U', 'T'] if x in e]:
            mg, vv = e['margin'].values, e[v].values
            dd = 100 * np.array([strat_diff(mg[i], vv[i], err[i]) for i in dr]); lo, hi = np.nanpercentile(dd, [2.5, 97.5])
            rowsB.append({'Presentation': P, 'Horizon': H, 'comparison': f'extra error at equal margin, high vs low {v} (pts)',
                          'estimate': round(100 * strat_diff(mg, vv, err), 2), 'CI95': f"[{lo:.2f}, {hi:.2f}]",
                          'significant': bool(lo > 0 or hi < 0)})
TB = pd.DataFrame(rowsB); TB.to_csv(os.path.join(OUT, "B_selective_2014.csv"), index=False)
print(TB.to_string(index=False))

print("\n########## C. PLANS (donneurs de 2013, K = 40) ##########")
ass = pd.read_csv(os.path.join(DATA, "assessments.csv"))
ass = ass[ass['assessment_type'] != 'Exam'].dropna(subset=['date'])
DUE = {}
for (m_, p_), g_ in ass.groupby(['code_module', 'code_presentation']):
    arr = np.zeros(80, int); w = (g_['date'].values // 7).astype(int); w = w[(w >= 0) & (w < 80)]; np.add.at(arr, w, 1)
    DUE[(str(m_), str(p_))] = arr
rowsC = []
for P in ['B', 'J']:
    for k, kt in [(5, 10), (10, 15)]:
        H, dk, dt = f"W{k}", D[(P, k)], D[(P, kt)]
        Rt = dt['R']; mt = {n: train_or_load(n, dt['tag'], None, None, None, None) for n in dict.fromkeys(Rt + ['XGBoost'])}
        p = np.column_stack([dk['pt'][n] for n in dk['R']])
        tgt = dk['te'][(p >= TAU).all(1)]
        keys_t = {tuple(r): i for i, r in enumerate(dt['ids'][id_cols].astype(str).values)}
        keys_k = [tuple(r) for r in dk['ids'][id_cols].astype(str).values]
        tpos = np.array([keys_t.get(kk, -1) for kk in keys_k])
        donors = np.where(dk['old'] & (tpos >= 0))[0]
        past = dk['X'][:, :, DYN].reshape(len(dk['X']), -1); nz = StandardScaler().fit(past[dk['tr']])
        sd = summary(dt['X'][tpos[donors]][:, k:kt]).std(0); wts = np.where(sd > 1e-9, 1 / np.maximum(sd, 1e-9), 0)
        mod = dk['ids']['code_module'].astype(str).values
        res = []
        for m_ in np.unique(mod[tgt]):
            tl, cand = tgt[mod[tgt] == m_], donors[mod[donors] == m_]
            if len(cand) < 5:
                res += [dict(module=m_, has_r=False, has_s=False, no_donor=True) for _ in tl]; continue
            _, nb = NearestNeighbors(n_neighbors=min(K_MAIN, len(cand))).fit(nz.transform(past[cand])).kneighbors(nz.transform(past[tl]))
            Xcf = np.zeros((len(tl) * nb.shape[1], kt, len(FEATURE_COLS)), np.float32)
            for j, (s, row) in enumerate(zip(tl, nb)):
                sl = slice(j * nb.shape[1], (j + 1) * nb.shape[1])
                Xcf[sl, :k] = dk['X'][s]; Xcf[sl, k:] = dt['X'][tpos[cand[row]]][:, k:kt]; Xcf[sl, k:, STAT] = dk['X'][s][0, STAT]
            Xcf = rederive(Xcf); Xcs = dt['sc'].transform(Xcf.reshape(-1, Xcf.shape[2])).reshape(Xcf.shape).astype(np.float32)
            pr = {n: predict(mt[n], n, Xcs) for n in mt}
            mx = np.max([pr[n] for n in Rt], axis=0); rob, sgl = mx < TAU, pr['XGBoost'] < TAU
            lev = summary(Xcf[:, k:]); pres_t = dk['ids']['code_presentation'].astype(str).values
            for j, s in enumerate(tl):
                sl = slice(j * nb.shape[1], (j + 1) * nb.shape[1])
                ref = summary(dk['X'][s][None, max(0, k - M_AHEAD):])[0] * np.array([1, 1, M_AHEAD / min(k, M_AHEAD), 1, 1])
                c = (np.abs(lev[sl] - ref) * wts).sum(1); r_, s_ = rob[sl], sgl[sl]
                due = DUE.get((m_, pres_t[s]), np.zeros(80, int))[k:kt]
                ok = (Xcf[sl][:, k:, NSUB] <= due[None, :] + 1e-9).all(1)
                x = dict(module=m_, has_r=bool(r_.any()), has_s=bool(s_.any()), no_donor=False)
                if r_.any():
                    b = np.where(r_)[0][c[r_].argmin()]; x.update(rc=c[b], sched=bool(ok[b]))
                if s_.any():
                    b1 = np.where(s_)[0][c[s_].argmin()]; x.update(scost=c[b1], s_valid=bool(r_[b1]))
                res.append(x)
        Rr = pd.DataFrame(res); both = Rr.dropna(subset=['rc', 'scost']) if {'rc', 'scost'} <= set(Rr) else Rr.iloc[:0]
        rowsC.append({'Presentation': P, 'Horizon': H, 'models_checked': len(Rt), 'n_targets': len(Rr),
                      'no_donor_module': int(Rr['no_donor'].sum()),
                      'robust_found_%': round(100 * Rr['has_r'].mean(), 1), 'single_found_%': round(100 * Rr['has_s'].mean(), 1),
                      'single_invalid_%': round(100 * (1 - Rr['s_valid'].dropna().astype(float).mean()), 1) if 's_valid' in Rr else np.nan,
                      'price_of_robustness_%': round(100 * (both['rc'].mean() - both['scost'].mean()) / both['scost'].mean(), 1) if len(both) else np.nan,
                      'robust_schedule_consistent_%': round(100 * Rr['sched'].dropna().astype(float).mean(), 1) if 'sched' in Rr else np.nan})
        del mt; tf.keras.backend.clear_session(); gc.collect()
TC = pd.DataFrame(rowsC); TC.to_csv(os.path.join(OUT, "C_plans_2014.csv"), index=False)
print(TC.to_string(index=False))
print("\nNote : robust_schedule_consistent_% = part des plans robustes dont les devoirs greffes (calendrier 2013)\n"
      "ne depassent pas le nombre de devoirs prevus chaque semaine en 2014.")
print(f"[OK] Resultats dans {OUT}")
