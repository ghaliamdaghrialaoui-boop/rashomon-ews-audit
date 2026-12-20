# Robust plans: donor pools, recalibration, durability, decline, trade-off, examples
import os, joblib, itertools, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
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

V2, V3 = os.path.join(ROOT, "v2"), os.path.join(ROOT, "v3")
VALP = os.path.join(V3, "val_predictions")
OUT = os.path.join(V3, "plans"); os.makedirs(OUT, exist_ok=True)
RUNS = {42: dict(models=os.path.join(ROOT, "fixed_split", "models"), split=os.path.join(ROOT, "profiling")),
        43: dict(models=os.path.join(ROOT, "rep_seed43", "fixed_split", "models"),
                 split=os.path.join(ROOT, "rep_seed43", "split"))}
KS, K_MAIN, M_AHEAD, TAU, N_PLACEBO, B = [20, 40, 60], 40, 5, 0.5, 20, 1000
PAIRS = [(5, 10), (10, 15)]
POOLS = ['heldout', 'train', 'prev_year']
MAIN = 'heldout'
CALS = ['raw', 'platt']
rng = np.random.default_rng(0)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
F = {c: i for i, c in enumerate(FEATURE_COLS)}
DYN = [i for i, c in enumerate(FEATURE_COLS) if c not in static_cols]
STAT = [F[c] for c in static_cols]
LEVERS = ['active_days', 'total_clicks', 'num_submissions', 'submission_delay', 'avg_score']
NSUB = F['num_submissions']

def key_list(df):
    return list(zip(df['code_module'].astype(str), df['code_presentation'].astype(str), df['id_student'].astype(int)))

def rederive(X):
    X = X.copy()
    clicks, nsub, avg = X[:, :, F['total_clicks']], X[:, :, NSUB], X[:, :, F['avg_score']]
    X[:, :, F['cumulative_clicks']] = np.cumsum(clicks, 1)
    X[:, :, F['click_slope']] = expanding_slope(clicks)
    X[:, :, F['cumulative_avg_score']] = np.cumsum(avg * nsub, 1) / np.maximum(np.cumsum(nsub, 1), 1)
    X[:, :, F['score_slope']] = expanding_slope(avg, nsub > 0)
    return X

def summary(Xw):
    nsub = Xw[:, :, NSUB]
    w = np.maximum(nsub.sum(1), 1e-9)
    return np.column_stack([
        Xw[:, :, F['active_days']].mean(1), Xw[:, :, F['total_clicks']].mean(1), nsub.sum(1),
        np.where(nsub.sum(1) > 0, (Xw[:, :, F['submission_delay']] * nsub).sum(1) / w, 0.0),
        np.where(nsub.sum(1) > 0, (Xw[:, :, F['avg_score']] * nsub).sum(1) / w, 0.0)])

def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def ece(y, p, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e

def cboot(fun, groups):
    u, inv = np.unique(groups, return_inverse=True)
    pos = [np.where(inv == j)[0] for j in range(len(u))]
    vals = []
    for _ in range(B):
        v = fun(np.concatenate([pos[j] for j in rng.integers(0, len(u), len(u))]))
        if np.isfinite(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 50, 97.5]) if vals else np.full(3, np.nan)

def fmt_ci(q, scale=100, d=1):
    return f"[{scale * q[0]:.{d}f}, {scale * q[2]:.{d}f}]"

TENS = {}
for P in ['B', 'J']:
    for k in [5, 10, 15]:
        X, y, ids, _ = build_tensor(k, P)
        kl = key_list(ids)
        TENS[(P, k)] = {'X': X, 'keys': kl, 'pos': {t: i for i, t in enumerate(kl)},
                        'mod': np.array([t[0] for t in kl]), 'pres': np.array([t[1] for t in kl]),
                        'stu': np.array([t[2] for t in kl])}

ass = pd.read_csv(os.path.join(DATA, "assessments.csv"))
if globals().get('EXCLUDE_FINAL_EXAM', True):
    ass = ass[ass['assessment_type'] != 'Exam']
ass = ass.dropna(subset=['date'])
DUE = {}
for (m, p), g in ass.groupby(['code_module', 'code_presentation']):
    arr = np.zeros(80, int); w = (g['date'].values // 7).astype(int); w = w[(w >= 0) & (w < 80)]
    np.add.at(arr, w, 1); DUE[(str(m), str(p))] = arr

RNAMES = {}
for run in RUNS:
    R = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", "rashomon_summary.csv"))
    for _, r in R.iterrows():
        RNAMES[(run, r['Presentation'], r['Horizon'])] = str(r['models_in_R']).split(',')

CACHE = {}

def models(run, P, H):
    if (run, P, H) not in CACHE:
        md, tag = RUNS[run]['models'], f"{P}_{H}_seed42"
        sc = joblib.load(os.path.join(md, f"scaler_{tag}.joblib")); ms = {}
        for n in dict.fromkeys(RNAMES[(run, P, H)] + ['XGBoost']):
            if n in ('LogReg', 'XGBoost'):
                ms[n] = joblib.load(os.path.join(md, f"{n}_{tag}.joblib"))
            else:
                ms[n] = tf.keras.models.load_model(os.path.join(md, f"{n}_{tag}.keras"), compile=False,
                                                   custom_objects={'PositionalEncoding': PositionalEncoding,
                                                                   'AttentionPooling': AttentionPooling})
        CACHE[(run, P, H)] = (sc, ms)
    return CACHE[(run, P, H)]

def predict_all(run, P, H, X):
    sc, ms = models(run, P, H)
    Xs = sc.transform(X.reshape(-1, X.shape[2])).reshape(X.shape).astype(np.float32)
    out = {}
    for n, m in ms.items():
        if n in ('LogReg', 'XGBoost'):
            out[n] = m.predict_proba(Xs.reshape(len(Xs), -1))[:, 1]
        else:
            out[n] = np.concatenate([np.asarray(m(Xs[i:i + 2048], training=False)).ravel()
                                     for i in range(0, len(Xs), 2048)])
    return out

PLATT, calib = {}, []
for run in RUNS:
    for P in ['B', 'J']:
        for H in ['W5', 'W10', 'W15']:
            v = pd.read_csv(os.path.join(VALP, f"pred_val_split{run}_{P}_{H}.csv"))
            a = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
            yv, yt = v['y_true'].values, a['y_true'].values
            for c in [c for c in v.columns if c.startswith('p_')]:
                n = c[2:]
                lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(v[c].values)[:, None], yv)
                A_, B_ = float(lr.coef_[0, 0]), float(lr.intercept_[0])
                PLATT[(run, P, H, n)] = (A_, B_)
                row = {'split': run, 'Presentation': P, 'Horizon': H, 'model': n, 'in_R': n in RNAMES[(run, P, H)],
                       'platt_a': round(A_, 3), 'platt_b': round(B_, 3),
                       'raw_threshold_equiv_to_0.5': round(1 / (1 + np.exp(B_ / A_)), 3),
                       'ECE_val_raw': round(ece(yv, v[c].values), 3),
                       'share_flagged_val_raw_%': round(100 * (v[c].values >= TAU).mean(), 1),
                       'share_at_risk_val_%': round(100 * yv.mean(), 1)}
                if c in a.columns:
                    pt = a[c].values; pc_ = 1 / (1 + np.exp(-(A_ * logit(pt) + B_)))
                    row.update({'ECE_test_raw': round(ece(yt, pt), 3), 'ECE_test_platt': round(ece(yt, pc_), 3),
                                'share_flagged_test_raw_%': round(100 * (pt >= TAU).mean(), 1),
                                'share_flagged_test_platt_%': round(100 * (pc_ >= TAU).mean(), 1)})
                calib.append(row)
CAL = pd.DataFrame(calib); CAL.to_csv(os.path.join(OUT, "0_calibration_per_model.csv"), index=False)
print("===== 0. CALIBRATION PAR MODELE (Platt ajuste sur la validation) =====")
print(CAL[CAL['in_R']].drop(columns=['in_R']).to_string(index=False))

def calibrate(pdict, run, P, H, cal):
    if cal == 'raw':
        return pdict
    out = {}
    for n, p in pdict.items():
        a_, b_ = PLATT[(run, P, H, n)]; out[n] = 1 / (1 + np.exp(-(a_ * logit(p) + b_)))
    return out

print("\n########## A. PLANS ROBUSTES ##########")
plans, pools_info, SIGMA = [], [], {}
for run, cfg in RUNS.items():
    for P in ['B', 'J']:
        sp = pd.read_csv(os.path.join(cfg['split'], f"split_students_{P}.csv"))
        SPL = dict(zip(key_list(sp), sp['split'].values))
        for k, kt in PAIRS:
            H, Ht = f"W{k}", f"W{kt}"
            print(f"  split {run} {P} : plan a {H} (semaines {k}-{kt - 1}), verifie par le Rashomon set de {Ht}")
            Tk, Tt = TENS[(P, k)], TENS[(P, kt)]
            lab = np.array([SPL.get(t, 'none') for t in Tk['keys']])
            a = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
            pc = [c for c in a.columns if c.startswith('p_')]
            ptest = {'raw': {c[2:]: a[c].values for c in pc}}
            ptest['platt'] = calibrate(ptest['raw'], run, P, H, 'platt')
            cons = {cal: np.all([ptest[cal][n] >= TAU for n in ptest[cal]], axis=0) for cal in CALS}
            init = {cal: np.mean([ptest[cal][n] for n in ptest[cal]], axis=0) for cal in CALS}
            akeys = key_list(a)
            tsel = [i for i in range(len(a)) if (cons['raw'][i] or cons['platt'][i]) and akeys[i] in Tk['pos']]
            Rt = RNAMES[(run, P, Ht)]
            past_all = Tk['X'][:, :, DYN].reshape(len(Tk['X']), -1)
            nz = StandardScaler().fit(past_all[lab == 'train'])
            tpos = np.array([Tt['pos'].get(t, -1) for t in Tk['keys']])
            elig = tpos >= 0
            prevp = {f"2014{P}": f"2013{P}"}
            for pool in POOLS:
                base = elig & (np.isin(lab, ['val', 'test']) if pool == 'heldout' else
                               (lab == 'train') if pool == 'train' else np.isin(Tk['pres'], list(prevp.values())))
                fut_pool = Tt['X'][tpos[base]][:, k:kt]
                sd = summary(fut_pool).std(0)
                wts = np.where(sd > 1e-9, 1 / np.maximum(sd, 1e-9), 0.0)
                SIGMA[(run, P, H, pool)] = sd
                Kp = KS if pool == MAIN else [K_MAIN]
                groups = {}
                for i in tsel:
                    m_, p_, s_ = akeys[i]
                    dp = p_ if pool != 'prev_year' else prevp.get(p_)
                    if dp is not None:
                        groups.setdefault((m_, p_, dp), []).append(i)
                for (m_, p_, dp), tl in groups.items():
                    cand = np.where(base & (Tk['mod'] == m_) & (Tk['pres'] == dp))[0]
                    pools_info.append({'split': run, 'Presentation': P, 'Horizon': H, 'pool': pool, 'module': m_,
                                       'target_presentation': p_, 'donor_presentation': dp,
                                       'eligible_donors': len(cand), 'targets': len(tl)})
                    if len(cand) < 5:
                        continue
                    nn = NearestNeighbors(n_neighbors=min(max(Kp) + 6, len(cand))).fit(nz.transform(past_all[cand]))
                    si = np.array([Tk['pos'][akeys[i]] for i in tl])
                    _, nb = nn.kneighbors(nz.transform(past_all[si]))
                    nbl = []
                    for s, row in zip(si, nb):
                        nbl.append(cand[[j for j in row if Tk['stu'][cand[j]] != Tk['stu'][s]][:max(Kp)]])
                    lens = np.array([len(x) for x in nbl])
                    if lens.sum() == 0:
                        continue
                    Xcf = np.zeros((lens.sum(), kt, len(FEATURE_COLS)), np.float32); o = 0
                    for s, d in zip(si, nbl):
                        Xcf[o:o + len(d), :k] = Tk['X'][s]
                        Xcf[o:o + len(d), k:] = Tt['X'][tpos[d]][:, k:kt]
                        Xcf[o:o + len(d), k:, STAT] = Tk['X'][s][0, STAT]; o += len(d)
                    Xcf = rederive(Xcf)
                    praw = predict_all(run, P, Ht, Xcf)
                    lev = summary(Xcf[:, k:])
                    due = DUE.get((m_, p_), np.zeros(80, int))[k:kt]
                    sched = (Xcf[:, k:, NSUB] <= due[None, :] + 1e-9).all(1)
                    o = 0
                    for i, s, d in zip(tl, si, nbl):
                        sl = slice(o, o + len(d)); o += len(d)
                        if len(d) == 0:
                            continue
                        past = Tk['X'][s]
                        ref = summary(past[None, max(0, k - M_AHEAD):])[0] * np.array([1, 1, M_AHEAD / min(k, M_AHEAD), 1, 1])
                        L = lev[sl]; dev = np.abs(L - ref) * wts
                        cost, cost_ns = dev.sum(1), dev[:, :4].sum(1)
                        for cal in CALS:
                            if not cons[cal][i]:
                                continue
                            pr = calibrate({n: praw[n][sl] for n in praw}, run, P, Ht, cal)
                            mx = np.max([pr[n] for n in Rt], axis=0)
                            robust, single = mx < TAU, pr['XGBoost'] < TAU
                            for K in Kp:
                                kk = min(K, len(d)); rb, sg = robust[:kk], single[:kk]
                                r = {'split': run, 'Presentation': P, 'Horizon': H, 'pool': pool, 'cal': cal, 'K': K,
                                     'code_module': m_, 'code_presentation': p_, 'id_student': akeys[i][2],
                                     'donor_presentation': dp, 'y_true': int(a['y_true'].iat[i]),
                                     'init_risk': init[cal][i], 'n_candidates': kk,
                                     'has_robust_plan': bool(rb.any()), 'has_single_plan': bool(sg.any())}
                                r.update({f'now_{l}': ref[j] for j, l in enumerate(LEVERS)})
                                if rb.any():
                                    b = np.where(rb)[0][cost[:kk][rb].argmin()]
                                    r.update({'robust_cost': cost[b], 'robust_cost_noscore': cost_ns[:kk][rb].min(),
                                              'robust_maxp': mx[b], 'robust_nb': int(d[b]), 'robust_sched_ok': bool(sched[sl][b]),
                                              'robust_risks': ';'.join(f"{n}={pr[n][b]:.3f}" for n in Rt),
                                              **{f'plan_{l}': L[b, j] for j, l in enumerate(LEVERS)}})
                                if sg.any():
                                    b1 = np.where(sg)[0][cost[:kk][sg].argmin()]
                                    r.update({'single_cost': cost[b1], 'single_cost_noscore': cost_ns[:kk][sg].min(),
                                              'single_maxp': mx[b1], 'single_nb': int(d[b1]),
                                              'single_valid_all_models': bool(robust[b1]),
                                              'single_risks': ';'.join(f"{n}={pr[n][b1]:.3f}" for n in Rt),
                                              **{f'single_plan_{l}': L[b1, j] for j, l in enumerate(LEVERS)}})
                                if pool == MAIN and K == K_MAIN and k == 5:
                                    e10 = np.array([TENS[(P, 15)]['pos'].get(Tk['keys'][j], -1) >= 0 for j in d])
                                    r['has_robust_plan_donors_eligible_W10'] = bool(robust[e10][:K_MAIN].any())
                                plans.append(r)
            if k == 5:
                T15 = TENS[(P, 15)]; R15 = RNAMES[(run, P, 'W15')]
                cur = [i for i, r in enumerate(plans) if r['split'] == run and r['Presentation'] == P
                       and r['Horizon'] == 'W5' and r['K'] == K_MAIN]
                for kind in ['robust', 'single']:
                    X15, who = [], []
                    for i in cur:
                        nbv = plans[i].get(f'{kind}_nb')
                        if nbv is None or (isinstance(nbv, float) and np.isnan(nbv)):
                            continue
                        key = Tk['keys'][int(nbv)]
                        if key not in T15['pos']:
                            plans[i][f'{kind}_donor_withdrawn_before_W15'] = True; continue
                        past = Tk['X'][Tk['pos'][(plans[i]['code_module'], plans[i]['code_presentation'], plans[i]['id_student'])]]
                        x = np.concatenate([past, T15['X'][T15['pos'][key]][5:15]])
                        x[5:, STAT] = past[0, STAT]; X15.append(x); who.append(i)
                    if X15:
                        praw = predict_all(run, P, 'W15', rederive(np.stack(X15)))
                        for cal in CALS:
                            pr = calibrate(praw, run, P, 'W15', cal)
                            mx15 = np.max([pr[n] for n in R15], axis=0)
                            for i, v in zip(who, mx15):
                                if plans[i]['cal'] == cal:
                                    plans[i][f'{kind}_still_valid_W15'] = float(v < TAU)
        for kk_ in [kk_ for kk_ in CACHE if kk_[:2] == (run, P)]:
            del CACHE[kk_]
        tf.keras.backend.clear_session()

PL = pd.DataFrame(plans)
PL.to_csv(os.path.join(OUT, "A_plans_students.csv"), index=False)
PI = pd.DataFrame(pools_info); PI.to_csv(os.path.join(OUT, "A_donor_pools.csv"), index=False)

def por(g, c1='robust_cost', c0='single_cost'):
    b = g.dropna(subset=[c1, c0])
    return (b[c1].mean() - b[c0].mean()) / b[c0].mean() if len(b) and b[c0].mean() > 0 else np.nan

summ = []
for (run, P, H, pool, cal, K), g in PL.groupby(['split', 'Presentation', 'Horizon', 'pool', 'cal', 'K']):
    hr, hs = g['has_robust_plan'], g['has_single_plan']
    both = g.dropna(subset=['robust_cost', 'single_cost'])
    pos_ = both[both['single_cost'] > 0]
    s = {'split': run, 'Presentation': P, 'Horizon': H, 'pool': pool, 'cal': cal, 'K': K, 'n_targets': len(g),
         'n_both': int((hr & hs).sum()), 'n_robust_only': int((hr & ~hs).sum()),
         'n_single_only': int((~hr & hs).sum()), 'n_none': int((~hr & ~hs).sum()),
         'robust_found_%': round(100 * hr.mean(), 1), 'single_found_%': round(100 * hs.mean(), 1),
         'single_invalid_for_other_models_%': round(100 * (1 - g['single_valid_all_models'].dropna().astype(float).mean()), 1)
         if 'single_valid_all_models' in g and g['single_valid_all_models'].notna().any() else np.nan,
         'price_of_robustness_%': round(100 * por(g), 1),
         'price_of_robustness_noscore_%': round(100 * por(g, 'robust_cost_noscore', 'single_cost_noscore'), 1),
         'median_individual_ratio': round(float((pos_['robust_cost'] / pos_['single_cost']).median()), 3) if len(pos_) else np.nan,
         'n_single_cost_zero': int((both['single_cost'] == 0).sum()),
         'robust_sched_ok_%': round(100 * g['robust_sched_ok'].dropna().astype(float).mean(), 1)
         if 'robust_sched_ok' in g and g['robust_sched_ok'].notna().any() else np.nan}
    if K == K_MAIN and len(both) >= 10:
        st = both['id_student'].values; rc, sc_ = both['robust_cost'].values, both['single_cost'].values
        s['PoR_CI95'] = fmt_ci(cboot(lambda i: (rc[i].mean() - sc_[i].mean()) / sc_[i].mean(), st))
    for kind in ['robust', 'single']:
        c = f'{kind}_still_valid_W15'
        if c in g and g[c].notna().any():
            s[f'{kind}_still_valid_W15_%'] = round(100 * g[c].mean(), 1); s[f'{kind}_n_W15'] = int(g[c].notna().sum())
        c2 = f'{kind}_donor_withdrawn_before_W15'
        if c2 in g:
            s[f'{kind}_donor_withdrawn_W15'] = int(g[c2].fillna(False).sum())
    summ.append(s)
SA = pd.DataFrame(summ); SA.to_csv(os.path.join(OUT, "A_plans_summary.csv"), index=False)
print("\n===== A. PLANS : analyse principale (donneurs validation + test, meme presentation, non recalibre) =====")
print(SA[(SA['pool'] == MAIN) & (SA['cal'] == 'raw')].drop(columns=['pool', 'cal']).to_string(index=False))
print("\n===== A. PLANS : variantes (K = 40) =====")
print(SA[(SA['K'] == K_MAIN) & ~((SA['pool'] == MAIN) & (SA['cal'] == 'raw'))][
    ['split', 'Presentation', 'Horizon', 'pool', 'cal', 'n_targets', 'n_both', 'n_robust_only', 'n_single_only', 'n_none',
     'robust_found_%', 'single_found_%', 'single_invalid_for_other_models_%', 'price_of_robustness_%',
     'price_of_robustness_noscore_%'] + [c for c in SA.columns if 'W15_%' in c]].to_string(index=False))
print("\nDonneurs eligibles par module (min / mediane / nb de modules avec < 40 donneurs) :")
print(PI.groupby(['split', 'Presentation', 'Horizon', 'pool'])['eligible_donors'].agg(
    min='min', median='median', modules_below_K=lambda x: int((x < K_MAIN).sum())).to_string())

fam = []
for (pool, cal, H), g in SA[SA['K'] == K_MAIN].groupby(['pool', 'cal', 'Horizon']):
    fam.append({'pool': pool, 'cal': cal, 'Horizon': H, 'configs': len(g),
                'robust_found_%_mean': round(g['robust_found_%'].mean(), 1),
                'single_found_%_mean': round(g['single_found_%'].mean(), 1),
                'single_invalid_%_mean': round(g['single_invalid_for_other_models_%'].mean(), 1),
                'PoR_%_range': f"{g['price_of_robustness_%'].min()} to {g['price_of_robustness_%'].max()}",
                'PoR_noscore_%_range': f"{g['price_of_robustness_noscore_%'].min()} to {g['price_of_robustness_noscore_%'].max()}"})
FA = pd.DataFrame(fam); FA.to_csv(os.path.join(OUT, "A_family_level.csv"), index=False)
print("\n===== A. NIVEAU FAMILLE (K = 40) =====")
print(FA.to_string(index=False))

print("\n########## B. DURABILITE A W15 (robuste - simple) ##########")

def strat5(flag, by, out, k=5):
    flag = np.asarray(flag, bool)
    if len(flag) < 10 or flag.all() or (~flag).all():
        return np.nan
    num = den = 0.0
    for g in np.array_split(np.argsort(by, kind='stable'), k):
        a_, b_ = flag[g], ~flag[g]
        if a_.any() and b_.any():
            num += len(g) * (out[g][a_].mean() - out[g][b_].mean()); den += len(g)
    return num / den if den else np.nan

rowsB, strata = [], []
M = PL[(PL['Horizon'] == 'W5') & (PL['K'] == K_MAIN)]
for (run, P, pool, cal), g in M.groupby(['split', 'Presentation', 'pool', 'cal']):
    if 'robust_still_valid_W15' not in g or 'single_still_valid_W15' not in g:
        continue
    parts = []
    for kind in ['robust', 'single']:
        x = g.dropna(subset=[f'{kind}_still_valid_W15'])
        parts.append(pd.DataFrame({'student': x['id_student'].values, 'maxp': x[f'{kind}_maxp'].values,
                                   'valid': x[f'{kind}_still_valid_W15'].values, 'robust': kind == 'robust'}))
    ch = pd.concat(parts, ignore_index=True)
    if ch['robust'].all() or (~ch['robust']).all():
        continue
    fl, by, out, st = ch['robust'].values, ch['maxp'].values, ch['valid'].values, ch['student'].values
    pr_ = g.dropna(subset=['robust_still_valid_W15', 'single_still_valid_W15'])
    dpair = pr_['robust_still_valid_W15'].values - pr_['single_still_valid_W15'].values
    qp = cboot(lambda i: dpair[i].mean(), pr_['id_student'].values) if len(pr_) >= 10 else np.full(3, np.nan)
    est = strat5(fl, by, out); qs = cboot(lambda i: strat5(fl[i], by[i], out[i]), st)
    rowsB.append({'split': run, 'Presentation': P, 'pool': pool, 'cal': cal,
                  'n_robust_plans': int(fl.sum()), 'n_single_plans': int((~fl).sum()), 'n_students_both': len(pr_),
                  'still_valid_W15_robust_%': round(100 * out[fl].mean(), 1),
                  'still_valid_W15_single_%': round(100 * out[~fl].mean(), 1),
                  'raw_gap_pts': round(100 * (out[fl].mean() - out[~fl].mean()), 1),
                  'paired_gap_pts (same students)': round(100 * dpair.mean(), 1) if len(dpair) else np.nan,
                  'paired_CI95': fmt_ci(qp),
                  'gap_at_equal_margin_pts': round(100 * est, 1), 'equal_margin_CI95': fmt_ci(qs),
                  'equal_margin_bootstrap_median': round(100 * qs[1], 1)})
    for j, gi in enumerate(np.array_split(np.argsort(by, kind='stable'), 5)):
        strata.append({'split': run, 'Presentation': P, 'pool': pool, 'cal': cal, 'stratum': j + 1,
                       'maxp_range': f"{by[gi].min():.3f}-{by[gi].max():.3f}",
                       'n_robust': int(fl[gi].sum()), 'n_single': int((~fl[gi]).sum())})
TB = pd.DataFrame(rowsB); TB.to_csv(os.path.join(OUT, "B_durability_W15.csv"), index=False)
pd.DataFrame(strata).to_csv(os.path.join(OUT, "B_durability_strata.csv"), index=False)
print(TB.to_string(index=False))
print("Strates de marge egale (maxp = risque maximal du Rashomon set a W10) : voir B_durability_strata.csv")

print("\n########## C. ASSOCIATION RETROSPECTIVE AVEC LA REUSSITE (exploratoire) ##########")
rowsC = []
for (run, P, H), g in PL[(PL['pool'] == MAIN) & (PL['cal'] == 'raw') & (PL['K'] == K_MAIN)
                         & PL['has_robust_plan']].groupby(['split', 'Presentation', 'Horizon']):
    k = int(H[1:]); kt = k + 5; Tt = TENS[(P, kt)]
    g = g[[(m, p, s) in Tt['pos'] for m, p, s in g[['code_module', 'code_presentation', 'id_student']].values]].reset_index(drop=True)
    if len(g) < 20:
        continue
    sd = SIGMA[(run, P, H, MAIN)]; wts = np.where(sd > 1e-9, 1 / np.maximum(sd, 1e-9), 0.0)
    act = summary(Tt['X'][[Tt['pos'][(m, p, s)] for m, p, s in g[['code_module', 'code_presentation', 'id_student']].values]][:, k:kt])
    plan = g[[f'plan_{l}' for l in LEVERS]].values; now = g[[f'now_{l}' for l in LEVERS]].values
    d_now = (np.abs(act - now) * wts).sum(1)
    followed = (np.abs(act - plan) * wts).sum(1) < d_now
    passed = 1 - g['y_true'].values; risk = g['init_risk'].values; mods = g['code_module'].values
    plac = np.zeros((len(g), N_PLACEBO), bool)
    for t in range(N_PLACEBO):
        perm = np.arange(len(g))
        for m in np.unique(mods):
            ix = np.where(mods == m)[0]; perm[ix] = rng.permutation(ix)
        plac[:, t] = (np.abs(act - plan[perm]) * wts).sum(1) < d_now
    gap = lambda i: strat5(followed[i], risk[i], passed[i]) - np.nanmean([strat5(plac[i, t], risk[i], passed[i]) for t in range(N_PLACEBO)])
    real = strat5(followed, risk, passed); pl = np.nanmean([strat5(plac[:, t], risk, passed) for t in range(N_PLACEBO)])
    q = cboot(gap, g['id_student'].values); qr = cboot(lambda i: strat5(followed[i], risk[i], passed[i]), g['id_student'].values)
    rowsC.append({'split': run, 'Presentation': P, 'Horizon': H, 'n': len(g), 'followed_%': round(100 * followed.mean(), 1),
                  'association_real_pts': round(100 * real, 1), 'real_CI95': fmt_ci(qr),
                  'association_placebo_mean20_pts': round(100 * pl, 1),
                  'plan_specific_pts': round(100 * (real - pl), 1), 'plan_specific_CI95': fmt_ci(q), 'plan_specific': bool(q[0] > 0)})
TC = pd.DataFrame(rowsC); TC.to_csv(os.path.join(OUT, "C_retrospective_placebo.csv"), index=False)
print(TC.to_string(index=False))

print("\n########## D. COMPROMIS STABILITE - ROBUSTESSE - BESOIN ##########")

def jac(a_, b_):
    a_, b_ = set(a_), set(b_); return len(a_ & b_) / max(len(a_ | b_), 1)

def select(policy, p, plan, n):
    pbar = p.mean(axis=1)
    if policy == 'single':
        return np.argsort(-p[:, 0], kind='stable')[:n]
    if policy == 'mean':
        return np.argsort(-pbar, kind='stable')[:n]
    if policy == 'vote':
        return np.lexsort((-pbar, -(p >= TAU).mean(axis=1)))[:n]
    first = np.where(plan)[0]; first = first[np.argsort(-pbar[first], kind='stable')]
    rest = np.where(~plan)[0]; rest = rest[np.argsort(-pbar[rest], kind='stable')]
    return np.concatenate([first, rest])[:n]

def stability(policy, p, plan, n):
    k = p.shape[1]
    if k < 2 or policy == 'robust_first':
        return np.nan
    q = 1 if policy == 'single' else k // 2; js = []
    for A in itertools.combinations(range(k), q):
        rest = [i for i in range(k) if i not in A]
        for Bs in itertools.combinations(rest, q):
            if A < Bs:
                js.append(jac(select(policy, p[:, list(A)], plan, n), select(policy, p[:, list(Bs)], plan, n)))
    return np.mean(js)

rowsD = []
for run in RUNS:
    for P in ['B', 'J']:
        for H in ['W5', 'W10']:
            d0 = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
            pc = [c for c in d0.columns if c.startswith('p_')]
            for cal in CALS:
                pd_ = calibrate({c[2:]: d0[c].values for c in pc}, run, P, H, cal)
                p = np.column_stack([pd_[c[2:]] for c in pc]); y = d0['y_true'].values; N = len(d0)
                r = PL[(PL['split'] == run) & (PL['Presentation'] == P) & (PL['Horizon'] == H) & (PL['K'] == K_MAIN)
                       & (PL['pool'] == MAIN) & (PL['cal'] == cal)]
                dk = pd.DataFrame({'k': key_list(d0)}).merge(
                    pd.DataFrame({'k': key_list(r), 'has': r['has_robust_plan'].values, 'cost': r.get('robust_cost', pd.Series(np.nan, index=r.index)).values}),
                    on='k', how='left')
                plan = dk['has'].fillna(False).astype(bool).values; cost = dk['cost'].values; pbar = p.mean(axis=1)
                for b in [0.10, 0.20, 0.30]:
                    n = int(round(b * N))
                    for pol in ['single', 'mean', 'vote', 'robust_first']:
                        variants = [p[:, [j]] for j in range(p.shape[1])] if pol == 'single' else [p]
                        met = []
                        for pv in variants:
                            S = select(pol, pv, plan, n)
                            met.append([100 * y[S].mean(), 100 * y[S].sum() / max(y.sum(), 1), 100 * plan[S].mean(),
                                        np.nanmean(cost[S][plan[S]]) if plan[S].any() else np.nan, pbar[S].mean()])
                        met = np.nanmean(np.array(met, float), axis=0)
                        rowsD.append({'split': run, 'Presentation': P, 'Horizon': H, 'cal': cal, 'budget_%': int(100 * b),
                                      'policy': pol, 'stability_jaccard': round(stability(pol, p, plan, n), 3),
                                      'precision_%': round(met[0], 1), 'recall_%': round(met[1], 1),
                                      'with_robust_plan_%': round(met[2], 1), 'mean_plan_cost': round(met[3], 3),
                                      'mean_pred_risk': round(met[4], 3)})
                n = int(round(0.20 * N))
                diff = lambda i: y[i][select('robust_first', p[i], plan[i], n)].mean() - y[i][select('mean', p[i], plan[i], n)].mean()
                q = cboot(diff, d0['id_student'].values)
                rowsD.append({'split': run, 'Presentation': P, 'Horizon': H, 'cal': cal, 'budget_%': 20,
                              'policy': 'DIFF precision robust_first - mean',
                              'precision_%': round(100 * diff(np.arange(N)), 1), 'CI95': fmt_ci(q)})
TD = pd.DataFrame(rowsD); TD.to_csv(os.path.join(OUT, "D_tradeoff.csv"), index=False)
print(TD[(TD['budget_%'] == 20) & ~TD['policy'].str.startswith('DIFF')][
    ['split', 'Presentation', 'Horizon', 'cal', 'policy', 'stability_jaccard', 'precision_%', 'recall_%',
     'with_robust_plan_%', 'mean_plan_cost']].to_string(index=False))
print("\nPrix du 'plan robuste d'abord' en precision (budget 20 %, IC par etudiant) :")
print(TD[TD['policy'].str.startswith('DIFF')][['split', 'Presentation', 'Horizon', 'cal', 'precision_%', 'CI95']].to_string(index=False))

print("\n########## E. DECOMPOSITION DE LA BAISSE W5 -> W10 ##########")
rowsE = []
for (run, P, cal), g in PL[(PL['pool'] == MAIN) & (PL['K'] == K_MAIN)].groupby(['split', 'Presentation', 'cal']):
    g5, g10 = g[g['Horizon'] == 'W5'], g[g['Horizon'] == 'W10']
    m = g5.merge(g10[['code_module', 'code_presentation', 'id_student', 'has_robust_plan']],
                 on=['code_module', 'code_presentation', 'id_student'], suffixes=('_W5', '_W10'))
    if len(m) < 10:
        continue
    a5, a5e, a10 = (m[c].astype(float).values for c in ['has_robust_plan_W5', 'has_robust_plan_donors_eligible_W10', 'has_robust_plan_W10'])
    q1 = cboot(lambda i: a5[i].mean() - a10[i].mean(), m['id_student'].values)
    q2 = cboot(lambda i: a5e[i].mean() - a10[i].mean(), m['id_student'].values)
    rowsE.append({'split': run, 'Presentation': P, 'cal': cal,
                  'all_W5_%': round(100 * g5['has_robust_plan'].mean(), 1), 'n_W5': len(g5),
                  'all_W10_%': round(100 * g10['has_robust_plan'].mean(), 1), 'n_W10': len(g10),
                  'common_cohort_n': len(m),
                  'common_W5_%': round(100 * a5.mean(), 1),
                  'common_W5_donors_eligible_W10_%': round(100 * a5e.mean(), 1),
                  'common_W10_%': round(100 * a10.mean(), 1),
                  'decline_common_cohort_pts': round(100 * (a5.mean() - a10.mean()), 1), 'CI95_1': fmt_ci(q1),
                  'decline_common_cohort_same_donors_pts': round(100 * (a5e.mean() - a10.mean()), 1), 'CI95_2': fmt_ci(q2)})
TE = pd.DataFrame(rowsE); TE.to_csv(os.path.join(OUT, "E_decline_decomposition.csv"), index=False)
print(TE.to_string(index=False))
print("Note : l'horizon du modele evaluateur (W10 pour un plan de W5, W15 pour un plan de W10) est lie a la longueur\n"
      "du plan et ne peut pas etre varie separement avec des modeles a longueur fixe.")

print("\n########## F. EXEMPLES DE TRAJECTOIRES ##########")
ex = []
base = PL[(PL['pool'] == MAIN) & (PL['cal'] == 'raw') & (PL['K'] == K_MAIN)]
for (run, P, H), g in base.groupby(['split', 'Presentation', 'Horizon']):
    ok = g.dropna(subset=['robust_cost'])
    if len(ok):
        med = ok.iloc[[(ok['robust_cost'] - ok['robust_cost'].median()).abs().values.argmin()]]
        ex.append(med.assign(example='robust plan, median cost'))
    if 'single_valid_all_models' in g:
        bad = g[g['single_valid_all_models'] == False]
        if len(bad):
            ex.append(bad.sort_values('single_maxp', ascending=False).head(1).assign(example='single plan rejected by another model'))
    none = g[~g['has_robust_plan']]
    if len(none):
        ex.append(none.sort_values('init_risk', ascending=False).head(1).assign(example='no robust plan among K donors'))
EX = pd.concat(ex, ignore_index=True) if ex else pd.DataFrame()
cols = ['split', 'Presentation', 'Horizon', 'example', 'code_module', 'code_presentation', 'y_true', 'init_risk'] + \
       [f'now_{l}' for l in LEVERS] + [f'plan_{l}' for l in LEVERS] + ['robust_cost', 'robust_risks'] + \
       [f'single_plan_{l}' for l in LEVERS] + ['single_cost', 'single_risks']
EX = EX[[c for c in cols if c in EX.columns]]
EX.to_csv(os.path.join(OUT, "F_examples.csv"), index=False)
print(EX[EX['split'] == 42].round(2).to_string(index=False))
print("\nNote : les donneurs du pool principal sont des etudiants de validation et de test (audit retrospectif).")
print(f"[OK] Resultats dans {OUT}")
