# Audit with the extended set (main models and seed copies)
import os, itertools, joblib, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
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
SEEDDIR = os.path.join(V2, "seed_models")
RUNS = {42: dict(models=os.path.join(ROOT, "fixed_split", "models"), split=os.path.join(ROOT, "profiling"),
                 pred=os.path.join(ROOT, "fixed_split", "predictions")),
        43: dict(models=os.path.join(ROOT, "rep_seed43", "fixed_split", "models"),
                 split=os.path.join(ROOT, "rep_seed43", "split"),
                 pred=os.path.join(ROOT, "rep_seed43", "fixed_split", "predictions"))}
AUCS = pd.read_csv(os.path.join(ROOT, "rashomon_validation", "auc_val_test_by_model.csv"))
SEEDAUC = pd.read_csv(os.path.join(SEEDDIR, "seed_val_test_auc.csv"))
EPS, TAU, B, BUDGET = 0.01, 0.5, 1000, 0.20
KS, K_MAIN, M_AHEAD = [20, 40, 60], 40, 5
PAIRS = [(5, 10), (10, 15)]
DONOR_SPLITS = ('val', 'test')
HORIZONS = ['W5', 'W10', 'W15']
OUTD = os.path.join(V2, "extended_rashomon"); os.makedirs(OUTD, exist_ok=True)
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)
F = {c: i for i, c in enumerate(FEATURE_COLS)}
DYN = [i for i, c in enumerate(FEATURE_COLS) if c not in static_cols]
STAT = [F[c] for c in static_cols]

def is_tree(n):
    return n == 'LogReg' or n.startswith('XGBoost')

def members(run, P, H):
    c = pd.concat([AUCS[(AUCS['split'] == run) & (AUCS['Presentation'] == P) & (AUCS['Horizon'] == H)][['model', 'AUC_val', 'AUC_test']],
                   SEEDAUC[(SEEDAUC['split'] == run) & (SEEDAUC['Presentation'] == P) & (SEEDAUC['Horizon'] == H)][['model', 'AUC_val', 'AUC_test']]])
    return sorted(c.loc[c['AUC_val'] >= c['AUC_val'].max() - EPS, 'model']), c

def test_preds(run, P, H, names):
    d = pd.read_csv(os.path.join(RUNS[run]['pred'], f"pred_{P}_{H}_seed42.csv"))
    s = pd.read_csv(os.path.join(SEEDDIR, f"split{run}", f"ext_test_predictions_{P}_{H}.csv"))
    for x in (d, s):
        x[id_cols] = x[id_cols].astype(str)
    sc = [c for c in s.columns if c.startswith('p_')]
    m = d.merge(s[id_cols + sc], on=id_cols, how='inner', validate='one_to_one')
    assert len(m) == len(d), f"{run} {P} {H}: etudiants non alignes"
    return m[id_cols + ['y_true']].reset_index(drop=True), m[[f'p_{n}' for n in names]].values

def load_models(run, P, H, names):
    md, tag = RUNS[run]['models'], f"{P}_{H}_seed42"
    sc = joblib.load(os.path.join(md, f"scaler_{tag}.joblib")); ms = {}
    for n in names:
        if '_seed' in n:
            f_ = os.path.join(SEEDDIR, f"split{run}", f"{n}_{P}_{H}." + ('joblib' if is_tree(n) else 'keras'))
        else:
            f_ = os.path.join(md, f"{n}_{tag}." + ('joblib' if is_tree(n) else 'keras'))
        ms[n] = joblib.load(f_) if is_tree(n) else tf.keras.models.load_model(
            f_, compile=False, custom_objects={'PositionalEncoding': PositionalEncoding, 'AttentionPooling': AttentionPooling})
    return sc, ms

def predict_all(sc, ms, X):
    Xs = sc.transform(X.reshape(-1, X.shape[2])).reshape(X.shape).astype(np.float32)
    out = {}
    for n, m in ms.items():
        if is_tree(n):
            out[n] = m.predict_proba(Xs.reshape(len(Xs), -1))[:, 1]
        else:
            out[n] = np.concatenate([np.asarray(m(Xs[i:i + 4096], training=False)).ravel() for i in range(0, len(Xs), 4096)])
    return pd.DataFrame(out)

def amb(p):
    d = p >= TAU
    return d.any(axis=1) & ~d.all(axis=1)

def ci_mean(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)

def stable_share(p, n):
    S = [set(np.argsort(-p[:, j], kind='stable')[:n]) for j in range(p.shape[1])]
    return 100 * len(set.intersection(*S)) / len(set.union(*S))

def risk_curve(score, err):
    e = err[np.lexsort((rng.random(len(score)), score))]
    return np.cumsum(e) / np.arange(1, len(e) + 1)

def aurc(score, err):
    return risk_curve(score, err).mean()

def combo(d, feats):
    X = d[feats].values; X = (X - X.mean(0)) / (X.std(0) + 1e-12); y = d['err'].values; out = np.zeros(len(d))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        out[te] = LogisticRegression().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out

def strat_diff(margin, v, err, k=10):
    num = den = 0.0
    for g in np.array_split(np.argsort(margin, kind='stable'), k):
        hi = v[g] > np.median(v[g])
        if hi.any() and (~hi).any():
            num += len(g) * (err[g][hi].mean() - err[g][~hi].mean()); den += len(g)
    return num / den if den else np.nan

def rederive(X):
    X = X.copy()
    clicks, nsub, avg = X[:, :, F['total_clicks']], X[:, :, F['num_submissions']], X[:, :, F['avg_score']]
    X[:, :, F['cumulative_clicks']] = np.cumsum(clicks, 1)
    X[:, :, F['click_slope']] = expanding_slope(clicks)
    X[:, :, F['cumulative_avg_score']] = np.cumsum(avg * nsub, 1) / np.maximum(np.cumsum(nsub, 1), 1)
    X[:, :, F['score_slope']] = expanding_slope(avg, nsub > 0)
    return X

def summary(Xw):
    nsub = Xw[:, :, F['num_submissions']]; w = np.maximum(nsub.sum(1), 1e-9)
    return np.column_stack([
        Xw[:, :, F['active_days']].mean(1), Xw[:, :, F['total_clicks']].mean(1), nsub.sum(1),
        np.where(nsub.sum(1) > 0, (Xw[:, :, F['submission_delay']] * nsub).sum(1) / w, 0.0),
        np.where(nsub.sum(1) > 0, (Xw[:, :, F['avg_score']] * nsub).sum(1) / w, 0.0)])

MEM = {(run, P, H): members(run, P, H) for run in RUNS for P in ['B', 'J'] for H in HORIZONS}

print("\n########## A. ENSEMBLE ELARGI (validation) ##########")
rowsA, rowsS, rowsE, prev, TEST = [], [], [], {}, {}
for run in RUNS:
    for P in ['B', 'J']:
        for H in HORIZONS:
            names, cand = MEM[(run, P, H)]
            ids_t, p = test_preds(run, P, H, names); y = ids_t['y_true'].values; N = len(y)
            TEST[(run, P, H)] = (ids_t, p, names)
            R_old = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", "rashomon_summary.csv"))
            R_old = R_old[(R_old['Presentation'] == P) & (R_old['Horizon'] == H)]['models_in_R'].iat[0].split(',')
            v = amb(p); m_, lo, hi = ci_mean(v)
            subs = list(itertools.combinations(range(len(names)), 3))
            sub_amb = [100 * amb(p[:, list(s)]).mean() for s in (subs if len(subs) <= 400 else
                       [subs[i] for i in rng.choice(len(subs), 400, replace=False)])]
            inR = cand[cand['model'].isin(names)]
            rowsA.append({'split': run, 'Presentation': P, 'Horizon': H, 'size_R': len(R_old), 'size_R_ext': len(names),
                          'families_in_R_ext': len({n.split('_seed')[0] for n in names}),
                          'XGB_copies': sum(n.startswith('XGBoost_seed') for n in names),
                          'GRU_copies': sum(n.startswith('GRU-Only_seed') for n in names),
                          'R_models_dropped': ','.join(sorted(set(R_old) - set(names))) or '-',
                          'AUC_val_range': round(inR['AUC_val'].max() - inR['AUC_val'].min(), 4),
                          'AUC_test_range': round(inR['AUC_test'].max() - inR['AUC_test'].min(), 4),
                          'ambiguity_%': round(m_, 1), 'CI95': f"[{lo:.1f}, {hi:.1f}]",
                          'ambiguity_3models_%': round(np.mean(sub_amb), 1),
                          'top20_stable_%': round(stable_share(p, int(round(BUDGET * N))), 1)})
            pbar = p.mean(1)
            e = ids_t[id_cols].copy(); e['pbar'] = pbar; e['U'] = p.std(1)
            e['margin'] = np.abs(pbar - TAU); e['err'] = ((pbar >= TAU).astype(int) != y).astype(int)
            ph = HORIZONS[HORIZONS.index(H) - 1] if H != 'W5' else None
            if ph and (run, P, ph) in prev:
                e = e.merge(prev[(run, P, ph)], on=id_cols, how='inner'); e['T'] = (e['pbar'] - e['pbar_prev']).abs()
            prev[(run, P, H)] = e[id_cols + ['pbar']].rename(columns={'pbar': 'pbar_prev'})
            e = e.reset_index(drop=True); err = e['err'].values; Ne = len(e)
            Sg = {'margin (reference)': -e['margin'].values, 'U disagreement': e['U'].values, 'margin+U': combo(e, ['margin', 'U'])}
            if 'T' in e:
                Sg.update({'T instability': e['T'].values, 'margin+T': combo(e, ['margin', 'T']),
                           'margin+U+T': combo(e, ['margin', 'U', 'T'])})
            idx = [rng.integers(0, Ne, Ne) for _ in range(B)]
            ref = np.array([aurc(Sg['margin (reference)'][i], err[i]) for i in idx])
            for name, s in Sg.items():
                r = {'split': run, 'Presentation': P, 'Horizon': H, 'signal': name, 'AURC': round(aurc(s, err), 4)}
                if name != 'margin (reference)':
                    dd = np.array([aurc(s[i], err[i]) for i in idx]) - ref; l_, h_ = np.percentile(dd, [2.5, 97.5])
                    r.update({'dAURC_vs_margin': round(aurc(s, err) - aurc(Sg['margin (reference)'], err), 4),
                              'CI95': f"[{l_:.4f}, {h_:.4f}]", 'beats_margin': bool(h_ < 0)})
                rowsS.append(r)
            for vname in [x for x in ['U', 'T'] if x in e]:
                mg, vv = e['margin'].values, e[vname].values
                vals = [strat_diff(mg[i], vv[i], err[i]) for i in idx]; l_, h_ = np.nanpercentile(vals, [2.5, 97.5])
                rowsE.append({'split': run, 'Presentation': P, 'Horizon': H, 'variable': vname,
                              'extra_error_at_equal_margin_pts': round(100 * strat_diff(mg, vv, err), 2),
                              'CI95': f"[{100 * l_:.2f}, {100 * h_:.2f}]", 'adds_information': bool(l_ > 0)})
            print(f"  split {run} {P} {H} : {len(names)} modeles dans l'ensemble elargi")
TA, TS, TE = pd.DataFrame(rowsA), pd.DataFrame(rowsS), pd.DataFrame(rowsE)
TA.to_csv(os.path.join(OUTD, "A_composition_ambiguity.csv"), index=False)
TS.to_csv(os.path.join(OUTD, "A_selective.csv"), index=False); TE.to_csv(os.path.join(OUTD, "A_equal_margin.csv"), index=False)

print("\n########## B. PLANS (ensemble elargi) ##########")
TENS = {}
for P in ['B', 'J']:
    for k in [5, 10, 15]:
        X, y, ids, _ = build_tensor(k, P)
        TENS[(P, k)] = {'X': X, 'ids': ids, 'pos': {tuple(r): i for i, r in enumerate(ids[id_cols].astype(str).values)}}
plans = []
for run, cfg in RUNS.items():
    for P in ['B', 'J']:
        split = pd.read_csv(os.path.join(cfg['split'], f"split_students_{P}.csv"))
        split[id_cols] = split[id_cols].astype(str)
        for k, kt in PAIRS:
            H, Ht = f"W{k}", f"W{kt}"
            names_t = MEM[(run, P, Ht)][0]
            sc_t, ms_t = load_models(run, P, Ht, names_t); has_xgb = 'XGBoost' in ms_t
            ids_t, p_k, _ = TEST[(run, P, H)]
            tgt = ids_t[(p_k >= TAU).all(axis=1)].reset_index(drop=True)
            tgt['init_risk'] = p_k[(p_k >= TAU).all(axis=1)].mean(1)
            Tk, Tt = TENS[(P, k)], TENS[(P, kt)]
            tgt = tgt[[tuple(x) in Tk['pos'] for x in tgt[id_cols].values]].reset_index(drop=True)
            si = np.array([Tk['pos'][tuple(x)] for x in tgt[id_cols].values])
            ids_k = Tk['ids'][id_cols].astype(str).merge(split, on=id_cols, how='left')
            cand = np.array([i for i, r in enumerate(ids_k[id_cols].values)
                             if ids_k['split'].iat[i] in DONOR_SPLITS and tuple(r) in Tt['pos']])
            train_idx = np.where(ids_k['split'].values == 'train')[0]
            past_all = Tk['X'][:, :, DYN].reshape(len(Tk['X']), -1)
            nz = StandardScaler().fit(past_all[train_idx])
            fut_all = Tt['X'][[Tt['pos'][tuple(r)] for r in ids_k[id_cols].values[cand]]][:, k:kt]
            sd = summary(fut_all).std(0) + 1e-9
            for mod in np.unique(tgt['code_module'].values):
                mm = np.where(tgt['code_module'].values == mod)[0]
                cm = ids_k['code_module'].values[cand] == mod
                if cm.sum() < 5:
                    continue
                c_idx, c_fut = cand[cm], fut_all[cm]
                nn = NearestNeighbors(n_neighbors=min(max(KS) + 1, len(c_idx))).fit(nz.transform(past_all[c_idx]))
                _, nb = nn.kneighbors(nz.transform(past_all[si[mm]]))
                blocks, meta = [], []
                for row_t, s, nbs in zip(mm, si[mm], nb):
                    nbs = np.array([j for j in nbs if c_idx[j] != s][:max(KS)])
                    if len(nbs) == 0:
                        continue
                    past = Tk['X'][s]
                    Xcf = np.repeat(np.concatenate([past, np.zeros((kt - k, past.shape[1]), np.float32)])[None], len(nbs), 0)
                    Xcf[:, k:, :] = c_fut[nbs]; Xcf[:, k:, STAT] = past[0, STAT]
                    blocks.append(rederive(Xcf)); meta.append((row_t, s, nbs, Xcf))
                if not blocks:
                    continue
                PR = predict_all(sc_t, ms_t, np.concatenate(blocks))
                off = 0
                for row_t, s, nbs, Xcf in meta:
                    pr = PR.iloc[off:off + len(nbs)].reset_index(drop=True); off += len(nbs)
                    past = Tk['X'][s]
                    ref = summary(past[None, max(0, k - M_AHEAD):])[0] * np.array([1, 1, M_AHEAD / min(k, M_AHEAD), 1, 1])
                    cost = (np.abs(summary(Xcf[:, k:]) - ref) / sd).sum(1)
                    mx = pr.max(axis=1).values; robust = mx < TAU
                    single = pr['XGBoost'].values < TAU if has_xgb else np.zeros(len(nbs), bool)
                    for K in KS:
                        kk = min(K, len(nbs))
                        r = {'split': run, 'Presentation': P, 'Horizon': H, 'K': K, 'size_R_ext_target': len(names_t),
                             **{c: tgt[c].iat[row_t] for c in id_cols}, 'y_true': tgt['y_true'].iat[row_t],
                             'init_risk': tgt['init_risk'].iat[row_t],
                             'has_robust_plan': bool(robust[:kk].any()), 'has_single_plan': bool(single[:kk].any())}
                        if robust[:kk].any():
                            b = np.where(robust[:kk])[0][cost[:kk][robust[:kk]].argmin()]
                            r.update({'robust_cost': cost[b], 'robust_nb': c_idx[nbs[b]]})
                        if single[:kk].any():
                            b1 = np.where(single[:kk])[0][cost[:kk][single[:kk]].argmin()]
                            r.update({'single_cost': cost[b1], 'single_nb': c_idx[nbs[b1]],
                                      'single_valid_all_models': bool(robust[b1])})
                        plans.append(r)
            if (k, kt) == (5, 10):
                names15 = MEM[(run, P, 'W15')][0]
                sc15, ms15 = load_models(run, P, 'W15', names15)
                cur = [i for i, r in enumerate(plans) if r['split'] == run and r['Presentation'] == P
                       and r['Horizon'] == 'W5' and r['K'] == K_MAIN]
                for kind in ['robust', 'single']:
                    X15, who = [], []
                    for i in cur:
                        nbv = plans[i].get(f'{kind}_nb', np.nan)
                        if not np.isfinite(nbv):
                            continue
                        key = tuple(ids_k[id_cols].values[int(nbv)])
                        if key not in TENS[(P, 15)]['pos']:
                            continue
                        past = Tk['X'][Tk['pos'][tuple(str(plans[i][c]) for c in id_cols)]]
                        x = np.concatenate([past, TENS[(P, 15)]['X'][TENS[(P, 15)]['pos'][key]][5:15]])
                        x[5:, STAT] = past[0, STAT]; X15.append(x); who.append(i)
                    if X15:
                        ok = predict_all(sc15, ms15, rederive(np.stack(X15))).max(axis=1).values < TAU
                        for i, v in zip(who, ok):
                            plans[i][f'{kind}_still_valid_W15'] = float(v)
                tf.keras.backend.clear_session()
            tf.keras.backend.clear_session()
            print(f"  split {run} {P} : plans a {H} verifies par {len(names_t)} modeles de {Ht} termines")
PL = pd.DataFrame(plans); PL.to_csv(os.path.join(OUTD, "B_plans_students.csv"), index=False)
summB = []
for (run, P, H, K), g in PL.groupby(['split', 'Presentation', 'Horizon', 'K']):
    both = g.dropna(subset=['robust_cost', 'single_cost'])
    s = {'split': run, 'Presentation': P, 'Horizon': H, 'K': K, 'models_checked': int(g['size_R_ext_target'].iat[0]),
         'n_consensus_at_risk': len(g), 'robust_plan_found_%': round(100 * g['has_robust_plan'].mean(), 1),
         'single_plans_invalid_%': round(100 * (1 - g['single_valid_all_models'].dropna().astype(float).mean()), 1)
         if g['single_valid_all_models'].notna().any() else np.nan,
         'price_of_robustness_%': round(100 * (both['robust_cost'].mean() - both['single_cost'].mean()) / both['single_cost'].mean(), 1)
         if len(both) else np.nan}
    for kind in ['robust', 'single']:
        c = f'{kind}_still_valid_W15'
        if c in g and g[c].notna().any():
            s[f'{kind}_still_valid_W15_%'] = round(100 * g[c].mean(), 1)
    summB.append(s)
SB = pd.DataFrame(summB); SB.to_csv(os.path.join(OUTD, "B_plans_summary.csv"), index=False)

print("\n########## C. COMPROMIS ##########")

def select(policy, p, plan, n):
    pbar = p.mean(axis=1)
    if policy == 'mean':
        return np.argsort(-pbar, kind='stable')[:n]
    first = np.where(plan)[0]; first = first[np.argsort(-pbar[first], kind='stable')]
    rest = np.where(~plan)[0]; rest = rest[np.argsort(-pbar[rest], kind='stable')]
    return np.concatenate([first, rest])[:n]

rowsC = []
for run in RUNS:
    for P in ['B', 'J']:
        for H in ['W5', 'W10']:
            ids_t, p, _ = TEST[(run, P, H)]
            r = PL[(PL['split'] == run) & (PL['Presentation'] == P) & (PL['Horizon'] == H) & (PL['K'] == K_MAIN)].copy()
            r[id_cols] = r[id_cols].astype(str)
            d = ids_t.merge(r[id_cols + ['has_robust_plan']], on=id_cols, how='left')
            y = d['y_true'].values; plan = d['has_robust_plan'].fillna(False).astype(bool).values
            N = len(d); n = int(round(BUDGET * N))
            Sm, Sr = select('mean', p, plan, n), select('robust_first', p, plan, n)
            diffs = []
            for _ in range(B):
                i = rng.integers(0, N, N)
                diffs.append(100 * (y[i][select('robust_first', p[i], plan[i], n)].mean() - y[i][select('mean', p[i], plan[i], n)].mean()))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rowsC.append({'split': run, 'Presentation': P, 'Horizon': H,
                          'precision_mean_%': round(100 * y[Sm].mean(), 1), 'precision_robust_first_%': round(100 * y[Sr].mean(), 1),
                          'diff_pts': round(100 * (y[Sr].mean() - y[Sm].mean()), 1), 'CI95': f"[{lo:.1f}, {hi:.1f}]",
                          'with_plan_mean_%': round(100 * plan[Sm].mean(), 1), 'with_plan_robust_first_%': round(100 * plan[Sr].mean(), 1),
                          'risk_mean': round(p.mean(1)[Sm].mean(), 3), 'risk_robust_first': round(p.mean(1)[Sr].mean(), 3)})
TC = pd.DataFrame(rowsC); TC.to_csv(os.path.join(OUTD, "C_tradeoff.csv"), index=False)

print("\n===== A. COMPOSITION ET AMBIGUITE DE L'ENSEMBLE ELARGI (validation, eps = 0.01) =====")
print(TA.to_string(index=False))
for s in [x for x in TS['signal'].unique() if x != 'margin (reference)']:
    t = TS[TS['signal'] == s]
    print(f"{s:16s} bat la marge dans {int(t['beats_margin'].sum())}/{len(t)} cas (dAURC moyen {t['dAURC_vs_margin'].mean():+.4f})")
for v in TE['variable'].unique():
    t = TE[TE['variable'] == v]
    print(f"{v} ajoute une information a marge egale dans {int(t['adds_information'].sum())}/{len(t)} cas")
print("\n===== B. PLANS VERIFIES CONTRE L'ENSEMBLE ELARGI =====")
old = pd.read_csv(os.path.join(V2, "donors_heldout", "A_recourse_summary.csv"))
cmp = SB.merge(old[['split', 'Presentation', 'Horizon', 'K', 'robust_plan_found_%']].rename(
    columns={'robust_plan_found_%': 'robust_found_R_%'}), on=['split', 'Presentation', 'Horizon', 'K'], how='left')
print(cmp.pivot_table(index=['split', 'Presentation', 'Horizon'], columns='K',
                      values=['robust_found_R_%', 'robust_plan_found_%']).to_string())
print()
print(SB[SB['K'] == K_MAIN].drop(columns=['K']).to_string(index=False))
print("\n===== C. COMPROMIS ROBUSTESSE - BESOIN (budget 20 %, ensemble elargi) =====")
print(TC.to_string(index=False))
print(f"\n[OK] Resultats dans {OUTD}")
