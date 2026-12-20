# Student-level split 2 (seed 43) and training of the six models
import os, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DATA, ROOT, PIPELINE
REP = os.path.join(ROOT, "rep_seed43")
OLD = os.path.join(ROOT, "profiling")
SEED = 43
os.makedirs(os.path.join(REP, "split"), exist_ok=True)
id_cols = ['code_module', 'code_presentation', 'id_student']
info = pd.read_csv(os.path.join(DATA, "studentInfo.csv"))
info['target'] = info['final_result'].isin(['Fail', 'Withdrawn']).astype(int)
for P in ['B', 'J']:
    st = info[info['code_presentation'].str.endswith(P)].drop_duplicates(id_cols).reset_index(drop=True)
    y, g = st['target'].values, st['id_student'].values
    trval, te = next(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, g))
    tr_rel, va_rel = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED + 1000)
                          .split(np.zeros(len(trval)), y[trval], g[trval]))
    split = np.empty(len(st), dtype=object)
    split[trval[tr_rel]], split[trval[va_rel]], split[te] = 'train', 'val', 'test'
    out = st[id_cols].copy(); out['split'] = split
    assert not (set(g[split == 'train']) & set(g[split == 'test'])), "fuite etudiant train/test"
    out.to_csv(os.path.join(REP, "split", f"split_students_{P}.csv"), index=False)
    old = pd.read_csv(os.path.join(OLD, f"split_students_{P}.csv"))
    m = out.merge(old, on=id_cols, suffixes=('_43', '_42'))
    t43 = m['split_43'] == 'test'
    print(f"{P} : {t43.sum()} etudiants test | dont {100 * (m.loc[t43, 'split_42'] == 'test').mean():.1f} % "
          f"etaient deja en test avec la graine 42")
print(f"[OK] Decoupage graine {SEED} dans {os.path.join(REP, 'split')}")

import os
os.environ.pop('OULAD_RERUN_MODELS', None)
os.environ['OULAD_PATH'] = DATA
os.environ['OULAD_OUT'] = os.path.join(ROOT, "rep_seed43")
os.environ['OULAD_FIXED_SPLIT'] = os.path.join(ROOT, "rep_seed43", "split")
os.environ['OULAD_H'] = '5,10,15'
os.environ['OULAD_WFULL'] = '0'
exec(open(PIPELINE, encoding='utf-8').read(), globals())

import os, glob, itertools
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

BASE = os.path.join(ROOT, "rep_seed43")
PRED_DIR = os.path.join(BASE, "fixed_split", "predictions")
PROF_DIR = os.path.join(ROOT, "profiling")
OUT = os.path.join(BASE, "rashomon"); os.makedirs(OUT, exist_ok=True)
id_cols = ['code_module', 'code_presentation', 'id_student']
EPS = 0.01
TOP = 0.20

summary, pairs, by_profile = [], [], []
for f in sorted(glob.glob(os.path.join(PRED_DIR, "pred_*_seed42.csv"))):
    _, P, H, _ = os.path.basename(f)[:-4].split('_')
    if H == 'WFull':
        continue
    d = pd.read_csv(f)
    models = [c[2:] for c in d.columns if c.startswith('p_')]
    auc = {m: roc_auc_score(d['y_true'], d[f'p_{m}']) for m in models}
    best = max(auc.values())
    R = [m for m in models if auc[m] >= best - EPS]
    flag = pd.DataFrame({m: (d[f'p_{m}'] >= 0.5).astype(int) for m in R})
    n_top = int(round(TOP * len(d)))
    top = pd.DataFrame({m: d[f'p_{m}'].rank(ascending=False, method='first') <= n_top for m in R})
    d['ambiguous_05'] = flag.nunique(axis=1) > 1
    d['ambiguous_top'] = top.nunique(axis=1) > 1
    d['p_std'] = d[[f'p_{m}' for m in R]].std(axis=1)
    always = top.all(axis=1).sum(); ever = top.any(axis=1).sum()
    summary.append({'Presentation': P, 'Horizon': H, 'n_test': len(d),
                    'AUC_min_R': round(min(auc[m] for m in R), 4), 'AUC_max_R': round(best, 4),
                    'models_in_R': ','.join(R),
                    'ambiguity_thr05_%': round(100 * d['ambiguous_05'].mean(), 1),
                    'ambiguity_top20_%': round(100 * d['ambiguous_top'].mean(), 1),
                    'top20_flagged_by_all': int(always), 'top20_flagged_by_any': int(ever),
                    'top20_stable_share_%': round(100 * always / max(ever, 1), 1),
                    'mean_prob_std': round(d['p_std'].mean(), 4)})
    for a, b in itertools.combinations(R, 2):
        ta, tb = top[a], top[b]
        pairs.append({'Presentation': P, 'Horizon': H, 'Model_A': a, 'Model_B': b,
                      'AUC_A': round(auc[a], 4), 'AUC_B': round(auc[b], 4),
                      'disagree_thr05_%': round(100 * (flag[a] != flag[b]).mean(), 1),
                      'jaccard_top20': round((ta & tb).sum() / max((ta | tb).sum(), 1), 3)})
    pf = os.path.join(PROF_DIR, f"profiles_weekly_{P}.csv")
    k = int(H[1:])
    if os.path.exists(pf):
        prof = pd.read_csv(pf, usecols=id_cols + ['week', 'profile_ae'])
        prof = prof[prof['week'] == k].drop(columns='week')
        m = d.merge(prof, on=id_cols, how='left')
        g = m.groupby('profile_ae').agg(n=('y_true', 'size'), at_risk_rate=('y_true', 'mean'),
                                        ambiguity_thr05=('ambiguous_05', 'mean'),
                                        ambiguity_top20=('ambiguous_top', 'mean'),
                                        mean_prob_std=('p_std', 'mean')).reset_index()
        g.insert(0, 'Horizon', H); g.insert(0, 'Presentation', P)
        by_profile.append(g)
    d.drop(columns=[c for c in d.columns if c.startswith('p_') and c[2:] not in R]).to_csv(
        os.path.join(OUT, f"ambiguity_students_{P}_{H}.csv"), index=False)

S = pd.DataFrame(summary).sort_values(['Presentation', 'Horizon'])
S.to_csv(os.path.join(OUT, "rashomon_summary.csv"), index=False)
pd.DataFrame(pairs).to_csv(os.path.join(OUT, "rashomon_pairs.csv"), index=False)
if by_profile:
    BP = pd.concat(by_profile).round(3)
    BP.to_csv(os.path.join(OUT, "rashomon_by_profile.csv"), index=False)
print(S.drop(columns='models_in_R').to_string(index=False))
if by_profile:
    print("\nAmbiguite par profil :")
    print(BP.to_string(index=False))
print(f"\n[OK] Resultats dans {OUT}")

import os, numpy as np, pandas as pd, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
os.environ.pop('OULAD_RERUN_MODELS', None)
os.environ['OULAD_PATH'] = DATA
os.environ['OULAD_OUT'] = os.path.join(ROOT, "rep_seed43")
os.environ['OULAD_FIXED_SPLIT'] = os.path.join(ROOT, "rep_seed43", "split")
SCRIPT = PIPELINE
BASE = os.path.join(ROOT, "rep_seed43")
MODELS_DIR = os.path.join(BASE, "fixed_split", "models")
RASH = os.path.join(BASE, "rashomon")
OUT = os.path.join(BASE, "recourse"); os.makedirs(OUT, exist_ok=True)
M_AHEAD = 5
N_NEIGH = 40
PAIRS = [(5, 10), (10, 15)]

src = open(SCRIPT, encoding='utf-8').read()
exec(src[:src.index("# MAIN")], globals())
F = {c: i for i, c in enumerate(FEATURE_COLS)}
DYN = [i for i, c in enumerate(FEATURE_COLS) if c not in static_cols]
LEVERS = ['active_days', 'total_clicks', 'num_submissions', 'submission_delay', 'avg_score']
DIRECTION = np.array([1, 1, 1, -1, 1])

def rederive(X):
    X = X.copy()
    clicks, nsub, avg = X[:, :, F['total_clicks']], X[:, :, F['num_submissions']], X[:, :, F['avg_score']]
    X[:, :, F['cumulative_clicks']] = np.cumsum(clicks, 1)
    X[:, :, F['click_slope']] = expanding_slope(clicks)
    X[:, :, F['cumulative_avg_score']] = np.cumsum(avg * nsub, 1) / np.maximum(np.cumsum(nsub, 1), 1)
    X[:, :, F['score_slope']] = expanding_slope(avg, nsub > 0)
    return X

def summary(Xw):
    nsub = Xw[:, :, F['num_submissions']]
    w = np.maximum(nsub.sum(1), 1e-9)
    return np.column_stack([
        Xw[:, :, F['active_days']].mean(1), Xw[:, :, F['total_clicks']].mean(1), nsub.sum(1),
        np.where(nsub.sum(1) > 0, (Xw[:, :, F['submission_delay']] * nsub).sum(1) / w, 0.0),
        np.where(nsub.sum(1) > 0, (Xw[:, :, F['avg_score']] * nsub).sum(1) / w, 0.0)])

def load_models(P, H):
    R = pd.read_csv(os.path.join(RASH, "rashomon_summary.csv")).set_index(['Presentation', 'Horizon'])
    names = R.loc[(P, H), 'models_in_R'].split(',')
    tag = f"{P}_{H}_seed42"
    sc = joblib.load(os.path.join(MODELS_DIR, f"scaler_{tag}.joblib"))
    ms = {}
    for n in names:
        if n in ('LogReg', 'XGBoost'):
            ms[n] = joblib.load(os.path.join(MODELS_DIR, f"{n}_{tag}.joblib"))
        else:
            ms[n] = tf.keras.models.load_model(os.path.join(MODELS_DIR, f"{n}_{tag}.keras"), compile=False,
                                               custom_objects={'PositionalEncoding': PositionalEncoding,
                                                               'AttentionPooling': AttentionPooling})
    return sc, ms

def predict_all(sc, ms, X):
    Fn = X.shape[2]
    Xs = sc.transform(X.reshape(-1, Fn)).reshape(X.shape).astype(np.float32)
    out = {}
    for n, m in ms.items():
        if n in ('LogReg', 'XGBoost'):
            out[n] = m.predict_proba(Xs.reshape(len(Xs), -1))[:, 1]
        else:
            out[n] = np.concatenate([np.asarray(m(Xs[i:i + 2048], training=False)).ravel()
                                     for i in range(0, len(Xs), 2048)])
    return pd.DataFrame(out)

info_cols = ['gender', 'age_band', 'highest_education', 'imd_band', 'disability']
demo = student_info[id_cols + info_cols].drop_duplicates(id_cols)
all_rows, summ = [], []
for P in ['B', 'J']:
    T = {}
    for k in sorted({h for p in PAIRS for h in p}):
        X, y, ids, _ = build_tensor(k, P)
        T[k] = {'X': X, 'y': y, 'ids': ids, 'pos': {tuple(r): i for i, r in enumerate(ids[id_cols].values)}}
    assert np.allclose(rederive(T[10]['X']), T[10]['X'], atol=1e-3), "rederive incoherent avec build_tensor"
    split = pd.read_csv(os.path.join(BASE, "split", f"split_students_{P}.csv"))
    for k, kt in PAIRS:
        H, Ht = f"W{k}", f"W{kt}"
        print(f"\n=== {P} : plan decide a {H}, verifie par les modeles de {Ht} ===")
        sc_t, ms_t = load_models(P, Ht)
        a = pd.read_csv(os.path.join(RASH, f"ambiguity_students_{P}_{H}.csv"))
        pcols = [c for c in a.columns if c.startswith('p_')]
        tgt = a[(a[pcols] >= 0.5).all(1)][id_cols + ['y_true']].reset_index(drop=True)
        si = np.array([T[k]['pos'][tuple(r)] for r in tgt[id_cols].values])
        ids_k = T[k]['ids'].merge(split, on=id_cols, how='left')
        cand = [i for i, r in enumerate(ids_k[id_cols].values)
                if ids_k['split'].iat[i] == 'train' and tuple(r) in T[kt]['pos']]
        cand = np.array(cand)
        past_all = T[k]['X'][:, :, DYN].reshape(len(T[k]['X']), -1)
        nz = StandardScaler().fit(past_all[cand])
        fut_all = T[kt]['X'][[T[kt]['pos'][tuple(r)] for r in ids_k[id_cols].values[cand]]][:, k:kt]
        sd = summary(fut_all).std(0) + 1e-9
        rows = []
        for mod in tgt['code_module'].unique():
            s_idx = si[tgt['code_module'].values == mod]
            c_mask = ids_k['code_module'].values[cand] == mod
            if c_mask.sum() < 5:
                continue
            c_idx, c_fut = cand[c_mask], fut_all[c_mask]
            nn = NearestNeighbors(n_neighbors=min(N_NEIGH, len(c_idx))).fit(nz.transform(past_all[c_idx]))
            _, nb = nn.kneighbors(nz.transform(past_all[s_idx]))
            for s, nbs in zip(s_idx, nb):
                past = T[k]['X'][s]
                Xcf = np.repeat(np.concatenate([past, np.zeros((kt - k, past.shape[1]), np.float32)])[None],
                                len(nbs), 0)
                Xcf[:, k:, :] = c_fut[nbs]
                Xcf[:, k:, [F[c] for c in static_cols]] = past[0, [F[c] for c in static_cols]]
                Xcf = rederive(Xcf)
                pr = predict_all(sc_t, ms_t, Xcf)
                ref = summary(past[None, max(0, k - M_AHEAD):])[0] * np.array([1, 1, M_AHEAD / min(k, M_AHEAD), 1, 1])
                plan = summary(Xcf[:, k:])
                cost = (np.abs(plan - ref) / sd).sum(1)
                robust = pr.max(1).values < 0.5
                single = pr['XGBoost'].values < 0.5 if 'XGBoost' in pr else robust
                r = {'id_row': s, 'n_candidates': len(nbs),
                     'has_robust_plan': robust.any(), 'has_single_plan': single.any()}
                if robust.any():
                    b = np.where(robust)[0][cost[robust].argmin()]
                    d = DIRECTION * (plan[b] - ref) / sd
                    r.update({'robust_cost': cost[b], 'robust_neighbor': c_idx[nbs[b]],
                              'primary_lever': LEVERS[int(np.argmax(d))],
                              **{f'plan_{l}': plan[b, j] for j, l in enumerate(LEVERS)},
                              **{f'now_{l}': ref[j] for j, l in enumerate(LEVERS)}})
                if single.any():
                    b1 = np.where(single)[0][cost[single].argmin()]
                    r.update({'single_cost': cost[b1], 'single_neighbor': c_idx[nbs[b1]],
                              'single_valid_all_models': bool(robust[b1])})
                rows.append(r)
        if not rows:
            print("  aucun etudiant a risque pour tous les modeles -> saute")
            continue
        res = pd.DataFrame(rows)
        res = pd.concat([T[k]['ids'].iloc[res['id_row']].reset_index(drop=True), res], axis=1)
        res = res.merge(tgt, on=id_cols, how='left').merge(demo, on=id_cols, how='left')
        for c in ['robust_cost', 'single_cost', 'robust_neighbor', 'single_neighbor',
                  'single_valid_all_models', 'primary_lever']:
            if c not in res:
                res[c] = np.nan
        if (k, kt) == (5, 10):
            sc15, ms15 = load_models(P, 'W15')
            for kind in ['robust', 'single']:
                col = f'{kind}_neighbor'
                ok = res[col].notna()
                keys = [tuple(ids_k[id_cols].values[int(j)]) for j in res.loc[ok, col]]
                has15 = np.array([kk in T[15]['pos'] for kk in keys])
                valid = np.full(ok.sum(), np.nan)
                if has15.any():
                    sub = res.loc[ok].index[has15]
                    X15 = []
                    for i, kk in zip(sub, np.array(keys, dtype=object)[has15]):
                        past = T[5]['X'][int(res.at[i, 'id_row'])]
                        x = np.concatenate([past, T[15]['X'][T[15]['pos'][tuple(kk)]][5:15]])
                        x[5:, [F[c] for c in static_cols]] = past[0, [F[c] for c in static_cols]]
                        X15.append(x)
                    p15 = predict_all(sc15, ms15, rederive(np.stack(X15)))
                    valid[has15] = (p15.max(1).values < 0.5).astype(float)
                res.loc[ok, f'{kind}_still_valid_W15'] = valid
        res.insert(0, 'Horizon', H); res.insert(0, 'Presentation', P)
        all_rows.append(res)
        s = {'Presentation': P, 'Horizon': H, 'checked_by': Ht,
             'n_consensus_at_risk': len(res),
             'robust_plan_found_%': round(100 * res['has_robust_plan'].mean(), 1),
             'xgb_only_plan_found_%': round(100 * res['has_single_plan'].mean(), 1),
             'xgb_only_plans_invalid_for_other_models_%':
                 round(100 * (1 - res['single_valid_all_models'].dropna().astype(float).mean()), 1),
             'mean_cost_xgb_only': round(res['single_cost'].mean(), 2),
             'mean_cost_robust': round(res['robust_cost'].mean(), 2)}
        if 'robust_still_valid_W15' in res:
            s['robust_plan_still_valid_W15_%'] = round(100 * res['robust_still_valid_W15'].mean(), 1)
            s['xgb_only_plan_still_valid_W15_%'] = round(100 * res['single_still_valid_W15'].mean(), 1)
        lev = res['primary_lever'].value_counts(normalize=True).mul(100).round(1)
        s.update({f'lever_{l}_%': lev.get(l, 0.0) for l in LEVERS})
        summ.append(s)
        print(pd.Series(s).to_string())

ALL = pd.concat(all_rows, ignore_index=True)
ALL.to_csv(os.path.join(OUT, "recourse_students.csv"), index=False)
S = pd.DataFrame(summ)
S.to_csv(os.path.join(OUT, "recourse_summary.csv"), index=False)
fair = []
for g in info_cols:
    t = (ALL.groupby(['Presentation', 'Horizon', g])
            .agg(n=('has_robust_plan', 'size'), robust_plan_found=('has_robust_plan', 'mean'),
                 mean_cost=('robust_cost', 'mean')).reset_index().rename(columns={g: 'group'}))
    t.insert(2, 'attribute', g)
    fair.append(t)
FAIR = pd.concat(fair).round(3)
FAIR.to_csv(os.path.join(OUT, "recourse_fairness.csv"), index=False)
pd.set_option('display.width', 250)
print("\n===== RESUME =====")
print(S.to_string(index=False))
print("\n===== EQUITE (groupes d'au moins 30 etudiants) =====")
print(FAIR[FAIR['n'] >= 30].to_string(index=False))
print(f"\n[OK] Resultats dans {OUT}")

import os, pandas as pd
A = ROOT
B = os.path.join(ROOT, "rep_seed43")
k = ['Presentation', 'Horizon']
pd.set_option('display.width', 250)
r42 = pd.read_csv(os.path.join(A, "rashomon", "rashomon_summary.csv"))
r43 = pd.read_csv(os.path.join(B, "rashomon", "rashomon_summary.csv"))
cols = ['AUC_max_R', 'ambiguity_thr05_%', 'ambiguity_top20_%', 'top20_stable_share_%']
R = r42[k + cols].merge(r43[k + cols], on=k, suffixes=('_s42', '_s43'))
for c in cols:
    R[f'{c}_diff'] = (R[f'{c}_s43'] - R[f'{c}_s42']).round(2)
print("===== CONTRIBUTION 2 : desaccord entre modeles, decoupage 42 vs 43 =====")
print(R[k + sum([[f'{c}_s42', f'{c}_s43', f'{c}_diff'] for c in cols], [])].to_string(index=False))
c42 = pd.read_csv(os.path.join(A, "recourse", "recourse_summary.csv"))
c43 = pd.read_csv(os.path.join(B, "recourse", "recourse_summary.csv"))
cols = ['robust_plan_found_%', 'xgb_only_plans_invalid_for_other_models_%',
        'robust_plan_still_valid_W15_%', 'xgb_only_plan_still_valid_W15_%']
C = c42[k + cols].merge(c43[k + cols], on=k, suffixes=('_s42', '_s43'))
for c in cols:
    C[f'{c}_diff'] = (C[f'{c}_s43'] - C[f'{c}_s42']).round(1)
print("\n===== CONTRIBUTION 3 : recours, decoupage 42 vs 43 =====")
print(C[k + sum([[f'{c}_s42', f'{c}_s43', f'{c}_diff'] for c in cols], [])].to_string(index=False))
R.to_csv(os.path.join(B, "replication_rashomon_42_vs_43.csv"), index=False)
C.to_csv(os.path.join(B, "replication_recourse_42_vs_43.csv"), index=False)
print(f"\n[OK] Tableaux de replication dans {B}")
