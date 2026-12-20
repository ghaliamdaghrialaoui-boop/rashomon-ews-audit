# Brier-based set, group-level ambiguity and profile of ambiguous students
import os, itertools, joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.stats import spearmanr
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
SEEDS = os.path.join(V2, "seed_baseline")
OUTD = os.path.join(V2, "reviewer2"); os.makedirs(OUTD, exist_ok=True)
RUNS = {42: dict(models=os.path.join(ROOT, "fixed_split", "models"), split=os.path.join(ROOT, "profiling")),
        43: dict(models=os.path.join(ROOT, "rep_seed43", "fixed_split", "models"),
                 split=os.path.join(ROOT, "rep_seed43", "split"))}
AUCS = pd.read_csv(os.path.join(ROOT, "rashomon_validation", "auc_val_test_by_model.csv"))
TAU, B, BUDGET = 0.5, 1000, 0.20
HORIZONS = ['W5', 'W10', 'W15']
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)

def rash_names(run, P, H):
    R = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", "rashomon_summary.csv"))
    return R[(R['Presentation'] == P) & (R['Horizon'] == H)]['models_in_R'].iat[0].split(',')

def load_R_and_seeds(run, P, H):
    a = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
    s = pd.read_csv(os.path.join(SEEDS, f"seed_predictions_split{run}_{P}_{H}.csv"))
    for d in (a, s):
        d[id_cols] = d[id_cols].astype(str)
    R = rash_names(run, P, H)
    pR = [f'p_{m}' for m in R]
    ext = [c for c in s.columns if c.startswith('p_XGBoost_seed') and not c.endswith('seed42')]
    if 'GRU-Only' in R:
        ext += [c for c in s.columns if c.startswith('p_GRU_seed') and not c.endswith('seed42')]
    m = a[id_cols + ['y_true'] + pR].merge(s[id_cols + ext], on=id_cols, how='inner', validate='one_to_one')
    assert len(m) == len(a), f"{run} {P} {H}: etudiants non alignes"
    return m, pR, ext

def amb(p):
    d = p >= TAU
    return d.any(axis=1) & ~d.all(axis=1)

def risk_curve(score, err):
    order = np.lexsort((rng.random(len(score)), score))
    e = err[order]
    return np.cumsum(e) / np.arange(1, len(e) + 1)

def aurc(score, err):
    return risk_curve(score, err).mean()

def combo(d, feats):
    X = d[feats].values; X = (X - X.mean(0)) / (X.std(0) + 1e-12); y = d['err'].values
    out = np.zeros(len(d))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        out[te] = LogisticRegression().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out

def strat_diff(margin, v, err, k=10):
    order = np.argsort(margin, kind='stable'); num = den = 0.0
    for g in np.array_split(order, k):
        hi = v[g] > np.median(v[g])
        if hi.any() and (~hi).any():
            num += len(g) * (err[g][hi].mean() - err[g][~hi].mean()); den += len(g)
    return num / den if den else np.nan

print("\n########## A. ENSEMBLE ELARGI ##########")
rowsA, rowsA2, prev = [], [], {}
for run in RUNS:
    for P in ['B', 'J']:
        for H in HORIZONS:
            m, pR, ext = load_R_and_seeds(run, P, H)
            cols = pR + ext; p = m[cols].values; y = m['y_true'].values
            pbar = p.mean(1)
            e = m[id_cols].copy(); e['y_true'] = y; e['pbar'] = pbar
            e['U'] = p.std(1); e['U_R'] = m[pR].values.std(1)
            e['margin'] = np.abs(pbar - TAU); e['err'] = ((pbar >= TAU).astype(int) != y).astype(int)
            auc = [roc_auc_score(y, m[c]) for c in cols]
            info = {'split': run, 'Presentation': P, 'Horizon': H, 'size_R': len(pR), 'size_extended': len(cols),
                    'test_AUC_range_extended': round(max(auc) - min(auc), 4),
                    'ambiguity_R_%': round(100 * amb(m[pR].values).mean(), 1),
                    'ambiguity_extended_%': round(100 * amb(p).mean(), 1),
                    'spearman_U_R_vs_U_ext': round(spearmanr(e['U_R'], e['U']).correlation, 3)}
            if H != 'W5' and (P, run, HORIZONS[HORIZONS.index(H) - 1]) in prev:
                e = e.merge(prev[(P, run, HORIZONS[HORIZONS.index(H) - 1])], on=id_cols, how='inner')
                e['T'] = (e['pbar'] - e['pbar_prev']).abs()
            prev[(P, run, H)] = e[id_cols + ['pbar']].rename(columns={'pbar': 'pbar_prev'})
            e = e.reset_index(drop=True); err = e['err'].values; N = len(e)
            Sg = {'margin (reference)': -e['margin'].values, 'U disagreement': e['U'].values,
                  'margin+U': combo(e, ['margin', 'U'])}
            if 'T' in e:
                Sg.update({'T instability': e['T'].values, 'margin+T': combo(e, ['margin', 'T']),
                           'margin+U+T': combo(e, ['margin', 'U', 'T'])})
            idx = [rng.integers(0, N, N) for _ in range(B)]
            ref = np.array([aurc(Sg['margin (reference)'][i], err[i]) for i in idx])
            for name, s in Sg.items():
                r = {**info, 'n': N, 'signal': name, 'AURC_x100': round(100 * aurc(s, err), 2)}
                if name != 'margin (reference)':
                    diff = np.array([aurc(s[i], err[i]) for i in idx]) - ref
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    r.update({'dAURC_vs_margin_x100': round(100 * (aurc(s, err) - aurc(Sg['margin (reference)'], err)), 2),
                              'CI95': f"[{100 * lo:.2f}, {100 * hi:.2f}]", 'beats_margin': bool(hi < 0)})
                rowsA.append(r)
            for v in [x for x in ['U', 'T'] if x in e]:
                mg, vv = e['margin'].values, e[v].values
                vals = [strat_diff(mg[i], vv[i], err[i]) for i in idx]
                lo, hi = np.nanpercentile(vals, [2.5, 97.5])
                rowsA2.append({'split': run, 'Presentation': P, 'Horizon': H, 'variable': v,
                               'extra_error_at_equal_margin_pts': round(100 * strat_diff(mg, vv, err), 2),
                               'CI95': f"[{100 * lo:.2f}, {100 * hi:.2f}]", 'adds_information': bool(lo > 0)})
            print(f"  split {run} {P} {H} : {len(cols)} modeles")
TA = pd.DataFrame(rowsA); TA.to_csv(os.path.join(OUTD, "A_selective_extended.csv"), index=False)
TA2 = pd.DataFrame(rowsA2); TA2.to_csv(os.path.join(OUTD, "A_equal_margin_extended.csv"), index=False)

print("\n########## B. RASHOMON SUR LE BRIER ##########")

def predict(mdl, name, Xs):
    if name in ('LogReg', 'XGBoost'):
        return mdl.predict_proba(Xs.reshape(len(Xs), -1))[:, 1]
    return np.concatenate([np.asarray(mdl(Xs[i:i + 2048], training=False)).ravel() for i in range(0, len(Xs), 2048)])

rowsB = []
for P in ['B', 'J']:
    for k in [5, 10, 15]:
        H = f"W{k}"
        X, y, ids, _ = build_tensor(k, P)
        for run, cfg in RUNS.items():
            sp = pd.read_csv(os.path.join(cfg['split'], f"split_students_{P}.csv"))
            lab = ids.astype({'code_module': str, 'code_presentation': str}).merge(
                sp.astype({'code_module': str, 'code_presentation': str}), on=id_cols, how='left')['split'].values
            va, te = np.where(lab == 'val')[0], np.where(lab == 'test')[0]
            tag = f"{P}_{H}_seed42"
            sc = joblib.load(os.path.join(cfg['models'], f"scaler_{tag}.joblib"))
            Xs = sc.transform(X.reshape(-1, X.shape[2])).reshape(X.shape).astype(np.float32)
            names = sorted(AUCS[(AUCS['split'] == run) & (AUCS['Presentation'] == P) & (AUCS['Horizon'] == H)]['model'])
            bv, pt = {}, {}
            for n in names:
                f_ = os.path.join(cfg['models'], f"{n}_{tag}." + ('joblib' if n in ('LogReg', 'XGBoost') else 'keras'))
                mdl = joblib.load(f_) if f_.endswith('joblib') else tf.keras.models.load_model(
                    f_, compile=False, custom_objects={'PositionalEncoding': PositionalEncoding, 'AttentionPooling': AttentionPooling})
                bv[n] = brier_score_loss(y[va], predict(mdl, n, Xs[va])); pt[n] = predict(mdl, n, Xs[te])
                tf.keras.backend.clear_session()
            R_auc = rash_names(run, P, H)
            for delta in [0.0025, 0.005]:
                RB = sorted([n for n in names if bv[n] <= min(bv.values()) + delta])
                p = np.column_stack([pt[n] for n in RB])
                subs = list(itertools.combinations(range(len(RB)), 3))
                rowsB.append({'split': run, 'Presentation': P, 'Horizon': H, 'delta_Brier': delta,
                              'best_val_Brier': round(min(bv.values()), 4), 'size_R_Brier': len(RB),
                              'models_R_Brier': ','.join(RB), 'same_as_R_AUC': set(RB) == set(R_auc),
                              'ambiguity_%': round(100 * amb(p).mean(), 1),
                              'ambiguity_3models_%': round(np.mean([100 * amb(p[:, list(s)]).mean() for s in subs]), 1) if subs else np.nan})
            print(f"  split {run} {P} {H} : Brier de validation {', '.join(f'{n}={bv[n]:.4f}' for n in names)}")
TB = pd.DataFrame(rowsB); TB.to_csv(os.path.join(OUTD, "B_rashomon_brier.csv"), index=False)

print("\n########## C. EQUITE ##########")
info = pd.read_csv(os.path.join(os.environ['OULAD_PATH'], "studentInfo.csv"))
info[id_cols] = info[id_cols].astype(str)
LOW_IMD = ['0-10%', '10-20', '10-20%', '20-30%', '30-40%', '40-50%']
GROUPS = {
    'gender': ('F', 'M', lambda d: d['gender'].map({'F': 1, 'M': 0})),
    'disability': ('Y', 'N', lambda d: d['disability'].map({'Y': 1, 'N': 0})),
    'imd_band': ('0-50% (most deprived)', '50-100%', lambda d: np.where(d['imd_band'].isna(), np.nan,
                                                                      d['imd_band'].isin(LOW_IMD).astype(float))),
    'age_band': ('0-35', '35+', lambda d: d['age_band'].map({'0-35': 1, '35-55': 0, '55<=': 0})),
    'highest_education': ('below A level', 'A level or higher', lambda d: d['highest_education'].map(
        {'No Formal quals': 1, 'Lower Than A Level': 1, 'A Level or Equivalent': 0,
         'HE Qualification': 0, 'Post Graduate Qualification': 0}))}

def group_diff(ambv, grp, margin, sid, adjust):
    ok = ~np.isnan(grp); a_, g_, m_ = ambv[ok], grp[ok].astype(int), margin[ok]
    if not adjust:
        return a_[g_ == 1].mean() - a_[g_ == 0].mean()
    num = den = 0.0
    for b in np.array_split(np.argsort(m_, kind='stable'), 10):
        if (g_[b] == 1).any() and (g_[b] == 0).any():
            num += len(b) * (a_[b][g_[b] == 1].mean() - a_[b][g_[b] == 0].mean()); den += len(b)
    return num / den if den else np.nan

rowsC = []
for run in RUNS:
    for P in ['B', 'J']:
        for H in HORIZONS:
            a = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
            a[id_cols] = a[id_cols].astype(str)
            pc = [c for c in a.columns if c.startswith('p_')]
            d = a.merge(info, on=id_cols, how='left', validate='one_to_one')
            p = d[pc].values; ambv = amb(p).astype(float); margin = np.abs(p.mean(1) - TAU)
            sid = d['id_student'].values; N = len(d)
            for att, (g1, g0, f) in GROUPS.items():
                grp = np.asarray(f(d), dtype=float)
                raw = group_diff(ambv, grp, margin, sid, False); adj = group_diff(ambv, grp, margin, sid, True)
                bs_raw, bs_adj = [], []
                for _ in range(B):
                    i = rng.integers(0, N, N)
                    bs_raw.append(group_diff(ambv[i], grp[i], margin[i], sid[i], False))
                    bs_adj.append(group_diff(ambv[i], grp[i], margin[i], sid[i], True))
                lr, hr = np.nanpercentile(bs_raw, [2.5, 97.5]); la, ha = np.nanpercentile(bs_adj, [2.5, 97.5])
                ok = ~np.isnan(grp)
                rowsC.append({'split': run, 'Presentation': P, 'Horizon': H, 'attribute': att, 'group': g1, 'reference': g0,
                              'share_group_%': round(100 * grp[ok].mean(), 1),
                              'ambiguity_group_%': round(100 * ambv[ok][grp[ok] == 1].mean(), 1),
                              'ambiguity_reference_%': round(100 * ambv[ok][grp[ok] == 0].mean(), 1),
                              'diff_raw_pts': round(100 * raw, 1), 'diff_raw_CI95': f"[{100 * lr:.1f}, {100 * hr:.1f}]",
                              'sig_raw': bool(lr > 0 or hr < 0),
                              'diff_equal_margin_pts': round(100 * adj, 1), 'diff_equal_margin_CI95': f"[{100 * la:.1f}, {100 * ha:.1f}]",
                              'sig_equal_margin': bool(la > 0 or ha < 0),
                              'mean_risk_group': round(p.mean(1)[ok][grp[ok] == 1].mean(), 3),
                              'mean_risk_reference': round(p.mean(1)[ok][grp[ok] == 0].mean(), 3)})
            print(f"  split {run} {P} {H} : fait")
TC = pd.DataFrame(rowsC); TC.to_csv(os.path.join(OUTD, "C_fairness_subgroups.csv"), index=False)

print("\n########## D. PROFIL ##########")
F = {c: i for i, c in enumerate(FEATURE_COLS)}
rowsD, rowsMod = [], []
for P in ['B', 'J']:
    for k in [5, 10, 15]:
        H = f"W{k}"
        X, y, ids, _ = build_tensor(k, P)
        nsub = X[:, :, F['num_submissions']]
        feat = ids[id_cols].astype(str).copy()
        feat['clicks_per_week'] = X[:, :, F['total_clicks']].mean(1)
        feat['active_days_per_week'] = X[:, :, F['active_days']].mean(1)
        feat['submissions'] = nsub.sum(1)
        feat['mean_score'] = np.where(nsub.sum(1) > 0, (X[:, :, F['avg_score']] * nsub).sum(1) / np.maximum(nsub.sum(1), 1e-9), np.nan)
        for run in RUNS:
            a = pd.read_csv(os.path.join(V2, f"split{run}", "rashomon", f"ambiguity_students_{P}_{H}.csv"))
            a[id_cols] = a[id_cols].astype(str)
            pc = [c for c in a.columns if c.startswith('p_')]
            d = a.merge(feat, on=id_cols, how='left', validate='one_to_one')
            dec = d[pc].values >= TAU
            d['group'] = np.where(dec.all(1), 'flagged by all', np.where(dec.any(1), 'ambiguous', 'flagged by none'))
            d['pbar'] = d[pc].values.mean(1)
            for gname, g in d.groupby('group'):
                rowsD.append({'split': run, 'Presentation': P, 'Horizon': H, 'group': gname, 'n': len(g),
                              'share_%': round(100 * len(g) / len(d), 1),
                              'mean_pbar': round(g['pbar'].mean(), 3),
                              'pbar_IQR': f"[{g['pbar'].quantile(.25):.2f}, {g['pbar'].quantile(.75):.2f}]",
                              'observed_at_risk_%': round(100 * g['y_true'].mean(), 1),
                              'median_clicks_per_week': round(g['clicks_per_week'].median(), 1),
                              'median_active_days_per_week': round(g['active_days_per_week'].median(), 2),
                              'median_submissions': round(g['submissions'].median(), 1),
                              'median_score': round(g['mean_score'].median(), 1),
                              'no_submission_%': round(100 * (g['submissions'] == 0).mean(), 1)})
            amb_mod = d.assign(a=(d['group'] == 'ambiguous').astype(float)).groupby('code_module')['a'].agg(['mean', 'size'])
            for mod, r in amb_mod.iterrows():
                rowsMod.append({'split': run, 'Presentation': P, 'Horizon': H, 'module': mod,
                                'students': int(r['size']), 'ambiguity_%': round(100 * r['mean'], 1)})
TD = pd.DataFrame(rowsD); TD.to_csv(os.path.join(OUTD, "D_profile_ambiguous.csv"), index=False)
TM = pd.DataFrame(rowsMod); TM.to_csv(os.path.join(OUTD, "D_ambiguity_by_module.csv"), index=False)

print("\n===== A. ENSEMBLE ELARGI : taille, ambiguite, correlation de U =====")
print(TA.drop_duplicates(['split', 'Presentation', 'Horizon'])[['split', 'Presentation', 'Horizon', 'size_R', 'size_extended',
      'test_AUC_range_extended', 'ambiguity_R_%', 'ambiguity_extended_%', 'spearman_U_R_vs_U_ext']].to_string(index=False))
print("\nAURC x 100 par signal (ensemble elargi) :")
print(TA.pivot_table(index=['split', 'Presentation', 'Horizon'], columns='signal', values='AURC_x100').to_string())
for s in [x for x in TA['signal'].unique() if x != 'margin (reference)']:
    t = TA[TA['signal'] == s]
    print(f"{s:16s} bat la marge dans {int(t['beats_margin'].sum())}/{len(t)} cas (dAURC moyen {t['dAURC_vs_margin_x100'].mean():+.3f})")
for v in TA2['variable'].unique():
    t = TA2[TA2['variable'] == v]
    print(f"{v} ajoute une information a marge egale dans {int(t['adds_information'].sum())}/{len(t)} cas "
          f"(ecart moyen {t['extra_error_at_equal_margin_pts'].mean():+.2f} pts)")
print("\n===== B. RASHOMON DEFINI SUR LE BRIER DE VALIDATION =====")
print(TB.to_string(index=False))
print("\n===== C. EQUITE : difference d'ambiguite (groupe - reference), en points =====")
print(TC[['split', 'Presentation', 'Horizon', 'attribute', 'ambiguity_group_%', 'ambiguity_reference_%', 'diff_raw_pts',
          'diff_raw_CI95', 'diff_equal_margin_pts', 'diff_equal_margin_CI95']].to_string(index=False))
print("\nBilan par attribut (12 configurations) :")
for att, t in TC.groupby('attribute'):
    print(f"  {att:18s} ({t['group'].iat[0]} vs {t['reference'].iat[0]}) : brut {t['diff_raw_pts'].min():+.1f} a {t['diff_raw_pts'].max():+.1f} pts, "
          f"significatif {int(t['sig_raw'].sum())}/12 | a marge egale {t['diff_equal_margin_pts'].min():+.1f} a {t['diff_equal_margin_pts'].max():+.1f} pts, "
          f"significatif {int(t['sig_equal_margin'].sum())}/12")
print("\n===== D. PROFIL DES ETUDIANTS (moyenne des 12 configurations) =====")
print(TD.groupby('group')[['share_%', 'mean_pbar', 'observed_at_risk_%', 'median_clicks_per_week',
                           'median_active_days_per_week', 'median_submissions', 'median_score', 'no_submission_%']].mean().round(2).to_string())
print("\nDetail par configuration :")
print(TD.to_string(index=False))
print("\nAmbiguite par module (min - max sur les 12 configurations) :")
print(TM.groupby('module')['ambiguity_%'].agg(['min', 'median', 'max']).to_string())
print(f"\n[OK] Resultats dans {OUTD}")
