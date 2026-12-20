# Weekly features and student-level split 1 (seed 42)
import os
import gc
import json
import time
import warnings
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DATA, ROOT, PIPELINE
warnings.filterwarnings('ignore')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             normalized_mutual_info_score, roc_auc_score)

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GRU, Dense, Masking, RepeatVector, TimeDistributed
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

DATA_PATH     = os.environ.get('OULAD_PATH', DATA)
PRESENTATIONS = os.environ.get('OULAD_PRES', 'B,J').split(',')
OUT_DIR       = os.path.join(os.environ.get('OULAD_OUT', ROOT), "profiling")
os.makedirs(OUT_DIR, exist_ok=True)

SEED   = 42
K_MIN  = int(os.environ.get('OULAD_KMIN', 3))
T_MAX  = int(os.environ.get('OULAD_TMAX', 20))
K_STEP = int(os.environ.get('OULAD_KSTEP', 1))
WEEKS  = list(range(K_MIN, T_MAX + 1, K_STEP))

EXCLUDE_FINAL_EXAM        = True
EXCLUDE_ALREADY_WITHDRAWN = True
TEST_FOLDS, VAL_FOLDS     = 7, 6

USE_STATIC_IN_AE = os.environ.get('OULAD_AE_STATIC', '0') == '1'

AE = {
    'enc_units': 64, 'latent_dim': int(os.environ.get('OULAD_LATENT', 16)), 'dec_units': 64,
    'epochs': int(os.environ.get('OULAD_EPOCHS', 50)), 'batch_size': 256, 'lr': 1e-3,
    'patience': 8, 'max_train_seq': 150_000,
}
K_RANGE = range(3, 9)
K_FORCED = int(os.environ['OULAD_K']) if 'OULAD_K' in os.environ else None
PAD = -99.0
SIL_SAMPLE = 10_000

tf.keras.utils.set_random_seed(SEED)
RNG = np.random.default_rng(SEED)
print(f"Sorties -> {os.path.abspath(OUT_DIR)}")

print("\n[1] Loading CSV files...")
student_info = pd.read_csv(os.path.join(DATA_PATH, "studentInfo.csv"))
student_vle  = pd.read_csv(os.path.join(DATA_PATH, "studentVle.csv"),
                           dtype={'code_module': 'category', 'code_presentation': 'category',
                                  'id_student': 'int32', 'id_site': 'int32',
                                  'date': 'int16', 'sum_click': 'int32'})
VLE_PRES_MASK = {p: student_vle['code_presentation'].str.endswith(p).to_numpy() for p in ['B', 'J']}
student_ass  = pd.read_csv(os.path.join(DATA_PATH, "studentAssessment.csv"))
assessments  = pd.read_csv(os.path.join(DATA_PATH, "assessments.csv"))
reg_path = os.path.join(DATA_PATH, "studentRegistration.csv")
student_reg = pd.read_csv(reg_path) if os.path.exists(reg_path) else None
if EXCLUDE_ALREADY_WITHDRAWN and student_reg is None:
    print("  [!] studentRegistration.csv absent -> EXCLUDE_ALREADY_WITHDRAWN desactive")
    EXCLUDE_ALREADY_WITHDRAWN = False

student_info['target'] = student_info['final_result'].isin(['Fail', 'Withdrawn']).astype(int)
student_info['age_band_enc'] = LabelEncoder().fit_transform(student_info['age_band'].astype(str))
student_info['highest_education_enc'] = LabelEncoder().fit_transform(
    student_info['highest_education'].astype(str))

id_cols     = ['code_module', 'code_presentation', 'id_student']
static_cols = ['studied_credits', 'num_of_prev_attempts', 'age_band_enc', 'highest_education_enc']
student_static = student_info[id_cols + static_cols + ['target']].copy()
if student_reg is not None:
    student_static = student_static.merge(student_reg[id_cols + ['date_unregistration']],
                                          on=id_cols, how='left')
else:
    student_static['date_unregistration'] = np.nan

student_vle['week'] = (student_vle['date'] // 7).clip(lower=0)
student_ass_merged = student_ass.merge(
    assessments[['id_assessment', 'date', 'assessment_type', 'code_module', 'code_presentation']],
    on='id_assessment', how='left')
if EXCLUDE_FINAL_EXAM:
    student_ass_merged = student_ass_merged[student_ass_merged['assessment_type'] != 'Exam']
student_ass_merged['week']  = student_ass_merged['date'] // 7
student_ass_merged['score'] = pd.to_numeric(student_ass_merged['score'], errors='coerce').fillna(0)

DYN_COLS = ['total_clicks', 'unique_materials', 'active_days', 'activity_density', 'inactivity_gap',
            'cumulative_clicks', 'click_slope', 'avg_score', 'score_std', 'submission_delay',
            'num_submissions', 'fail_rate', 'cumulative_avg_score', 'score_slope']
FEATURE_COLS = DYN_COLS + static_cols
AE_COLS = FEATURE_COLS if USE_STATIC_IN_AE else DYN_COLS
AE_IDX = [FEATURE_COLS.index(c) for c in AE_COLS]

def build_vle_features(vle_filtered):
    grp = vle_filtered.groupby(id_cols + ['week']).agg(
        total_clicks=('sum_click', 'sum'), unique_materials=('id_site', 'nunique'),
        active_days=('date', 'nunique'), last_day=('date', 'max')).reset_index()
    grp['activity_density'] = grp['total_clicks'] / grp['active_days'].clip(lower=1)
    grp['inactivity_gap'] = ((grp['week'] * 7 + 6) - grp['last_day']).clip(lower=0)
    return grp.drop(columns='last_day')

def build_ass_features(ass_filtered, horizon_week):
    horizon_last_day = horizon_week * 7 - 1
    a = ass_filtered[ass_filtered['date_submitted'] <= horizon_last_day].copy()
    a['submission_delay'] = (a['date_submitted'] - a['date']).fillna(0)
    a['fail'] = (a['score'] < 40).astype(int)
    grp = a.groupby(id_cols + ['week']).agg(
        avg_score=('score', 'mean'), score_std=('score', 'std'),
        submission_delay=('submission_delay', 'mean'), num_submissions=('id_assessment', 'count'),
        fail_rate=('fail', 'mean'), score_sum=('score', 'sum')).reset_index()
    return grp.fillna({'score_std': 0, 'submission_delay': 0})

def expanding_slope(Y, M=None):
    n, T = Y.shape
    x = np.broadcast_to(np.arange(T, dtype=float), (n, T))
    M = np.ones_like(Y) if M is None else M.astype(float)
    k = np.cumsum(M, 1); Sx = np.cumsum(M * x, 1); Sxx = np.cumsum(M * x * x, 1)
    Sy = np.cumsum(M * Y, 1); Sxy = np.cumsum(M * x * Y, 1)
    den = k * Sxx - Sx ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where((k >= 2) & (den > 0), (k * Sxy - Sx * Sy) / den, 0.0)
    return np.nan_to_num(s)

def build_tensor(horizon_week, presentation):
    T = horizon_week
    pres = student_static['code_presentation'].str.endswith(presentation)
    static_filt = student_static[pres].copy()
    if EXCLUDE_ALREADY_WITHDRAWN:
        already = static_filt['date_unregistration'] < horizon_week * 7
        static_filt = static_filt[~already.fillna(False)]

    vle_filt = student_vle[(student_vle['week'].to_numpy() < T) & VLE_PRES_MASK[presentation]]
    vle_filt = vle_filt.astype({'code_module': str, 'code_presentation': str})
    ass_filt = student_ass_merged[(student_ass_merged['week'] < T) &
                                  student_ass_merged['code_presentation'].str.endswith(presentation)]
    vle_feat = build_vle_features(vle_filt)
    ass_feat = build_ass_features(ass_filt, horizon_week)

    ids = static_filt[id_cols].drop_duplicates().sort_values(id_cols).reset_index(drop=True)
    grid = ids.assign(_k=1).merge(pd.DataFrame({'week': range(T), '_k': 1}), on='_k').drop(columns='_k')
    grid = (grid.merge(vle_feat, on=id_cols + ['week'], how='left')
                .merge(ass_feat, on=id_cols + ['week'], how='left'))
    grid = grid.sort_values(id_cols + ['week']).reset_index(drop=True)
    n = len(ids)

    def mat(col):
        return grid[col].fillna(0).values.reshape(n, T).astype(float)

    clicks = mat('total_clicks')
    inact = grid['inactivity_gap'].values.reshape(n, T)
    inact = np.where(np.isnan(inact), 7.0, inact)
    nsub = mat('num_submissions'); has_sub = nsub > 0
    score_sum, avg_score = mat('score_sum'), mat('avg_score')
    feats = {
        'total_clicks': clicks, 'unique_materials': mat('unique_materials'),
        'active_days': mat('active_days'), 'activity_density': mat('activity_density'),
        'inactivity_gap': inact, 'cumulative_clicks': np.cumsum(clicks, 1),
        'click_slope': expanding_slope(clicks), 'avg_score': avg_score,
        'score_std': mat('score_std'), 'submission_delay': mat('submission_delay'),
        'num_submissions': nsub, 'fail_rate': mat('fail_rate'),
        'cumulative_avg_score': np.cumsum(score_sum, 1) / np.maximum(np.cumsum(nsub, 1), 1),
        'score_slope': expanding_slope(avg_score, has_sub),
    }
    st = ids.merge(static_filt, on=id_cols, how='left')
    for c in static_cols:
        feats[c] = np.repeat(st[c].fillna(0).values[:, None].astype(float), T, axis=1)
    X = np.stack([feats[c] for c in FEATURE_COLS], axis=2).astype(np.float32)
    y = st['target'].values.astype(int)
    return X, y, ids

def student_split(presentation):
    st = student_static[student_static['code_presentation'].str.endswith(presentation)]
    st = st.drop_duplicates(id_cols).reset_index(drop=True)
    y, g = st['target'].values, st['id_student'].values
    sgkf = StratifiedGroupKFold(n_splits=TEST_FOLDS, shuffle=True, random_state=SEED)
    trval, te = next(sgkf.split(np.zeros(len(y)), y, g))
    sgkf2 = StratifiedGroupKFold(n_splits=VAL_FOLDS, shuffle=True, random_state=SEED + 1000)
    tr_rel, va_rel = next(sgkf2.split(np.zeros(len(trval)), y[trval], g[trval]))
    split = np.empty(len(st), dtype=object)
    split[trval[tr_rel]], split[trval[va_rel]], split[te] = 'train', 'val', 'test'
    out = st[id_cols].copy()
    out['split'] = split
    assert not (set(g[split == 'train']) & set(g[split == 'test'])), "fuite etudiant train/test"
    return out

def pad(Xk):
    out = np.full((len(Xk), T_MAX, Xk.shape[2]), PAD, dtype=np.float32)
    out[:, :Xk.shape[1]] = Xk
    return out

def masked_mse(y_true, y_pred):
    mask = y_true[..., -1:]
    err = tf.reduce_mean(tf.square(y_true[..., :-1] - y_pred), axis=-1, keepdims=True)
    return tf.reduce_sum(err * mask) / (tf.reduce_sum(mask) + 1e-8)

def build_autoencoder(F):
    inp = Input(shape=(T_MAX, F))
    x = Masking(mask_value=PAD)(inp)
    x = GRU(AE['enc_units'], return_sequences=True)(x)
    z = GRU(AE['latent_dim'], name='embedding')(x)
    d = RepeatVector(T_MAX)(z)
    d = GRU(AE['dec_units'], return_sequences=True)(d)
    out = TimeDistributed(Dense(F))(d)
    ae = Model(inp, out, name='GRU_Autoencoder')
    ae.compile(optimizer=Adam(AE['lr']), loss=masked_mse)
    return ae, Model(inp, z, name='GRU_Encoder')

def ae_targets(Xp):
    mask = (Xp[..., :1] != PAD).astype(np.float32)
    return np.concatenate([np.where(Xp == PAD, 0.0, Xp), mask], axis=-1)

def summary_features(Xk):
    return np.concatenate([Xk.mean(1), Xk[:, -1]], axis=1)

def kmeans_select(E, name):
    rows, models = [], {}
    sample = E[RNG.choice(len(E), min(SIL_SAMPLE, len(E)), replace=False)]
    for k in ([K_FORCED] if K_FORCED else K_RANGE):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(E)
        lab = km.predict(sample)
        rows.append({'Representation': name, 'K': k,
                     'Silhouette': silhouette_score(sample, lab),
                     'Davies_Bouldin': davies_bouldin_score(sample, lab),
                     'Calinski_Harabasz': calinski_harabasz_score(sample, lab),
                     'Inertia': km.inertia_})
        models[k] = km
    best = max(rows, key=lambda r: r['Silhouette'])['K']
    return models[best], best, rows

def order_by_risk(labels_train, y_train, K):
    rate = np.array([y_train[labels_train == c].mean() if (labels_train == c).any() else 0.0
                     for c in range(K)])
    order = np.argsort(rate)
    remap = np.empty(K, dtype=int); remap[order] = np.arange(K)
    return remap, rate[order]

t0 = time.time()
for presentation in PRESENTATIONS:
    print(f"\n{'=' * 70}\n  PRESENTATION {presentation}  (semaines {WEEKS[0]}..{WEEKS[-1]})\n{'=' * 70}")
    split_df = student_split(presentation)
    split_df.to_csv(os.path.join(OUT_DIR, f"split_students_{presentation}.csv"), index=False)

    PREF = {}
    for k in WEEKS:
        X, y, ids = build_tensor(k, presentation)
        ids = ids.merge(split_df, on=id_cols, how='left')
        PREF[k] = {'X': X[:, :, AE_IDX], 'y': y, 'ids': ids}
        print(f"    semaine {k:>2} : {len(y):>6} lignes etudiant-module actives | "
              f"a risque {y.mean():.1%}")
        del X; gc.collect()

    Fd = len(AE_IDX)
    tr_steps = np.concatenate([PREF[k]['X'][PREF[k]['ids']['split'].values == 'train'].reshape(-1, Fd)
                               for k in WEEKS])
    scaler = StandardScaler().fit(tr_steps)
    del tr_steps
    for k in WEEKS:
        PREF[k]['Xs'] = scaler.transform(PREF[k]['X'].reshape(-1, Fd)).reshape(PREF[k]['X'].shape)

    def stack(split):
        Xs = [pad(PREF[k]['Xs'][PREF[k]['ids']['split'].values == split]) for k in WEEKS]
        return np.concatenate(Xs)

    Xtr, Xva = stack('train'), stack('val')
    if len(Xtr) > AE['max_train_seq']:
        Xtr = Xtr[RNG.choice(len(Xtr), AE['max_train_seq'], replace=False)]
    print(f"\n  Autoencodeur : {len(Xtr)} sequences train, {len(Xva)} val, {Fd} variables")
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(SEED)
    ae, encoder = build_autoencoder(Fd)
    hist = ae.fit(Xtr, ae_targets(Xtr), validation_data=(Xva, ae_targets(Xva)),
                  epochs=AE['epochs'], batch_size=AE['batch_size'], verbose=2,
                  callbacks=[EarlyStopping(monitor='val_loss', patience=AE['patience'],
                                           restore_best_weights=True),
                             ReduceLROnPlateau(monitor='val_loss', patience=4, factor=0.5)])
    del Xtr, Xva; gc.collect()
    encoder.save(os.path.join(OUT_DIR, f"encoder_{presentation}.keras"))
    joblib.dump(scaler, os.path.join(OUT_DIR, f"scaler_{presentation}.joblib"))

    for k in WEEKS:
        PREF[k]['Z'] = encoder.predict(pad(PREF[k]['Xs']), batch_size=1024, verbose=0)
        PREF[k]['S'] = summary_features(PREF[k]['Xs'])

    def pool(key, split):
        return np.concatenate([PREF[k][key][PREF[k]['ids']['split'].values == split] for k in WEEKS])

    y_tr_pool = pool('y', 'train')

    print("\n  Selection du nombre de profils...")
    km_ae, K_ae, rows_ae = kmeans_select(pool('Z', 'train'), 'Autoencoder+KMeans')
    km_cl, K_cl, rows_cl = kmeans_select(pool('S', 'train'), 'KMeans classique')
    if K_cl != K_ae:
        km_cl = KMeans(n_clusters=K_ae, n_init=10, random_state=SEED).fit(pool('S', 'train'))
    K = K_ae
    pd.DataFrame(rows_ae + rows_cl).round(4).to_csv(
        os.path.join(OUT_DIR, f"cluster_selection_{presentation}.csv"), index=False)
    print(f"    K retenu (silhouette AE) = {K}  | K classique seul aurait ete = {K_cl}")

    remap_ae, rate_ae = order_by_risk(km_ae.predict(pool('Z', 'train')), y_tr_pool, K)
    remap_cl, rate_cl = order_by_risk(km_cl.predict(pool('S', 'train')), y_tr_pool, K)
    joblib.dump({'kmeans': km_ae, 'remap': remap_ae, 'fail_rate_train': rate_ae, 'K': K,
                 'weeks': WEEKS, 'ae_cols': AE_COLS, 'T_MAX': T_MAX, 'PAD': PAD},
                os.path.join(OUT_DIR, f"kmeans_{presentation}.joblib"))

    frames = []
    for k in WEEKS:
        f = PREF[k]['ids'].copy()
        f['week'] = k
        f['target'] = PREF[k]['y']
        f['profile_ae'] = remap_ae[km_ae.predict(PREF[k]['Z'])]
        f['profile_km'] = remap_cl[km_cl.predict(PREF[k]['S'])]
        last = PREF[k]['X'][:, -1, :]
        for j, c in enumerate(AE_COLS):
            f[c] = last[:, j]
        frames.append(f)
    prof = pd.concat(frames, ignore_index=True)
    prof.to_csv(os.path.join(OUT_DIR, f"profiles_weekly_{presentation}.csv"), index=False)

    desc = (prof[prof['split'] == 'train'].groupby('profile_ae')
            .agg(n=('target', 'size'), outcome_at_risk_rate=('target', 'mean'),
                 **{c: (c, 'mean') for c in AE_COLS}).reset_index())
    desc.round(3).to_csv(os.path.join(OUT_DIR, f"profile_description_{presentation}.csv"), index=False)
    print("\n  Profils (AE), ordonnes par taux d'echec train :")
    print(desc[['profile_ae', 'n', 'outcome_at_risk_rate', 'total_clicks', 'cumulative_avg_score',
                'inactivity_gap']].round(3).to_string(index=False))

    states = [f'P{i}' for i in range(K)] + ['W']
    key = id_cols
    seq = prof.pivot_table(index=key, columns='week', values='profile_ae', aggfunc='first')
    seq = seq.reindex(columns=WEEKS)
    seq = seq[seq.notna().any(axis=1)]
    lab = seq.apply(lambda col: col.map(lambda v: f'P{int(v)}' if pd.notna(v) else 'W'))
    meta = (prof.drop_duplicates(key).set_index(key)[['split', 'target']]
            .reindex(lab.index))

    def transitions(rows):
        a, b = rows.values[:, :-1].ravel(), rows.values[:, 1:].ravel()
        keep = a != 'W'
        return a[keep], b[keep]

    a_tr, b_tr = transitions(lab[meta['split'] == 'train'])
    C = pd.crosstab(pd.Categorical(a_tr, states), pd.Categorical(b_tr, states), dropna=False)
    P = C.div(C.sum(1).replace(0, np.nan), axis=0).fillna(0)
    P.index.name, P.columns.name = 'from', 'to'
    P.loc['W'] = 0.0; P.loc['W', 'W'] = 1.0
    P.round(4).to_csv(os.path.join(OUT_DIR, f"transition_matrix_{presentation}.csv"))

    risk_rows = []
    for split in ['train', 'test']:
        L, tgt = lab[meta['split'] == split].values, meta.loc[meta['split'] == split, 'target'].values
        base = tgt.mean()
        for i in range(K):
            for j in range(K):
                if i == j:
                    continue
                hit = ((L[:, :-1] == f'P{i}') & (L[:, 1:] == f'P{j}')).any(1)
                if hit.sum() == 0:
                    continue
                risk_rows.append({'split': split, 'from': f'P{i}', 'to': f'P{j}',
                                  'type': 'degradation' if j > i else 'amelioration',
                                  'n_students': int(hit.sum()), 'fail_rate': tgt[hit].mean(),
                                  'base_rate': base, 'lift': tgt[hit].mean() / max(base, 1e-9)})
    tr_risk = pd.DataFrame(risk_rows)
    tr_risk.round(4).to_csv(os.path.join(OUT_DIR, f"transition_risk_{presentation}.csv"), index=False)

    wk_rows = []
    for split in ['train', 'test']:
        L = lab[meta['split'] == split].values
        tgt = meta.loc[meta['split'] == split, 'target'].values
        A, B = L[:, :-1], L[:, 1:]
        Y = np.broadcast_to(tgt[:, None], A.shape)
        for i in range(K):
            a_ = f'P{i}'
            stay = (A == a_) & (B == a_)
            if stay.sum() == 0:
                continue
            ref = Y[stay].mean()
            for j in range(K):
                if j == i:
                    continue
                hit = (A == a_) & (B == f'P{j}')
                if hit.sum() == 0:
                    continue
                wk_rows.append({'split': split, 'from': a_, 'to': f'P{j}',
                                'type': 'degradation' if j > i else 'amelioration',
                                'n_student_weeks': int(hit.sum()),
                                'n_students': int(hit.any(1).sum()),
                                'fail_rate_transition': Y[hit].mean(),
                                'fail_rate_stay_same_profile': ref,
                                'lift_vs_stay': Y[hit].mean() / max(ref, 1e-9)})
    tr_wk = pd.DataFrame(wk_rows)
    tr_wk.round(4).to_csv(os.path.join(OUT_DIR, f"transition_risk_weekly_{presentation}.csv"),
                          index=False)
    print("\n  Transitions les plus dangereuses (train, n >= 30, sans biais de survie) :")
    show = tr_wk[(tr_wk['split'] == 'train') & (tr_wk['n_students'] >= 30)]
    print(show.sort_values('lift_vs_stay', ascending=False).head(6).round(3).to_string(index=False))

    comp = []
    test = prof[prof['split'] == 'test']
    train = prof[prof['split'] == 'train']
    for col, name in [('profile_ae', 'Autoencoder+KMeans'), ('profile_km', 'KMeans classique')]:
        rate = train.groupby(col)['target'].mean()
        for k in WEEKS:
            t = test[test['week'] == k]
            score = t[col].map(rate).fillna(train['target'].mean())
            row = {'Representation': name, 'week': k,
                   'NMI_profile_outcome': normalized_mutual_info_score(t['target'], t[col]),
                   'AUC_profile_risk': roc_auc_score(t['target'], score)
                   if t['target'].nunique() > 1 else np.nan}
            if k != WEEKS[-1]:
                nxt = test[test['week'] == k + K_STEP][key + [col]]
                m = t[key + [col]].merge(nxt, on=key, suffixes=('', '_next'))
                row['change_rate_next_week'] = (m[col] != m[f'{col}_next']).mean() if len(m) else np.nan
            comp.append(row)
    comp = pd.DataFrame(comp)
    comp.round(4).to_csv(os.path.join(OUT_DIR, f"comparison_AE_vs_KM_{presentation}.csv"), index=False)
    print("\n  Comparaison (moyenne sur les semaines, etudiants test) :")
    print(comp.groupby('Representation')[['NMI_profile_outcome', 'AUC_profile_risk',
                                          'change_rate_next_week']].mean().round(4).to_string())

    fig, ax = plt.subplots(figsize=(1.0 * len(states) + 2, 0.9 * len(states) + 1.5))
    im = ax.imshow(P.values, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(states)), states); ax.set_yticks(range(len(states)), states)
    for i in range(len(states)):
        for j in range(len(states)):
            v = P.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha='center', va='center', fontsize=8,
                    color='white' if v > 0.5 else 'black')
    ax.set_xlabel("Profil semaine k+1"); ax.set_ylabel("Profil semaine k")
    ax.set_title(f"Matrice de transition — Presentation {presentation}")
    plt.colorbar(im, ax=ax, fraction=0.046); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"fig_transition_matrix_{presentation}.png"), dpi=300); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, g in comp.groupby('Representation'):
        axes[0].plot(g['week'], g['AUC_profile_risk'], marker='o', label=name)
        axes[1].plot(g['week'], g['change_rate_next_week'], marker='o', label=name)
    axes[0].set_title("Information de risque portee par le profil (AUC, test)")
    axes[1].set_title("Taux de changement de profil d'une semaine a l'autre")
    for a in axes:
        a.set_xlabel("Semaine"); a.grid(alpha=0.3); a.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"fig_AE_vs_KM_{presentation}.png"), dpi=300); plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(hist.history['loss'], label='train'); plt.plot(hist.history['val_loss'], label='val')
    plt.xlabel("Epoque"); plt.ylabel("MSE masquee"); plt.title(f"Autoencodeur — {presentation}")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"fig_ae_loss_{presentation}.png"), dpi=300); plt.close()

    del PREF, prof, encoder, ae; tf.keras.backend.clear_session(); gc.collect()

with open(os.path.join(OUT_DIR, "config_profiling.json"), 'w') as f:
    json.dump({'weeks': WEEKS, 'T_MAX': T_MAX, 'ae': AE, 'ae_cols': AE_COLS,
               'use_static_in_ae': USE_STATIC_IN_AE, 'k_range': list(K_RANGE),
               'k_forced': K_FORCED, 'seed': SEED, 'split': '70/15/15 par etudiant, fixe',
               'exclude_final_exam': EXCLUDE_FINAL_EXAM,
               'exclude_already_withdrawn': EXCLUDE_ALREADY_WITHDRAWN}, f, indent=2)
print(f"\n  Temps total : {(time.time() - t0) / 60:.1f} min\n[SUCCESS] Resultats dans : {OUT_DIR}")
