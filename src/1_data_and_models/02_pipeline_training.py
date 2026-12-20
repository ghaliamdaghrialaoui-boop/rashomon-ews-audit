# Multi-horizon pipeline: data, features and training of the six models
import os
import json
import time
import itertools
import gc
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

from scipy import stats

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             average_precision_score, brier_score_loss)
from sklearn.utils.class_weight import compute_class_weight

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_XGB = False

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, LayerNormalization, MultiHeadAttention,
    GlobalAveragePooling1D, Bidirectional, GRU, LSTM, Layer, Add,
    Conv2D, MaxPooling2D, BatchNormalization, Reshape
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

DATA_PATH     = os.environ.get('OULAD_PATH', DATA)
PRESENTATIONS = ['B', 'J']
RUN_PRESENTATIONS = os.environ.get('OULAD_PRES', ','.join(PRESENTATIONS)).split(',')
EARLY_HORIZONS = [int(h) for h in os.environ.get("OULAD_H","5,10,15").split(",")]
INCLUDE_WFULL  = os.environ.get('OULAD_WFULL','1')=='1'
N_SEEDS        = int(os.environ.get('OULAD_SEEDS', 10))
BASE_SEED      = 42

RERUN_MODELS = [m for m in os.environ.get('OULAD_RERUN_MODELS', '').split(',') if m]

FIXED_SPLIT_DIR = os.environ.get('OULAD_FIXED_SPLIT', '')
if FIXED_SPLIT_DIR:
    N_SEEDS = 1
SAVE_MODELS = bool(FIXED_SPLIT_DIR)

EXCLUDE_FINAL_EXAM        = True
EXCLUDE_ALREADY_WITHDRAWN = True

TEST_FOLDS = 7
VAL_FOLDS  = 6

DL_HPARAMS = {
    'epochs': int(os.environ.get('OULAD_EPOCHS', 50)),
    'batch_size': 64,
    'learning_rate': 1e-3,
    'early_stopping': {'monitor': 'val_auc', 'patience': 10, 'mode': 'max',
                       'restore_best_weights': True},
    'reduce_lr': {'monitor': 'val_loss', 'patience': 5, 'factor': 0.5},
    'class_weight': 'balanced',
    'decision_threshold': 0.5,
    'Transformer': {'d_model': 64, 'num_heads': 4, 'ff_dim': 128,
                    'num_blocks': 2, 'dropout': 0.2, 'head_dense': 32},
    'BiGRU-Attention': {'gru1': 64, 'gru2': 32, 'dropout1': 0.3,
                        'dropout2': 0.4, 'head_dense': 32},
    'GRU-Only': {'gru1': 64, 'gru2': 32, 'dropout': 0.3, 'head_dense': 32},
    'CNN2D-LSTM': {'conv_filters': [32, 64], 'kernel': [3, 3], 'pool': [2, 2],
                   'conv_dropout': 0.25, 'lstm_units': [64, 32], 'dropout': 0.5,
                   'head_dense': 32},
}
CLASSIC_HPARAMS = {
    'LogReg': {'C': 1.0, 'penalty': 'l2', 'max_iter': 2000,
               'class_weight': 'balanced', 'input': 'tenseur aplati, standardise'},
    'XGBoost': {'n_estimators': 400, 'max_depth': 5, 'learning_rate': 0.05,
                'subsample': 0.8, 'colsample_bytree': 0.8,
                'scale_pos_weight': 'n_neg/n_pos (train)',
                'early_stopping_rounds': 30, 'input': 'tenseur aplati'},
}

MODELS = ['LogReg', 'XGBoost', 'CNN2D-LSTM', 'GRU-Only', 'BiGRU-Attention', 'Transformer']

OUT_DIR = os.environ.get('OULAD_OUT', ROOT)
if FIXED_SPLIT_DIR:
    OUT_DIR = os.path.join(OUT_DIR, "fixed_split")
os.makedirs(OUT_DIR, exist_ok=True)
PRED_DIR = os.path.join(OUT_DIR, "predictions")
os.makedirs(PRED_DIR, exist_ok=True)
print(f"Sorties -> {os.path.abspath(OUT_DIR)}")

RESULTS, CM_ROWS, DATASET_ROWS = [], [], []

def safe_save(df, filename, **kw):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, filename)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False, **kw)
    os.replace(tmp, path)

_ckpt = os.path.join(OUT_DIR, "results_per_seed.csv")
_ckpt_cm = os.path.join(OUT_DIR, "confusion_matrices_per_seed.csv")
if os.path.exists(_ckpt):
    RESULTS = pd.read_csv(_ckpt).to_dict('records')
    if os.path.exists(_ckpt_cm):
        CM_ROWS = pd.read_csv(_ckpt_cm).to_dict('records')
    print(f"  [REPRISE] {len(RESULTS)} lignes deja calculees rechargees depuis {_ckpt}")
    if RERUN_MODELS:
        import shutil
        for _f in (_ckpt, _ckpt_cm):
            if os.path.exists(_f):
                shutil.copy(_f, _f.replace('.csv', '_backup_before_rerun.csv'))
        RESULTS = [r for r in RESULTS if r['Model'] not in RERUN_MODELS]
        CM_ROWS = [r for r in CM_ROWS if r['Model'] not in RERUN_MODELS]
        print(f"  [RERUN] {RERUN_MODELS} supprimes (sauvegarde *_backup_before_rerun.csv) -> recalcules")
_ckpt_ds = os.path.join(OUT_DIR, "dataset_statistics.csv")
if os.path.exists(_ckpt_ds):
    DATASET_ROWS = pd.read_csv(_ckpt_ds).to_dict('records')

print("=" * 70)
print("   OULAD — MULTI-HORIZON (W5/W10/W15/WFull) — VERSION REVISEE")
print("=" * 70)

print("\n[1] Loading CSV files...")
student_info = pd.read_csv(os.path.join(DATA_PATH, "studentInfo.csv"))
student_vle  = pd.read_csv(os.path.join(DATA_PATH, "studentVle.csv"),
                           dtype={'code_module': 'category', 'code_presentation': 'category',
                                  'id_student': 'int32', 'id_site': 'int32',
                                  'date': 'int16', 'sum_click': 'int32'})
VLE_PRES_MASK = {p: student_vle['code_presentation'].str.endswith(p).to_numpy()
                 for p in ['B', 'J']}
student_ass  = pd.read_csv(os.path.join(DATA_PATH, "studentAssessment.csv"))
assessments  = pd.read_csv(os.path.join(DATA_PATH, "assessments.csv"))
reg_path = os.path.join(DATA_PATH, "studentRegistration.csv")
student_reg = pd.read_csv(reg_path) if os.path.exists(reg_path) else None
if EXCLUDE_ALREADY_WITHDRAWN and student_reg is None:
    print("  [!] studentRegistration.csv absent -> EXCLUDE_ALREADY_WITHDRAWN desactive")
    EXCLUDE_ALREADY_WITHDRAWN = False

for n, d in [('studentInfo', student_info), ('studentVle', student_vle),
             ('studentAssessment', student_ass), ('assessments', assessments)]:
    print(f"  {n:<18}: {d.shape}")

print("\n[2] Preparing target + static features...")
student_info['target'] = student_info['final_result'].isin(['Fail', 'Withdrawn']).astype(int)
student_info['age_band_enc'] = LabelEncoder().fit_transform(student_info['age_band'].astype(str))
student_info['highest_education_enc'] = LabelEncoder().fit_transform(
    student_info['highest_education'].astype(str))

id_cols     = ['code_module', 'code_presentation', 'id_student']
static_cols = ['studied_credits', 'num_of_prev_attempts',
               'age_band_enc', 'highest_education_enc']
student_static = student_info[id_cols + static_cols + ['target']].copy()

if student_reg is not None:
    student_static = student_static.merge(
        student_reg[id_cols + ['date_unregistration']], on=id_cols, how='left')
else:
    student_static['date_unregistration'] = np.nan

student_vle['week'] = (student_vle['date'] // 7).clip(lower=0)

student_ass_merged = student_ass.merge(
    assessments[['id_assessment', 'date', 'assessment_type',
                 'code_module', 'code_presentation']],
    on='id_assessment', how='left')
if EXCLUDE_FINAL_EXAM:
    student_ass_merged = student_ass_merged[student_ass_merged['assessment_type'] != 'Exam']
student_ass_merged['week']  = student_ass_merged['date'] // 7
student_ass_merged['score'] = pd.to_numeric(student_ass_merged['score'], errors='coerce').fillna(0)

FEATURE_COLS = [
    'total_clicks', 'unique_materials', 'active_days',
    'activity_density', 'inactivity_gap', 'cumulative_clicks', 'click_slope',
    'avg_score', 'score_std', 'submission_delay', 'num_submissions', 'fail_rate',
    'cumulative_avg_score', 'score_slope',
] + static_cols

def build_vle_features(vle_filtered):
    grp = vle_filtered.groupby(id_cols + ['week']).agg(
        total_clicks=('sum_click', 'sum'),
        unique_materials=('id_site', 'nunique'),
        active_days=('date', 'nunique'),
        last_day=('date', 'max')).reset_index()
    grp['activity_density'] = grp['total_clicks'] / grp['active_days'].clip(lower=1)
    grp['inactivity_gap'] = ((grp['week'] * 7 + 6) - grp['last_day']).clip(lower=0)
    return grp.drop(columns='last_day')

def build_ass_features(ass_filtered, horizon_week):
    horizon_last_day = horizon_week * 7 - 1
    a = ass_filtered[ass_filtered['date_submitted'] <= horizon_last_day].copy()
    a['submission_delay'] = (a['date_submitted'] - a['date']).fillna(0)
    a['fail'] = (a['score'] < 40).astype(int)
    grp = a.groupby(id_cols + ['week']).agg(
        avg_score=('score', 'mean'),
        score_std=('score', 'std'),
        submission_delay=('submission_delay', 'mean'),
        num_submissions=('id_assessment', 'count'),
        fail_rate=('fail', 'mean'),
        score_sum=('score', 'sum')).reset_index()
    return grp.fillna({'score_std': 0, 'submission_delay': 0})

def expanding_slope(Y, M=None):
    n, T = Y.shape
    x = np.broadcast_to(np.arange(T, dtype=float), (n, T))
    M = np.ones_like(Y) if M is None else M.astype(float)
    k   = np.cumsum(M, 1)
    Sx  = np.cumsum(M * x, 1)
    Sxx = np.cumsum(M * x * x, 1)
    Sy  = np.cumsum(M * Y, 1)
    Sxy = np.cumsum(M * x * Y, 1)
    den = k * Sxx - Sx ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where((k >= 2) & (den > 0), (k * Sxy - Sx * Sy) / den, 0.0)
    return np.nan_to_num(s)

def build_tensor(horizon_week, presentation):
    T = horizon_week
    pres = student_static['code_presentation'].str.endswith(presentation)
    static_filt = student_static[pres].copy()

    n_before = len(static_filt)
    if EXCLUDE_ALREADY_WITHDRAWN:
        already = static_filt['date_unregistration'] < horizon_week * 7
        static_filt = static_filt[~already.fillna(False)]
    n_excl = n_before - len(static_filt)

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
    nsub = mat('num_submissions')
    has_sub = nsub > 0
    score_sum, avg_score = mat('score_sum'), mat('avg_score')

    feats = {
        'total_clicks': clicks,
        'unique_materials': mat('unique_materials'),
        'active_days': mat('active_days'),
        'activity_density': mat('activity_density'),
        'inactivity_gap': inact,
        'cumulative_clicks': np.cumsum(clicks, 1),
        'click_slope': expanding_slope(clicks),
        'avg_score': avg_score,
        'score_std': mat('score_std'),
        'submission_delay': mat('submission_delay'),
        'num_submissions': nsub,
        'fail_rate': mat('fail_rate'),
        'cumulative_avg_score': np.cumsum(score_sum, 1) / np.maximum(np.cumsum(nsub, 1), 1),
        'score_slope': expanding_slope(avg_score, has_sub),
    }
    st = ids.merge(static_filt, on=id_cols, how='left')
    for c in static_cols:
        feats[c] = np.repeat(st[c].fillna(0).values[:, None].astype(float), T, axis=1)

    X = np.stack([feats[c] for c in FEATURE_COLS], axis=2).astype(np.float32)
    del feats, grid, vle_feat, ass_feat, vle_filt, ass_filt
    y = st['target'].values.astype(int)

    info = {'Presentation': presentation, 'n_students_rows': n,
            'n_unique_students': ids['id_student'].nunique(),
            'n_excluded_already_withdrawn': n_excl,
            'n_at_risk': int(y.sum()), 'n_pass': int((y == 0).sum()),
            'at_risk_ratio': round(float(y.mean()), 4),
            'n_no_vle_activity': int((clicks.sum(1) == 0).sum())}
    print(f"    X {X.shape} | At-risk {info['n_at_risk']} ({info['at_risk_ratio']:.1%}) "
          f"| Pass {info['n_pass']} | exclus deja desinscrits: {n_excl}")
    return X, y, ids, info

class PositionalEncoding(Layer):
    def __init__(self, n_weeks, d_model, **kwargs):
        super().__init__(**kwargs)
        self.n_weeks, self.d_model = n_weeks, d_model
        pos = np.arange(n_weeks)[:, None]
        i = np.arange(d_model)[None, :]
        ang = pos / np.power(10000.0, (2 * (i // 2)) / np.float32(d_model))
        ang[:, 0::2] = np.sin(ang[:, 0::2])
        ang[:, 1::2] = np.cos(ang[:, 1::2])
        self.pos_encoding = tf.constant(ang[None, ...], dtype=tf.float32)

    def call(self, x):
        return x + self.pos_encoding

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"n_weeks": self.n_weeks, "d_model": self.d_model})
        return cfg

def _compile(model):
    model.compile(optimizer=Adam(DL_HPARAMS['learning_rate']), loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model

def build_transformer(T, F):
    h = DL_HPARAMS['Transformer']
    inp = Input(shape=(T, F))
    x = Dense(h['d_model'])(inp)
    x = PositionalEncoding(T, h['d_model'])(x)
    x = Dropout(h['dropout'])(x)
    for _ in range(h['num_blocks']):
        a = MultiHeadAttention(num_heads=h['num_heads'], key_dim=h['d_model'] // h['num_heads'],
                               dropout=h['dropout'])(x, x)
        x = LayerNormalization(epsilon=1e-6)(Add()([x, a]))
        f = Dense(h['ff_dim'], activation='relu')(x)
        f = Dense(h['d_model'])(Dropout(h['dropout'])(f))
        x = LayerNormalization(epsilon=1e-6)(Add()([x, f]))
    x = Dropout(h['dropout'])(GlobalAveragePooling1D()(x))
    x = Dense(h['head_dense'], activation='relu')(x)
    return _compile(Model(inp, Dense(1, activation='sigmoid')(x), name="Transformer"))

class AttentionPooling(Layer):
    def build(self, input_shape):
        self.W = self.add_weight(name="att_W", shape=(input_shape[-1], 1),
                                 initializer="glorot_uniform", trainable=True)
        super().build(input_shape)

    def call(self, x):
        w = tf.nn.softmax(tf.squeeze(tf.matmul(x, self.W), -1), axis=-1)
        return tf.reduce_sum(x * tf.expand_dims(w, -1), axis=1)

def build_gru_attention(T, F):
    h = DL_HPARAMS['BiGRU-Attention']
    inp = Input(shape=(T, F))
    x = Bidirectional(GRU(h['gru1'], return_sequences=True))(inp)
    x = Dropout(h['dropout1'])(x)
    x = Bidirectional(GRU(h['gru2'], return_sequences=True))(x)
    x = Dropout(h['dropout2'])(AttentionPooling()(x))
    x = Dense(h['head_dense'], activation='relu')(x)
    return _compile(Model(inp, Dense(1, activation='sigmoid')(x), name="BiGRU-Attention"))

def build_gru_only(T, F):
    h = DL_HPARAMS['GRU-Only']
    inp = Input(shape=(T, F))
    x = GRU(h['gru1'], return_sequences=True)(inp)
    x = Dropout(h['dropout'])(GRU(h['gru2'])(x))
    x = Dense(h['head_dense'], activation='relu')(x)
    return _compile(Model(inp, Dense(1, activation='sigmoid')(x), name="GRU-Only"))

def build_cnn2d_lstm(T, F):
    h = DL_HPARAMS['CNN2D-LSTM']
    inp = Input(shape=(T, F))
    x = Reshape((T, F, 1))(inp)
    for nf in h['conv_filters']:
        x = Conv2D(nf, tuple(h['kernel']), padding='same', activation='relu')(x)
        x = MaxPooling2D(pool_size=tuple(h['pool']), padding='same')(x)
        x = Dropout(h['conv_dropout'])(x)
    x = Reshape((int(x.shape[1]), int(x.shape[2]) * int(x.shape[3])))(x)
    x = LSTM(h['lstm_units'][0], return_sequences=True)(x)
    x = LSTM(h['lstm_units'][1])(x)
    x = Dropout(h['dropout'])(x)
    x = Dense(h['head_dense'], activation='relu')(x)
    return _compile(Model(inp, Dense(1, activation='sigmoid')(x), name="CNN2D-LSTM"))

DL_BUILDERS = {'CNN2D-LSTM': build_cnn2d_lstm, 'GRU-Only': build_gru_only,
               'BiGRU-Attention': build_gru_attention, 'Transformer': build_transformer}

def compute_ece(y_true, y_prob, n_bins=10):
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    idx = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.sum() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece / max(len(y_true), 1))

def evaluate(name, y_true, y_prob, horizon, presentation, seed):
    y_pred = (y_prob >= DL_HPARAMS['decision_threshold']).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    row = {
        'Model': name, 'Horizon': horizon, 'Presentation': presentation, 'Seed': seed,
        'Precision_AtRisk': precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        'Recall_AtRisk':    recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        'F1_AtRisk':        f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        'AUPRC_AtRisk':     average_precision_score(y_true, y_prob),
        'Precision_Pass':   precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        'Recall_Pass':      recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        'F1_Pass':          f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        'Accuracy':         accuracy_score(y_true, y_pred),
        'AUC':              roc_auc_score(y_true, y_prob),
        'ECE':              compute_ece(y_true, y_prob),
        'Brier':            brier_score_loss(y_true, y_prob),
    }
    RESULTS.append(row)
    CM_ROWS.append({'Model': name, 'Horizon': horizon, 'Presentation': presentation,
                    'Seed': seed, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})
    print(f"      {name:<16} AUC={row['AUC']:.4f}  F1_risk={row['F1_AtRisk']:.4f}  "
          f"Rec_risk={row['Recall_AtRisk']:.4f}  ECE={row['ECE']:.4f}")

def grouped_split(y, groups, seed):
    sgkf = StratifiedGroupKFold(n_splits=TEST_FOLDS, shuffle=True, random_state=seed)
    trval_idx, test_idx = next(sgkf.split(np.zeros(len(y)), y, groups))
    sgkf2 = StratifiedGroupKFold(n_splits=VAL_FOLDS, shuffle=True, random_state=seed + 1000)
    tr_rel, va_rel = next(sgkf2.split(np.zeros(len(trval_idx)), y[trval_idx], groups[trval_idx]))
    tr_idx, va_idx = trval_idx[tr_rel], trval_idx[va_rel]
    assert not (set(groups[tr_idx]) & set(groups[test_idx])), "fuite etudiant train/test"
    assert not (set(groups[va_idx]) & set(groups[test_idx])), "fuite etudiant val/test"
    return tr_idx, va_idx, test_idx

def fixed_split(ids, presentation):
    sp = pd.read_csv(os.path.join(FIXED_SPLIT_DIR, f"split_students_{presentation}.csv"))
    lab = ids.astype({'code_module': str, 'code_presentation': str}).merge(
        sp.astype({'code_module': str, 'code_presentation': str}), on=id_cols, how='left')['split']
    assert lab.notna().all(), "etudiants absents du fichier de split"
    lab = lab.values
    tr, va, te = (np.where(lab == k)[0] for k in ('train', 'val', 'test'))
    g = ids['id_student'].values
    assert not (set(g[tr]) & set(g[te])), "fuite etudiant train/test"
    return tr, va, te

def get_split(y, ids, presentation, seed):
    if FIXED_SPLIT_DIR:
        return fixed_split(ids, presentation)
    return grouped_split(y, ids['id_student'].values, seed)

def scale(Xtr, Xva, Xte):
    F = Xtr.shape[2]
    sc = StandardScaler().fit(Xtr.reshape(-1, F))
    f = lambda A: sc.transform(A.reshape(-1, F)).reshape(A.shape)
    scale.last_scaler = sc
    return f(Xtr), f(Xva), f(Xte)

def run_one_seed(X, y, ids, horizon_label, presentation, seed, models=None):
    models = set(MODELS if models is None else models)
    tf.keras.utils.set_random_seed(seed)
    tr, va, te = get_split(y, ids, presentation, seed)
    Xtr, Xva, Xte = (A.astype(np.float32) for A in scale(X[tr], X[va], X[te]))
    ytr, yva, yte = y[tr], y[va], y[te]
    preds = {}
    tag = f"{presentation}_{horizon_label}_seed{seed}"
    mdir = os.path.join(OUT_DIR, "models")
    if SAVE_MODELS:
        import joblib
        os.makedirs(mdir, exist_ok=True)
        joblib.dump(scale.last_scaler, os.path.join(mdir, f"scaler_{tag}.joblib"))

    ftr, fva, fte = (A.reshape(len(A), -1) for A in (Xtr, Xva, Xte))
    if 'LogReg' in models:
        lr = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced')
        lr.fit(ftr, ytr)
        preds['LogReg'] = lr.predict_proba(fte)[:, 1]
        evaluate('LogReg', yte, preds['LogReg'], horizon_label, presentation, seed)
        if SAVE_MODELS:
            joblib.dump(lr, os.path.join(mdir, f"LogReg_{tag}.joblib"))

    if 'XGBoost' in models:
        if HAS_XGB:
            spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
            xgb = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, scale_pos_weight=spw, eval_metric='auc',
                                early_stopping_rounds=30, random_state=seed, n_jobs=-1, verbosity=0)
            xgb.fit(ftr, ytr, eval_set=[(fva, yva)], verbose=False)
        else:
            xgb = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=400,
                                                 class_weight='balanced', random_state=seed)
            xgb.fit(ftr, ytr)
        preds['XGBoost'] = xgb.predict_proba(fte)[:, 1]
        evaluate('XGBoost', yte, preds['XGBoost'], horizon_label, presentation, seed)
        if SAVE_MODELS:
            joblib.dump(xgb, os.path.join(mdir, f"XGBoost_{tag}.joblib"))

    cls = np.unique(ytr)
    cw = dict(zip(cls.tolist(), compute_class_weight('balanced', classes=cls, y=ytr).tolist()))
    es, rl = DL_HPARAMS['early_stopping'], DL_HPARAMS['reduce_lr']
    T, F = X.shape[1], X.shape[2]
    for name, builder in DL_BUILDERS.items():
        if name not in models:
            continue
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        m = builder(T, F)
        m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=DL_HPARAMS['epochs'],
              batch_size=DL_HPARAMS['batch_size'], class_weight=cw, verbose=0,
              callbacks=[EarlyStopping(**es), ReduceLROnPlateau(**rl)])
        preds[name] = m.predict(Xte, verbose=0).ravel()
        evaluate(name, yte, preds[name], horizon_label, presentation, seed)
        if SAVE_MODELS:
            m.save(os.path.join(mdir, f"{name}_{tag}.keras"))
        del m
        tf.keras.backend.clear_session()
        gc.collect()

    out = ids.iloc[te][id_cols].reset_index(drop=True).copy()
    out['y_true'] = yte
    for k, v in preds.items():
        out[f'p_{k}'] = v
    path = os.path.join(PRED_DIR, f"pred_{tag}.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        keep = [c for c in old.columns if c.startswith('p_') and c not in out.columns]
        if keep and len(old) == len(out):
            out = pd.concat([out, old[keep]], axis=1)
    out.to_csv(path, index=False)
    gc.collect()

# MAIN

sets = {p: set(student_info.loc[student_info['code_presentation'].str.endswith(p), 'id_student'])
        for p in PRESENTATIONS}
overlap_rows = []
for p1, p2 in itertools.combinations(PRESENTATIONS, 2):
    inter = sets[p1] & sets[p2]
    overlap_rows.append({'pres_1': p1, 'pres_2': p2, 'n_1': len(sets[p1]), 'n_2': len(sets[p2]),
                         'n_overlap': len(inter),
                         'pct_of_smaller': round(100 * len(inter) / max(min(len(sets[p1]), len(sets[p2])), 1), 2)})
    print(f"\n  Chevauchement etudiants {p1}/{p2} : {len(inter)} "
          f"(les modeles sont entraines PAR presentation, donc pas de fuite inter-presentation ;"
          f" les doublons intra-presentation sont geres par le split groupe)")
dup = student_info.groupby('id_student').size()
overlap_rows.append({'pres_1': 'ALL', 'pres_2': 'multi-inscriptions',
                     'n_1': len(dup), 'n_2': int((dup > 1).sum()), 'n_overlap': int((dup > 1).sum()),
                     'pct_of_smaller': round(100 * (dup > 1).mean(), 2)})
safe_save(pd.DataFrame(overlap_rows), "student_overlap.csv")

seeds = [BASE_SEED + i for i in range(N_SEEDS)]
t0 = time.time()
for presentation in RUN_PRESENTATIONS:
    print(f"\n{'=' * 70}\n  PRESENTATION: {presentation}\n{'=' * 70}")
    horizons = [(h, f'W{h}') for h in EARLY_HORIZONS]
    if INCLUDE_WFULL:
        horizons.append((int(student_vle.loc[VLE_PRES_MASK[presentation], 'week'].max()) + 1, 'WFull'))

    for hw, label in horizons:
        _all_done = all(set(MODELS) <= {r['Model'] for r in RESULTS if r['Presentation'] == presentation
                                        and r['Horizon'] == label and r['Seed'] == s} for s in seeds)
        _has_stats = any(d.get('Presentation') == presentation and d.get('Horizon') == label
                         for d in DATASET_ROWS)
        if _all_done and _has_stats:
            print(f"  {presentation} {label} : deja complet -> saute")
            continue
        print(f"\n  --- Horizon {label} (k = {hw}) ---")
        gc.collect()
        X, y, ids, info = build_tensor(hw, presentation)
        info.update({'Horizon': label, 'k_weeks': hw})
        tr, va, te = get_split(y, ids, presentation, BASE_SEED)
        info.update({'n_train': len(tr), 'n_val': len(va), 'n_test': len(te),
                     'at_risk_train': round(y[tr].mean(), 4),
                     'at_risk_val': round(y[va].mean(), 4),
                     'at_risk_test': round(y[te].mean(), 4)})
        DATASET_ROWS[:] = [d for d in DATASET_ROWS
                           if not (d['Presentation'] == presentation and d['Horizon'] == label)]
        DATASET_ROWS.append(info)
        safe_save(pd.DataFrame(DATASET_ROWS), "dataset_statistics.csv")

        for s in seeds:
            done = {r['Model'] for r in RESULTS
                    if r['Presentation'] == presentation and r['Horizon'] == label and r['Seed'] == s}
            if set(MODELS) <= done:
                print(f"    seed {s} : deja fait (reprise) -> saute")
                continue
            todo = [m for m in MODELS if m not in done]
            print(f"    seed {s} : {todo}")
            run_one_seed(X, y, ids, label, presentation, s, models=todo)
            safe_save(pd.DataFrame(RESULTS), "results_per_seed.csv")
            safe_save(pd.DataFrame(CM_ROWS), "confusion_matrices_per_seed.csv")
print(f"\n  Temps total : {(time.time() - t0) / 60:.1f} min")

print(f"\n{'=' * 70}\n  EXPORT\n{'=' * 70}")
HORIZON_ORDER = [f'W{h}' for h in EARLY_HORIZONS] + (['WFull'] if INCLUDE_WFULL else [])
METRICS = ['AUC', 'AUPRC_AtRisk', 'F1_AtRisk', 'Recall_AtRisk', 'Precision_AtRisk',
           'Accuracy', 'ECE', 'Brier']

os.makedirs(OUT_DIR, exist_ok=True)
df = pd.DataFrame(RESULTS)
with open(os.path.join(OUT_DIR, "hyperparameters.json"), 'w') as f:
    json.dump({'deep_learning': DL_HPARAMS, 'classical': CLASSIC_HPARAMS,
               'xgboost_available': HAS_XGB, 'n_seeds': N_SEEDS, 'seeds': seeds,
               'split': ('fixed profiling split (split_students_<P>.csv), seed 42' if FIXED_SPLIT_DIR
                         else '70/15/15 StratifiedGroupKFold by id_student, re-drawn per seed and horizon'),
               'exclude_final_exam': EXCLUDE_FINAL_EXAM,
               'exclude_already_withdrawn': EXCLUDE_ALREADY_WITHDRAWN,
               'features': FEATURE_COLS}, f, indent=2)

def ci95(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))

rows = []
for (p, h, m), g in df.groupby(['Presentation', 'Horizon', 'Model']):
    r = {'Presentation': p, 'Horizon': h, 'Model': m, 'n_seeds': len(g)}
    for met in METRICS:
        r[f'{met}_mean'] = g[met].mean()
        r[f'{met}_std'] = g[met].std(ddof=1) if len(g) > 1 else 0.0
        r[f'{met}_ci95'] = ci95(g[met])
    rows.append(r)
summary = pd.DataFrame(rows)
summary['Horizon'] = pd.Categorical(summary['Horizon'], HORIZON_ORDER, ordered=True)
summary['Model'] = pd.Categorical(summary['Model'], MODELS, ordered=True)
summary = summary.sort_values(['Presentation', 'Horizon', 'Model'])
summary.round(4).to_csv(os.path.join(OUT_DIR, "results_summary_mean_std_ci95.csv"), index=False)

def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj

sig_rows = []
for met in ['AUC', 'F1_AtRisk', 'Recall_AtRisk', 'ECE']:
    for (p, h), g in df.groupby(['Presentation', 'Horizon']):
        piv = g.pivot_table(index='Seed', columns='Model', values=met)
        block = []
        for a, b in itertools.combinations([m for m in MODELS if m in piv.columns], 2):
            d = (piv[a] - piv[b]).dropna()
            if len(d) < 2 or np.allclose(d, 0):
                pv = 1.0
            else:
                pv = stats.wilcoxon(piv[a], piv[b], zero_method='wilcox').pvalue
            block.append({'Metric': met, 'Presentation': p, 'Horizon': h,
                          'Model_A': a, 'Model_B': b, 'mean_diff_A_minus_B': d.mean(),
                          'n_pairs': len(d), 'p_wilcoxon': pv})
        if block:
            adj = holm([r['p_wilcoxon'] for r in block])
            for r, pa in zip(block, adj):
                r['p_holm'] = pa
                r['significant_0.05'] = bool(pa < 0.05)
            sig_rows += block
sig = pd.DataFrame(sig_rows)
sig.round(5).to_csv(os.path.join(OUT_DIR, "significance_wilcoxon_holm.csv"), index=False)

var_rows = []
for p, g in df.groupby('Presentation'):
    cell = g.groupby(['Horizon', 'Model'])['AUC'].mean().unstack()
    var_rows.append({'Presentation': p,
                     'AUC_range_across_horizons (mean over models)': float((cell.max(0) - cell.min(0)).mean()),
                     'AUC_range_across_models (mean over horizons)': float((cell.max(1) - cell.min(1)).mean())})
pd.DataFrame(var_rows).round(4).to_csv(os.path.join(OUT_DIR, "horizon_vs_architecture_effect.csv"), index=False)

def fmt(r, met):
    return f"{r[f'{met}_mean']:.3f} $\\pm$ {r[f'{met}_std']:.3f}"

tex_metrics = ['AUC', 'AUPRC_AtRisk', 'F1_AtRisk', 'Recall_AtRisk', 'ECE']
lines = [r"\begin{table*}[t]\centering\small",
         rf"\caption{{Test performance (mean $\pm$ std over {N_SEEDS} seeds, student-grouped 70/15/15 splits). "
         r"Best mean per block in bold.}",
         r"\label{tab:results}",
         r"\begin{tabular}{lll" + "c" * len(tex_metrics) + "}", r"\toprule",
         "Pres. & Horizon & Model & " + " & ".join(m.replace('_AtRisk', ' (risk)').replace('_', ' ')
                                                    for m in tex_metrics) + r" \\", r"\midrule"]
for (p, h), g in summary.groupby(['Presentation', 'Horizon'], observed=True):
    best = {m: (g[f'{m}_mean'].min() if m == 'ECE' else g[f'{m}_mean'].max()) for m in tex_metrics}
    for i, (_, r) in enumerate(g.iterrows()):
        cells = []
        for m in tex_metrics:
            c = fmt(r, m)
            cells.append(rf"\textbf{{{c}}}" if np.isclose(r[f'{m}_mean'], best[m]) else c)
        lines.append(f"{p if i == 0 else ''} & {h if i == 0 else ''} & {r['Model']} & "
                     + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines += [r"\end{tabular}", r"\end{table*}"]
with open(os.path.join(OUT_DIR, "table_results.tex"), 'w') as f:
    f.write("\n".join(lines))

for met, ylab in [('AUC', 'AUC'), ('F1_AtRisk', 'F1 (at-risk)'),
                  ('Recall_AtRisk', 'Recall (at-risk)'), ('ECE', 'ECE (lower is better)')]:
    fig, axes = plt.subplots(1, len(PRESENTATIONS), figsize=(6 * len(PRESENTATIONS), 4.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, PRESENTATIONS):
        sp = summary[summary['Presentation'] == p]
        for m in MODELS:
            sm = sp[sp['Model'] == m].sort_values('Horizon')
            if sm.empty:
                continue
            xs = [HORIZON_ORDER.index(h) for h in sm['Horizon']]
            ax.errorbar(xs, sm[f'{met}_mean'], yerr=sm[f'{met}_ci95'], marker='o',
                        capsize=3, linewidth=1.6, label=m,
                        linestyle='--' if m in ('LogReg', 'XGBoost') else '-')
        ax.set_xticks(range(len(HORIZON_ORDER)), HORIZON_ORDER)
        ax.set_title(f"Presentation {p}")
        ax.set_xlabel("Prediction horizon")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"{ylab} (mean ± 95% CI)")
    axes[-1].legend(fontsize=8, loc='best')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"fig_horizons_{met}.png"), dpi=300)
    plt.close()

print(summary[['Presentation', 'Horizon', 'Model', 'AUC_mean', 'AUC_ci95',
               'F1_AtRisk_mean', 'Recall_AtRisk_mean', 'ECE_mean']].round(4).to_string(index=False))
print(f"\n[SUCCESS] Resultats dans : {OUT_DIR}")
