# Extra seed copies of XGBoost and GRU-Only (seeds 43-46)
import os, gc, joblib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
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
SEEDDIR = os.path.join(V2, "seed_models")
SEEDS = [43, 44, 45, 46]
rows = []

for run in [42, 43]:
    FIXED_SPLIT_DIR = SPLIT_DIRS[run]
    od = os.path.join(SEEDDIR, f"split{run}"); os.makedirs(od, exist_ok=True)
    for P in ['B', 'J']:
        for k in [5, 10, 15]:
            H = f"W{k}"
            X, y, ids, _ = build_tensor(k, P)
            tr, va, te = fixed_split(ids, P)
            Xtr, Xva, Xte = (A.astype(np.float32) for A in scale(X[tr], X[va], X[te]))
            out = ids.iloc[te][id_cols].astype(str).reset_index(drop=True); out['y_true'] = y[te]
            spw = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
            for s in SEEDS:
                name = f"XGBoost_seed{s}"; f_ = os.path.join(od, f"{name}_{P}_{H}.joblib")
                if os.path.exists(f_):
                    m = joblib.load(f_)
                else:
                    m = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                      colsample_bytree=0.8, scale_pos_weight=spw, eval_metric='auc',
                                      early_stopping_rounds=30, random_state=s, n_jobs=-1, verbosity=0)
                    m.fit(Xtr.reshape(len(Xtr), -1), y[tr], eval_set=[(Xva.reshape(len(Xva), -1), y[va])], verbose=False)
                    joblib.dump(m, f_)
                pv, pt = m.predict_proba(Xva.reshape(len(Xva), -1))[:, 1], m.predict_proba(Xte.reshape(len(Xte), -1))[:, 1]
                out[f'p_{name}'] = pt
                rows.append({'split': run, 'Presentation': P, 'Horizon': H, 'model': name,
                             'AUC_val': roc_auc_score(y[va], pv), 'AUC_test': roc_auc_score(y[te], pt)})
            print(f"  split {run} {P} {H} : XGBoost termine")
            cls = np.unique(y[tr])
            cw = dict(zip(cls.tolist(), compute_class_weight('balanced', classes=cls, y=y[tr]).tolist()))
            for s in SEEDS:
                name = f"GRU-Only_seed{s}"; f_ = os.path.join(od, f"{name}_{P}_{H}.keras")
                if os.path.exists(f_):
                    m = tf.keras.models.load_model(f_, compile=False)
                else:
                    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(s)
                    m = build_gru_only(X.shape[1], X.shape[2])
                    m.fit(Xtr, y[tr], validation_data=(Xva, y[va]), epochs=DL_HPARAMS['epochs'],
                          batch_size=DL_HPARAMS['batch_size'], class_weight=cw, verbose=0,
                          callbacks=[EarlyStopping(**DL_HPARAMS['early_stopping']), ReduceLROnPlateau(**DL_HPARAMS['reduce_lr'])])
                    m.save(f_)
                pv, pt = m.predict(Xva, verbose=0).ravel(), m.predict(Xte, verbose=0).ravel()
                out[f'p_{name}'] = pt
                rows.append({'split': run, 'Presentation': P, 'Horizon': H, 'model': name,
                             'AUC_val': roc_auc_score(y[va], pv), 'AUC_test': roc_auc_score(y[te], pt)})
                del m; gc.collect()
                print(f"  split {run} {P} {H} : GRU graine {s} terminee")
            out.to_csv(os.path.join(od, f"ext_test_predictions_{P}_{H}.csv"), index=False)

A = pd.DataFrame(rows)
A.to_csv(os.path.join(SEEDDIR, "seed_val_test_auc.csv"), index=False)
pd.set_option('display.width', 250)
print("\n===== AUC DES COPIES (validation / test) =====")
print(A.round(4).to_string(index=False))
print(f"\n[OK] {SEEDDIR}")
