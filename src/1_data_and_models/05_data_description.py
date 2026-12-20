# Exact counts per split, presentation, horizon and set; retained record identifiers
import os, numpy as np, pandas as pd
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

SPLITS = {42: os.path.join(ROOT, "profiling"), 43: os.path.join(ROOT, "rep_seed43", "split")}
OUT = os.path.join(ROOT, "v3", "data_description"); os.makedirs(OUT, exist_ok=True)
IDS = os.path.join(OUT, "retained_ids"); os.makedirs(IDS, exist_ok=True)
pd.set_option('display.width', 250)

print("===== 1. VARIABLES =====")
print("Dynamiques (par semaine) :", [c for c in FEATURE_COLS if c not in static_cols])
print("Statiques                :", static_cols)
print("Exclusion des etudiants deja desinscrits a l'horizon :", EXCLUDE_ALREADY_WITHDRAWN)

counts, pres, multi, fixed = [], [], [], []
for run, sdir in SPLITS.items():
    for P in ['B', 'J']:
        sp = pd.read_csv(os.path.join(sdir, f"split_students_{P}.csv")).astype({'code_module': str, 'code_presentation': str})
        prev_ids = None
        for k in [5, 10, 15]:
            H = f"W{k}"
            X, y, ids, _ = build_tensor(k, P)
            d = ids[id_cols].astype({'code_module': str, 'code_presentation': str}).merge(sp, on=id_cols, how='left')
            assert d['split'].notna().all(), f"{run} {P} {H}: inscriptions absentes du fichier de split"
            d['y'] = y
            for s in ['train', 'val', 'test']:
                g = d[d['split'] == s]
                counts.append({'split': run, 'Presentation': P, 'Horizon': H, 'set': s, 'enrolments': len(g),
                               'students': g['id_student'].nunique(), 'at_risk': int(g['y'].sum()),
                               'at_risk_%': round(100 * g['y'].mean(), 1)})
            c = d.groupby('id_student').size()
            multi.append({'split': run, 'Presentation': P, 'Horizon': H, 'students': len(c),
                          'students_with_2+_enrolments': int((c > 1).sum()),
                          'enrolments_of_these_students': int(c[c > 1].sum()),
                          'same_module_repeated': int(d.groupby(['id_student', 'code_module']).size().gt(1).sum()),
                          'students_in_2+_sets': int(d.groupby('id_student')['split'].nunique().gt(1).sum())})
            for (cp, s), g in d.groupby(['code_presentation', 'split']):
                pres.append({'split': run, 'Presentation': P, 'Horizon': H, 'code_presentation': cp, 'set': s, 'enrolments': len(g)})
            if prev_ids is not None:
                m = prev_ids.merge(d[id_cols + ['split']], on=id_cols, how='inner', suffixes=('_prev', ''))
                fixed.append({'split': run, 'Presentation': P, 'from': f"W{k - 5}", 'to': H,
                              'common_enrolments': len(m), 'same_set_%': round(100 * (m['split'] == m['split_prev']).mean(), 2),
                              'dropped_(withdrawn)': len(prev_ids) - len(m)})
            prev_ids = d[id_cols + ['split']]
            d[id_cols + ['split', 'y']].rename(columns={'y': 'at_risk'}).to_csv(
                os.path.join(IDS, f"retained_split{run}_{P}_{H}.csv"), index=False)

C, PR, M, FX = map(pd.DataFrame, (counts, pres, multi, fixed))
for name, df in [("counts.csv", C), ("presentations.csv", PR), ("multiple_enrolments.csv", M), ("split_fixed_across_horizons.csv", FX)]:
    df.to_csv(os.path.join(OUT, name), index=False)
print("\n===== 2. EFFECTIFS EXACTS =====")
print(C.pivot_table(index=['split', 'Presentation', 'Horizon'], columns='set',
                    values=['enrolments', 'at_risk']).to_string())
print("\n===== 3. PRESENTATIONS REELLES (inscriptions, test seulement) =====")
print(PR[PR['set'] == 'test'].pivot_table(index=['split', 'Presentation', 'Horizon'], columns='code_presentation',
                                           values='enrolments', fill_value=0).to_string())
print("\n===== 4. INSCRIPTIONS MULTIPLES =====")
print(M.to_string(index=False))
print("\n===== 5. LE SPLIT EST-IL FIXE ENTRE HORIZONS ? =====")
print(FX.to_string(index=False))
print(f"\n[OK] Resultats dans {OUT}")
