"""Fixed, label-independent quality rules, exact deduplication and conflict removal.

The only label use here is detecting contradictory labels on identical signals.
No model results influence selection. All original rows have an audit outcome.
"""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

root = Path(__file__).resolve().parent
output = root/'data'/'prepared_v1'
output.mkdir(parents=True, exist_ok=False)
reports = {}
for name, layout in [('abide.npy','SNT'),('ADHD.npy','STN'),('ADNI_Multiclass.npy','STN')]:
    source = root.parent/'alter'/name
    arrays = np.load(source,allow_pickle=True).item()
    ts = np.asarray(arrays['timeseires'])
    if layout == 'STN': ts = ts.transpose(0,2,1)
    labels = np.asarray(arrays['label']).reshape(-1).astype(int)
    groups, fingerprints = {}, []
    for row,x in enumerate(ts):
        fp = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        fingerprints.append(fp); groups.setdefault(fp,[]).append(row)
    outcomes, kept = {}, []
    for fp, rows in groups.items():
        if len(set(labels[rows]))>1:
            for row in rows: outcomes[row]='exclude_conflicting_duplicate_labels'
            continue
        x = ts[rows[0]]
        valid = np.isfinite(x).all() and not (x.std(-1)<1e-6).any()
        # Same eligible cohort for the planned 40%, 50%, 60% window comparisons.
        for ratio in (.4,.5,.6):
            width = int(x.shape[-1]*ratio)
            for start in np.floor(np.linspace(0,x.shape[-1]-width,3)).astype(int):
                valid = valid and not (x[:,start:start+width].std(-1)<1e-6).any()
        if not valid:
            for row in rows: outcomes[row]='exclude_nonfinite_or_constant_roi_in_planned_windows'
            continue
        kept.append(rows[0]); outcomes[rows[0]]='retain_group_representative'
        for row in rows[1:]: outcomes[row]='exclude_exact_duplicate_copy'
    kept.sort()
    stem = source.stem
    atlas = f'LOCAL_{stem}_{ts.shape[1]}_ROI_ORDER_NOT_ANATOMICAL_LABEL'
    np.savez_compressed(output/(stem+'.npz'), timeseries=ts[kept].astype(np.float32),
        label=labels[kept], record_group_id=np.array([fingerprints[i] for i in kept]),
        source_row_index=np.array(kept), atlas=np.array(atlas),
        identity_basis=np.array('exact_timeseries_groups_not_verified_subject_ids'))
    with (output/(stem+'_row_audit.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['source_row_index','label','time_series_group_sha256','decision'])
        w.writerows([[i,int(labels[i]),fingerprints[i],outcomes[i]] for i in range(len(ts))])
    digest=hashlib.sha256()
    with source.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    reports[stem]={'source':str(source),'source_sha256':digest.hexdigest(),'input_layout':layout,
        'original_records':len(ts),'retained_groups':len(kept),
        'decisions':{decision:list(outcomes.values()).count(decision) for decision in sorted(set(outcomes.values()))},
        'class_counts':{str(c):int((labels[kept]==c).sum()) for c in sorted(set(labels))},
        'shape_SNT':[len(kept),int(ts.shape[1]),int(ts.shape[2])], 'atlas':atlas,
        'identity_basis':'exact_timeseries_groups_not_verified_subject_ids',
        'selection':'finite, nonconstant at full length and all three windows at ratios .4/.5/.6; exclude entire label-conflict groups; keep first row of remaining exact groups'}
    print(json.dumps(reports[stem],ensure_ascii=False),flush=True)
    del arrays,ts
(output/'preparation_report.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'docs').mkdir(parents=True, exist_ok=True)
(root/'docs'/'preparation_report.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
