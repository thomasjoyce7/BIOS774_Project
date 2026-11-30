"""Evaluation-only cell annotations; never added to features or learning targets."""
import json
from pathlib import Path
import pandas as pd


def align_annotations(spec,ids,splits):
    frame=pd.read_csv(spec.path,dtype={spec.id_column:str})
    if spec.id_column not in frame or spec.label_column not in frame:raise ValueError('Missing annotation identifier/label column')
    canonical=lambda s:s.astype(str).str.replace(r'-1$','',regex=True) if spec.barcode_transform=='strip_dash1' else s.astype(str)
    keys=canonical(frame[spec.id_column]);query=canonical(pd.Series(ids,index=ids))
    if frame[spec.id_column].isna().any() or keys.duplicated().any() or query.duplicated().any():raise ValueError('Duplicate or ambiguous annotation barcode mapping')
    frame.index=keys
    allowed=ids[splits.ne('test')];mapped=frame.reindex(query.loc[allowed].to_numpy()).copy();mapped.index=allowed
    original=mapped[spec.label_column].copy()
    labels=original.where(original.notna() & ~original.astype(str).str.strip().isin(['','Unknown','Unassigned','NA']))
    result=pd.DataFrame({'original_label':original,'label':labels},index=allowed)
    if spec.confidence_column:
        result['confidence']=pd.to_numeric(mapped[spec.confidence_column],errors='raise')
    provenance=json.loads(Path(spec.source_manifest_path).read_text())
    summary={'available':True,'role':spec.role,'provenance':spec.provenance,'derived_from':spec.derived_from,
        'independent_biological_validation':spec.derived_from=='external_measurement','barcode_transform':spec.barcode_transform,
        'source_rows':len(frame),'matched':int(query.isin(keys).sum()),'unmatched':int((~query.isin(keys)).sum()),
        'ambiguous':0,'excluded_source_rows':int((~keys.isin(query)).sum()),'labeled_non_test':int(labels.notna().sum()),
        'label_counts':{str(k):int(v) for k,v in labels.value_counts().items()},
        'partition_coverage':{s:{'cells':int(splits.eq(s).sum()),'labeled':int(result.reindex(ids[splits.eq(s)]).label.notna().sum())} for s in ['train','validation'] if splits.eq(s).any()},
        'uncertainty':'Reference confidence is not calibrated ground-truth probability; missing labels never remove cells from unsupervised fitting.',
        'source_citation':provenance.get('source_url',provenance.get('reference_source','Not recorded'))}
    if 'confidence' in result:
        confidence=result.confidence.dropna()
        summary['confidence_summary']={'available_cells':len(confidence),'median_score':float(confidence.median()) if len(confidence) else None,
            'score_below_0_5':int((confidence<.5).sum()),'interpretation':'Descriptive uncalibrated classifier scores; no cells excluded or relabeled by this flag.'}
    return result,summary
