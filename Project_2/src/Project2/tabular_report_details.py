"""Compact report tables from saved tabular metrics and explicit decisions only."""
from .report_presentation import table, fmt, threshold_description


def label(name):
    return name.replace('_',' ')


def pair(real, synthetic):
    return f'{fmt(real)} / {fmt(synthetic)}'


def candidate_tables(initial):
    lines=[]
    summary=initial.get('decision_summary')
    if summary:
        lines += table(['Candidate model','Planner choice','Explicit reason'],
            [(c['model'],'Selected' if c['selected'] else 'Not selected',c['reason']) for c in summary['candidates']])
    else:
        lines += ['No structured candidate comparison was recorded in this historical plan; none is inferred.']
    return lines+['']


def grouping_tables(grouping):
    lines=[]
    details=grouping.get('details',{}) if grouping else {}
    active={c:d for c,d in details.items() if d['method']!='none'}
    lines += ['**Category grouping in the retained attempt**', '']
    if not active:
        lines += ['No categorical variables were grouped.']
    else:
        rows=[]
        for column,detail in active.items():
            setting=threshold_description(detail)
            rows.append((label(column),detail['method'],setting,detail['original_training_categories'],
                         detail['grouped_training_categories'],detail['combined_original_categories']))
        lines += table(['Variable','Method','Threshold','Levels before','Levels after','Combined'],rows)
        for column,detail in active.items():
            lines += ['',f"{label(column)}: {detail['rationale']} {detail['information_loss']} {detail['unseen_policy']}"]
        lines += ['', 'Mappings were fit on training observations only and then applied consistently to every reference partition. Missing values and protected nonresponse labels remain separate. Outputs stay in grouped form; original subgroups cannot be reconstructed.']
    return lines+['']


def planner_tables(initial, grouping):
    return candidate_tables(initial)+(grouping_tables(grouping) if initial['dataset']=='mimic' else [])


def metric_tables(metrics):
    lines=['**Continuous variables** (R / S = real reference / synthetic; standard deviation uses ddof=1; Wasserstein retains original units).','']
    rows=[]
    for reference,result in metrics.items():
        for name,item in result['continuous'].items():
            real,synthetic=item['real'],item['synthetic']
            rows.append((reference,label(name),*[pair(real.get(k),synthetic.get(k)) for k in ('mean','std','median','iqr')],item.get('ks_statistic'),item.get('wasserstein_distance')))
    lines += table(['Reference','Variable','Mean R / S','SD R / S','Median R / S','IQR R / S','KS','W dist.'],rows)
    lines += ['', '**Categorical variables** (TV compared observed-value proportions; complete counts and proportions were retained separately).','']
    lines += table(['Reference','Variable','Levels R / S','TV','Missing R / S','Combined'],[
        (reference,label(name),pair(item.get('real_n_categories',len(item['real_frequencies'])),item.get('synthetic_n_categories',len(item['synthetic_frequencies']))),
         item['total_variation'],pair(item['real_missing_fraction'],item['synthetic_missing_fraction']),item.get('rare_categories_combined',0))
        for reference,result in metrics.items() for name,item in result['categorical'].items()])
    lines += ['', '**Continuous missingness** (fractions of all rows).','']
    lines += table(['Reference','Variable','Real missing','Synthetic missing'],[
        (reference,label(name),item.get('real_missing_fraction'),item.get('synthetic_missing_fraction'))
        for reference,result in metrics.items() for name,item in result['continuous'].items()])
    largest=[]
    for reference,result in metrics.items():
        if reference not in ('validation','test'): continue
        deviations=[]
        for name,item in result['categorical'].items():
            for category in set(item['real_frequencies'])|set(item['synthetic_frequencies']):
                real=item['real_frequencies'].get(category,0);syn=item['synthetic_frequencies'].get(category,0)
                deviations.append((abs(real-syn),label(name),category,real,syn))
        largest.extend((reference,*v[1:]) for v in sorted(deviations,reverse=True)[:3])
    if largest:
        lines += ['', '**Largest categorical proportion discrepancies** (three per held-out reference).','']
        lines += table(['Reference','Variable','Category','Real','Synthetic'],largest)
    associations=[];means=[]
    for reference,result in metrics.items():
        values=[a for a in result['associations'] if a['absolute_difference'] is not None]
        means.append((reference,sum(a['absolute_difference'] for a in values)/len(values) if values else None,len(values)))
        if reference in ('validation','test'):
            for a in sorted(values,key=lambda a:a['absolute_difference'],reverse=True)[:3]:
                associations.append((reference,label(a['feature_a'])+' / '+label(a['feature_b']),label(a['method']),a['real'],a['synthetic'],a['absolute_difference']))
    lines += ['', '**Feature dependencies**: Pearson for continuous pairs, uncorrected Cramér’s V for categorical pairs, and correlation ratio eta for mixed pairs; pairwise complete observations. Discrepancy is the absolute difference using the same measure in real and synthetic data. The mean mixes signed-correlation and nonnegative-association scales; tiny samples and high cardinality can inflate V/eta.','']
    lines += table(['Reference','Mean absolute discrepancy','Comparable pairs'],means)
    lines += ['']+table(['Reference','Pair','Measure','Real','Synthetic','Absolute gap'],associations)
    rows=[]
    for reference,result in metrics.items():
        n=result['n_synthetic'];item=result['nearest_neighbors']
        rows.append((reference,item['exact_matches'],item.get('exact_match_fraction',item['exact_matches']/n if n else None),item['close_matches'],
                     item.get('close_match_fraction',item['close_matches']/n if n else None),item['close_match_threshold'],item['unscorable']))
    lines += ['', '**Gower neighbor diagnostics**: reference is the indicated real-data partition; continuous ranges and the close threshold are fitted on training data only. Exact means distance ≤ 1e-12 on jointly observed fields, not necessarily identical full records. Close means distance ≤ the fifth percentile of training leave-one-out nearest distances. Fractions divide by all synthetic rows; unscorable rows are explicit. Grouping reduces resolution and can increase matches. These diagnostics provide no formal privacy guarantee.','']
    lines += table(['Reference','Exact N','Exact fraction','Close N','Close fraction','Close threshold','Unscorable'],rows)
    return lines
