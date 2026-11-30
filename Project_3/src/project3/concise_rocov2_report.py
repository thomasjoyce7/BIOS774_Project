"""Concise ROCOv2 submission report from one run's saved evidence only."""
import argparse
import json
from pathlib import Path

from .io_utils import file_hash, save_json
from .pdf_layout import export_pdf
from .report_document import table, excerpt
from .training_status import training_facts


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else default


def render(source, output, final=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    run = read(source/'run.json')
    request = read(source/'request.json')
    assert request['dataset'] == 'rocov2' and request['evaluation_mode'] == 'validation'
    attempts = read(source/'attempts.json', [])
    reviews = read(source/'reviews.json', [])
    summary = read(source/'dataset_summary.json', {})
    selected = next((a for a in attempts if a['index'] == run.get('selected_attempt')), None)
    receipt = read(Path(final)/'final_evaluation.json', {}) if final else {}
    test = read(Path(final)/'test_metrics.json') if final else None
    if test is not None:
        assert receipt['test_evaluations'] == 1 and not receipt['selection_uses_test_outcomes']
        assert selected and receipt['checkpoint_sha256'] == file_hash(source/selected['directory']/'checkpoint.pt')
        assert Path(receipt['source_run']).resolve() == source
        assert test['strict']['first_to_second']['query_count'] == summary['usable_split_counts']['test']
    output.mkdir(parents=True, exist_ok=False)
    initial = attempts[0]['plan'] if attempts else {}
    lines = ['# ROCOv2 bidirectional image-text retrieval', '',
             '## 1. Experiment overview', '',
             'This experiment learns paired representations of radiology images and captions for bidirectional image-text retrieval. '
             'A live Planner proposes a configuration, the executor validates and trains it, and a live Reviewer assesses validation evidence. '
             'Reviewer requests can trigger bounded revisions within this single experiment.', '',
             f"Development status: **{run['status']}**. Workflow: **{run.get('workflow_state', 'unresolved').replace('_', ' ')}**.", '',
             '**Prior test-set exposure:** official-test outcomes were observed in earlier project development. '
             'This fresh run excludes those outcomes from planning, review and selection, but its final test evaluation is not pristine independent confirmation.', '',
             '## 2. Dataset and preprocessing', '']
    counts = summary.get('usable_split_counts', {})
    diag = selected.get('diagnostics', {}) if selected else {}
    lines += table(['Partition', 'Eligible pairs', 'Used in this experiment'], [
        ['Training', counts.get('train'), diag.get('train_observations', 0)],
        ['Validation', counts.get('validation'), diag.get('validation_observations', 0)],
        ['Test', counts.get('test'), receipt.get('test_observations', 0)]])
    if selected:
        plan = selected['plan']; prep = plan['preprocessing']
        pretrained = any(e['modality'] == 'image' and e['initialization'] == 'pretrained' for e in plan['encoders'])
        lines += ['', ('Images use RGB conversion, short-edge resize to 256, center crop to 224 and ImageNet normalization. '
                       if pretrained else f"Images use RGB conversion and the selected {prep['image_size']}-pixel preprocessing. ") +
                  f"Image normalization: {prep['image_normalization']}; augmentation: {prep['image_augmentation']}. " +
                  ('The pinned pretrained tokenizer' if any(e['architecture']=='distilbert' for e in plan['encoders']) else 'A training-fitted vocabulary') +
                  f" processes captions with a {prep['max_tokens']}-token limit. Caption text is the linguistic input; publication and concept metadata are excluded.", '']
    lines += ['Official split assignments and image-caption identifiers are preserved. Empty captions are excluded. '
              'Identifier disjointness and alignment are checked before fitting. Publication and normalized-caption overlap are recorded separately; '
              'these dependencies and unscreened near duplicates limit independence.', '',
              '## 3. Planner decision and model configuration', '']
    if attempts:
        lines += ['Initial Planner rationale: '+excerpt(initial.get('rationale', 'Unavailable'), 550), '']
        rows = []
        for a in attempts:
            p = a['plan']; t = p['training']
            rows.append([a['index']+1,
                         '; '.join(f"{e['modality']}: {e['architecture']}, {e['initialization']}, {e['tuning']}" for e in p['encoders']),
                         f"{p['embedding_dim']} dimensions; {p['strategy']} / {p['loss']}",
                         f"batch {t['batch_size']}; LR {t['learning_rate']:g}; backbone LR {t.get('backbone_learning_rate')}; temperature {t['temperature']:g}"])
        lines += table(['Attempt', 'Encoders and policy', 'Representation / objective', 'Training'], rows)+['',
                  'Trainable projection heads map modalities into the selected shared space. Retrieval L2-normalizes modality embeddings and ranks by cosine similarity. '
                  'Contrastive configurations use the existing symmetric multi-positive InfoNCE implementation. '
                  'Within-attempt checkpoints minimize validation objective loss; across-attempt retention maximizes strict-pair bidirectional validation Recall@1, with earlier attempts winning ties.', '']
    else:
        lines += ['No executable initial plan was completed.', '']
    lines += ['## 4. Agent workflow and Reviewer outcome', '']
    rows = []; facts = []
    for a in attempts:
        review = next((r['assessment'] for r in reviews if r['attempt']==a['index']), {})
        f = training_facts(a.get('diagnostics', {}), a['plan'], read(source/a['directory']/'history.json', []))
        facts.append(f)
        rows.append([a['index']+1, a['status'], review.get('decision', 'unresolved'),
                     f"{f.get('epochs_completed', 0)} / {f.get('planned_epochs', '?')}",
                     f.get('stopping_reason'), a['index']==run.get('selected_attempt')])
    lines += table(['Attempt', 'Execution', 'Reviewer', 'Full / planned epochs', 'Stop', 'Retained'], rows)+['']
    if len(attempts)==1:
        lines += ['No revised training attempt was executed.', '']
    for r in reviews:
        assessment = r['assessment']
        reasons = assessment.get('reasons', [])
        lines += [f"Attempt {r['attempt']+1}: **{assessment['decision']}**. "+excerpt(' '.join(reasons), 500), '']
    lines += [f"Retained-model Reviewer acceptance: **{run.get('reviewer_accepted_retained', False)}**. "
              'Acceptance is determined from saved validation-stage decisions, never from test results.', '',
              'Fitting caps are checked at batch boundaries. A final validation pass and checkpoint write can exceed the nominal cap. '
              'Time-budget termination does not mean the planned epoch schedule completed.', '']
    lines += table(['Attempt', 'Fit cap (s)', 'Actual fit (s)', 'Best epoch', 'Patience'], [
        [a['index']+1, f.get('fitting_time_limit_seconds'), f.get('training_seconds'), f.get('best_epoch'), f.get('early_stopping_patience')]
        for a,f in zip(attempts,facts)])+['', '## 5. Experimental results', '']
    if selected:
        validation = selected['validation']
        rows = []
        for split, m in [('Validation', validation), ('Test', test)]:
            if m is None:
                continue
            for direction, key in [('Image to text', 'first_to_second'), ('Text to image', 'second_to_first')]:
                d = m['strict'][key]
                rows.append([split, direction]+[f"{d[f'recall_at_{k}']:.6f}" for k in [1,5,10]])
            rows.append([split, 'Bidirectional mean']+[f"{m[f'bidirectional_recall_at_{k}']:.6f}" for k in [1,5,10]])
        lines += [f"All rows below refer to the retained Attempt {selected['index']+1} checkpoint. Recalls are proportions.", '']
        lines += table(['Partition', 'Direction', 'Recall@1', 'Recall@5', 'Recall@10'], rows)+['']
        for split,m in [('Validation', validation), ('Test', test)]:
            if m:
                d=m['strict']['first_to_second']
                lines += [f"{split}: {d['query_count']:,} paired queries and {d['candidate_count']:,} candidates per direction, using the entire eligible partition. "
                          'Strict-pair retrieval treats the original paired item as positive; stable candidate-index ordering resolves ties.', '']
        equivalent_rows = [[split]+[f"{m['equivalent_bidirectional'][f'recall_at_{k}']:.6f}" for k in [1,5,10]]
                           for split,m in [('Validation', validation), ('Test', test)] if m and m.get('equivalent_bidirectional')]
        if equivalent_rows:
            lines += ['Repeated-caption-aware retrieval additionally accepts normalized identical captions as positives. These secondary results do not determine selection.', '']
            lines += table(['Partition', 'Mean Recall@1', 'Mean Recall@5', 'Mean Recall@10'], equivalent_rows)+['']
    if len(attempts)>1:
        lines += ['Validation comparison across attempts (same candidate pool):', '']+table(
            ['Attempt', 'Mean Recall@1', 'Mean Recall@5', 'Mean Recall@10'],
            [[a['index']+1]+[f"{a['validation'][f'bidirectional_recall_at_{k}']:.6f}" for k in [1,5,10]]
             for a in attempts if 'validation' in a])+['']
    if test is None:
        blocker = read(Path(final)/'held_out_status.json', {}) if final else {}
        lines += ['**Test evaluation unavailable:** '+blocker.get('reason', f"Development ended with {run.get('stop_reason', run['status'])}; no completed test receipt exists.")+'.', '']
    lines += ['## 6. Conclusions', '',
              f"The workflow ended in **{run.get('workflow_state', run['status']).replace('_', ' ')}**; retained-model acceptance is **{run.get('reviewer_accepted_retained', False)}**. "]
    if selected:
        lines[-1] += f"Retained validation bidirectional Recall@1 was {selected['validation']['bidirectional_recall_at_1']:.6f}. "
    if test:
        lines[-1] += f"The locked model achieved official-test bidirectional Recall@1 of {test['bidirectional_recall_at_1']:.6f}. "
    if len(attempts)>1 and all('validation' in a for a in attempts):
        change=attempts[-1]['validation']['bidirectional_recall_at_1']-attempts[0]['validation']['bidirectional_recall_at_1']
        lines[-1] += f"The final executed attempt changed validation Recall@1 by {change:+.6f} relative to the initial attempt. "
    lines += ['', 'These are single-seed exploratory results under bounded fitting. Publication dependence, repeated captions, unscreened near duplicates and prior test exposure limit interpretation. '
              'Changes involving several training settings cannot isolate a causal fine-tuning effect. Retrieval metrics do not establish clinical utility or external generalization.', '',
              f"Random seed: {request['seed']}. Development elapsed time: {run.get('elapsed_seconds', 0):.1f} seconds. "
              f"Final evaluation/report stage time: {receipt.get('elapsed_seconds', 0):.1f} seconds before this concise rendering. "
              'Resolved configurations, source snapshots, software versions, partition identities, checkpoints, epoch logs, API decisions and full metrics are preserved as separate reproducibility artifacts.', '']
    markdown=output/'rocov2_report.md';markdown.write_text('\n'.join(lines))
    export_pdf(markdown)
    save_json(output/'report_values.json', {'source_run':str(source), 'selected_attempt':run.get('selected_attempt'),
        'validation_metrics':selected['validation'] if selected else None, 'test_metrics':test,
        'attempt_training_facts':facts, 'reviewer_accepted':run.get('reviewer_accepted_retained', False),
        'source_hashes':{str(p):file_hash(p) for p in [source/'run.json',source/'attempts.json',source/'request.json']},
        'pdf_sha256':file_hash(markdown.with_suffix('.pdf')), 'visual_inspection':'pending'})
    return markdown.with_suffix('.pdf')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True);parser.add_argument('--output',required=True);parser.add_argument('--final')
    args=parser.parse_args();print(render(args.run,args.output,args.final))
