"""Deterministic campaign summaries; no LLM calls and no test evaluation."""
import argparse,fcntl,json,subprocess
from pathlib import Path
from .io import save_json


def update_summary(manifest_path):
    manifest_path=Path(manifest_path);manifest=json.loads(manifest_path.read_text());root=manifest_path.parent
    with (root/'summary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ledger=Path(manifest['api_ledger']);attempts=json.loads(ledger.read_text()).get('attempts',[]) if ledger.exists() else []
        summary={'campaign_id':manifest['campaign_id'],'api_attempts':len(attempts),'api_limit':16,'held_out_test':'deferred','experiments':{}}
        lines=['# Primary experiments summary','',f'Campaign: `{manifest["campaign_id"]}`. Live centralized planning/review; at most two scientific iterations per experiment.',
               '',f'API attempts reserved: **{len(attempts)}/16**. Per-experiment limit: eight. Failed/correction calls count. Held-out test evaluation: **deferred**.','',
               'This file updates when each job finishes, or when the campaign summary command is rerun. Pending/running experiments have no final scientific conclusion.','']
        for name,entry in manifest['experiments'].items():
            states=sorted(Path(entry['output_root']).glob('*/state.json'));record={'job_id':entry.get('job_id'),'status':'submitted' if entry.get('job_id') else 'not_submitted'}
            lines += [f'## {name.upper()}','',f'Job: {entry.get("job_id","not submitted")}. Requested: {entry["cpus"]} CPUs, {entry["memory_mb"]} MB, {entry["gpus"]} GPU(s), partition {entry["partition"]}.',
                      f'Analysis ceiling {entry["analysis_seconds"]/3600:g} h; Slurm wall {entry["slurm_seconds"]/3600:g} h.','']
            if states:
                directory=states[-1].parent;state=json.loads(states[-1].read_text());record.update(state=state,status=state['status'],directory=str(directory))
                records=json.loads((directory/'results.json').read_text()) if (directory/'results.json').exists() else []
                history=json.loads((directory/'review_history.json').read_text()) if (directory/'review_history.json').exists() else []
                selection=json.loads((directory/'final_selection.json').read_text()) if (directory/'final_selection.json').exists() else None
                # Technical recovery directories share the original experiment ID.
                # Include every spent attempt, not only the last allocation's ledger.
                local=[a for a in attempts if a.get('experiment')==name]
                if not local:local=json.loads((directory/'api_calls.json').read_text()).get('attempts',[]) if (directory/'api_calls.json').exists() else []
                usage={key:sum((a.get('usage') or {}).get(key,0) or 0 for a in local) for key in ['input_tokens','output_tokens','total_tokens']}
                record.update(scientific_iterations=len(history),final_selection=selection,api_attempts=len(local),token_usage=usage,
                              token_usage_missing_attempts=[a.get('attempt',a.get('attempt_id')) for a in local if not a.get('usage') and a.get('status')!='reserved'],
                              structured_returns=sum(a.get('status')=='returned_structured' for a in local),validated_responses=sum(a.get('deterministic_validation')=='passed' for a in local),
                              requested_models=sorted({a['requested_model'] for a in local if a.get('requested_model')}),returned_models=sorted({a['returned_model'] for a in local if a.get('returned_model')}))
                lines += [f'Execution: **{state["status"]}**, stage `{state["stage"]}`. Scientific status: **{state.get("scientific_review","pending")}**.',
                          f'Scientific reviews completed: {len(history)}. Elapsed analysis: {state.get("elapsed_seconds",0):.1f} seconds.',
                          f'API attempts: {len(local)}/8; structured returns {record["structured_returns"]}; deterministically validated responses {record["validated_responses"]}.',
                          f'Tokens: {usage}. Requested models: {record["requested_models"]}; returned models: {record["returned_models"]}. Estimated API cost: unavailable (no authoritative price supplied).','',
                          'Actually invoked modules: '+', '.join(dict.fromkeys(r['module_id'] for r in records))+'.','']
                if selection:lines += ['Final selection: `'+json.dumps(selection,sort_keys=True)+'`','']
                choices=directory/'input_representation_choices.json'
                if choices.exists():
                    data=json.loads(choices.read_text())
                    for c in data['choices']:lines += ['- '+c['task_id']+': '+', '.join(i['name'] for i in c['inputs'])+'. '+c['justification']]
                    record['input_choices']=data['choices'];lines.append('')
                for h in history:
                    lines += [f'Iteration {h["round"]+1}: {h["review"]["decision"]}. '+h['review']['objective_coverage'],'']
                for r in records:
                    selected_metrics=[m for m in r['metrics'] if m['name'] in ('macro_auroc','macro_auprc','micro_auroc','micro_auprc','bidirectional_recall_at_1','silhouette')]
                    for m in selected_metrics:lines.append(f'- {r["task_id"]}: {m["name"]} = {m["value"]}; {m["split"]}, N={m["n"]}.')
                    if r['status']!='succeeded':lines.append(f'- Execution limitation: {r["task_id"]} {r["status"]}: {r.get("error_code")}.')
                lines += ['',f'Report: [{entry["report_stem"]}.md]({directory/ (entry["report_stem"]+".md")}); [PDF]({directory/(entry["report_stem"]+".pdf")}).','']
            else:lines+=['No run state exists yet; the job may be queued.','']
            summary['experiments'][name]=record
        job_ids=[str(e['job_id']) for e in manifest['experiments'].values() if e.get('job_id')]
        if job_ids:
            try:
                account=subprocess.run(['sacct','-j',','.join(job_ids),'--format=JobID,State,Elapsed,TotalCPU,MaxRSS,AllocTRES','-P'],capture_output=True,text=True,timeout=10)
                if account.returncode==0:(root/'slurm_accounting.txt').write_text(account.stdout)
            except (OSError,subprocess.TimeoutExpired):pass
        lines += ['## Interpretation and next steps','',
                  'Use the locked analysis and validated Central Reviewer assessment for scientific conclusions. Validation is adaptive development, not independent test confirmation. Interpret annotations according to their recorded provenance: RNA-derived labels are not independent biological validation. Single-donor data do not establish donor generalization; predictive results do not establish clinical utility.',
                  'Review failed tasks, unsupported criteria, unresolved reviewer findings and representation justifications before authorizing another campaign. No automatic additional primary campaign is scheduled.',
                  'For the final course report, compare the two scientific objectives, actual module/input choices, evidence-grounded revision behavior, validation findings, limitations and API/resource use. Do not claim live specialist Planners or force every specialist into both experiments.','',
                  f'Detailed provenance, frozen code, requests and scheduler accounting: `{root}`.','']
        content='\n'.join(lines)
        for path in [root/'PRIMARY_EXPERIMENTS_SUMMARY.md',Path(manifest['summary_path'])]:
            temporary=path.with_suffix('.tmp');temporary.write_text(content);temporary.replace(path)
        save_json(root/'campaign_status.json',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',required=True,type=Path)
    update_summary(parser.parse_args().manifest)
