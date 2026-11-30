"""Reporting-only refinements: original wording, provenance, wrapping and invariants."""
import json
import shutil,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
import pytest
from project4.report_narrative import complete_sentences,ResponseExcerpts,ReportTables,visible_response
from project4.contracts import ExecutionResult,ScientificProvenance,Metric,ModuleDecision
from project4.io import save_json
from project4.reporting import write_report


@pytest.mark.parametrize('value,count,expected',[
    ('One complete sentence. Another complete sentence.',1,'One complete sentence.'),
    ('Dr. Smith used e.g. RNA counts. The result was 0.25.',1,'Dr. Smith used e.g. RNA counts.'),
    ('A score of 0.004 is recorded. Do not infer causality.',2,'A score of 0.004 is recorded. Do not infer causality.'),
    ('No sentence separator '+('very long scientific text '*80),1,'No sentence separator '+('very long scientific text '*80).rstrip()),
    ('',2,''),
])
def test_selection_never_cuts_a_sentence(value,count,expected):
    result=complete_sentences(value,count)
    assert result==expected and '…' not in result


def save_response(tmp_path,field,value,role='planner',iteration=0):
    receipt={'attempt_id':1,'response_id':'response_fixture_1'}
    folder=tmp_path/'history'/f'round_{iteration:02d}';folder.mkdir(parents=True,exist_ok=True)
    save_json(folder/(role+'_receipt.json'),receipt)
    save_json(tmp_path/'llm_response_01.json',{'response':{'id':'response_fixture_1','output':[
        {'type':'reasoning','content':[{'type':'output_text','text':'NEVER INCLUDE PRIVATE REASONING'}]},
        {'type':'message','content':[{'type':'output_text','text':json.dumps({field:value})}]}]}})
    return receipt


def test_original_api_excerpt_exact_and_addressable(tmp_path):
    value='A complete rationale with RNA_sequencing and [bounded] inputs. Another valid sentence.'
    save_response(tmp_path,'method_justification',value)
    excerpts=ResponseExcerpts(tmp_path,{'planner_source':'live_openai'})
    lines=excerpts.emit('Central Planner',0,('method_justification',),value,sentences=1);excerpts.save()
    record=excerpts.records[0]
    assert record['verified_against_original_api'] and record['selected_text']==complete_sentences(value,1)
    assert record['response_id']=='response_fixture_1' and record['raw_response_sha256']
    assert record['omitted_remainder'] and any('Original API Response Excerpt' in x for x in lines)
    assert 'PRIVATE REASONING' not in '\n'.join(lines)


def test_mismatched_or_missing_original_response_is_not_claimed_as_api(tmp_path):
    save_response(tmp_path,'method_justification','Actual saved response.')
    e=ResponseExcerpts(tmp_path,{'planner_source':'live_openai'})
    lines=e.emit('Central Planner',0,('method_justification',),'Different recorded value.')
    assert not e.records[0]['verified_against_original_api']
    assert 'Original API Response Excerpt' not in '\n'.join(lines)
    assert e.emit('Central Reviewer',0,('interpretation',),'')==['Recorded explanation unavailable.','']


def test_numbered_tables_preserve_complete_long_cells():
    tables=ReportTables();rationale='This is a complete scientific rationale. '*30
    output=tables(['Capability origin','Selected methods / disposition','Recorded scientific rationale'],[['Project 1','PCA',rationale]])
    assert rationale.strip() in '\n'.join(output)
    assert tables.records[0]['number']==1 and output[1].startswith('Table: Table 1.')
    second=tables(['Metric','Value'],[['Score',.12345678]])
    assert '0.1235' in '\n'.join(second) and tables.records[1]['number']==2


def test_long_narratives_wrap_without_mutating_profile_or_values(fixture_data,prediction_plan,tmp_path,monkeypatch):
    from project4.inspection import inspect_dataset
    from project4.loading import LoaderRegistry
    request,_=fixture_data;request.render_pdf=bool(shutil.which('pandoc') and shutil.which('xelatex'));profile=inspect_dataset(LoaderRegistry().load(request.dataset,42));before=profile.model_dump()
    prediction_plan.method_justification='An intentionally long complete scientific explanation '+('with relevant qualification '*60)+'. A second complete explanation.'
    prediction_plan.module_decisions=[ModuleDecision.model_validate({'module_id':'project1_eda','applicability':'conditional','feasibility':'feasible','disposition':'deferred','justification':'One long recorded rationale '+('and a scientific qualification '*40)+'.'})]
    result=ExecutionResult(task_id='a_very_long_method_and_task_identifier_for_a_complete_scientific_description',module_id='classification',status='succeeded',
        metrics=[Metric(name='macro_auroc',value=.712345678,split='validation',n=12,definition='Original validation AUROC')],
        warnings=['A recorded limitation.'],provenance=ScientificProvenance(mode='fresh_fit'))
    monkeypatch.setattr('project4.llm.structured_call',lambda *a,**k:pytest.fail('Report requested an API call'))
    write_report(tmp_path,request,profile,prediction_plan,[result],'offline_fixture')
    md=(tmp_path/'report.md').read_text();first=(tmp_path/'api_response_excerpts.json').read_bytes()
    assert prediction_plan.method_justification.split('. ')[0]+'.' in md
    assert '…' not in md and '0.7123' in md and profile.model_dump()==before
    assert json.loads((tmp_path/'report_values.json').read_text())[0]['value']==.712345678
    if request.render_pdf:
        assert json.loads((tmp_path/'report_render.json').read_text())['status']=='succeeded'
        tree=ET.fromstring(subprocess.check_output(['pdftotext','-bbox',str(tmp_path/'report.pdf'),'-']))
        words=tree.findall('.//{http://www.w3.org/1999/xhtml}word')
        assert all(float(w.attrib['xMin'])>=45 and float(w.attrib['xMax'])<=567 for w in words)
    write_report(tmp_path,request,profile,prediction_plan,[result],'offline_fixture')
    assert (tmp_path/'report.md').read_text()==md and (tmp_path/'api_response_excerpts.json').read_bytes()==first


def test_hierarchical_fixture_presentation_never_claims_live_native_planner(fixture_data,prediction_plan,tmp_path):
    request,_=fixture_data;request.orchestration.mode='hierarchical'
    save_json(tmp_path/'hierarchy_round_00.json',{'source':'offline_injected','specialists':[
        {'planner':'project1','task_id':prediction_plan.tasks[0].task_id,'reused':False,
         'delegation':{'objective':'Inspect geometric structure without outcomes.'},
         'response':{'parameters':{'method':'pca'},'rationale':'Choose PCA to expose linear structure.','alternatives':['SVD remains feasible.'],'limitations':['Exploratory features only.']},'receipt':None}]})
    write_report(tmp_path,request,None,prediction_plan,[],'offline_fixture')
    text=(tmp_path/'report.md').read_text();excerpts=json.loads((tmp_path/'api_response_excerpts.json').read_text())['excerpts']
    specialist=next(e for e in excerpts if 'compatibility Planner' in e['role'])
    assert specialist['fixture'] and not specialist['live_experiment'] and 'offline fixture; not a live experiment' in text
    assert 'standalone native live' not in text
    assert 'specialist:project1' in (tmp_path/'workflow.dot').read_text()


def test_historical_centralized_report_does_not_invent_specialists(fixture_data,prediction_plan,tmp_path):
    request,_=fixture_data
    write_report(tmp_path,request,None,prediction_plan,[],'live_openai')
    assert 'specialist:' not in (tmp_path/'workflow.dot').read_text()
    assert 'No module-specific live planning was recorded' in (tmp_path/'report.md').read_text()


def test_metric_populations_are_recorded_per_metric_when_different(fixture_data,prediction_plan,tmp_path):
    request,_=fixture_data
    result=ExecutionResult(task_id='clustering',module_id='clustering',status='succeeded',provenance=ScientificProvenance(mode='fresh_fit'),metrics=[
        Metric(name='silhouette',value=.2,split='train',n=512,definition='Sampled geometry'),
        Metric(name='seed_stability_mean_ari',value=.7,split='train',n=7555,definition='Full fitted population')])
    write_report(tmp_path,request,None,prediction_plan,[result],'offline_fixture')
    text=(tmp_path/'report.md').read_text()
    assert 'N=512' in text and 'N=7555' in text and 'N per metric' in text


def test_scientific_layout_flows_and_repeats_table_headers():
    root=Path(__file__).resolve().parents[1]
    lua=(root/'src/project4/scientific_layout.lua').read_text()
    assert 'clearpage' not in lua and 'newpage' not in lua
    assert 'colspecs' in lua and 'capability origin' in lua


def test_audit_style_remains_available(fixture_data,prediction_plan,tmp_path):
    request,_=fixture_data;request.report_style='audit'
    write_report(tmp_path,request,None,prediction_plan,[],'offline_fixture')
    assert 'Returned Planner fields' in (tmp_path/'report.md').read_text()


def test_layout_controls_do_not_become_printed_text(tmp_path):
    if not shutil.which('pandoc'):pytest.skip('Pandoc unavailable')
    root=Path(__file__).resolve().parents[1]
    source=tmp_path/'source.md'
    source.write_text('# Heading\n\n::: {.api-excerpt}\n\n**Reviewer excerpt**\n\n> A complete original scientific explanation.\n\n:::\n')
    latex=subprocess.check_output(['pandoc',str(source),'--lua-filter='+str(root/'src/project4/scientific_layout.lua'),'-t','latex'],text=True)
    commands=[l for l in latex.splitlines() if 'eportneedspace' in l]
    assert commands and all(l.startswith('\\reportneedspace') for l in commands)
    assert 'A complete original scientific explanation.' in latex
