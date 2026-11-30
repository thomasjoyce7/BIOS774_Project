"""Explicit longer full workflows preserve default and per-fit resource limits."""
import pytest
from project3.schemas import Request,budget_for,bounded_plan_schema


def test_five_hour_fits_with_revision_and_reporting_headroom():
    req=Request(dataset='rocov2',data_path='unused',objective='retrieval',budget='full',
                evaluation_mode='validation',attempt_seconds=18000,training_seconds=64800,
                max_revisions=2,post_training_reserve_seconds=1800)
    budget=budget_for(req)
    assert budget['total_seconds']==64800 and budget['attempt_seconds']==18000
    assert budget['total_seconds']-(req.max_revisions+1)*budget['attempt_seconds']>=req.post_training_reserve_seconds
    schema=bounded_plan_schema(budget).model_json_schema()
    assert schema['$defs']['BudgetedTraining']['properties']['max_seconds']['maximum']==18000
    assert schema['$defs']['BudgetedTraining']['properties']['patience']['maximum']==20
    assert req.minimum_epochs==1


def test_default_and_other_resource_caps_are_preserved():
    req=Request(dataset='rocov2',data_path='unused',objective='retrieval',budget='full')
    assert budget_for(req)['total_seconds']==43200
    with pytest.raises(ValueError,match='tier cap 64800'):
        budget_for(req.model_copy(update={'training_seconds':64801}))
    with pytest.raises(ValueError,match='tier cap 128'):
        budget_for(req.model_copy(update={'batch_size_cap':129}))
    with pytest.raises(ValueError,match='tier cap 300'):
        budget_for(req.model_copy(update={'budget':'small','training_seconds':301}))
