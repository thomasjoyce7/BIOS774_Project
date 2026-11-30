"""Generic strategy contracts; architecture fitting is compute-gated in Project4."""
import pytest
from project3.integration import plan_numeric


def test_two_named_numeric_modalities_and_strategy():
    plan=plan_numeric(['rna','atac'],'retrieval',epochs=1,seconds=2.)
    assert [e.modality for e in plan.encoders]==['rna','atac'] and plan.strategy=='contrastive'
    assert plan_numeric(['first','second'],'classification').strategy=='supervised_fusion'


def test_invalid_modality_pair_rejected():
    with pytest.raises(ValueError):plan_numeric(['same','same'],'retrieval')
    with pytest.raises(ValueError):plan_numeric(['one'],'retrieval')


@pytest.mark.skipif('login' in __import__('platform').node().lower() and not __import__('os').environ.get('SLURM_JOB_ID'),reason='Native encoder forward check deferred to an actual compute allocation')
def test_encoder_preserves_original_width_and_adds_named_width():
    from types import SimpleNamespace
    torch=pytest.importorskip('torch')
    from project3.models import Encoder
    original=SimpleNamespace(modality='tabular',architecture='mlp',initialization='random',tuning='full')
    native=Encoder(original,8,2,SimpleNamespace(state={'tabular_dim':3}))
    with torch.no_grad():assert native({'tabular':torch.zeros(2,3)}).shape==(2,2)
    named=SimpleNamespace(modality='omics',architecture='mlp',initialization='random',tuning='full')
    generic=Encoder(named,8,2,SimpleNamespace(state={'modality_dims':{'omics':4}}))
    with torch.no_grad():assert generic({'omics':torch.zeros(2,4)}).shape==(2,2)
