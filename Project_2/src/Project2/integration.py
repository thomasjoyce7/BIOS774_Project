"""General mixed-table specialist, using original training/evaluation tools.

No loader, downloads, predefined cohort, test access, or report renderer is required.
Central ownership supplies a plan; specialist ownership may inject a native planner.
The built-in offline policy is explicitly deterministic, never live autonomy.
"""
from pathlib import Path
import platform
import os
from .schemas import Plan


def plan_table(feature_types, objective, *, method='tabular_vae', epochs=2, seconds=5., samples=32,
               bounds=None, mask_rate=.2,hidden_dim=8,latent_dim=2):
    if not feature_types or any(v not in ('continuous','categorical') for v in feature_types.values()):
        raise ValueError('Explicit continuous/categorical feature types required')
    if not 8<=hidden_dim<=64:raise ValueError('Hidden dimension must be in 8..64')
    if objective not in ('synthetic_generation','imputation') or method not in ('tabular_vae','tabular_gan'):
        raise ValueError('Unsupported table objective/model')
    if objective=='imputation' and method!='tabular_vae':
        raise ValueError('Conditional imputation is implemented for the VAE only')
    bounds=bounds or {}
    for name, pair in bounds.items():
        if feature_types.get(name)!='continuous' or len(pair)!=2 or (None not in pair and pair[0]>pair[1]):
            raise ValueError('Invalid continuous variable bounds')
    return Plan(dataset='generic',objective=objective,model=method,
        rationale='Fit a bounded mixed-table model with explicit variable types and train-only transformations.',
        preprocessing=dict(continuous_scaling='standard',los_transform='identity',category_encoding='one_hot_observed',
            missing_policy='mask_observed_loss' if method=='tabular_vae' else 'generate_observed_masks',category_smoothing=0.),
        architecture=dict(latent_dim=latent_dim,hidden_dims=[hidden_dim],dropout=0.),
        training=dict(learning_rate=.001,batch_size=8,max_epochs=epochs,kl_weight=.01,weight_decay=0.,patience=2,max_seconds=seconds),
        generation=dict(n_samples=samples,temperature=1.,constraints='explicit_bounds' if bounds else 'none',
            variable_bounds=[{'column':k,'lower':v[0],'upper':v[1]} for k,v in bounds.items()]),
        evaluation=dict(continuous_metric='both',categorical_metric='total_variation',associations='all_pairs',memorization='gower'),
        downstream_use='Exploratory generation or conditional point imputation; no clinical or privacy guarantee.',
        imputation=dict(mask_rate=mask_rate,inference='encoder_mean') if objective=='imputation' else None,
        gan=dict(discriminator_learning_rate=.001,discriminator_steps=1,beta1=.5,gumbel_temperature=.7,moment_weight=1.) if method=='tabular_gan' else None)


def run_table(train, validation, feature_types, directory, *, plan=None, planner=None,
              objective='synthetic_generation', seed=42, device='cpu', bounds=None):
    if 'login' in platform.node().lower() and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Neural specialist fitting requires a compute allocation')
    import numpy as np
    import torch
    from .execution import execute_attempt
    from .tabular_gan_execution import execute_tabular_gan
    from .evaluation import evaluate
    from .imputation import (mcar_mask,hide_values,fit_baseline,baseline_complete,evaluate_imputation,
                             load_imputer,conditional_complete)
    from .io_utils import save_json
    torch.set_num_threads(1)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if list(train.columns)!=list(feature_types) or list(validation.columns)!=list(feature_types):
        raise ValueError('Feature order/type specification mismatch')
    if set(train.index)&set(validation.index):
        raise ValueError('Training/validation identities overlap')
    summary={'modalities':['mixed_tabular'],'training_rows':len(train),'feature_types':feature_types,
             'training_missingness':train.isna().sum().to_dict(),'objective':objective}
    selected=Plan.model_validate(planner(summary)) if planner else plan or plan_table(feature_types,objective,bounds=bounds)
    if selected.dataset!='generic' or selected.objective!=objective or selected.preprocessing.los_transform!='identity' or selected.generation.constraints=='nonnegative_age_los':
        raise ValueError('Generic inputs require a generic plan without LOS semantics')
    save_json(directory/'specialist_decision.json',{'source':'injected_native_planner' if planner else 'central_plan' if plan else 'native_offline_policy',
        'revisions':0,'plan':selected.model_dump()})
    metadata={'feature_types':feature_types,'limitations':['Generic mixed-table analysis; no causal/clinical/privacy guarantee.']}
    mask=mcar_mask(validation,selected.imputation.mask_rate,seed+101) if objective=='imputation' else None
    executor=execute_tabular_gan if selected.model=='tabular_gan' else execute_attempt
    generated,prep,diagnostics=executor(train,validation,metadata,selected,directory,seed=seed,device=device,validation_mask=mask)
    if objective=='imputation':
        model,prep=load_imputer(directory,selected,device)
        from .constraints import bounds_for
        partial=hide_values(validation,mask)
        completed=conditional_complete(model,prep,partial,device,bounds=bounds_for(selected))
        baseline=baseline_complete(partial,fit_baseline(train,feature_types))
        metrics=evaluate_imputation(validation,completed,baseline,mask,feature_types)
        completed.to_csv(directory/'masked_validation_completed.csv',index=True)
        np.savez_compressed(directory/'artificial_masks.npz',validation=mask)
        # Natural missingness completion is a distinct artifact, never the scored artificial-mask table.
        completed_train=conditional_complete(model,prep,train,device,bounds=bounds_for(selected))
        completed_valid=conditional_complete(model,prep,validation,device,bounds=bounds_for(selected))
        completed_train.to_csv(directory/'completed_train.csv',index=True)
        completed_valid.to_csv(directory/'completed_validation.csv',index=True)
    else:
        metrics=evaluate(generated,validation,train,metadata,selected.evaluation,preprocessor=prep,reference_name='validation')
    save_json(directory/'evaluation.json',metrics)
    return {'plan':selected,'preprocessor':prep,'metrics':metrics,'diagnostics':diagnostics,'generated':generated}
