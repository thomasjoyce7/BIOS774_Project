"""Bounded mixed-tabular GAN tool; invoked only when selected by a validated plan."""
from pathlib import Path
import random
from time import monotonic
import numpy as np
import pandas as pd
import torch
from .execution import TrainingFailure
from .io_utils import save_json
from .preprocessing import MixedPreprocessor
from .models.tabular_gan import (MixedTabularGenerator, MixedTabularDiscriminator,
    discriminator_loss, generator_loss, descriptor_score)


def build_tabular_gan(preprocessor, plan):
    a = plan.architecture
    return (MixedTabularGenerator(len(preprocessor.continuous),
        [len(preprocessor.vocabularies[c]) for c in preprocessor.categorical],
        a.latent_dim,a.hidden_dims,a.dropout),
        MixedTabularDiscriminator(preprocessor.input_dim,a.hidden_dims,a.dropout))


def sample_tabular_gan(model, prep, plan, seed, device='cpu'):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        _,values,cats,masks = model(torch.randn((plan.generation.n_samples,model.latent_dim),generator=rng,device=device),
            temperature=plan.gan.gumbel_temperature,generator=rng,logit_temperature=plan.generation.temperature)
    indices=np.column_stack([head.argmax(-1).cpu().numpy() for head in cats]) if cats else np.empty((len(values),0),dtype=int)
    frame=prep.inverse(values.cpu().numpy(),indices)
    mask=masks.cpu().numpy().astype(bool)
    for i,column in enumerate(prep.continuous+prep.categorical):
        frame.loc[~mask[:,i],column]=np.nan
    if not np.isfinite(frame[prep.continuous].to_numpy()[frame[prep.continuous].notna().to_numpy()]).all():
        raise TrainingFailure('Nonfinite observed GAN predictions.')
    from .constraints import bounds_for, constrain
    corrections=constrain(frame,bounds_for(plan))
    if plan.generation.constraints=='nonnegative_age_los':
        corrections={k.replace('_constrained','_negative_clipped'):v for k,v in corrections.items()}
    return frame,corrections


def execute_tabular_gan(train, validation, metadata, plan, directory, *, seed, device='cpu', validation_mask=None):
    if plan.model!='tabular_gan' or plan.objective!='synthetic_generation' or plan.gan is None:
        raise ValueError('Mixed tabular GAN requires a generation plan and GAN settings.')
    if device not in ('cpu','cuda') or (device=='cuda' and not torch.cuda.is_available()):
        raise TrainingFailure('Requested GAN device is unavailable.')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if device=='cuda':
        torch.cuda.manual_seed_all(seed);torch.cuda.reset_peak_memory_stats()
    prep=MixedPreprocessor(metadata['feature_types'],plan.preprocessing.los_transform,plan.preprocessing.category_grouping).fit(train)
    encoded,held=prep.transform(train),prep.transform(validation)
    real=torch.as_tensor(encoded.inputs,device=device)
    reference=torch.as_tensor(held.inputs,device=device)
    generator,discriminator=build_tabular_gan(prep,plan)
    generator.to(device);discriminator.to(device)
    settings=plan.gan
    gopt=torch.optim.AdamW(generator.parameters(),lr=plan.training.learning_rate,betas=(settings.beta1,.999),weight_decay=plan.training.weight_decay)
    dopt=torch.optim.AdamW(discriminator.parameters(),lr=settings.discriminator_learning_rate,betas=(settings.beta1,.999),weight_decay=plan.training.weight_decay)
    rng=torch.Generator(device=device).manual_seed(seed)
    validation_rng_seed=seed+501
    fixed=torch.randn((min(512,max(64,len(validation))),plan.architecture.latent_dim),generator=torch.Generator(device=device).manual_seed(validation_rng_seed),device=device)
    for name,value in [('preprocessing.json',prep.to_dict()),('category_grouping.json',prep.grouper.to_dict()),('validated_plan.json',plan.model_dump()),
        ('training_config.json',{'seed':seed,'device':device,'plan':plan.model_dump(),'training_rows':len(train),'validation_rows':len(validation),
         'model_definition':'Mixed MLP GAN with continuous heads, straight-through categorical and observed-mask heads; not CTGAN.',
         'validation_noise_seed':validation_rng_seed})]:
        save_json(directory/name,value)
    started=monotonic();history=[];best=float('inf');bad=0;checkpoint=None;stop='max_epochs'
    for epoch in range(plan.training.max_epochs):
        if monotonic()-started>=plan.training.max_seconds:
            stop='time_budget';break
        generator.train();discriminator.train();totals=np.zeros(4);processed=0
        for indices in torch.randperm(len(train),generator=rng,device=device).split(plan.training.batch_size):
            if monotonic()-started>=plan.training.max_seconds:
                stop='time_budget';break
            batch=real[indices]
            for _ in range(settings.discriminator_steps):
                dopt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    fake=generator(torch.randn((len(batch),plan.architecture.latent_dim),device=device,generator=rng),temperature=settings.gumbel_temperature,generator=rng)[0]
                dloss=discriminator_loss(discriminator(batch),discriminator(fake))
                if not torch.isfinite(dloss): raise TrainingFailure('Nonfinite tabular discriminator loss.')
                dloss.backward();torch.nn.utils.clip_grad_norm_(discriminator.parameters(),5,error_if_nonfinite=True);dopt.step()
            for p in discriminator.parameters(): p.requires_grad_(False)
            gopt.zero_grad(set_to_none=True)
            fake=generator(torch.randn((len(batch),plan.architecture.latent_dim),device=device,generator=rng),temperature=settings.gumbel_temperature,generator=rng)[0]
            gloss,adversarial,moments=generator_loss(discriminator(fake),fake,batch,settings.moment_weight)
            if not torch.isfinite(gloss): raise TrainingFailure('Nonfinite tabular generator loss.')
            gloss.backward();torch.nn.utils.clip_grad_norm_(generator.parameters(),5,error_if_nonfinite=True);gopt.step()
            for p in discriminator.parameters(): p.requires_grad_(True)
            totals+=np.array([gloss.item(),dloss.item(),adversarial.item(),moments.item()])*len(batch);processed+=len(batch)
        if not processed: break
        generator.eval()
        with torch.no_grad():
            fake=generator(fixed,temperature=settings.gumbel_temperature,generator=torch.Generator(device=device).manual_seed(seed+502))[0]
            score=descriptor_score(fake,reference).item()
        if not np.isfinite(score): raise TrainingFailure('Nonfinite GAN validation criterion.')
        history.append({'epoch':epoch+1,'train_total':totals[0]/processed,'discriminator_loss':totals[1]/processed,
            'generator_adversarial':totals[2]/processed,'moment_penalty':totals[3]/processed,'validation_total':score,'elapsed_seconds':monotonic()-started})
        pd.DataFrame(history).to_csv(directory/'training_history.csv',index=False)
        if score<best-1e-5:
            best=score;bad=0
            checkpoint={'state_dict':{k:v.detach().cpu().clone() for k,v in generator.state_dict().items()},
                'discriminator_state_dict':{k:v.detach().cpu().clone() for k,v in discriminator.state_dict().items()},
                'preprocessing':prep.to_dict(),'plan':plan.model_dump(),'seed':seed,'best_epoch':epoch+1,'validation_loss':best}
            torch.save(checkpoint,directory/'model_checkpoint.pt')
        else: bad+=1
        if stop=='time_budget': break
        if bad>=plan.training.patience:
            stop='early_stopping';break
    if checkpoint is None: raise TrainingFailure('GAN budget expired before a valid checkpoint.')
    generator.load_state_dict(checkpoint['state_dict'])
    generated,corrections=sample_tabular_gan(generator,prep,plan,seed+1000,device)
    generated.to_csv(directory/'synthetic_data.csv',index=False)
    diagnostics={'best_epoch':checkpoint['best_epoch'],'best_validation_loss':best,'epochs_completed':len(history),'stop_reason':stop,
        'training_seconds':monotonic()-started,'checkpoint_restored':True,
        'checkpoint_metric':'Fixed-noise validation encoded feature/mask mean and standard-deviation RMSE; lower is better. Not comparable with VAE reconstruction/KL loss.',
        'parameter_count':sum(p.numel() for p in generator.parameters())+sum(p.numel() for p in discriminator.parameters()),
        'unknown_validation_categories':held.unknown_counts,'generation_corrections':corrections,
        'warnings':['Mixed tabular GAN is not CTGAN; adversarial instability and small-cohort memorization remain risks.',
                    'Observed-mask heads model descriptive missingness, not MCAR/MAR/MNAR mechanisms.',
                    'Validation descriptors zero-fill and mask unseen categories; their counts remain explicit.'],
        'resource_usage':{'device':device,'cpu_threads':torch.get_num_threads(),
                          'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None}}
    save_json(directory/'training_diagnostics.json',diagnostics)
    return generated,prep,diagnostics
