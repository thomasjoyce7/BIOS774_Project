"""Bounded CPU/CUDA image training with validation-only checkpoint selection."""
from pathlib import Path
from time import monotonic
import random
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from .execution import TrainingFailure
from .image_evaluation import unit_images, pooled_features
from .image_diagnostics import validate_vae, paired_grid, save_prior_grid
from .io_utils import save_json
from .models.images import ConvVAE, Generator, Discriminator, conv_vae_loss


def sample_images(model, plan, count, seed, device='cpu'):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    batches = []
    with torch.no_grad():
        for start in range(0, count, 64):
            z = torch.randn((min(64, count-start), plan.architecture.latent_dim), generator=rng, device=device)
            z *= plan.generation.latent_scale
            images = model.decode(z) if plan.model == 'conv_vae' else (model(z) + 1) / 2
            batches.append(images.cpu())
    output = torch.cat(batches)
    if not torch.isfinite(output).all() or output.min() < 0 or output.max() > 1:
        raise TrainingFailure('Nonfinite or out-of-range generated images.')
    return output


def execute_image_attempt(train, validation, metadata, plan, directory, *, seed, device='cpu'):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if device not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise TrainingFailure('CUDA unavailable; use an authorized GPU allocation or CPU smoke test.')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True)
    # Keep the dataset on CPU. Only a minibatch, parameters and optimizer states use GPU memory.
    x, val = unit_images(train).cpu(), unit_images(validation).cpu()
    a, config = plan.architecture, plan.training
    model = (ConvVAE(a.latent_dim, a.base_channels) if plan.model == 'conv_vae'
             else Generator(a.latent_dim, a.base_channels)).to(device)
    discriminator = Discriminator(a.base_channels).to(device) if plan.model == 'gan' else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
        weight_decay=config.weight_decay, betas=(config.beta1, .999))
    if discriminator is not None:
        d_optimizer = torch.optim.AdamW(discriminator.parameters(), lr=config.discriminator_learning_rate,
            weight_decay=config.weight_decay, betas=(config.beta1, .999))
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    initial_d = {k: v.detach().cpu().clone() for k, v in discriminator.state_dict().items()} if discriminator else None
    save_json(directory / 'validated_plan.json', plan.model_dump())
    save_json(directory / 'training_config.json', {'plan': plan.model_dump(), 'seed': seed, 'device': device,
        'n_train': len(x), 'n_validation': len(val), 'cpu_threads': torch.get_num_threads(),
        'dataset_residency': 'CPU; training/validation minibatches transferred to requested device',
        'checkpoint_probe_seed': seed+500, 'snapshot_seed': seed+700})
    save_json(directory / 'preprocessing.json', {'normalization': plan.preprocessing.normalization,
        'output': 'NCHW float32 [0,1]', 'learned_transforms': False})
    rng = torch.Generator().manual_seed(seed)
    best, bad, history, state = float('inf'), 0, [], None
    snapshots, posterior_history = [], []
    stop, started, d_steps, g_steps = 'max_epochs', monotonic(), 0, 0
    interval = max(1, config.max_epochs // 5)
    for epoch in range(config.max_epochs):
        model.train()
        if discriminator: discriminator.train()
        totals, count, epoch_steps = {}, 0, 0
        def accumulate(name, value, size):
            totals[name] = totals.get(name, 0.) + float(value) * size
        for indices in torch.randperm(len(x), generator=rng).split(config.batch_size):
            if monotonic() - started >= config.max_seconds:
                stop = 'time_budget'; break
            batch = x[indices].to(device)
            model.train()  # Fixed-prior validation probes put the generator into eval mode.
            optimizer.zero_grad(set_to_none=True)
            if plan.model == 'conv_vae':
                loss, reconstruction, kl = conv_vae_loss(model(batch), batch, config.kl_weight)
                accumulate('train_reconstruction', reconstruction.item(), len(batch))
                accumulate('train_kl', kl.item(), len(batch))
            else:
                real = batch * 2 - 1
                z = torch.randn((len(batch), a.latent_dim), device=device)
                fake = model(z)
                d_optimizer.zero_grad(set_to_none=True)
                real_logits, fake_logits = discriminator(real), discriminator(fake.detach())
                d_loss = F.binary_cross_entropy_with_logits(real_logits, torch.full((len(batch),), 1-config.label_smoothing, device=device))
                d_loss += F.binary_cross_entropy_with_logits(fake_logits, torch.zeros(len(batch), device=device))
                if not torch.isfinite(d_loss): raise TrainingFailure('Nonfinite discriminator loss.')
                d_loss.backward()
                d_norm = torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 5, error_if_nonfinite=True)
                d_optimizer.step(); d_steps += 1
                for parameter in discriminator.parameters(): parameter.requires_grad_(False)
                loss = F.binary_cross_entropy_with_logits(discriminator(fake), torch.ones(len(batch), device=device))
                for key, value in {'discriminator_loss': d_loss.item(), 'discriminator_gradient_norm': d_norm.item(),
                    'discriminator_real_probability': real_logits.detach().sigmoid().mean().item(),
                    'discriminator_fake_probability': fake_logits.detach().sigmoid().mean().item()}.items():
                    accumulate(key, value, len(batch))
            if not torch.isfinite(loss): raise TrainingFailure('Nonfinite image model loss.')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step(); g_steps += 1; epoch_steps += 1
            if discriminator:
                for parameter in discriminator.parameters(): parameter.requires_grad_(True)
                accumulate('generator_loss', loss.item(), len(batch))
            accumulate('generator_gradient_norm', norm.item(), len(batch))
            accumulate('train_total', loss.item(), len(batch))
            count += len(batch)
        if not count: break
        model.eval()
        if plan.model == 'conv_vae':
            validation_losses, posterior = validate_vae(model, val, plan, device)
            score = validation_losses['total']
            posterior_history.append({'epoch': epoch+1, **posterior})
        else:
            probes = sample_images(model, plan, min(32, len(val)), seed+500, device)
            f, r = pooled_features(probes), pooled_features(val)
            score = float(np.sqrt(np.mean((f.mean(0)-r.mean(0))**2)) + np.sqrt(np.mean((f.std(0)-r.std(0))**2)))
        if not np.isfinite(score): raise TrainingFailure('Nonfinite validation score.')
        row = {'epoch': epoch+1, **{key: value/count for key, value in totals.items()},
               'validation_total': score, 'training_rows_processed': count,
               'generator_steps': g_steps, 'discriminator_steps': d_steps, 'epoch_generator_steps': epoch_steps,
               'elapsed_seconds': monotonic()-started}
        if plan.model == 'conv_vae':
            row.update(validation_reconstruction=validation_losses['reconstruction'], validation_kl=validation_losses['kl'],
                validation_active_latent_axes=posterior['active_axes_variance_gt_0_01'])
        history.append(row)
        # Save completed history before the next epoch, including if a later GPU allocation fails.
        pd.DataFrame(history).to_csv(directory / 'training_history.csv', index=False)
        if score < best - 1e-7:
            best, bad = score, 0
            state = {'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                'discriminator_state_dict': {k: v.detach().cpu().clone() for k, v in discriminator.state_dict().items()} if discriminator else None,
                'plan': plan.model_dump(), 'seed': seed, 'best_epoch': epoch+1, 'validation_score': score}
            torch.save(state, directory / 'model_checkpoint.pt')
        else: bad += 1
        if epoch == 0 or (epoch+1) % interval == 0:
            snapshots.append((epoch+1, sample_images(model, plan, 16, seed+700, device)))
        if stop == 'time_budget': break
        if bad >= config.patience:
            stop = 'early_stopping'; break
    if state is None: raise TrainingFailure('Image training budget expired before producing a valid checkpoint.')
    if not snapshots or snapshots[-1][0] != len(history):
        snapshots.append((len(history), sample_images(model, plan, 16, seed+700, device)))
    model.load_state_dict(state['state_dict'])
    generated = sample_images(model, plan, plan.generation.n_samples, seed+1000, device)
    np.save(directory / 'synthetic_images.npy', generated.numpy(), allow_pickle=False)
    training_seconds = monotonic()-started
    warnings = ['Software completion and decreasing reconstruction loss do not establish unconditional generation quality.',
        'Validation checkpoint criteria differ by model; raw loss magnitudes are not comparable between VAE and GAN.']
    if len(history) <= 2 or len(x) < 1000:
        warnings.append('Tiny subset/short-budget training verifies mechanics, not useful fitted biomedical generation.')
    if stop == 'time_budget':
        warnings.append('Training hit the explicit wall-clock cap; inspect completed epochs before interpreting calibration.')
    artifacts = []
    for epoch, images in snapshots:
        name = f'figures/diagnostics/prior_epoch_{epoch:04d}.png'
        save_prior_grid(images, directory/name, f'Fixed prior seed {seed+700}; epoch {epoch}')
        np.save(directory/f'prior_epoch_{epoch:04d}.npy', images.numpy(), allow_pickle=False)
        artifacts.append(name)
    paired_grid(val, generated, directory/'figures/diagnostics/real_generated.png', ('Real validation', 'Independent prior sample'))
    artifacts.append('figures/diagnostics/real_generated.png')
    if plan.model == 'conv_vae':
        retained_losses, posterior = validate_vae(model, val, plan, device)
        with torch.no_grad(): reconstructions = model(val[:8].to(device), sample=False)[0].cpu()
        np.save(directory/'validation_reconstructions.npy', reconstructions.numpy(), allow_pickle=False)
        paired_grid(val, reconstructions, directory/'figures/diagnostics/reconstructions.png')
        artifacts.append('figures/diagnostics/reconstructions.png')
        save_json(directory/'posterior_history.json', posterior_history)
        if posterior['possible_posterior_collapse']:
            warnings.append('Possible posterior collapse/inactive latent axes by heuristic KL/variance thresholds; inspect reconstruction and prior samples separately.')
    if any(abs(row.get('generator_loss', 0)) > 20 or abs(row.get('discriminator_loss', 0)) > 20 for row in history):
        warnings.append('Possible adversarial instability: loss magnitude exceeded heuristic threshold 20; this is not an image-quality score.')
    diagnostics = {'best_epoch': state['best_epoch'], 'best_validation_loss': best,
        'epochs_completed': len(history), 'stop_reason': stop, 'training_seconds': training_seconds,
        'attempt_seconds_including_figures': monotonic()-started,
        'generator_steps': g_steps, 'discriminator_steps': d_steps,
        'generator_parameter_change_l1': float(sum((model.state_dict()[k].cpu()-v).abs().sum().item() for k, v in initial.items())),
        'discriminator_parameter_change_l1': float(sum((state['discriminator_state_dict'][k]-v).abs().sum().item() for k, v in initial_d.items())) if initial_d else None,
        'checkpoint_metric': 'validation reconstruction MSE + weighted per-axis KL' if plan.model == 'conv_vae' else 'validation pooled RGB mean RMSE + std RMSE of fixed prior probes',
        'checkpoint_restored': True, 'snapshot_seed': seed+700, 'snapshot_epochs': [epoch for epoch, _ in snapshots],
        'resource_usage': {'device': device, 'cpu_threads': torch.get_num_threads(),
            'dataset_cpu_bytes': x.numel()*x.element_size()+val.numel()*val.element_size(),
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None,
            'gpu_name': torch.cuda.get_device_name() if device == 'cuda' else None},
        'final_epoch_diagnostics': history[-1], 'artifacts': artifacts,
        'parameter_count': sum(p.numel() for p in model.parameters()), 'warnings': warnings}
    if plan.model == 'conv_vae': diagnostics.update(posterior=posterior, retained_validation_components=retained_losses)
    save_json(directory / 'training_diagnostics.json', diagnostics)
    return generated, None, diagnostics
