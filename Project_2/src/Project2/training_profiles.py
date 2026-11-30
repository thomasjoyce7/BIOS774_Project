"""Defaults and hard time limits; explicit user values always take precedence."""
PROFILES = {
    'legacy': {'image': (2, 5., 128, 64), 'tabular': (100, 30., 128, 64), 'seconds_limit': 120.},
    'smoke': {'image': (2, 5., 64, 32), 'tabular': (2, 5., 64, 32), 'seconds_limit': 10.},
    'calibration': {'image': (50, 1800., 2000, 256), 'tabular': (200, 120., 128, 64), 'seconds_limit': 7200.},
    'full': {'image': (100, 7200., 11959, 512), 'tabular': (200, 300., 128, 64), 'seconds_limit': 86400.},
}


def resolve_profile(profile='legacy', *, image=False, max_epochs=None, max_seconds=None,
                    train_limit=None, eval_limit=None, evaluation_mode=None):
    if profile not in PROFILES:
        raise ValueError('Unsupported training profile.')
    defaults = PROFILES[profile]['image' if image else 'tabular']
    supplied = [max_epochs, max_seconds, train_limit, eval_limit]
    values = [default if value is None else value for value, default in zip(supplied, defaults)]
    return dict(zip(['max_epochs', 'max_seconds', 'train_limit', 'eval_limit'], values),
                evaluation_mode=evaluation_mode or ('validation' if profile == 'calibration' else 'final'))
