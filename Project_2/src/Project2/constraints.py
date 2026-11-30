"""Explicit generic constraints, with the original MIMIC policy preserved."""


def bounds_for(plan):
    if plan.generation.constraints == 'nonnegative_age_los':
        return {c: [0., None] for c in ['age_at_admission', 'length_of_stay_days']}
    return {b.column:[b.lower,b.upper] for b in plan.generation.variable_bounds} if plan.generation.constraints == 'explicit_bounds' else {}


def constrain(frame, bounds, missing_masks=None):
    corrections = {}
    for column, limits in bounds.items():
        if column not in frame:
            continue
        if len(limits) != 2 or (limits[0] is not None and limits[1] is not None and limits[0] > limits[1]):
            raise ValueError('Bounds require a valid [lower, upper] pair')
        selected = frame[column].notna() if missing_masks is None else missing_masks[column]
        before = frame.loc[selected, column].copy()
        frame.loc[selected, column] = before.clip(lower=limits[0], upper=limits[1])
        corrections[column + '_constrained'] = int((before != frame.loc[selected, column]).sum())
    return corrections
