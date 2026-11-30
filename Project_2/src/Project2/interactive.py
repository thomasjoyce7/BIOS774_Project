"""Interactive request collection; never prompt inside a Slurm job."""
import os


def choose(prompt, options, default=1):
    while True:
        print(prompt)
        for i, label in enumerate(options, 1):
            print(f'  {i}. {label}')
        value = input(f'Select [{default}] (q to cancel): ').strip()
        if value.lower() in ('q', 'quit', 'cancel'):
            raise KeyboardInterrupt
        if not value:
            return options[default-1]
        if value.isdigit() and 1 <= int(value) <= len(options):
            return options[int(value)-1]
        print('Enter a listed number or q.')


def collect():
    if os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Interactive prompting must occur before Slurm submission. Supply arguments and --yes in batch jobs.')
    print('BIOS 774 — Generative Modeling Agent')
    dataset = choose('Dataset:', ['mimic', 'bloodmnist'])
    task = choose('Task:', ['synthetic_generation', 'imputation'] if dataset == 'mimic' else ['synthetic_generation'])
    objective = input('Objective (optional; q to cancel): ').strip()
    if objective.lower() == 'q':
        raise KeyboardInterrupt
    budget = choose('Computational budget:', ['small', 'standard', 'extended'])
    planning = choose('Planning mode:', ['independent', 'experience-informed'])
    context = input('Historical calibration context file: ').strip() if planning == 'experience-informed' else None
    execution = choose('Execution mode:', ['live', 'mock'])
    args = ['--dataset', dataset, '--task', task, '--budget', budget, '--planning-mode', planning,
            '--execution-mode', execution, '--objective', objective]
    if context:
        args += ['--calibration-context', context]
    return args
