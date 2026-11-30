"""Run the submission's lightweight, offline regression suites independently."""
from pathlib import Path
import ast
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    for folder in ['Project_1', 'Project_2', 'Project_3', 'Project_4', 'scripts']:
        for path in (ROOT / folder).rglob('*.py'):
            if not {'outputs', '__pycache__'} & set(path.parts):
                ast.parse(path.read_text(), filename=str(path))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENAI_API_KEY='',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for folder in ['Project_2', 'Project_3', 'Project_4']:
        command = [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider']
        if folder == 'Project_4':
            command += ['-m', 'not compute']
        print(f'Validating {folder}', flush=True)
        result = subprocess.run(command + ['tests'], cwd=ROOT / folder, env=env)
        if result.returncode:
            return result.returncode
    print('Offline validation passed. Project 1 is exercised by Project 4 integration tests.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
