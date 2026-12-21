import argparse
import os
from pathlib import Path
import subprocess
import sys

from scripts.make_splits import make_splits
from scripts.prepare import prepare
from scripts.search import OP_THREADS
from scripts.verify import verify_results, verify_split


ROOT = Path(__file__).resolve().parent
MODEL_ORDER = ('hist', 'rf', 'extra', 'dt', 'lr')


def find_csv(data_dir, kind):
    filename = f'train_{kind}.csv'
    direct = data_dir / filename
    for path in (direct, direct / filename):
        if path.is_file():
            return path
    raise FileNotFoundError(f'Expected {direct} or {direct / filename}')


def run_search(work_dir, sequential):
    workers = []
    try:
        for name in MODEL_ORDER:
            env = dict(os.environ, OMP_NUM_THREADS=str(OP_THREADS[name]), OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
            with (work_dir / f'{name}.log').open('w', encoding='utf-8') as log:
                process = subprocess.Popen(
                    [sys.executable, '-u', '-m', 'scripts.search', name, str(work_dir)],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                )
            workers.append((name, process))
            print(f'Started {name} ({process.pid}). Log: {work_dir / f"{name}.log"}', flush=True)
            if sequential and process.wait():
                raise RuntimeError(f'{name} worker failed. See {work_dir / f"{name}.log"}')
        failures = [name for name, process in workers if process.wait()]
        if failures:
            raise RuntimeError(f'Tuning workers failed: {", ".join(failures)}. See the logs in {work_dir}')
    finally:
        for _, process in workers:
            if process.poll() is None:
                process.terminate()
                process.wait()


def main():
    parser = argparse.ArgumentParser(description='Train and rank five Bosch defect classifiers.')
    parser.add_argument('--data-dir', required=True, type=Path, help='Directory containing both extracted train CSVs.')
    parser.add_argument('--work-dir', type=Path, default=ROOT / '.runs' / 'latest', help='New or empty directory for run outputs.')
    parser.add_argument('--sequential', action='store_true', help='Tune one model family at a time to reduce memory usage.')
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if any(work_dir.iterdir()):
        parser.error(f'choose a new or empty --work-dir: {work_dir}')
    sources = {kind: find_csv(args.data_dir, kind) for kind in ('numeric', 'date')}
    for kind, source in sources.items():
        prepare(kind, source, work_dir)
    make_splits(work_dir)
    verify_split(work_dir)
    run_search(work_dir, args.sequential)
    subprocess.run([sys.executable, '-u', '-m', 'scripts.search', 'final', str(work_dir)], cwd=ROOT, check=True)
    verify_results(work_dir)
    print(f'Results: {work_dir / "final.json"}')


if __name__ == '__main__':
    main()
