import argparse
from pathlib import Path

from dace.experiment import lock
from dace.evaluation import evaluate
from scripts.train_context import open_run


def run_suite(run,suite='all'):
    game,cfg = open_run(run)
    with lock(run/'.evaluate.lock'):
        evaluate(game,cfg,run,suite)


def main():
    p = argparse.ArgumentParser(description='Evaluate a trained population against independent opponents.')
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--suite',choices=['all','frontier','adaptation','audit'],default='all')
    a = p.parse_args()
    run_suite(a.run,a.suite)


if __name__ == '__main__':
    main()
