import argparse
from pathlib import Path

from dace.experiment import config
from dace.pipeline import run_experiment
from scripts.plot import plot
from scripts.report import generate


def run_grid(cfg,seeds,methods):
    for seed in seeds or cfg['seeds']:
        for method in methods or cfg['methods']:
            run_experiment(cfg, method, seed)
    plot(Path(cfg['output_root']),cfg['label'])


def main():
    p = argparse.ArgumentParser(description='Run all stages for each benchmark in sequence on one GPU.')
    p.add_argument('--config',required=True,nargs='+')
    p.add_argument('--seeds',type=int,nargs='+')
    p.add_argument('--methods',nargs='+')
    a = p.parse_args()
    configs = [config(path) for path in a.config]
    for cfg in configs:
        run_grid(cfg,a.seeds,a.methods)
    print(generate(configs,a.seeds,a.methods),flush=True)


if __name__ == '__main__':
    main()
