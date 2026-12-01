import argparse
from pathlib import Path

from dace.experiment import config, deployment_modes
from scripts.train_population import train as population
from scripts.train_context import train as context
from scripts.evaluate import run_suite
from scripts.plot import plot
from scripts.report import generate


def run_grid(cfg,seeds,methods):
    for seed in seeds or cfg['seeds']:
        for method in methods or cfg['methods']:
            print(f'{cfg["label"]} {method} seed={seed}: population',flush=True)
            run = population(cfg,method,seed)
            if any(m in ('lp','interpolation','argmax','random_context','no_history') for m in deployment_modes(method)):
                print(f'{method}: context',flush=True)
                context(run)
            print(f'{method}: evaluation',flush=True)
            run_suite(run)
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
