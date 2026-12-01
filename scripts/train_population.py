import argparse

from dace.banks import build_bank
from dace.experiment import METHODS, config, initialize
from dace.population import train_population


def train(cfg,method,seed):
    game,run = initialize(cfg,method,seed)
    _,targets = build_bank(game,cfg,seed,'target')
    train_population(game,cfg,method,seed,run,targets)
    return run


def main():
    p = argparse.ArgumentParser(description='Train or resume a frozen DACE or baseline population.')
    p.add_argument('--config',required=True)
    p.add_argument('--method',choices=METHODS,default='dace')
    p.add_argument('--seed',type=int,default=11)
    a = p.parse_args()
    print(train(config(a.config),a.method,a.seed))


if __name__ == '__main__':
    main()
