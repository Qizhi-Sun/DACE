import argparse

from dace.experiment import METHODS, config
from dace.pipeline import population as train


def main():
    p = argparse.ArgumentParser(description='Train or resume a frozen DACE or baseline population.')
    p.add_argument('--config',required=True)
    p.add_argument('--method',choices=METHODS,default='dace')
    p.add_argument('--seed',type=int,default=11)
    a = p.parse_args()
    print(train(config(a.config),a.method,a.seed))


if __name__ == '__main__':
    main()
