import argparse
from pathlib import Path

from dace.pipeline import run_suite


def main():
    p = argparse.ArgumentParser(description='Evaluate a trained population against independent opponents.')
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--suite',choices=['all','frontier','adaptation','audit'],default='all')
    a = p.parse_args()
    run_suite(a.run,a.suite)


if __name__ == '__main__':
    main()
