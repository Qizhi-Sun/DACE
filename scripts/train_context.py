import argparse
from pathlib import Path

from dace.pipeline import context as train


def main():
    p = argparse.ArgumentParser(description='Train the return predictor on frozen population IDs.')
    p.add_argument('--run',type=Path,required=True)
    train(p.parse_args().run)


if __name__ == '__main__':
    main()
