"""Continue a frozen DACE training run with extra blocks in a distinct directory."""
import argparse
from pathlib import Path
import shutil

from dace.experiment import config, initialize, json_file, lock, require_final
from dace.checkpoints import load_population
from dace.population import train_population


def extend(source, cfg):
    original = config(source / 'config_resolved.yaml')
    seed = original['seed']
    if original['method'] != 'dace' or cfg['expansion_blocks'] <= original['expansion_blocks']:
        raise ValueError('Expected a DACE run and a strictly larger block budget')
    expected = dict(cfg, seed=seed, method='dace', output_root=original['output_root'],
                    expansion_blocks=original['expansion_blocks'])
    if expected != original:
        raise ValueError('Only output_root and expansion_blocks may differ')
    final = require_final(source, original)
    game, dest = initialize(cfg, 'dace', seed)
    if source.resolve() == dest.resolve():
        raise ValueError('Continuation requires a distinct output directory')
    _, _, targets, _, _, _ = load_population(source, final['version'])
    with lock(dest / '.continuation.lock'):
        for group in ('policies', 'matrices', 'checkpoints'):
            for file in sorted((source / group).iterdir()):
                target = dest / group / file.name
                if target.exists():
                    if target.read_bytes() != file.read_bytes():
                        raise ValueError(f'Divergent training prefix at {target}')
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                staging = target.with_suffix('.stage')
                shutil.copy2(file, staging)
                staging.replace(target)
        # Frozen context-training opponent policies are shared by both block budgets.
        # Copy only train/validation assets into the new, independent cache.
        for split in ('train', 'val'):
            for folder in (source.parents[1]/'_banks'/str(seed)).glob('*/'+split):
                target = dest.parents[1]/'_banks'/str(seed)/folder.parent.name/split
                shutil.copytree(folder, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns('.lock'))
        json_file(dest/'continuation.json', dict(source=str(source), version=final['version'],
                                                 original_steps=final['total_br_steps']))
        train_population(game, cfg, 'dace', seed, dest, targets)
    print(dest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('outputs/leduc/dace/11'))
    parser.add_argument('--config', type=Path, default=Path('configs/leduc_more_rounds.yaml'))
    args = parser.parse_args()
    extend(args.source, config(args.config))
