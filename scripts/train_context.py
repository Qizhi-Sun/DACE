import argparse
from pathlib import Path

from dace.banks import build_bank
from dace.context import train_context, load_context
from dace.experiment import config, initialize, json_file, lock, require_final
from dace.population import load_population


def open_run(run):
    cfg = config(run/'config_resolved.yaml')
    game,expected = initialize(cfg,cfg['method'],cfg['seed'])
    if expected.resolve() != run.resolve():
        raise ValueError(f'Run path differs from resolved configuration: {expected}')
    require_final(run,cfg)
    return game,cfg


def train(run):
    game,cfg = open_run(run)
    seed = cfg['seed']
    with lock(run/'.context.lock'):
        P,Q,_,M,_,_ = load_population(run)
        if (run/'context.pt').exists() and (run/'context_metrics.json').exists():
            load_context(game,P,cfg,run)
            return
        train_set,_ = build_bank(game,cfg,seed,'train')
        val_set,_ = build_bank(game,cfg,seed,'val')
        # Test generation is isolated by role-specific master seeds and identity prefixes.
        for field in ('lineage','identity'):
            if {getattr(o,field) for o in train_set} & {getattr(o,field) for o in val_set}:
                raise ValueError(f'Train/validation overlap in {field}')
        json_file(run/'context_split.json', {k:[dict(identity=o.identity,lineage=o.lineage,family=o.family)
                                               for o in members]
                                              for k,members in [('train',train_set),('validation',val_set)]})
        train_context(game,P,Q,M,train_set,val_set,cfg,seed,run)


def main():
    p = argparse.ArgumentParser(description='Train the return predictor on frozen population IDs.')
    p.add_argument('--run',type=Path,required=True)
    train(p.parse_args().run)


if __name__ == '__main__':
    main()
