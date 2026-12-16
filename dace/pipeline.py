"""Stage orchestration and artifact handoff. CLI modules only parse arguments."""
from pathlib import Path

from dace.banks import build_bank
from dace.checkpoints import deployment_inputs
from dace.context import load_context, train_context
from dace.deployment import needs_context
from dace.evaluation import evaluate
from dace.experiment import initialize, json_file, lock, open_run
from dace.population import train_population


def population(cfg, method, seed):
    game, run = initialize(cfg, method, seed)
    _, targets = build_bank(game, cfg, seed, 'target')
    train_population(game, cfg, method, seed, run, targets)
    return run


def context(run):
    run = Path(run)
    game, cfg, final = open_run(run)
    seed = cfg['seed']
    with lock(run / '.context.lock'):
        actors, matrix = deployment_inputs(run, final)
        if (run / 'context.pt').exists() and (run / 'context_metrics.json').exists():
            load_context(game, actors, cfg, run)
            return
        train, _ = build_bank(game, cfg, seed, 'train')
        validation, _ = build_bank(game, cfg, seed, 'val')
        split = {name: [dict(identity=o.identity, lineage=o.lineage, family=o.family) for o in members]
                 for name, members in [('train', train), ('validation', validation)]}
        json_file(run / 'context_split.json', split)
        train_context(game, actors, matrix, train, validation, cfg, seed, run)


def run_suite(run, suite='all'):
    run = Path(run)
    game, cfg, _ = open_run(run)
    with lock(run / '.evaluate.lock'):
        evaluate(game, cfg, run, suite)


def run_experiment(cfg, method, seed):
    print(f'{cfg["label"]} {method} seed={seed}: population', flush=True)
    run = population(cfg, method, seed)
    if needs_context(method):
        print(f'{method}: context', flush=True)
        context(run)
    print(f'{method}: evaluation', flush=True)
    run_suite(run)
    return run
