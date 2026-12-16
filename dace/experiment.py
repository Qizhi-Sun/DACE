"""Run identity, reproducible seed streams and configuration shared by all commands."""
from contextlib import contextmanager
from hashlib import sha256, file_digest
from importlib.metadata import version
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
if os.name == 'nt':
    import msvcrt
else:
    import fcntl

import torch
import yaml


DEPLOYMENT_MODES = {
    'dace': ('lp', 'nash', 'argmax', 'no_history', 'random_context'),
    'nash': ('nash', 'exp3', 'interpolation', 'lp'),
    'uniform': ('uniform',), 'selfplay': ('selfplay',), 'nash_standard': ('nash',),
    'random_task': ('lp',), 'target_only': ('lp',), 'psd': ('lp',),
}
METHODS = tuple(DEPLOYMENT_MODES)


def file_hash(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def stream(seed, *labels):
    key = json.dumps([int(seed), *labels], separators=(',', ':'), default=str)
    return int.from_bytes(sha256(key.encode()).digest()[:4], 'little')


def config(path):
    path = Path(path)
    with path.open() as f:
        overrides = yaml.safe_load(f)
    parent = overrides.pop('extends', None)
    base = config(path.parent / parent) if parent else {}
    for key, val in overrides.items():
        if isinstance(val, dict):
            base[key] = {**base.get(key, {}), **val}
        else:
            base[key] = val
    return base


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    try:
        for attempt in range(7):
            try:
                os.replace(tmp.name, path)
                break
            except PermissionError:
                if os.name != 'nt' or attempt == 6:
                    raise
                time.sleep(.05 * 2**attempt)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def json_file(path, value):
    write_text(path, json.dumps(value, indent=2, allow_nan=False))


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as f:
        if os.name == 'nt':
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def locked_config(run, cfg):
    path = Path(run) / 'config_resolved.yaml'
    if path.exists() and yaml.safe_load(path.read_text()) != cfg:
        raise ValueError(f'Configuration differs from {path}. Select a separate output_root.')
    if not path.exists():
        write_text(path, yaml.safe_dump(cfg, sort_keys=False))


def initialize(cfg, method, seed):
    if "screening" in cfg:
        raise ValueError("Frozen-option configurations belong to c23c031. Use the online LP configuration and a fresh output root.")
    from dace.engine import Game
    if method not in METHODS:
        raise ValueError(f'Unknown population method {method}')
    if cfg['device'].startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA training device unavailable in this process.')
    torch.set_num_threads(cfg.get('torch_threads', 1))
    game = Game(cfg['game'], cfg['game_params'])
    run = Path(cfg['output_root']) / cfg['label'] / method / str(seed)
    with lock(run / '.setup.lock'):
        locked_config(run, dict(cfg, method=method, seed=seed))
        env = dict(game=game.name, requested_game=cfg['game'], parameters=game.game.get_parameters(),
                   observation_encoding='information_state' if game.use_information_state else 'observation',
                   observation_dim=game.obs_dim,
                   normalization_scale=float(game.scale), training_device=cfg['device'],
                   torch=str(torch.__version__), cuda=torch.version.cuda,
                   open_spiel=version('open-spiel'), scipy=version('scipy'),
                   gpu=torch.cuda.get_device_name(torch.device(cfg['device']))
                   if cfg['device'].startswith('cuda') else None)
        json_file(run / 'environment.json', env)
    return game, run



def open_run(run):
    cfg = config(run/'config_resolved.yaml')
    game, expected = initialize(cfg, cfg['method'], cfg['seed'])
    if expected.resolve() != run.resolve():
        raise ValueError(f'Run path differs from resolved configuration: {expected}')
    return game, cfg, require_final(run, cfg)


def standard_psro_budgets(cfg):
    """Match the post-warm DACE decision-step budget using paired PSRO updates."""
    steps = cfg['br_steps']
    calls = 3 * cfg['expansion_blocks']
    budgets = [(steps, steps)] * (calls // 2)
    if calls % 2:
        first = (steps + 1) // 2
        second = steps - first
        if not second:
            raise ValueError('A partial standard PSRO round needs at least two training steps')
        budgets.append((first, second))
    return budgets

def require_final(run, cfg):
    """Training checkpoints are committed atomically; downstream products need the last one."""
    files = sorted((Path(run) / 'checkpoints').glob('*.json'))
    last = json.loads(files[-1].read_text()) if files else {}
    if "screening" in last or "screening" in cfg:
        raise ValueError("Frozen-option results belong to c23c031. Refusing to mix deployment protocols.")
    blocks, warm = cfg['expansion_blocks'], cfg['warmstart_br_rounds']
    if cfg['method'] == 'selfplay':
        expected = (0, 'selfplay')
    elif blocks and cfg['method'] == 'nash_standard':
        expected = (warm + len(standard_psro_budgets(cfg)), 'standard_nash')
    elif blocks:
        expected = (warm + 3*blocks, 'risk_b')
    else:
        expected = (warm, 'warm' if warm else 'init')
    if (last.get('version'), last.get('stage')) != expected:
        raise ValueError(f'Population unfinished at {run}. Resume train_population before this stage.')
    return last
