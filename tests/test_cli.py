"""A bounded real-OpenSpiel regression for CLI locking, resume and artifact handoff."""
import json
import os
import shutil
from queue import Queue
from threading import Thread
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from dace.experiment import config
from dace.evaluation import merge_match_parts


def test_legacy_match_parts_with_mixed_epsilon_types(tmp_path):
    integer_part = tmp_path/'nash.parquet'
    float_part = tmp_path/'lp.parquet'
    merged = tmp_path/'match_returns.parquet'
    pq.write_table(pa.table({'epsilon': [0], 'reward': [-1.]}), integer_part)
    pq.write_table(pa.table({'epsilon': [.025], 'reward': [1.]}), float_part)

    for parts in ([integer_part, float_part], [float_part, integer_part]):
        merge_match_parts(parts, merged)
        table = pq.read_table(merged)
        assert table.schema.field('epsilon').type == pa.float64()
        assert sorted(table['epsilon'].to_pylist()) == [0., .025]
        assert sorted(table['reward'].to_pylist()) == [-1., 1.]


def test_five_cli_entry_points_and_resume(tmp_path):
    cfg = config('configs/kuhn_smoke.yaml')
    cfg.update(output_root=str(tmp_path/'runs'), device='cpu', br_steps=12, test_matches=1,
               bank_dqn_steps=12, bank_ppo_steps=8, audit_steps=4, audit_seeds=1,
               audit_eval_episodes=4, risk_grid=[.2], match_horizon=[2])
    cfg['context'].update(matches=1, epochs=1, ensemble=1)
    path = tmp_path/'small.yaml'
    path.write_text(yaml.safe_dump(cfg))
    def cli(name,*args):
        env = dict(os.environ, MPLCONFIGDIR=str(tmp_path/'mpl'))
        subprocess.run([sys.executable,'-m','scripts.'+name,*map(str,args)],
                       check=True,capture_output=True,text=True,env=env,timeout=90)
    cli('train_population','--config',path,'--method','dace','--seed',11)
    run = Path(cfg['output_root'])/'kuhn/dace/11'
    cli('train_context','--run',run)
    cli('evaluate','--run',run,'--suite','all')
    cli('plot','--root',cfg['output_root'],'--game','kuhn')
    draws = pq.read_table(run/'match_returns.parquet')
    assert draws.num_rows == 5*7*2
    assert set(draws.column('episode').to_pylist()) == {1,2}
    lp = draws.to_pandas().query("mode == 'lp'")
    assert lp.lp_attempted.equals(lp.episode.gt(1))
    assert lp.lp_solved.equals(lp.lp_attempted)
    assert lp.lp_min_slack.dropna().min() >= -1e-7
    risk = pd.read_csv(run/'online_risk.csv').set_index('mode')
    assert risk.loc['lp', 'hands'] == len(lp)
    assert risk.loc['lp', 'max_loss'] >= risk.loc['lp', 'max_increase'] - 1e-8
    assert pd.read_csv(run/'audit.csv')['selected'].all()
    assert len(json.loads((run/'test_split.json').read_text())) == 7
    files = [run/'match_returns.parquet',run/'audit.csv',run/'context.pt',run/'checkpoints/0004.json']
    before = [p.stat().st_mtime_ns for p in files]
    cli('run_all','--config',path,'--methods','dace','--seeds',11)
    assert before == [p.stat().st_mtime_ns for p in files]

    report = Path(cfg['output_root'])/'kuhn/DACE_所选实验报告.md'
    assert report.is_file()
    text = report.read_text()
    assert 'Kuhn Poker' in text and '机制消融' in text
    assert (Path(cfg['output_root'])/'kuhn/report_figures_subset/online.png').is_file()
    assert '跨训练种子区间' in text

    # A final checkpoint alone, or a partially published evaluation, cannot produce a report.
    result = subprocess.run([sys.executable, '-m', 'scripts.report', '--config', str(path)],
                            capture_output=True, text=True, timeout=30,
                            env=dict(os.environ, MPLCONFIGDIR=str(tmp_path/'mpl')))
    assert result.returncode != 0
    assert '待完成' in result.stderr
    assert not (Path(cfg['output_root'])/'kuhn/DACE_实验报告.md').exists()

    # An attached report waiter publishes automatically when the last result is committed.
    audit = run/'audit.csv'
    withheld = run/'audit.staged'
    audit.rename(withheld)
    report.unlink()
    command = [sys.executable, '-u', '-m', 'scripts.report', '--config', str(path),
               '--methods', 'dace', '--wait', '--poll-seconds', '1']
    env = dict(os.environ, MPLCONFIGDIR=str(tmp_path/'mpl'))
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, env=env) as waiter:
        try:
            # Windows select() only supports sockets, not subprocess stdout pipes.
            line = Queue()
            reader = Thread(target=lambda: line.put(waiter.stdout.readline()), daemon=True)
            reader.start()
            assert '0/1' in line.get(timeout=30)
            reader.join()
            assert not report.exists()
            withheld.replace(audit)
            out, err = waiter.communicate(timeout=30)
            assert waiter.returncode == 0, err
            assert report.is_file() and str(report) in out
        finally:
            if waiter.poll() is None:
                waiter.kill()
            if withheld.exists():
                withheld.replace(audit)


    cli('evaluate_controlled','--run',run,'--matches',1,'--horizon',24,'--device','cpu')
    controlled = next((run/'controlled').glob('v*/H24_*'))
    frame = pd.read_parquet(controlled/'match_returns.parquet')
    assert len(frame) == 3 * 7 * 24
    nash_gap = pd.read_csv(controlled/'summary.csv').query('opponent == "exact_nash"').equilibrium_gap
    assert nash_gap.ge(-1e-10).all()
    for start, end in [('A','B'),('B','A')]:
        mask = frame.episode.lt(17)
        left = frame[mask & frame.opponent.eq(f'{start}_to_{end}')].reward.tolist()
        right = frame[mask & frame.opponent.eq(f'fixed_{start}')].reward.tolist()
        assert left == right
    assert (controlled/'报告.md').exists()

    # Reproduce a deployment in a separate folder with no target payoffs or rival models.
    from dace.deployment import load_online_agent
    from dace.engine import Game, play, uniform_policy
    package = tmp_path / 'deployed'
    checkpoint = files[-1]
    state = json.loads(checkpoint.read_text())
    for rel in ['config_resolved.yaml', 'context.pt', checkpoint.relative_to(run),
                *(state['registry'][i]['path'] for i in state['P'])]:
        (package / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / rel, package / rel)
    matrix = state['matrices']
    (package / matrix).parent.mkdir(parents=True, exist_ok=True)
    with np.load(run / matrix) as data:
        keys = ['M', 'P_ids', 'P_hashes', 'Q_ids', 'Q_hashes']
        np.savez(package / matrix, **{key: data[key] for key in keys})
    agent = load_online_agent(package, 19)
    game = Game(cfg['game'], cfg['game_params'])
    i, x = agent.begin_episode()
    np.testing.assert_allclose(x[:len(state['anchor'])], state['anchor'])
    agent.end_episode(*play(game, agent.actors[i], uniform_policy(game, 'opponent'), 23))
    _, x = agent.begin_episode()
    assert 'value' in agent.last_lp and not agent.errors
    assert np.all(x @ agent.M >= agent.floor - 1e-7)
