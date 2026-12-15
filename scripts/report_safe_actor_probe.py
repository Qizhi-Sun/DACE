"""Check the safe Actor probe and reproduce the reference plot and summary."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.report_style import REPORT_STYLE


@plt.rc_context(REPORT_STYLE)
def report(root):
    data = pd.concat([pd.read_csv(root/f'seed{s}.csv') for s in (11, 22, 33)], ignore_index=True)
    data['suite'] = data.opponent.str.split('_').str[0]
    keys = ['seed', 'anchor', 'sigma']
    if data.duplicated(keys + ['opponent']).any() or len(data) != 3*2*2*44:
        raise ValueError('Incomplete seed or opponent selection')
    np.testing.assert_allclose(data.gain, data.static_gain + data.history_gain, atol=1e-10)
    for (seed, anchor, sigma), group in data.groupby(keys):
        with np.load(root/f'{anchor}_{sigma:g}_{seed}.npz') as library:
            worst = library['worst']
            if len(group) != 44 or worst[0]-worst.min() > sigma+1e-9:
                raise ValueError('Missing games or excess risk')
            np.testing.assert_allclose(group.bound, worst[0]-worst.min(), atol=1e-9)
            np.testing.assert_allclose(library['M'].min(axis=1), worst, atol=1e-8)
    summary = data.groupby(['anchor','sigma','suite']).agg(
        gain=('gain','mean'), static_gain=('static_gain','mean'), history_gain=('history_gain','mean'),
        peak_delta=('peak_delta','max'), min_gain=('gain','min'), baseline_risk=('baseline_risk','mean'),
        mean_risk=('mean_risk','mean'), positive=('gain',lambda x: (x>0).sum()), count=('gain','size'))
    summary.to_csv(root/'summary.csv')
    print(summary.to_string())
    fixed = data.query('anchor=="final" and sigma==0 and suite=="fixed"')
    same_seed = fixed[fixed.seed.eq(11)].set_index('opponent')
    old = pd.read_csv(root.parent/'normal_deploy/eval/11/baseline/summary.csv').set_index('opponent')
    old = old.loc[same_seed.index]
    np.testing.assert_allclose(old.pool_nash, same_seed.baseline, atol=1e-9)
    offset = (same_seed.baseline-same_seed.exact_nash).mean()
    points = [
        ('完整博弈 Nash', 0., 0.),
        ('池内固定 Nash', same_seed.baseline_risk.mean(), offset),
        ('原版 DACE', old.risk.mean(), offset+old.gain.mean()),
        ('安全 Actor 原型（σ = 0）', same_seed.mean_risk.mean(), offset+same_seed.gain.mean()),
    ]
    pd.DataFrame(points, columns=['method','risk','gain_vs_exact']).to_csv(root/'points.csv', index=False)
    fig, ax = plt.subplots(figsize=(8,4.7), layout='constrained')
    for label, x, y in points:
        ax.scatter(x, y, s=85, label=label)
    ax.set(title='Leduc 四类固定对手 · 种子 11', xlabel='平均单局可利用度',
           ylabel='相对完整博弈 Nash 的期望收益增量', xlim=(-.005,.09), ylim=(-.006,.085))
    ax.legend(loc='upper left')
    for ext in ('svg','png'):
        fig.savefig(root/f'frontier.{ext}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    report(Path('outputs/safe_actor_probe'))
