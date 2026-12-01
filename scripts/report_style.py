"""Matplotlib settings shared by the experiment figures."""
from cycler import cycler


REPORT_STYLE = {
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#151515',
    'axes.linewidth': 1,
    'axes.axisbelow': True,
    'axes.grid': True,
    'axes.grid.axis': 'both',
    'grid.color': '#dce0e4',
    'grid.linewidth': .8,
    'grid.alpha': .85,
    'axes.titleweight': 'bold',
    'axes.titlesize': 16,
    'axes.titlepad': 9,
    'axes.labelsize': 11,
    'font.family': ['DejaVu Sans', 'Noto Sans CJK SC'],
    'axes.prop_cycle': cycler(color=[
        '#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#d62728',
        '#8c564b', '#17becf', '#e377c2', '#7f7f7f', '#bcbd22',
    ]),
    'lines.linewidth': 2.1,
    'legend.frameon': True,
    'legend.facecolor': 'white',
    'legend.edgecolor': '#cccccc',
    'legend.framealpha': .94,
}
