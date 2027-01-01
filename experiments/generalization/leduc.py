"""Independent replication using the original Leduc trainers and frozen scoring."""

from pathlib import Path
from experiments.conditional import run
from experiments.conditional.expand import train

ARMS = ["switch", "dual", "fixed_equal", "nash", "psd"]


def protocol(smoke):
    spec = run.protocol(smoke)
    spec.update(
        seeds=[9971] if smoke else list(range(1601, 1606)),
        repeats=1,
        arms=ARMS,
        controls=ARMS + ["sp-lp"],
        online_controls=ARMS + ["sp"],
        paired_whole=["switch"],
        online_modes=["lp", "same-start", "static"],
        horizons=[4, 8, 16, 32, 64],
        switch_design={
            "switch": ["own", "dual"],
            "dual": ["own", "dual"],
            "fixed_equal": ["fixed", "equal"],
        },
        budgets={"fixed": [0.50, 0.25, 0.25]},
    )
    return spec


def execute(root, spec, name, seed, trial):
    if name in ARMS:
        population = train(root, spec, name, seed, trial)
        routed = name in ("switch", "fixed_equal")
        expected = "lookup" if routed else "mlp"
        if any(a.kind != expected for a in population.P[-spec["blocks"] :]):
            raise RuntimeError(
                f"Unexpected actor representation for {name}, expected {expected}"
            )
    else:
        run.execute(root, spec, name, seed, trial)


def main():
    args = run.arguments()
    spec = protocol(args.smoke)
    root = Path("outputs_generalization") / ("leduc_check" if args.smoke else "leduc")
    graph = {("warm", s, 0): [] for s in spec["seeds"]}
    for s in spec["seeds"]:
        graph["sp", s, 0] = []
        for a in ARMS:
            graph[a, s, 0] = [("warm", s, 0)]
        graph["evaluate", s, 0] = [(a, s, 0) for a in ARMS + ["sp"]]
        graph["online", s, 0] = [("evaluate", s, 0)]
    run.dispatch(args, root, spec, graph, execute, "experiments.generalization.leduc")


if __name__ == "__main__":
    main()
