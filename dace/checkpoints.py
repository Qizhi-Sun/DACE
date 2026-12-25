"""Immutable population assets, atomic checkpoints, and reconstruction of derived logs."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import numpy as np

from dace.engine import load_policy, save_policy
from dace.lp import relative_floor
from dace.experiment import file_hash, json_file, write_text


def read(path):
    return json.loads(path.read_text())


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def population_checkpoints(run):
    return [read(p) for p in sorted((Path(run) / "checkpoints").glob("*.json"))]


def version_path(version, suffix):
    return f"{int(version):04d}.{suffix}"


def latest(run):
    checkpoints = sorted((Path(run) / "checkpoints").glob("*.json"))
    return read(checkpoints[-1]) if checkpoints else None


def load_actors(run, snap, names):
    assets = {}
    for key in names:
        record = snap["registry"][key]
        # Older Windows manifests contain relative paths with backslashes.
        path = run / record["path"].replace("\\", "/")
        if file_hash(path) != record["sha256"]:
            raise ValueError(f"policy checksum differs for {path}")
        policy = load_policy(path)
        if policy.policy_id != key:
            raise ValueError(f"policy identity differs for {path}")
        assets[key] = policy
    return [assets[i] for i in names]


def groups(run, snap):
    return tuple(load_actors(run, snap, snap[key]) for key in ("P", "Q", "T"))


def deployment_inputs(run, snap):
    """Read the frozen own actors and matrix only. No opponent checkpoints or target table."""
    actors = load_actors(run, snap, snap['P'])
    with np.load(run / snap['matrices'], allow_pickle=False) as data:
        for side in ('P', 'Q'):
            hashes = [snap['registry'][i]['sha256'] for i in snap[side]]
            if (data[side + '_ids'].tolist() != snap[side]
                    or data[side + '_hashes'].tolist() != hashes):
                raise ValueError("Deployment matrix does not match the ordered population")
        M = data['M']
    if M.shape != (len(actors), len(snap['Q'])):
        raise ValueError("Invalid deployment matrix dimensions")
    if not np.allclose(relative_floor(M, snap['anchor'], 0.), snap['baseline'], atol=1e-10, rtol=0):
        raise ValueError("Deployment matrix disagrees with the frozen baseline")
    return actors, M


def load_population(run, version=None):
    run = Path(run)
    snap = latest(run) if version is None else read(run / "checkpoints" / version_path(version, "json"))
    if not snap:
        raise FileNotFoundError(f"no committed population checkpoint in {run}")
    P, Q, T = groups(run, snap)
    with np.load(run / snap["matrices"], allow_pickle=False) as data:
        M, R = data["M"], data["R"]
    return P, Q, T, M, R, snap["v_ref"]


def register(run, registry, policies):
    for policy in policies:
        key = policy.policy_id
        if key in registry:
            continue
        # The id may contain path separators from externally generated target names.
        rel = Path("policies") / (fingerprint(key) + ".pt")
        (run / rel).parent.mkdir(parents=True, exist_ok=True)
        save_policy(policy, run / rel)
        registry[key] = {"path": rel.as_posix(), "sha256": file_hash(run / rel)}


def append_column(tables, registry, name, result, count):
    """Keep exactly the screened sample and identity when a probe is admitted."""
    tables['Q_ids'] = np.append(tables['Q_ids'], name)
    tables['Q_hashes'] = np.append(tables['Q_hashes'], registry[name]['sha256'])
    values = (result.column, result.variance, np.full(len(result.column), count), result.seeds)
    for key, column in zip(('M', 'M_var', 'M_count', 'M_seed'), values):
        tables[key] = np.column_stack((tables[key], column))


def save_matrices(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez_compressed(f, **data)
    os.replace(f.name, path)


def publish(run):
    """Rebuild derived files from atomic checkpoint commits after interrupted writes."""
    snapshots = population_checkpoints(run)
    if not snapshots:
        return
    last = snapshots[-1]
    json_file(run / "population_state.json", last)
    json_file(run / "policy_registry.json", last["registry"])
    logs = (event for s in snapshots for event in s["oracle_events"])
    write_text(run / "oracle_log.jsonl", "".join(json.dumps(e, allow_nan=False) + "\n" for e in logs))
    csv_out = io.StringIO()
    fields = ["version", "stage", "block", "target", "epsilon", "floor", "value",
              "solver_status", "solver_message", "min_slack", "dual_gap", "mu_l1"]
    writer = csv.DictWriter(csv_out, fieldnames=fields)
    writer.writeheader()
    for s in snapshots:
        for row in s["frontiers"]:
            writer.writerow(dict(version=s["version"], stage=s["stage"], block=s["block"], **row))
    write_text(run / "training_frontier.csv", csv_out.getvalue())


def _copy_asset(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        # Both manifests point to immutable files, usually on the same filesystem.
        try:
            os.link(src, dest)
        except OSError:
            with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
                with src.open("rb") as source:
                    shutil.copyfileobj(source, f)
            os.replace(f.name, dest)


def import_warm(cache, run, reference, source):
    last = latest(run)
    cursor = last["version"] if last else -1
    for snap in population_checkpoints(cache):
        if snap["version"] <= cursor:
            continue
        for asset in snap["registry"].values():
            _copy_asset(cache / asset["path"], run / asset["path"])
        rel = snap["matrices"]
        _copy_asset(cache / rel, run / rel)
        snap.update(v_ref=reference, reference_source=source)
        json_file(run / "checkpoints" / version_path(snap["version"], "json"), snap)
    publish(run)
