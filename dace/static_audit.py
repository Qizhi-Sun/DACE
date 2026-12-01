"""Sampled best-response audits of frozen episode-level mixtures in Markov games."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from dace.engine import load_policy, play, save_policy
from dace.experiment import json_file, lock, stream
from dace.lp import nash
from dace.ppo import train_br


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _profile_identity(P, Q, folder):
    # The content of the immutable actor matters even when a display id is reused.
    groups = []
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "policy.pt"
        for group in (P, Q):
            checksums = []
            for policy in group:
                save_policy(policy, path)
                checksums.append(_digest(path))
            groups.append(checksums)
    return groups


def _episodes(game, P, x, Q, y, count, seed):
    """One independently chosen actor per seat per episode. Return A's normalized reward."""
    a_rng = np.random.default_rng(stream(seed, "select_a"))
    b_rng = np.random.default_rng(stream(seed, "select_b"))
    a_indices = a_rng.choice(len(P), p=x, size=count)
    b_indices = b_rng.choice(len(Q), p=y, size=count)
    seeds = np.random.default_rng(stream(seed, "play")).integers(2**63, size=count, dtype=np.uint64)
    returns = np.asarray([play(game, P[a], Q[b], int(s))[1]
                          for a, b, s in zip(a_indices, b_indices, seeds)], dtype=np.float64)
    return dict(values=returns, seeds=seeds, a_indices=a_indices, b_indices=b_indices)


def _candidate(game, pool, weights, player, steps, train_seed, cfg, folder, index):
    path = folder / f"player_{player}_seed_{index}.pt"
    commit = path.with_suffix(".json")
    if commit.exists():
        record = json.loads(commit.read_text())
        if _digest(path) != record["sha256"]:
            raise ValueError(f"Static audit policy checksum failed at {path}")
        return load_policy(path), record
    policy_id = f"static_audit.s{train_seed}.p{player}"
    policy, stats = train_br(game, pool, weights, player, steps, train_seed, cfg, policy_id)
    save_policy(policy, path)
    record = dict(policy_id=policy_id, seed=train_seed, sha256=_digest(path), stats=stats)
    json_file(commit, record)
    return policy, record


def _response(game, P, x, Q, y, player, steps, repeats, count, cfg, seed, folder):
    pool, weights = (Q, y) if player == 0 else (P, x)
    policies, records, scores = [], [], []
    for k in range(repeats):
        train_seed = stream(seed, "br_train", player, k)
        policy, record = _candidate(game, pool, weights, player, steps, train_seed, cfg, folder, k)
        policies.append(policy)
        records.append(record)
        if repeats > 1:
            # Validation draw is shared by candidates in one seat. Reporting draws are disjoint.
            args = ([policy], [1.], Q, y) if player == 0 else (P, x, [policy], [1.])
            score = _episodes(game, *args, count, stream(seed, "selection", player))["values"].mean()
            scores.append(float(score))
    chosen = 0
    if scores:
        chosen = int(np.argmax(scores) if player == 0 else np.argmin(scores))
    result = dict(selected_policy=records[chosen]["policy_id"], selection_scores=scores,
                  training_steps=sum(r["stats"]["actual_steps"] for r in records),
                  training_seconds=sum(r["stats"]["elapsed_seconds"] for r in records),
                  env_steps=sum(r["stats"]["env_steps"] for r in records))
    return policies[chosen], result


def static_sampled(game, P, Q, M, ref, cfg, seed, run, version):
    """Estimate NashConv and reference-relative shortfall using independent PPO responses.

    All statistics use A's normalized payoff. For exact expectation the gap between
    the two discovered responses lower-bounds NashConv. The Monte Carlo point
    estimate has sampling error and retains its sign.
    """
    run = Path(run)
    steps = int(cfg.get("static_audit_steps", cfg.get("audit_steps", 100000)))
    repeats = int(cfg.get("static_audit_seeds", cfg.get("audit_seeds", 3)))
    count = int(cfg.get("static_audit_eval_episodes", cfg.get("audit_eval_episodes", 2048)))
    if min(steps, repeats, count) < 1:
        raise ValueError("audit steps, seed count and held-out episodes must be positive")
    M = np.asarray(M, dtype=np.float64)
    if M.shape != (len(P), len(Q)) or not np.isfinite(ref):
        raise ValueError("inconsistent static audit profile or reference")
    x, y, _ = nash(M)
    base = run / "static_audit" / f"{int(version):04d}"
    base.mkdir(parents=True, exist_ok=True)
    signature = dict(schema=1, game=str(game.game), normalization=game.scale, matrix=M.tolist(),
                     profiles=_profile_identity(P, Q, base), x=x.tolist(), y=y.tolist(),
                     ref=float(ref), seed=int(seed), version=int(version), steps=steps,
                     repeats=repeats, count=count, device=cfg.get("device"), ppo=cfg.get("ppo", {}))
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    folder = base / fingerprint
    with lock(folder / ".lock"):
        result_path = folder / "metrics.json"
        data_path = folder / "heldout.npz"
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if _digest(data_path) != result["static_heldout_sha256"]:
                raise ValueError(f"Static audit sample checksum failed at {data_path}")
            return result
        json_file(folder / "profile.json", signature)
        audit_seed = stream(seed, "static_sampled", version)
        selected_a, record_a = _response(game, P, x, Q, y, 0, steps, repeats, count, cfg, audit_seed, folder)
        selected_b, record_b = _response(game, P, x, Q, y, 1, steps, repeats, count, cfg, audit_seed, folder)
        profiles = {
            "profile": (P, x, Q, y),
            "response_a": ([selected_a], [1.], Q, y),
            "response_b": (P, x, [selected_b], [1.]),
        }
        samples, mean, se = {}, {}, {}
        for tag, profile in profiles.items():
            sample = _episodes(game, *profile, count, stream(audit_seed, "heldout", tag))
            values = sample.pop("values")
            samples[tag] = values
            samples.update({f"{tag}_{k}": v for k, v in sample.items()})
            mean[tag] = float(values.mean())
            se[tag] = float(values.std(ddof=1) / np.sqrt(count)) if count > 1 else None
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            np.savez_compressed(tmp, **samples)
        os.replace(tmp.name, data_path)
        json_file(folder / "selection.json", dict(player_a=record_a, player_b=record_b))
        result = dict(
            static_estimator="sampled_ppo_best_responses",
            sampled_nash_conv_lower_estimate=mean["response_a"] - mean["response_b"],
            sampled_nash_conv_standard_error=(float(np.hypot(se["response_a"], se["response_b"]))
                                              if count > 1 else None),
            reference_relative_shortfall_estimate=float(ref) - mean["response_b"],
            reference_relative_shortfall_standard_error=se["response_b"],
            sampled_profile_return=mean["profile"], worst_response_return=mean["response_b"],
            a_response_return=mean["response_a"], a_deviation_gain=mean["response_a"]-mean["profile"],
            b_deviation_gain=mean["profile"]-mean["response_b"],
            static_training_steps=record_a["training_steps"] + record_b["training_steps"],
            static_response_seeds_per_seat=repeats,
            static_training_env_steps=record_a["env_steps"] + record_b["env_steps"],
            static_training_seconds=record_a["training_seconds"] + record_b["training_seconds"],
            static_heldout_episodes=3*count, static_heldout_episodes_per_profile=count,
            static_selection_episodes=2*repeats*count if repeats > 1 else 0,
            static_a_selected_policy=record_a["selected_policy"], static_b_selected_policy=record_b["selected_policy"],
            static_heldout_path=str(data_path.relative_to(run)), static_heldout_sha256=_digest(data_path),
        )
        json_file(result_path, result)
        return result
