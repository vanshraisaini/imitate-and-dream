"""Merge collect_policy_data.py files into one file with as many successful as failed episodes.

Keeps every episode of the rarer outcome and an equal number of the other, chosen at random
(seeded), then writes them as demo_0..demo_{N-1} in start-seed order. Episodes are copied whole,
with their attributes (success, success_step, start_seed, noise_seed), so the output is read by
EncoderWMDataset exactly like a collector file. The output's collection_config is the first
input's, plus a "balanced_from" record of the inputs and the selection.

python -m scripts.datasets.balance_policy_data \
    --inputs datasets/policy/dinov2_raw/square_policy_dinov2_s*.hdf5 \
    --output datasets/policy/square_policy_s1000_dinov2_balanced.hdf5
"""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", nargs="+", required=True, type=Path, help="collect_policy_data.py outputs")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", type=int, default=0, help="RNG seed for choosing which episodes to keep")
    p.add_argument("--per-outcome", type=int, default=None,
                   help="episodes per outcome (default: all of the rarer outcome)")
    return p.parse_args(argv)


def list_episodes(paths):
    """[(path, name, success, start_seed)] over all complete input files."""
    episodes = []
    for path in paths:
        with h5py.File(path, "r") as f:
            if not f.attrs.get("collection_complete", False):
                raise ValueError(f"{path} is not a complete collection")
            for name, group in f["data"].items():
                episodes.append((path, name, bool(group.attrs["success"]), int(group.attrs["start_seed"])))
    seeds = [e[3] for e in episodes]
    if len(set(seeds)) != len(seeds):
        raise ValueError("the inputs share start seeds; collect them with disjoint --start-seed ranges")
    return episodes


def select(episodes, per_outcome=None, seed=0):
    """Every episode of the rarer outcome (or per_outcome of each), the same number of the other."""
    succ = [e for e in episodes if e[2]]
    fail = [e for e in episodes if not e[2]]
    n = min(len(succ), len(fail)) if per_outcome is None else per_outcome
    if n < 1 or n > min(len(succ), len(fail)):
        raise ValueError(f"cannot take {n} per outcome from {len(succ)} successes and {len(fail)} failures")
    rng = np.random.default_rng(seed)
    pick = lambda xs: [xs[i] for i in sorted(rng.choice(len(xs), n, replace=False))]
    return sorted(pick(succ) + pick(fail), key=lambda e: e[3])


def write(chosen, inputs, output, seed):
    output = Path(output)
    partial = output.with_name(output.name + ".part")
    if output.exists() or partial.exists():
        raise FileExistsError(f"Refusing to overwrite {output} or {partial}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(inputs[0], "r") as first:
        config = json.loads(first.attrs["collection_config"])
        env_args = first["data"].attrs["env_args"]
    config["balanced_from"] = {
        "inputs": [str(Path(p).resolve()) for p in inputs], "seed": seed,
        "episodes": [{"file": str(Path(p).name), "name": n, "start_seed": s, "success": ok}
                     for p, n, ok, s in chosen],
    }
    total = n_success = 0
    with h5py.File(partial, "x") as out:
        out.attrs["collection_complete"] = False
        out.attrs["schema_version"] = 1
        out.attrs["collection_config"] = json.dumps(config)
        data = out.create_group("data")
        data.attrs["env_args"] = env_args
        handles = {}
        try:
            for i, (path, name, ok, _) in enumerate(chosen):
                if path not in handles:
                    handles[path] = h5py.File(path, "r")
                src = handles[path]["data"][name]
                handles[path].copy(src, data, name=f"demo_{i}")
                total += int(src.attrs["num_samples"])
                n_success += ok
        finally:
            for h in handles.values():
                h.close()
        data.attrs["total"] = total
        data.attrs["num_success"] = n_success
        out.attrs.modify("collection_complete", True)
    os.link(partial, output)
    partial.unlink()
    return n_success, len(chosen) - n_success, total


def main(argv=None):
    args = parse_args(argv)
    episodes = list_episodes(args.inputs)
    n_succ = sum(e[2] for e in episodes)
    print(f"{len(episodes)} episodes in {len(args.inputs)} file(s): {n_succ} success, {len(episodes) - n_succ} fail")
    chosen = select(episodes, args.per_outcome, args.seed)
    s, f, total = write(chosen, args.inputs, args.output, args.seed)
    print(f"Saved {args.output}: {s} success + {f} fail episodes, {total} transitions")


if __name__ == "__main__":
    main()
