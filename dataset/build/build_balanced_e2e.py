"""Build a matched 42 + 42 subset without changing any source record (requires SciPy)."""

import json
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

DATA = Path(__file__).resolve().parents[1] / "e2e"


def stratum(row):
    return row["expected_route"], row["difficulty"]


def build():
    lines = (DATA / "e2e_240.jsonl").read_text(encoding="utf-8").splitlines()
    records = {row["sample_id"]: row for row in map(json.loads, lines)}
    changed = [r for r in records.values() if "changed" in r["category"]]
    quotas = Counter(map(stratum, changed))
    domains = Counter(r["domain"] for r in changed)
    candidates = [
        r
        for r in records.values()
        if "changed" not in r["category"]
        and stratum(r) in quotas
        and r["domain"] in domains
    ]
    # Binary selection plus one absolute deviation variable per domain.
    n, k = len(candidates), len(domains)
    constraints = []
    for key, count in quotas.items():
        mask = [stratum(r) == key for r in candidates]
        constraints.append(LinearConstraint(mask + [0] * k, count, count))
    for j, (domain, count) in enumerate(domains.items()):
        mask = [int(r["domain"] == domain) for r in candidates]
        slack = [-int(i == j) for i in range(k)]
        for sign in (1, -1):
            constraints.append(
                LinearConstraint(
                    [sign * x for x in mask] + slack, -np.inf, sign * count
                )
            )
    # Break ties without looking at labels, system outputs or grades.
    rng = Random(42)
    result = milp(
        c=[rng.random() / n for _ in candidates] + [1] * k,
        integrality=1,
        bounds=Bounds(0, [1] * n + [len(changed)] * k),
        constraints=constraints,
    )
    if not result.success:
        raise ValueError(result.message)
    controls = [r for i, r in enumerate(candidates) if result.x[i] > 0.5]
    assert Counter(map(stratum, controls)) == quotas
    selected = changed + controls
    assert len(changed) == len(controls) == 42
    assert len({(r["question"], r["as_of_date"]) for r in selected}) == 84
    ids = {r["sample_id"] for r in selected}
    subset = [line for line in lines if json.loads(line)["sample_id"] in ids]
    assert len(subset) == 84
    (DATA / "e2e_balanced_84.jsonl").write_bytes(("\n".join(subset) + "\n").encode())
    for group in (changed, controls):
        print(len(group), Counter(r["domain"] for r in group))


if __name__ == "__main__":
    build()
