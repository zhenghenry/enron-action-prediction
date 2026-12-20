"""Send only allowlisted numerical trial metrics and configuration to W&B."""

import os
import re
import time
from pathlib import Path

import requests

PROJECT = "enron-action-prediction"


def key():
    return re.search(
        r"""(?m)^\s*(?:export\s+)?WANDB_API_KEY\s*=\s*['"]?([^'"\s#]+)""",
        (Path.home() / ".env").read_text(),
    )[1]


def gql(query, **variables):
    response = requests.post(
        "https://api.wandb.ai/graphql",
        json={"query": query, "variables": variables},
        auth=("api", key()),
        timeout=22,
    )
    if response.status_code != 400:
        response.raise_for_status()
    data = response.json()
    if data.get("errors"):
        raise RuntimeError([x["message"][:140] for x in data["errors"]])
    return data["data"]


def metrics(path, step=1):
    import json
    from statistics import mean

    def read(name):
        return json.loads((path / name).read_text())

    measured = read("metrics.json")
    result = {
        k: v
        for k, v in measured.items()
        if k.startswith(("teacher/", "mismatch/", "ripo/", "train/", "replay/"))
        and isinstance(v, (float, int))
    }
    rows = read("reward.json")
    assert len(rows) % 4 == 0
    groups = [rows[i : i + 4] for i in range(0, len(rows), 4)]
    valid = [g for g in groups if all(r["reward"] is not None for r in g)]
    active = [g for g in valid if len({r["reward"]["generator"] for r in g}) > 1]
    complete = [r for g in valid for r in g]
    result.update(
        {
            "train/groups": len(groups),
            "train/valid_groups": len(valid),
            "train/groups_with_signal": len(active),
            "train/rollouts": len(rows),
            "predictor/reward": mean(r["reward"]["student"] for r in complete),
            "predictor/teacher_forced_nll": mean(-mean(r["logp"]) for r in complete),
            "teacher/reward": mean(r["reward"]["generator"] for r in complete),
            "teacher/prefill_delta": mean(
                r["reward"]["prefill_delta"] for r in complete
            ),
            "teacher/selected_count": mean(
                r["reward"]["selected_count"] for r in complete
            ),
            "teacher/context_penalty": mean(r["reward"]["penalty"] for r in complete),
            "train/optimizer_step": step,
        }
    )
    return result


def log_step(run, path, step=1):
    values = metrics(path, step)
    run.log(values, step=values["train/optimizer_step"])
    return values


if __name__ == "__main__":
    import json
    from hashlib import sha256

    path = Path("data/train-step").resolve()
    entity = gql("query {viewer {entity}}")["viewer"]["entity"]
    project = gql(
        "query($e:String!,$p:String!){project(name:$p,entityName:$e){access}}",
        e=entity,
        p=PROJECT,
    )["project"]
    if project["access"] != "PRIVATE":
        raise RuntimeError("Expected PRIVATE project")
    os.environ["WANDB_API_KEY"] = key()
    os.environ["WANDB_BASE_URL"] = "https://api.wandb.ai"
    import wandb

    settings = wandb.Settings(
        console="off",
        disable_code=True,
        disable_git=True,
        disable_job_creation=True,
        x_disable_meta=True,
        x_disable_stats=True,
        x_disable_machine_info=True,
    )
    identifier = "step-" + sha256((path / "step.pt").read_bytes()).hexdigest()[:12]
    with wandb.init(
        entity=entity,
        project=PROJECT,
        id=identifier,
        resume="allow",
        name="generator-pissa-muon-smoke-01",
        job_type="training-smoke",
        dir=str(path),
        settings=settings,
        config={
            "model": "Qwen3.6-35B-A3B",
            "judge": "Qwen3.6-27B",
            "role": "generator",
            "training": "single update, frozen predictor and judge",
            "adapter": "PiSSA",
            "rank": 16,
            "layer": 39,
            "optimizer": "Muon",
            "lr": 0.001,
            "group_size": 4,
            "grpo_std_norm": False,
            "topk_log_probs": 128,
            "top_k": 20,
            "router_replay": "R3",
            "ripo_mask_delta": 0.05,
            "seed": 42,
            "reconstructed_metrics": True,
        },
    ) as run:
        if not run.resumed:
            values = log_step(run, path)
        print(run.url, flush=True)
        (path / "wandb-url.txt").write_text(run.url)
    expected = metrics(path)
    for delay in (0, 1, 2, 4, 8, 16):
        time.sleep(delay)
        saved = wandb.Api().run(f"{entity}/{PROJECT}/{identifier}")
        summary = saved.summary._json_dict
        if all(k in summary and abs(summary[k] - v) < 1e-6 for k, v in expected.items()):
            break
    else:
        raise RuntimeError("W&B run summary differs from local step metrics")
    print(json.dumps(expected, indent=2))
