"""Supervise just the current paired experiment, exiting after the configured final update or a stop request."""

import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request

from training import h200_judge
from training.reward_version import PREFIX, FIRST, LAST
from training.joint import BASE, ROLES, SSH, D

STOP = D / "STOP_SUPERVISOR"


def note(message):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, flush=True)


def commands():
    text = subprocess.check_output(["ps", "-A", "-o", "pid=,args="], text=True)
    return [
        int(s.split()[0])
        for s in text.splitlines()
        if s.strip().endswith(" -m training.joint")
    ]


def ssh(cmd, argv=SSH, timeout=40):
    return subprocess.check_output(
        argv + [cmd], timeout=timeout, text=True, stderr=subprocess.DEVNULL
    ).strip()


def next_step(root=D):
    return next(
        (
            i
            for i in range(FIRST, LAST + 1)
            if not (root / f"step-{i:02d}" / "logged").exists()
        ),
        LAST + 1,
    )


def verify(n):
    if not n:
        return
    folder = D / f"step-{n:02d}"
    checks = [
        hashlib.sha256((folder / f"{r}.pt").read_bytes()).hexdigest() for r in ROLES
    ]
    actual = ssh(f"cd {BASE}/{PREFIX}{n} && sha256sum generator.pt predictor.pt")
    if [x.split()[0] for x in actual.splitlines()] != checks:
        raise ValueError("checkpoint mismatch")


def judge_online():
    try:
        with urllib.request.urlopen(
            "http://127.0.0.1:18767/v1/models", timeout=8
        ) as res:
            return any(r["id"] == "Qwen/Qwen3.6-27B" for r in json.load(res)["data"])
    except (OSError, ValueError, KeyError):
        return False


def repair_judge():
    rt = shlex.split(os.environ["RTX_SSH"])
    state = ssh(
        """cd /workspace/enron || exit 1
    if curl -fsS --max-time 8 http://127.0.0.1:18767/v1/models | grep -q Qwen3.6-27B; then echo healthy
    elif ! kill -0 $(cat judge.pid) 2>/dev/null && [ -x /venv/main/bin/vllm ] && [ -s serve_high.sh ] && [ -d weights ] && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
        nohup bash serve_high.sh >>high.log 2>&1 </dev/null & echo $! >judge.pid; echo relaunched
    else echo busy;fi""",
        rt,
    )
    if state == "healthy" and not judge_online():
        if (
            subprocess.run(
                ["lsof", "-nP", "-iTCP:18767", "-sTCP:LISTEN"],
                stdout=subprocess.DEVNULL,
            ).returncode
            == 1
        ):
            subprocess.Popen(
                rt[:1]
                + [
                    "-o",
                    "ExitOnForwardFailure=yes",
                    "-o",
                    "ServerAliveInterval=15",
                    "-o",
                    "ServerAliveCountMax=4",
                    "-N",
                    "-L",
                    "127.0.0.1:18767:127.0.0.1:18767",
                ]
                + rt[1:],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            note("Restoring local judge tunnel")
    if state == "relaunched":
        note("Relaunched frozen judge on existing instance")


def remote_status(n):
    return json.loads(
        ssh(f"""python3 - {n} <<'PYREMOTE'
import sys,json,time
from pathlib import Path
n=sys.argv[1]
base=Path('/dev/shm/{PREFIX}'+n)
running=[]
for proc in Path('/proc').glob('[0-9]*'):
    try:
        args=(proc/'cmdline').read_bytes().split(b'\\x00')
        if len(args)<2 or not args[1].endswith((b'/joint_worker.py',b'/joint_train.py')):continue
        d=(proc/'cwd').resolve().relative_to('/dev/shm')
        if d.parts[0] in ['{PREFIX}'+n,'{PREFIX}'+n+'-val']:running.append([str(d),args[1].decode().split('/')[-1]])
    except (ValueError,OSError):pass
print(json.dumps(dict(running=running, published=Path('{BASE}/{PREFIX}'+n).is_dir(),
    training_started=(base/'predictor/train.log').exists() or (base/'generator/train.log').exists(),
    live=[p.stem for p in (base/'stream').glob('predictor*.json') if time.time()-p.stat().st_mtime<150],
    events=sum(1 for p in (base/'stream/results').glob('*.json')),
    gpu_ready=Path('/dev/shm/enron-qwen/config.json').exists())))
PYREMOTE""")
    )


def repair_partial(n, folder):
    # Only called when all workers and the controller have exited. Keep complete
    # prompts, and remove partial scores before generating a fresh set of draws.
    cmd = f"""cd /dev/shm/{PREFIX}{n} || exit 0
    python3 - <<'PYREMOTE'
import json
from pathlib import Path
root=Path('stream')
missing=[]
for f in (root/'claimed').glob('*.json'):
    k=f.stem.split('-',1)[1]
    if not all((root/'results'/f'{{k}}-c{{i}}.json').exists() for i in range(json.loads(f.read_text()).get('controls',0))) or not (Path('predictor')/(k+'.pt')).exists() or not all((root/'results'/f'{{k}}-{{i}}.json').exists() for i in range(32)) or (json.loads(f.read_text())['selected'] and not all((root/'results'/f'{{k}}-{{i}}.json').exists() for i in ['base','plus'])):
        missing.append(k)
print(json.dumps(missing))
PYREMOTE"""
    missing = set(json.loads(ssh(cmd) or "[]"))
    if not missing:
        return
    committed = (
        {json.loads(x)["id"] for x in (folder / "rows.jsonl").read_text().splitlines()}
        if (folder / "rows.jsonl").exists()
        else set()
    )
    if committed & missing:
        raise ValueError("missing committed replay")
    assert all(len(k) == 64 and k.isalnum() for k in missing)
    ledger = folder / "judgments.jsonl"
    if ledger.exists():
        backup = folder / f"judgments-{time.time_ns()}.bak"
        backup.write_bytes(ledger.read_bytes())
        kept = [
            s
            for s in backup.read_text().splitlines()
            if json.loads(s)[0].split("-")[0] not in missing
        ]
        temp = ledger.with_suffix(".tmp")
        temp.write_text("".join(s + "\n" for s in kept))
        temp.replace(ledger)
    ssh(
        f'cd /dev/shm/{PREFIX}{n}/stream || exit 1; mkdir -p interrupted; for k in {" ".join(missing)}; do for f in results/$k-*.json claimed/*-$k.json;do if test -f "$f";then mv "$f" interrupted/;fi;done;done'
    )
    note(f"Requeued {len(missing)} interrupted prompts")


def recover(n, state):
    if commands() or STOP.exists() or not state["gpu_ready"]:
        return False
    if any(role == "joint_train.py" for _, role in state["running"]):
        return False
    if state["running"]:
        # Stop just the orphaned paired worker processes at their next safe boundary.
        for d, role in state["running"]:
            if (
                d.split("/")[-1] in ("generator", "predictor", "predictor-second")
                or d.split("/")[-1].startswith("preselect-")
            ) and role == "joint_worker.py":
                ssh("touch /dev/shm/" + shlex.quote(d) + "/stop")
        return False
    if h200_judge.ACTIVE:
        h200_judge.stop(lambda cmd: ssh(cmd, timeout=150))
    verify(n - 1)
    folder = D / f"step-{n:02d}"
    if state["published"]:
        verify(n)
    if not state["published"]:
        repair_partial(n, folder)
    if next_step() != n or commands() or STOP.exists():
        return False
    env = dict(os.environ, PYTHONPATH="data/.wandb-lib:.")
    with (D / "run.log").open("a") as f:
        p = subprocess.Popen(
            [sys.executable, "-u", "-m", "training.joint"],
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    note(f"Relaunched controller PID {p.pid} for update {n}")
    return True


def main():
    with (D / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = None
        last = None
        changed = time.monotonic()
        misses = attempts = badjudge = 0
        while not STOP.exists():
            try:
                n = next_step()
                if (D / "STOP_AFTER_STEP").exists() and not commands():
                    return
                if n == LAST + 1:
                    verify(LAST)
                    note(
                        f"Through step {LAST} logged and final checkpoint verified. Exiting."
                    )
                    return
                if n != prior:
                    verify(n - 1)
                    attempts = 0
                    note(f"Watching update {n}; previous checkpoint pair verified")
                    prior = n
                procs = commands()
                state = remote_status(n)
                online = h200_judge.available() if h200_judge.ACTIVE else judge_online()
                badjudge = 0 if online else badjudge + 1
                if badjudge >= 2 and not h200_judge.ACTIVE:
                    repair_judge()
                folder = D / f"step-{n:02d}"
                files = [
                    folder / f
                    for f in (
                        "rows.jsonl",
                        "judgments.jsonl",
                        "metrics.json",
                        "validation-rows.jsonl",
                        "validation.json",
                    )
                ]
                marker = (
                    n,
                    state["events"],
                    tuple(p.stat().st_size if p.exists() else 0 for p in files),
                )
                if marker != last:
                    last = marker
                    changed = time.monotonic()
                idle = int(time.monotonic() - changed)
                misses = 0 if procs else misses + 1
                note(
                    f"update={n} controller={procs} judge={online} remote={state['running']} events={state['events']} unchanged_s={idle}"
                )
                if misses >= 2 and (online or h200_judge.ACTIVE) and attempts < 3:
                    if recover(n, state):
                        attempts += 1
                        misses = 0
                elif misses >= 2 and attempts >= 3:
                    note("Retry limit reached; needs inspection")
                    return
                elif (
                    len(procs) == 1
                    and idle > 360
                    and not state["training_started"]
                    and not state["published"]
                    and not any(r == "joint_train.py" for _, r in state["running"])
                    and (folder / "judgments.jsonl").exists()
                    and len(state["live"]) < (1 if h200_judge.ACTIVE else 2)
                    and not (folder / "metrics.json").exists()
                ):
                    # A continuous worker has disappeared during collection.
                    if commands() == procs and not STOP.exists():
                        import signal

                        note(
                            "Worker missing and no new results for over 6 minutes; draining controller"
                        )
                        os.kill(procs[0], signal.SIGTERM)
            except Exception as e:
                note("Health check failed: " + type(e).__name__)
            time.sleep(45)
        note("Stop requested. Exiting without changing the run.")


if __name__ == "__main__":
    main()
