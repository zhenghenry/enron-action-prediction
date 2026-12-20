# Qwen native-context pilot and veRL v0.10.0 experiment

## Serving

Use [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#best-practices) for generation and prediction, and a separate frozen [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B#best-practices) for judgment. The vLLM launch scripts use local weights and a 262,144-token limit including output. No YaRN extension. The 35B server uses the qwen3 reasoning parser. Keep the API on loopback and use SSH forwarding. Both scripts assume the existing Vast images and paths. The policy checkpoint in /dev/shm is volatile. The judge checkpoint is on the rental's local disk.

| Role | Thinking | Temperature | Top p | Sampling k | Min p | Presence | Repetition | Output cap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generator | off | 0.7 | 0.8 | 20 | 0 | 1.5 | 1 | 256 |
| Predictor | on | 1 | 0.95 | 20 | 0 | 1.5 | 1 | 32,768 |
| Judge | off | 0.7 | 0.8 | 20 | 0 | 1.5 | 1 | 1,024 |

All three calls request JSON and use seed 42. The predictor's reasoning field is checked and discarded. The judge gets the predictor's actual situation, selected emails, final actions and observed reply. Score the same structured reference using a fixed empty reasoning section in both prefill passes. This diagnostic isolates the change in reference likelihood under the different evidence. It does not marginalize over predicted reasoning.

The native run uses data/archive/native, separate from the older 8K outputs. Generator inputs include all eligible stored excerpts, split recursively only if they exceed the model limit. Up to three survivors per call are reranked if necessary. The predictor still receives at most 850 characters per selected mail for comparability with the retrieval control. Held-out splits are excluded.

## Proposed training configuration

Use independent single-turn jobs for the two roles. Keep generator choices and predictor samples in separate GRPO groups with separate optimizer states. The judge never updates. For one request and role, center the four sampled rewards by the group mean without standard deviation normalization. The generator gets the correctness signal plus clipped prefill improvement minus selection cost from rewards.py. The predictor gets judge correctness only. The training fragments do not implement simultaneous policy switching, live adapter synchronization or reward service orchestration.

[Router replay](https://github.com/verl-project/verl/blob/v0.10.0/examples/router_replay/README.md) uses R3. Preserve the expert indices at each layer for prompt and generated positions through the penultimate token. Do not infer missing routes on the trainer. [Muon](https://github.com/verl-project/verl/blob/v0.10.0/examples/muon/README.md) requires Megatron-Core with emerging_optimizers. Apply it to adapter matrices. The standalone PEFT smoke test uses torch.optim.Muon on matrices and AdamW on DoRA's vector.

PiSSA modifies the frozen base at initialization. With initial factors A0,B0 and trained factors A,B, export the product [B,-B0] times [A;A0] with the same multiplier against the original weights. A rank-16 training adapter becomes rank 32. The test checks this identity on one actual attention output projection. Keep the per-role initial factors for export. The stock veRL configuration uses ordinary LoRA until that conversion is wired into checkpoint synchronization. Direct DoRA hot-loading is rejected by the installed vLLM 0.35.0. Merge for standalone DoRA evaluation.

## Masked centering

Let q be the sampled policy and p the current policy on the recorded support. The [paper's equation 11](https://arxiv.org/pdf/2607.10169#page=4) gives the radius used to define our binary gate. We use a symmetric test, delta 0.05. This differs from implementing the paper's clipped objective.

    m_i = 1[q_i > 0 and (p_i - q_i)^2 <= delta * q_i]
    w_i = stopgrad(q_i m_i / sum_j q_j m_j)
    loss_t = -A_t m_sample (log p_sample - sum_i w_i log p_i)

Set loss to zero for empty accepted support. Normalize over original response tokens. No IS ratio multiplies either loss term. The centering expectation is conditional on surviving the gate. The gate and weights are detached. Match the sampler's temperature and subtract the presence penalty on previously generated tokens before renormalizing the trainer over the recorded support. Prompt tokens are excluded from the presence counts.

The rollout records 128 global processed log probabilities. Sampling top-k 20 followed by top-p normally leaves at most 20 positive entries, so a complete receipt has zero omitted mass. The veRL patch requires proof of complete coverage and fails closed for unknown truncated support. For a separate unrestricted-sampling experiment ripo_center.correction approximates unknown tail probabilities using the trainer's tail scaled to the sampler residual mass. The residual excludes the entire original head, even rejected entries. The gate is evaluated independently for every inferred tail probability. Rejected mass never becomes extra tail mass. That approximation needs full logits and is tested separately from the active truncated-support path.

## Checks

Use a dedicated checkout of [veRL v0.10.0](https://github.com/verl-project/verl/releases/tag/v0.10.0) for this patch. It specializes the single-turn path. A full 262K training backward pass could exceed the available memory even though inference fits.

```bash
python training/settings.py "$VERL_DIR"
python training/make_patch.py "$VERL_DIR" > training/verl.patch
git -C "$VERL_DIR" apply --check "$PWD/training/verl.patch"
git -C "$VERL_DIR" apply "$PWD/training/verl.patch"
cp training/ripo_center.py "$VERL_DIR/verl/trainer/ppo/"
python training/extract_checks.py "$VERL_DIR" > data/verl_check_helpers.py
```

For the standalone tests copy the extracted helper module next to check_routes.py, and copy ripo_center.py next to check_gpu.py. The helper extractor copies just the router replay classes and log-probability validation functions from the pinned source for testing without a Megatron cluster. Run each in a fresh process on a free H200 with the policy weights present. Hydra composition and these checks do not validate a distributed optimizer step or online training.

## Reproduce the native pilot

Keep the original pilot inputs and structured references in data/archive/frozen. Forward local port 18765 to the policy and 18767 to the RTX judge. These scripts expect those servers to be ready. Choose an empty native output directory for a fresh experiment. The predictor resumes per example and condition. To replay just the viewer, only the last command is needed.

```bash
export ENRON_RUN=native
mkdir -p data/archive/native
cp data/archive/frozen/{baseline,history,random,scored}.jsonl data/archive/native/
.venv/bin/python -c 'from generator_pilot import select,load,Path; select([r["id"] for r in load(Path("pilot-targets.jsonl"))])'
.venv/bin/python thinking_pilot.py
.venv/bin/python native_eval.py --prefill
.venv/bin/python native_eval.py
.venv/bin/python signal_view.py --thinking
```

The native experiment reuses the question and reference fields from the earlier pilot. It recomputes the three control predictions and generator predictions, target prefill log probabilities and judgments. Every condition shares the same answer for teacher forcing. If the judge marks any condition unscorable, exclude the same case across all conditions. Inspect withheld rows separately for scoring mistakes.

## Private smoke run metrics

Install wandb==0.26.1 and requests==2.32.5 locally. From the project root, run
`PYTHONPATH=data/.wandb-lib .venv/bin/python training/track.py` with the isolated
SDK installation. This reads WANDB_API_KEY from ~/.env and expects an existing
private enron-action-prediction project in the default entity. It reads
metrics.json, reward.json and the step.pt checksum from data/train-step.
Only use the entry point for the recorded single-step configuration. For a
multi-step run call `log_step(run, path, step)` once per completed optimizer
step with the corresponding directory and a monotonically increasing step.

Teacher loss is the generator objective. Predictor reward is the mean binary
judge result over complete groups of four, including groups with no reward
variation. Predictor teacher-forced NLL averages per-response mean negative
reference log probabilities. Mismatch compares sampled token log probabilities
between rollout and trainer on the generator update batch. Sampler-support
KL excludes unobserved vocabulary mass. This logger does not launch training.

## Dynamic sampling run

The high-effort labels are in data/archive/glm-high. The comparison uses the
same 10,215 source IDs in both runs. The independent screen on discarded
pairs measures disagreement only. Run `GLM_EFFORT=high .venv/bin/python glm_pack.py`
and `GLM_EFFORT=high .venv/bin/python glm_view.py` to regenerate the pack and viewer
from saved labels and reviews. Run `.venv/bin/python glm_compare.py` for the paired
comparison. Avoid regenerating tasks under an active run.

The local controller is `training.dynamic`. Its H200_SSH setting is the SSH
command for the H200 instance. The frozen predictor and judge use loopback
ports 18765 and 18767. Only the two batch worker scripts and the existing
veRL helper and score centering modules are required on the H200 machine.
Keep the local score cache specific to the exact frozen models, prompts,
judge rubric and sampling settings. A changed experiment needs a new run
ID and directory. The selector reads ranked excerpts for up to 24 prior
messages. The predictor sees the full saved texts of up to three picks.

Each step uses a seeded shuffle without replacement within the step.
Each prompt has 32 draws. A malformed selection or an unscorable subset
excludes its whole group. Draws with identical selections share a frozen
score. All other complete groups with positive standard deviation of
composite generator reward are retained in input order until 256 groups
have accumulated. Only then does GPU 1 swap from generation to training.
The update is synchronous across policy versions. Rollouts and reward
requests overlap within a version. This is a custom PyTorch driver using
veRL replay utilities. Only the selector adapter receives updates.

Use `.venv/bin/python -m training.diagnose` to summarize completed prompt
groups and checkpoints. Check the all-wrong, all-right and mixed counts
for prompts with different selections to distinguish retrieval collapse
from difficult prediction. Per-step sampled accuracy is selection-biased.
Use held-out data for a generalization claim. KL on the sampler support
measures trainer mismatch. Reference KL compares the pre-update generator
to the initial model on the same response positions and fixed expert
routes, before top-k, top-p and presence penalty at temperature 0.7.

### Predictor grouping correction

The controller above is the selector-only experiment. It was stopped before
the first update. W&B history rows record sampling progress and do not count
optimizer steps. A selector draw is a subset of mail. A predictor draw is
a separate thinking completion for a fixed situation and a fixed subset.
Do not reuse the selector score cache to populate predictor groups.

The predictor grouping checks in training/predictor_groups.py require 64
unique retained predictor inputs and 32 sampled completions per input.
Only the scored draws enter the group mean. An entirely unscorable group
is excluded from both objectives. The advantage
subtracts the per-input mean without standard-deviation scaling. Run
`.venv/bin/python -m training.predictor_check` to test one input against
the live thinking and judge endpoints. This diagnostic does not train.

The frozen validation split contains 207 September and October direct pairs,
with 33 from September and 174 from October. Validation skips the standard
deviation filter. Report paired reward change and the number of scorable
pairs alongside the raw reward. Training examples and cached scores stay
separate from validation. Timing measurements use the union of concurrent
client call intervals. Trainer idle includes collection and orchestration.
Rollout idle is wall time outside active selector generation batches.
These are role timings. See serving.jsonl for physical GPU activity.

## Synchronized controller

The active entry point is `training.joint`. The selector-only experiment above
is historical. Each situation gets exactly one selection. The predictor sees
one fixed input with that selection and produces 32 thinking completions.
The frozen judge grades the final actions individually against the actual
reply and the context shown to the predictor. The two teacher-forced inputs
share the same predictor, reference tokens and non-thinking answer prefix.

The selector receives mean binary correctness plus half the per-token
reference log-probability improvement clipped to [-0.5, 0.5] minus 0.01
per selected email. Its policy gradient uses that reward less the mean
of all other scorable situations in the current collection. It has one
draw per situation and no within-situation GRPO or variance filter.
The predictor uses its own binary rewards with the valid-draw mean removed.
All-correct and all-wrong groups inform the selector, while the predictor
replaces both until it has 64 mixed groups. Unscorable draws are excluded
from both reward means and from predictor gradients and token denominators.

The roles use separate PiSSA adapters and Muon states. Each trainer works
from its own matching rollout checkpoint and recorded routes. Both workers
request 128 processed log probabilities and check complete support before
dropping padding beyond sampling top-k 20. Each policy uses its own sampling
temperature. The remote pair directory appears only once both trainers
succeed. Validation uses both updated checkpoints every five steps and a
fixed 207-prompt set without a variance filter. Progress goes to W&B
summary fields. Only joint optimizer updates contribute history rows.

The paired controller uses Megatron Core 0.21 and Bridge 0.8 for model
construction, replay, forward and backward. The custom outer loop uses
torch.optim.Muon and vLLM plus the extracted veRL log-probability helper.
The model runs at TP 1. Each role has one adapter on the last attention
projection. That is decoder block 78 in the 80-block Megatron hybrid layout
and layer 39 in vLLM. Reference KL samples every 32nd replay trajectory.
The short generator pass prepares reserve cases. Both H200s then generate
predictions and separate again for updates. To rebuild the per-image
Megatron dependencies use training/install_mcore.sh on the H200 host. Its GPU workers use /dev/shm/pair-N for transient batches.
The local controller needs the H200_SSH command, the judge tunnel on port
18767, a W&B SDK and the local WANDB_API_KEY. Refer to data/paired for
logs and checkpoints. Do not run a second controller on the same folders.


### Continuous scheduling

The active paired-async-g1-p32-b64-v2 run uses the vLLM engine request
queue directly. The rollout path imports veRL's extracted top-k support
checker. It does not launch the veRL Ray trainer. The two Megatron Core
updates still publish together. The workers never train on requests
from a previous policy version.

Each H200 claims predictor inputs by renaming queue files on the shared
host. Each input fans out to 32 independently seeded thinking requests.
The engine admits new work while previous sequences decode. A background
writer validates top-k coverage, saves expert routes and publishes individual
responses. Both roles use the same predictor version for prefill and sampling.
The judge receives each completed action and the selected evidence. The
controller saves scores by prompt ID and draw index and commits in shuffled
input order, so a short response does not get preference over a longer one.

At most 28 prompts are under consideration at once. The controller may
prefetch up to 12 more for likely replacements. Spare generations expire
at the update boundary. Group size means draws requested, so 2,048 draws
are associated with 64 retained prompts. train/unmasked_draws is the actual
number contributing. sampling/retained_masked_draws counts excluded draws.
For the first migrated step, missing_replay counts legacy mixed groups
whose original trainer files had been deleted. They only train the selector.
The initial step includes work from the previous scheduler and partial
timing intervals. Compare steady-state timing from step two onward.

## Supervision and review

The local supervisor for this run is `python -m training.supervise`. It
uses H200_SSH and RTX_SSH and runs from this project with the W&B SDK on
PYTHONPATH. It does not rent machines. It checks the existing processes,
the judge endpoint, the stream heartbeat and output files every 45 seconds.
It waits for two consecutive missing-controller checks and a healthy judge
before recovery. It waits out active trainer processes, drains orphaned
rollout workers and verifies both previous checkpoint hashes before
relaunching. It will not train through a missing or inconsistent checkpoint.
It allows three controller restarts per update and exits after update 20.
Read data/paired/supervisor.log to check progress. To stop automatic
restarts create data/paired/STOP_SUPERVISOR before intentionally stopping
the controller. The supervisor and the controller require this Mac to
remain awake and connected.

Run `python -m training.pull_outputs 1 2 3 4 5` with H200_SSH to fetch final
predictor actions for those collections. The script checks the saved
token totals against the training ledger and omits unfinished rows.
`python -m training.inspect_judge` scores the featured draws on the local
judge tunnel and appends to a separate replay file. It never edits the
original rewards. Use `python -m training.generation_view` to generate
the offline data/paired/generations.html viewer. The number in each
case is the update that used these rollouts, so the weights in batch n
are the weights after n minus one updates. The original judge's full
response was not kept. Judgment reasons shown in the viewer come only
from the separate replay file.
