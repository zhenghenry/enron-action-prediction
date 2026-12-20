# Required history continuation

The active run is `paired-v4-history-21-40` under `data/paired-history`. The earlier V4 paired run stopped before updating step 21. Its archived rollouts are excluded. The replacement uses separate replay paths, optimizer outputs, and a W&B run starting from the same verified step 20 generator and predictor checkpoints.

The continuation through step 70 keeps the same W&B ID and resumes both verified step 40 checkpoints. Every five steps, wait for both `validation.json` and `logged` before running `data/paired-history/with-run -m training.milestone N`. Compare common validation cases against step 40, the preceding milestone and the V4 rescore of step 20.

Before step 61 the controller waits for both `data/paired-history/audit-60/review.md` and `data/paired-history/audit-60/continue`. The monitor writes the second file only after verifying both step 60 checkpoints and recording a decision to proceed. A prepared selection for 61 is expected during the pause. The controller checks `STOP_AFTER_STEP` while waiting.

Use `data/paired-history/with-run` for the controller, supervisor and audits. The generator must select one to three distinct prior emails. The decoding grammar excludes an empty list. Duplicate selections are resampled before storing the final replay, and the controller checks the indices again.

Training generates 32 thinking responses for each prompt with selected history and no control responses. Dynamic filtering replaces zero-variance prompts until 64 remain. The generator receives the mean valid predictor grade plus half the change in mean target log probability clipped to ±0.5, minus 0.01 per email. The comparison prefill evaluates the known target with and without mail. It does not generate a second decision. Absolute grade can depend on prompt difficulty.

Validation every five updates generates one decision per case with history. Compare paired changes against the archived V4 step 20 predictions and the previous milestone. No current thread-only reward or retrieval lift is measured. Step 20 allowed empty retrieval. The first comparison includes both policy training and the change in selection rules.

The RTX uses training/serve_judge_96gb.sh, prefix caching and 96 concurrent requests. Stop generation just before the reason key after the graded fields. Retry incomplete output in full. Milestone sampling stores separate full explanation replays and flags any grade disagreement. Never substitute a replay grade for the original.

The 192-example benchmark used six groups of 32 previously graded selected-history predictions. Shared prefix rates and request rates may differ from live operation. See data/paired-history/benchmark.jsonl for the measurements.

## Step 25 cap comparison

The normal 207-case validation is the max-3 arm. The step 25 evaluation then runs the same selector on the same candidate menus with the limit in the prompt and decoding grammar raised to eight. Neither training nor later validation changes. Both arms use the same model snapshots, example-specific initial sampling seeds and frozen V4 grading. Repeated indices trigger resampling. The predictor receives the selected emails in chronological order, so identical sets reuse one score.

See `step-25/cap-comparison/summary.json` and `rows.jsonl` under the run directory, plus W&B metrics under `caps/`. The main estimate is the paired mean grade change (eight minus three) over jointly scorable cases with a 95% employee bootstrap interval. Input tokens count the predictor user message, excluding the constant system and chat template. The email-adjusted change subtracts 0.01 per additional email. Token costs are a sensitivity analysis only. The comparison measures the effect of allowing up to eight emails with the current policy. The subset using over three is descriptive because the selector chooses these cases.

## Staggered predictor training from update 24

The active wrapper sets PAIRED_DP=1, HELPER_PCT=30 and PACK_TOKENS=12288. During optimization GPU 1 starts the primary predictor replica with 45 complete prompt groups. GPU 0 runs the generator update, then processes the other 19 predictor groups. Both replicas load the same predictor weights and use the global valid response token count. They form independent Megatron processes, each with a singleton process group. The helper transfers gradients through an atomic file in shared memory. The primary verifies the update identifier, source checkpoint digest, batch digest and disjoint coverage, then sums the gradients, clips and runs one Muon step. The helper never takes an optimizer step.

Packed sequences use Megatron THD boundaries, per-sequence positions and matching replay routes. The last token of each sequence is omitted from the input and response losses are gathered separately. Presence penalties reset per response. Reference KL probes and trajectories larger than the budget run individually. Predictor reference sampling occurs every 32 unique trajectories within each shard.

GPU 0 can stage the next selector after the helper exits. The staged files stay under the current step until both updated adapters are published. They move into the next generator directory only after verifying the generator checkpoint. The controller checks weights and task contents again when consuming them. No predictor generations start early. The final step skips staging.

For timing compare timing/step_s against the steps 21–23 mean of 1,405 seconds. The first optimized step still includes its own selection. Check timing/optimization_s, timing/selection_overlap_s, timing/next_selection_s and timing/prefetched separately. Do not sum overlapping intervals. The validation and cap comparison durations are separate from the training step duration.

On a replay of four step 23 groups, 234,683 active response tokens packed into 34 training forwards. Relative to unpacked replay, gradient cosine was 0.999886 and update cosine 0.999688. One token changed RIPO acceptance. For two packed replicas versus one, relative gradient error was 8.26e-8 and relative adapter step error was 1.87e-6. The test verified arithmetic, not steady-state performance.

## Recovery after step 65 training

The H200 host retained both adapter files for every step from 20 to 65. Its temporary replay cache was lost before validation finished. Keep the first 128 committed validation rows and resume with the remaining 79. Discard the orphaned step 66 selector staging and regenerate from the verified step 65 weights. Treat validation time for step 65 as partial.

With data/paired-history/H200_JUDGE present, GPU 0 runs the selector, then the frozen Qwen3.6-27B judge on port 18771 while GPU 1 predicts. The judge exits before optimization. Use the same V4 rubric. Full explanation replays require a live judge and tunnel. The RTX is unavailable. Keep recovery archives under data/server-backup private. The predictor actions are now also stored with committed rows. The sampling and training objectives stay unchanged.
