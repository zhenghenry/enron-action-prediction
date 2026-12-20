# Enron V4 continuation

The private W&B run `paired-v4-lift-21-40` resumes the generator and predictor from `paired-graded-v3-p100-k20` step 20, including both PiSSA factors, initial factors and Muon states. Use the local `data/paired-v4/with-run` wrapper. Its controller, supervisor, remote code, replay, score ledger and checkpoints are isolated from V3. Keep the treatment and control scores in the same version. The supervisor checks the previous pair of SHA-256 hashes before recovery.

## Generator objective

For each nonempty selection, the same predictor worker runs 32 selected-history completions and 32 thread-only controls, using the same seed per index. Only selected-arm completions have training replay. A valid pair has two scorable outcomes. Compute the mean selected-minus-control reward over valid pairs. Skip the generator example below 16 pairs. For empty selections reuse identical predictions and grades and set lift and prefill difference to zero.

    teacher = mean_paired_lift + 0.5 * clip(prefill_delta, -0.5, 0.5) - 0.01 * email_count

The generator keeps leave-one-out centering across eligible prompts. The predictor keeps raw V4 graded rewards, GRPO without standard deviation normalization, individual masks and 64 nonconstant groups of 32 draws. A constant predictor group can still provide generator evidence. Generator reference KL now uses all training draws. The predictor samples every 32nd stream entry as before.

## Comparisons

The frozen judge is Qwen3.6-27B with thinking off. The V4 rubric includes an additional outcome check when action details contain the words status, update or updates. The check changes the instructions, never the score directly. Replaying the 240 existing blind AI labels gave 219 agreements at the 0.75 threshold and 173 exact, versus 209 and 171 for V3. These examples informed tuning and are not independent human validation.

Step 20 in this run is a regrade of the archived V3 validation outputs, without an optimizer update. Empty selections share a single grade. Of 207 direct cases, 206 paired scores gave 0.2670 selected and 0.2451 thread only. The employee bootstrap interval for lift was −0.0146 to +0.0611. Compare future scores with this baseline. The change from V3 is evaluation protocol sensitivity, not learning.

After a milestone has both validation.json and logged, run `data/paired-v4/with-run -m training.milestone N` for N in 25, 30, 35, 40. Read blind predictions before verdicts, then inspect traces and history pools. Audit the teacher term by pairing rewards and control_rewards at the same indices in rows.jsonl. Compare against step 20 and the preceding evaluation. Stop after 40.
