# Predictor reward audit

This review covers a snapshot of 643 groups from updates 1–6, including a partial sixth update. It samples observed, unmasked rewards. It does not measure unscorable rates or evaluate a newly trained policy.

## Sample design

The fixed seed is 78294. Exclude the six featured groups and two other previously inspected groups. Take 50 mixed groups and 10 all-zero groups uniformly without replacement within those strata. The only all-positive group was featured, so it is excluded. Select four scored draws from each mixed group, aiming for two per outcome and filling any shortfall from the other outcome. Sample two draws from each all-zero group. Shuffle the group order and the draws within each group.

The AI reviewer read the subject, employee reply and predicted decision details, consulting incoming messages, full replies and action types where needed. Original and replay scores were hidden during labeling. The AI reviewer knew the sampling design. This review is independent of the Qwen judge but is not human ground truth. The reply notes were added after labels were fixed and scores revealed.

## Reference rubric

- F (1) means the decision matches, including its material specifics.
- M (0.75) means the primary decision matches with incomplete details.
- P (0.25) means partial agreement, such as an extra unsupported request alongside the right decision.
- W (0) means wrong, contradictory or failing to choose a decision.

The review credits F and M for the binary comparison. W is a clear error under the review standard. Report P separately because its interpretation can change the conclusion. A stated reply takes precedence over a conflicting number in the request, even if the reply could contain a typo.

## Paired comparison

The original record contains only a binary score. Call the same frozen judge again on the same situation, employee reply and prediction. Derive both comparison rewards from that single replay to isolate the mapping. Pairwise comparisons include only same-group draws with distinct review scores. Pairs share draws and are descriptive. They do not estimate the effect of changing the training algorithm or sampling filter.

For retained-group estimates, weight each observation by the inverse of its group and conditional draw selection probabilities. Bootstrap 5,000 times by situation ID, keeping repeated occurrences together. The percentile intervals reflect sampling uncertainty only. They do not account for possible mistakes by the reviewer.

## Reproduction

Run `.venv/bin/python -m training.reward_audit` with the original viewer snapshot and the frozen judge tunnel. Existing sample and replay records are reused. Keep data/paired/audit/sample.json paired with replay.jsonl because replay keys are positional. Run `.venv/bin/python -m training.audit_report` for the local HTML and CSV using the fixed labels. Run `.venv/bin/python tests/reward_audit_browser.py` to check navigation and verify the sample against the viewer. The viewer may grow after the snapshot. Keep the saved sample when rebuilding the report.

## Revised rubrics

Run `.venv/bin/python -m training.reward_audit --v2` and `.venv/bin/python -m training.reward_audit --v3`, then `.venv/bin/python -m training.compare_judges`. The frozen judge sees exactly the same 220 predictions as before. The revised prompts were developed using these cases, so agreement is a development result. V2 is stricter about unsupported details. V3 allows incidental procedural assumptions and separates them from new outward commitments. V3 is the graded training prompt. The comparison page uses a common complete-case subset for its error metrics. A masked verdict can reflect response validation failure or an unscorable reply.

The graded experiment uses `PAIR_GRADED=1` for both training.joint and training.supervise. It has separate directories for receipts, checkpoint pairs, training ledgers and W&B. The four reward levels are 0, 0.25, 0.75 and 1. Invalid predictor generations receive zero. Unscorable verdicts are masked individually. Every constant group is filtered from predictor updates including groups of identical fractional scores. The generator receives the mean of valid grades plus the existing clipped log probability bonus minus email cost. Original successful judge verdicts are retained locally per draw.

Use `.venv/bin/python -m training.history_audit` to analyze historical selector outputs from binary updates 1–7. Each selector job covers 1,346 prompts, including reserves. Only 764 prompts were scored. Comparing rewards across selected versus empty groups is observational because task difficulty differs. The support check in training/selector_support.py reads sampled token distributions on the rollout host before cleanup. A single finite token at every position gives zero gradient under the current centered loss.
