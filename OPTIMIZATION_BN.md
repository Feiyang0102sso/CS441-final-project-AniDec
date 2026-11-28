# BatchNorm diagnosis and bounded optimization

This stage follows the completed small-region sampling ablation. It uses validation
to diagnose regression and select a candidate; no new test feedback changes training.

## Diagnostic intervention

For each existing fine-tuned checkpoint, replace only the 24 running-statistic buffers
of the 8 localization BatchNorm layers with their values from the original baseline.
Keep every affine parameter and convolution/linear weight from the fine-tuned model.
Check all unchanged tensors exactly, then evaluate the complete validation set.

This is a post-hoc counterfactual. A harmful swap does not rule out an effect of BN
during training: learned weights and statistics may have adapted together. It does
show that swapping old statistics into these learned weights is not a successful fix.

## Optimization rule and recorded revision

The initial diagnostic rule is retained in `.local_demo/bn_optimization/protocol.json`.
The control checkpoint's first restored-stat result was substantially worse, so before
any new optimization training the low-LR branch was revised to a combined stabilization
candidate. The evidence, revision time, and initial/current source hashes are preserved
in `optimization_revision.json` and the source manifests.

If a restored-stat checkpoint already beats baseline small-region F1 and passes the
overall guard, select it without additional training. Otherwise:

- Start again from the original supplied checkpoint, never the degraded fine-tune.
- Reuse the exact previous uniform-sampling draw list, seed 42, and 33,376 draws.
- Freeze localization BN running statistics. BN affine parameters remain trainable.
- If restoration did not explain substantial regression, reduce maximum LR from 5e-5
  to 1e-5; keep minimum LR at 1e-6. This is a combined low-LR/frozen-BN optimization,
  not a causal ablation of one factor.
- Keep the same loss, augmentation, batch size 1, accumulation 16, optimizer and
  one-round update budget (2,086 updates).
- Verify a gradient update before the long run; verify all BN buffers remain equal
  to baseline at its end. Detection/backbone/source state remains frozen.

If restoration explains at least half the control small-F1 regression and improves
its overall F1, the first optimization trial freezes BN at the prior LR instead.
All actual settings are written prospectively to `training_protocol.json`.

## Selection and outputs

Use the same validation rule as the prior experiment: maximize <5% inpainting F1,
subject to overall inpainting F1 staying within 0.005 of the original baseline.
Keep baseline eligible. Evaluate only one newly selected candidate on the full test
set after locking the validation decision. If baseline wins, reuse its existing test.

Artifacts are in `.local_demo/bn_optimization/`. `diagnosis.json`, `selection.json`,
`summary.json`, `report.md` and `validation_comparison.png` hold the results. New
checkpoints are separate files. Reports from the completed run are published in
[`result/localization_20261128/`](result/localization_20261128/README.md); local source
manifests, protocol amendments and report artifacts were recorded separately from the
drivers. The drivers produce diagnosis and selection JSON files, but do not automate
the selected test evaluation or restore the demo. Run `script/evaluate.py` on the
validation-selected checkpoint, then use `start_demo.cmd` to start the original demo.

## Observed results

Direct BN-stat swaps reduced control small-region validation F1 to 0.243943 and
weighted small-region F1 to 0.048149. They were not selected. The combined low-LR,
frozen-stat candidate reached validation small-region F1 0.498371 and overall F1
0.778847, versus baseline 0.496643 and 0.776894. It passed the guard and was selected
before its single full-test evaluation.

Test small-region F1 increased from 0.493503 to 0.496938; overall inpainting F1
increased from 0.796779 to 0.798336. Detection and source decisions were unchanged.
All 24 localization BN buffers and 737 frozen tensors matched baseline exactly;
61 localization tensors changed. The run completed 2,086 optimizer updates without
AMP skips. Gains are small, and the validation family-bootstrap interval includes
zero; a stable improvement across training seeds has not been demonstrated.
