# Form-tag improvements without additional data

## Current position

The two-route deployment separates structural and source-tag inference:

- **M6 (`m6-structural`)** handles structural poetry questions because it has the
  stronger structural validation results.
- **V3 (`m7-form-tags-v3`)** handles canonical multi-label source-directory form
  tagging because it improves tag F1 and prompt robustness.

V3 should not be used for structural answers: it has a measurable structural
regression. Directory names are weak, multi-label provenance labels rather than
guaranteed literary ground truth.

The following improvements use only the existing poems, labels, and checkpoints.

## No additional training required

### 1. Evaluate an existing-checkpoint ensemble

- Combine M5, M6, and V3 tag probabilities with averaging or
  validation-weighted voting.
- Measure macro/micro F1, Brier score, and prompt prediction-flip rate on the
  existing holdout.
- Retain the ensemble only if it improves those metrics without making inference
  latency or memory use unacceptable.

### 2. Retune calibration and thresholds

- Fit per-tag temperatures or isotonic calibration on the existing calibration
  split; never fit on the test split.
- Optimize thresholds for an operational target such as precision >= 0.8 rather
  than maximizing F1 alone.
- Add an explicit `uncertain` outcome when no tag clears a safe threshold or the
  leading scores are too close.
- Package thresholds, calibration provenance, and the inference contract with
  the model.

### 3. Mine hard negatives from existing errors

- Identify the poem/tag pairs that the models confuse most often.
- Generate more comparative questions for those exact pairs.
- Add related-form comparisons, adversarial phrasing, punctuation changes, and
  option reordering without collecting new poems.
- Preserve every variant in the original poem-level split to prevent leakage.

### 4. Add consistency rules

- Apply hierarchical constraints such as `italian-sonnet => sonnet` where these
  relationships are unambiguous.
- Suppress mutually incompatible high-confidence predictions only when the
  definitions justify the constraint; do not force every tag into a single-label
  hierarchy.
- Extend structural vetoes only to forms with unambiguous requirements. Current
  vetoes reject villanelle unless the poem has 19 nonempty lines and sestina
  unless it has 39.

### 5. Extract more evidence from the current holdouts

- Use stratified cross-validation on the existing poems.
- Add bootstrap confidence intervals for per-tag F1 instead of treating tiny
  samples as conclusive.
- Analyze errors by author, source, tag family, prompt variant, and confidence
  range.
- Run fixed adversarial and paraphrased prompt suites in CI before deployment.
- Include regression cases such as Sonnet 18: `sonnet` must be accepted and
  `villanelle` must be rejected across every prompt variant.

## Training allowed, but still no new data

### 6. Reduce forgetting with parameter-efficient training

- Evaluate LoRA/adapters or freeze most of the backbone instead of performing
  another full fine-tune.
- Start from M6, use a lower learning rate, and retain structural replay.
- Require the same structural regression gate as a full fine-tune before
  promotion.

### 7. Distill structural behavior

- Train the tag model to match M6's structural logits on existing structural
  examples while learning the source-directory tags.
- Use this distillation loss to limit structural drift without requiring new
  text.
- Evaluate structural and tag metrics separately during checkpoint selection.

### 8. Use consistency training

- Penalize prediction changes across prompt variants and option orders in
  addition to penalizing incorrect labels.
- Measure both label quality and prediction stability during training and early
  stopping.

## Acceptance and deployment gates

Before promoting a new single model or ensemble, require:

- Better tag F1 than the current M6 baseline.
- Prompt-flip rate no worse than the V3 result (approximately 14.8% on the
  current robustness suite).
- Structural Brier within 0.001 of the structural baseline.
- No meaningful calibration regression.
- Sonnet 18 passing every prompt variant.
- Confidence intervals and example counts reported with per-tag metrics.

Deploy candidates behind an A/B comparison or canary and retain M6 for rollback.
Record the selected route and checkpoint in inference output.

## Hard limitation

Thirty-one tags currently lack positive test examples, and many others have only
one to three. New training alone cannot establish reliable quality for these
categories. For them, production should return an explicit
`insufficient_evidence` or `uncertain` result rather than a confident
classification. Reliable claims for those tags require more reviewed examples,
not more optimization.
