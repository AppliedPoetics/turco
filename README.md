# Form model

A structural reader for poetry and a laboratory for inventing poetic forms.
It answers questions about poems with probabilities and evidence; it does not
write poems or train on subjective judgments of merit.

## The desired outcome

Give the model a poem and a typed question:

> Does line 9 scan as `-+-+-+-+-+`?

Receive an auditable answer:

```json
{
  "type": "noul",
  "probabilities": {"true": 0.86, "false": 0.14},
  "evidence": {
    "alternative_parses_retained": true,
    "calibration": "held-out real poems"
  }
}
```

The numbers above illustrate the intended interaction, not a claimed result.
The same interface supports unordered choices and ordered scores, custom
criteria, and explicit uncertainty where no ground truth exists.

A second loop explores new forms **as specifications, never as generated
poems**. A candidate should arrive for a poet's review with its complete spec,
symbolic feasibility evidence, inherited-constraint mix, objective self-tests,
and a novelty score that helps a shortlist span genuinely different ideas.

## Principles

- **Answers need evidence.** Preserve alternative parses, provenance,
  calibration data, and disagreements—not just a winning label.
- **Objective training only.** Analyzer-derived labels may be soft; subjective
  criteria belong to users at inference time, not in the training targets.
- **Real poems require care.** Respect licensing, underlying rights, and
  poem-level evaluation splits.
- **Poets make the judgments.** Software checks structure and diversity; poets
  decide whether a proposed form is worth pursuing.
