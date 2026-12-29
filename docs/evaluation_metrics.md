# Evaluation Metrics Notation

This note describes the metrics implemented in
`src/evaluation/metrics.py`. Mask markers such as `<|extra_0|>` are
treated as atomic units for character error rate (CER). Top-k accuracy is
computed over target mask-token positions, and mask-token precision,
recall, and F1 are computed from multiset overlap between target and
predicted mask markers.

## Notation

For sample \(i\), let \(y_i\) be the target text and \(\hat{y}_i\) be the
predicted text. Let \(M_i\) be the set of target mask-token positions, and
let \(t_m\) denote the mask marker at position \(m\). Let \(c_i(m)\) be the
ground-truth character immediately following mask token \(m\), and let
\(\hat{c}_i(m)\) be the predicted character immediately following the same
mask token.

Let \(C_i^{(5)}(m)\) be the list of five predicted candidate characters for
mask token \(m\). Let \(T_i\) and \(\hat{T}_i\) be the multisets of mask
tokens in the target and prediction. The term \(|T_i \cap \hat{T}_i|\)
denotes multiset overlap.

Let \(\tau(\cdot)\) tokenize text into CER units: each mask marker is one
unit, and every other character is one unit. Let \(d_{\mathrm{lev}}\) be
Levenshtein edit distance over those units.

## Top-1 Accuracy

\[
\mathrm{Top1}
=
\frac{\sum_i \sum_{m \in M_i}
\mathbf{1}\left[\hat{c}_i(m)=c_i(m)\right]}
{\sum_i |M_i|}
\]

## Top-5 Accuracy

\[
\mathrm{Top5}
=
\frac{\sum_i \sum_{m \in M_i}
\mathbf{1}\left[c_i(m)\in C_i^{(5)}(m)\right]}
{\sum_i |M_i|}
\]

## Character Error Rate

\[
\mathrm{CER}
=
\frac{\sum_i d_{\mathrm{lev}}\left(\tau(\hat{y}_i), \tau(y_i)\right)}
{\sum_i |\tau(y_i)|}
\]

## Mask-Token Precision, Recall, and F1

\[
P_{\mathrm{mask}}
=
\frac{\sum_i |T_i \cap \hat{T}_i|}
{\sum_i |\hat{T}_i|}
\]

\[
R_{\mathrm{mask}}
=
\frac{\sum_i |T_i \cap \hat{T}_i|}
{\sum_i |T_i|}
\]

\[
F1_{\mathrm{mask}}
=
\frac{2P_{\mathrm{mask}}R_{\mathrm{mask}}}
{P_{\mathrm{mask}}+R_{\mathrm{mask}}}
\]

## Contextual Semantic Top-5 Metrics

The standalone SikuBERT evaluator treats each damaged character position
as one semantic evaluation unit. It first fills every damaged position on
the page with its ground-truth character. For focal position \(m\), it
constructs one ground-truth sequence and five sequences that differ only by
replacing \(m\) with candidate \(c_j\). Long pages use a centered window of
at most 510 content tokens plus `[CLS]` and `[SEP]`.

Let \(h_i(m,c)\) be the final-layer SikuBERT hidden state at focal position
\(m\) when character \(c\) occupies that position. Candidate similarity is

\[
s_j = \cos\left(h_i(m,c_i(m)), h_i(m,c_j)\right).
\]

The per-position metrics are

\[
\mathrm{MaxSem@5}_i(m) = \max_{j=1}^{5} s_j,
\qquad
\mathrm{MeanSem@5}_i(m) = \frac{1}{5}\sum_{j=1}^{5}s_j.
\]

Dataset metrics are position-weighted means over the shared compatible
cohort. A position belongs to that cohort only when its ground truth and all
five candidates from every compared prediction file are exactly one
non-special, non-`[UNK]` SikuBERT token and round-trip to the original
character.

For each prediction model, the report also partitions the shared cohort into
`correct` positions, whose five candidates contain the ground-truth character,
and `incorrect` positions, whose candidates do not. Both partitions use the
same five-candidate MaxSem@5 and MeanSem@5 formulas above. Consequently,
MaxSem@5 for every `correct` position is approximately 1 because the
ground-truth sequence is compared with itself. An empty partition is reported
with `null` semantic metrics and zero `evaluated_positions`.

For a `correct` position, the report additionally removes the ground-truth
candidate and evaluates the four remaining predictions:

\[
\mathrm{MaxSemWithoutGT}_i(m)
= \max_{j:c_j \ne c_i(m)} s_j,
\qquad
\mathrm{MeanSemWithoutGT}_i(m)
= \frac{1}{4}\sum_{j:c_j \ne c_i(m)}s_j.
\]

These values appear as `maxsem_without_ground_truth` and
`meansem_without_ground_truth` in both the per-position model result and the
aggregated `correct` cohort. Incorrect positions use `null` for these fields.
The calculation reuses the existing candidate hidden states and does not run
SikuBERT again.

The random baseline samples five distinct compatible vocabulary characters
independently for every position and seed, using the identical context,
window, encoder, and aggregation pipeline. Its report contains each seed's
scores and the mean ± sample standard deviation across seeds.

Run the vocabulary audit and semantic evaluation with:

```bash
just validate-sikubert-vocab
just eval-sikubert-semantic batch_size=16 device=auto
```

The evaluator writes `outputs/sikubert_semantic_metrics.json` and
`outputs/sikubert_semantic_positions.jsonl`. Use `--help` on either CLI to
override model revision, inputs, seeds, device, batch size, or output paths.
The metrics JSON is atomically refreshed after every input page, so it can be
read safely while evaluation is still running. Its model and random metrics
cover only the positions processed so far; the `progress` object reports the
processed and total page/position counts, and `completed` becomes `true` in
the final snapshot. The `coverage` object continues to describe the full
preselected cohort. Each model entry retains its overall metrics and adds
nested `correct` and `incorrect` summaries. The position JSONL records the
corresponding classification as `top5_correct` for each model.

## Implementation Notes

- The dataset-level formulas above are micro-averaged, matching
  `summarize_samples`.
- The same formulas apply at sample level by removing the outer summation
  over \(i\).
- For the reported non-full CER and mask-token metrics, predictions are
  cropped to at most \(2|M_i|\) CER units before scoring.
- The `_full` metric variants use the entire prediction text without
  cropping.
- If a sample has no target mask tokens, top-1 and top-5 accuracy default to
  \(1.0\).
- If both target and prediction contain no mask tokens, mask precision,
  recall, and F1 default to \(1.0\).
- If CER has zero target units, it defaults to \(0.0\).
- SikuBERT semantic metrics use final-layer focal-token states in model eval
  mode under inference-only execution.
