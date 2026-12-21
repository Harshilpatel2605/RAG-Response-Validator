# M4: Numeric consistency check

## Implementation

The validator extracts numbers written as digits from each answer sentence and
compares their normalized values with the retrieved evidence. It handles
thousands separators, trailing decimal zeroes, ordinal suffixes, and percent
values written with `%`, `percent`, or `per cent`. It does not interpret
number words such as “five” or convert units.

The UI reports numeric values missing from retrieved evidence as a review
warning. A strict option is available through
`decision.number_check_enforce` in `configs/default.yaml`, but it is disabled
by default because of the measured false alarms.

## Dev measurement

This comparison reuses the saved full-dev hybrid retrieval and MiniCheck scores
with MiniCheck threshold **0.20** and the existing BGE similarity threshold
**0.71**. No model inference was rerun. Scores are in
`results/minicheck_number_check_dev.json`.

| Decision | Precision (unsupported) | Recall (unsupported) | F1 (unsupported) | Predicted unsupported |
|---|---:|---:|---:|---:|
| MiniCheck + retrieval baseline | 0.1426 | 0.8197 | 0.2430 | 6,184 |
| Baseline plus strict numeric check | 0.1421 | 0.8550 | 0.2437 | 6,474 |

The numeric check found **536** mismatch cases, including **371** gold-supported
sentences. Strict enforcement introduced **252 additional false alarms** and
**38 additional true positives** beyond the baseline. Its F1 gain was only
**0.0007**, while precision decreased. Therefore the application surfaces
mismatches as advisory by default rather than automatically changing the
verdict.

## Limits and next step

This is a simple token-presence check, not numerical entailment: a number can
appear in evidence while referring to a different fact, and a valid equivalent
expressed in words or different units may not match. The saved measurement above
used the earlier **0.71** BGE cutoff and **0.20** MiniCheck threshold (since
replaced by `null` and **0.06** in [the M3 findings](m3-minicheck-retrieval.md)).
Keep strict enforcement disabled by default; re-measure only after running
the frozen configuration if strict numeric checks are revisited.
