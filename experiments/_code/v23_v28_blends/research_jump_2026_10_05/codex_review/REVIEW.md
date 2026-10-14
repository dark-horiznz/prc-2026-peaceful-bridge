# Independent Review: PRC Taxi-Out Pipeline

Scope: read-only review of the requested scripts plus local diagnostics written in this folder. I did not submit anything, use Kaggle, or touch network services.

Diagnostics added/run:
- `diagnostics_v23.py`
- `diagnostics_v23.out`
- `assembled_v21test.parquet` and `_tmp_v21test/` from a local, submission-free `assemble_v23.py` run against the provided `post_v21test` artifacts.

Note: the available `post_v21test/val_v21test.parquet` artifact is Jan+Jul only, not a full 12-month v23 post-process artifact. Findings that rely on that artifact are marked accordingly.

## Findings

### 1. HIGH: `assemble_v23.py` protects the 22 v14 Rome hedge rows, then `tail_patch.py` overwrites 16 of them

Files/lines:
- `research_jump_2026_10_05/assemble_v23.py:72-75` restores `Dr[hedge] = v14`.
- `research_jump_2026_10_05/assemble_v23.py:87-88` then runs `tail_patch.py`.
- `research_jump_2026_10_05/tail/tail_patch.py:24-27` maps tail predictions onto every tail candidate in the incoming submission, with no hedge exclusion.

What is wrong:
The v23 assembler says the 22 v14 Rome hedge rows keep their v14 values before blending, but the later tail patch is allowed to modify them. This is a ranking-path mismatch with the documented intent and with the old blend assumption that these special rows remain fixed.

Evidence:
Confirmed by diagnostics. Of the 22 hedge rows, 16 are also tail-patch candidates. The tail replacement changes those 16 by RMS 3,439 s versus v14, with one row moving from 13,628 to 2,672 seconds. In the locally assembled file, 18 rows differ from v22 by more than 300 s; 16 of those are the overwritten hedge rows.

Suggested fix:
Pass the hedge ids to `tail_patch.py` or re-apply the v14 hedge values after `tail_patch.py` and before `post_lirf_arrival.py`/`apply_level.py`. Add an assertion after all post-steps that all 22 hedge rows still equal v14 unless intentionally disabled by an explicit flag.

Rough impact:
Potentially around 500-700 MSE-equivalent over the full ranking set if the v14 hedge values were the intended safer values, roughly 1-1.5 public RMSE points at the current score scale, but highly concentrated in Rome tail rows.

### 2. MEDIUM: v23 final blend weights are selected on the same Jan+Jul validation rows being reported, for only ~0.02 RMSE apparent gain

Files/lines:
- `research_jump_2026_10_05/assemble_v23.py:49-56` grid-searches blend weights on the Jan+Jul validation labels.
- `research_jump_2026_10_05/assemble_v23.py:61-63` reports the same fitted validation score.
- The older `research_gap_2026_10_04/blend3.py:3-8` explicitly avoided unstable per-group weights.

What is wrong:
This is validation optimism/model-selection leakage. The selected evidence/Rome weights are fitted on the evaluation rows and then their RMSE is reported on those same rows. The fitted all-month evidence/Rome weights `[0.3, 0.3, 0.1, 0.3]` differ from Jan-only `[0.3, 0.3, 0.4, 0.0]` and Jul-only `[0.3, 0.2, 0.1, 0.4]`, so the D-system contribution is not stable.

Evidence:
Confirmed by `diagnostics_v23.out` and the local assembler run:
- v23 all/all blend RMSE: 295.13.
- v22-style blend RMSE: 295.15.
- Jan-tuned and Jul-tuned weights disagree on D weight.
- Ranking blend differs from v22-style by RMS only 6.3 s before tail/level effects.

Suggested fix:
For submission, prefer the stable v22-style weights unless a 12-month cross-fitted blend selection proves the new weights out-of-sample. At minimum, report a cross-month score, e.g. Jan scored with Jul-selected weights and Jul scored with Jan-selected weights, and lock weights from that protocol.

Rough impact:
The measured validation gain is too small to trust. Expected direct leaderboard impact is likely small, but the risk is negative because it adds another tuned degree of freedom without robust transfer evidence.

### 3. MEDIUM/LOW: `post_v23.py` and `assemble_v23.py` use different ADS-B feature files for the evidence/no-evidence gate

Files/lines:
- `research_jump_2026_10_05/post_v23.py:31` defaults to `features_425_v2.parquet`.
- `research_jump_2026_10_05/assemble_v23.py:18` hard-codes `features_425.parquet`.
- `research_jump_2026_10_05/assemble_v23.py:37-43` and `:76-81` use that older file to decide validation/ranking evidence groups.

What is wrong:
The post-processor and final assembler can disagree about which rows have ADS-B evidence. That changes which blend regime a row receives (`wE` versus `wN`) and can make validation grouping inconsistent with the system D path.

Evidence:
Confirmed by diagnostics:
- The two feature files do not have the same id set.
- Evidence mask differs on 3,587 train rows and 3 ranking rows.
- For the available Jan+Jul `post_v21test` artifact, the Jan+Jul validation mask happened to match, so the current observable ranking effect is tiny.

Suggested fix:
Make `assemble_v23.py` accept the same `--feat` path used by `post_v23.py`, or better, write the exact evidence/no-evidence gate into `rank_<tag>.parquet`/`val_<tag>.parquet` and consume that instead of recomputing it from a separate file.

Rough impact:
Tiny on the current ranking artifacts (3 rows), but it is a real path mismatch and may be larger for the intended all-12-month v23 run.

### 4. LOW/MEDIUM: corrector training has dead filtering code and trains final ranking corrector on all eligible rows, not `trainable`

Files/lines:
- `research_jump_2026_10_05/post_v23.py:186` defines `trainable = ev & (D.y < 85000) if False else ev`.
- `research_jump_2026_10_05/post_v23.py:195-199` trains OOF folds on `ev`.
- `research_jump_2026_10_05/post_v23.py:223-226` refits ranking corrector on `ev & cm`.

What is wrong:
The `if False` makes the target-quality filter unreachable. If the 12-month run has placeholder/extreme labels or rows whose residual is not a normal corrector target, the ranking corrector will learn from them. The optional `--mixcorr` branch does use a cleaner normal-row filter, which suggests the broad training set may not be intended.

Evidence:
Static confirmed. On the available Jan+Jul artifact there are no `y >= 85000` eligible rows and only 93 eligible rows with `y > 7200`, so this is not a demonstrated Jan+Jul failure. It remains a transfer-risk hypothesis for the full 12-month v23 run.

Suggested fix:
Replace the dead assignment with an explicit policy, e.g. `trainable = ev & (D.y < 85000)` or `ev & (D.is_fill == 0) & (D.y <= 7200)` depending on the intended residual target. Use `trainable & cm` consistently for OOF and final refit, and print excluded counts by month/airport.

Rough impact:
Probably low on the available Jan+Jul artifact; unknown for 12 months. Could matter if a small number of large synthetic labels are included in final refit.

## Checked Clean

- Ranking MVT_ID alignment in the available `post_v21test` output: 344,841 unique rank rows, all orderable to the template.
- Validation joins in `assemble_v23.py` on the available artifacts: 344,419 rows in A/B/C/D and zero rows lost by the inner join.
- `tail_patch.py` and `post_lirf_arrival.py` candidate sets do not overlap on current ranking data: 18 tail candidates, 18 arrival candidates, 0 overlap.
- Base notebook submission assembly maps predictions to the template by unique `MVT_ID`, not by raw position.
- `blend3.py` aligns A/B/C submissions by `MVT_ID_mvt` and asserts row count/identity before blending.
- The Rome target-encoding helpers exclude held-out months in `exp3_classifier.py`/`exp13_endtoend.py`; I did not see direct fold-label leakage there.
