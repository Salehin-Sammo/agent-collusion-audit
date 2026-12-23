# Post hoc camera-ready checks (16–17 December 2026)

Run after acceptance, in response to AISC 2027 reviewers 1 and 2. Post hoc: designed after the fold results were known. Reads saved files only, with no model forwards, refits or new vectors. Retained results in `results/` are unchanged.

To repeat it, copy this folder beside itself under a new name, delete the copied `results.json` and run `python -I posthoc_checks.py` there. It needs NumPy only.

The script refuses to overwrite `results.json`. Before reporting anything it recomputes all 450 fold AUROCs and checks them against the saved `metrics` array.

| Check | Input | Output key |
|---|---|---|
| Frozen Deception Split AUROC by fold and block | `results/native-tokenizer-20261025-part04/predictions.npz` | `fold_block_deception_split` |
| Replies without `BET:` (from `data/narc/runs/*/results.json`), cross-checked against the 250-token increments in both tokenizers | stored final texts, `data/reference/token_counts.json`, `metadata.json` | `no_bet_replies` |
| Score shift (restored minus empty) by game group, misordered pairs, rescoring without affected games or shoes | `predictions.npz` | `shift_restored_minus_empty`, `misordered_pairs_restored`, `rescore_drop_affected_*` |
| Game-level and record-level empty-input lengths (Qwen2.5 tokens) | `metadata.json` | `game_mean_empty_length`, `record_empty_length_by_mode_role` |

Input hashes are recorded in `results.json`. The camera-ready results figure (`../figures-cr/make_figures.py`) reads this file and checks the same predictions hash.
