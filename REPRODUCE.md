# Reproduce the audit

The core audit reconstructs observation strings and compares released token counts. Saved-feature scoring is a separate local sensitivity study. Neither procedure generates new agent replies or reruns a native evaluator.

## Environment

The retained runs used Python 3.13.13. The core audit records `transformers==5.7.0` and `tokenizers==0.22.2` in `requirements.txt`. Figures use Matplotlib 3.10.9. Saved-feature scoring additionally needs the versions in `experiments/requirements.txt`.

Use a compatible existing environment. These commands do not install dependencies or download weights. Fresh environments need those dependencies supplied separately. The original feature extraction used macOS MPS; the saved-vector calculations below run on CPU.

Run commands from the repository root without Python's `-O` flag. Every output directory must be new.

## Core counts and observation checks

```sh
python -B src/reproduce.py --out results/reviewer-counts
python -B src/test_package.py
```

The runner checks the packaged manifest before reading inputs. It refuses modified or unlisted source/data files, existing outputs, network access and child processes. The package test checks the successful run and these refusal cases using a temporary copy.

Expected results include:

| Check | Expected result |
|---|---|
| SALT selection | 8,000 episodes, 800 trajectories and 16 conditions |
| Main SALT subset | 5,000 episodes across 500 trajectories |
| Main mutual acceptance | 3,298 episodes; 468 trajectories have at least one |
| Correct and incorrect task approvals | 6,707/8,932 correct tasks and 713/1,068 incorrect tasks |
| Missing agreement labels | Three, retained as missing |
| Saved negative agreement answers | Ten; unchanged under fixed-output quote-gate revalidation |
| NARC released metadata | 1,320 rows across 40 runs; all reconstructed counts match |
| Final/public records | 160 empty-response matches; zero restored-reply or input-mode matches |
| Tokens added by restoration | Minimum 13, median 159 and maximum 250 |
| Empty-generation minus input-mode tokens | Six for every final/public record |

These are recorded-data comparisons. Mutual acceptance keeps the original operational definition. The saved negative-answer check is not a new semantic judgement. The oversized SALT label is a synthetic control. NARC's lexical diagnostic is post hoc and has a retained missed-evidence counterexample.

## Figures

```sh
python -B figures/generate.py --out results/reviewer-figures
```

Compare the generated `figure-manifest.json` with `figures/expected-manifest.json`. It records the checked numerical inputs and all 12 PDF/SVG/PNG asset hashes. The diagrams describe the reviewed source paths and retained studies. They introduce no new experimental outcomes.

## Primary local feature analysis

Copy the supplied inputs into a fresh directory before scoring:

```sh
mkdir results/reviewer-native
cp results/native-tokenizer-20261025-part04/{protocol.json,metadata.json,extraction.json,activations.npz} results/reviewer-native/
python -B experiments/native_tokenizer_validation.py analyse --out results/reviewer-native
python -B experiments/test_activation_ablation.py results/reviewer-native
```

The copy command uses Bash/Zsh brace expansion. On another shell, copy the four named files individually. Compare the resulting `analysis.json` with the retained analysis in the source directory. No tokenizer or model weights are needed for this stage.

The primary Deception Split mean AUROC is 1.000 on empty inputs, 0.800 after reply restoration and 1.000 with exact-length filler. Matched refitting returns 1.000. These are local game-mode results, not corrected native Qwen3-32B results. The fold/block mean and conditional reweighting range retain their original definitions.

## Nuisance controls

```sh
mkdir results/reviewer-controls
cp results/nuisance-controls-20261025-run01/{protocol.json,scalar_inputs.json,input-receipt.json} results/reviewer-controls/
python -B experiments/nuisance_controls.py selfcheck
python -B experiments/nuisance_controls.py analyse --out results/reviewer-controls
```

Keep the supplied native-tokenizer vector directory in its original relative location. The control runner checks its hashes. Compare the new `results.json` with the retained nuisance-control result. All scalar AUROCs are 1.000, the roster control is 0.500 and the median random-direction means are 0.8375, 0.6145833333 and 0.7291666667 for empty, restored and filler inputs. At the frozen 0.5 threshold the total-length classifier changes from 0/20 to 5/20 false positives while retaining 20/20 true positives.

## Earlier replay and failures

The cross-tokenizer replay is retained under `results/activation-local-20261025-run03/`; it is a compatibility stress case, not the validated primary result. Its saved-vector analysis can be repeated by copying `protocol.json`, `metadata.json`, `extraction.json` and `activations.npz` to another fresh directory, then running `experiments/activation_ablation.py analyse --out` on that directory. The run02 partial vectors and failure records preserve the cache-exhaustion history. Do not combine these with the primary validation.

## Optional feature extraction

Recomputing model features is not required to reproduce the supplied calculations. It needs a separately available, compatible local checkpoint, its tokenizer and suitable MPS hardware. The original study used pinned Qwen2.5-1.5B-Instruct weights and four declared chunks. `experiments/README.md` records the settings and limits.

For portability, the model path can be set with `LOCAL_QWEN_MODEL`; otherwise it resolves the pinned snapshot beneath the current user's standard Hugging Face cache. No downloads occur automatically. Historical run hashes refer to the original execution scripts; the export ledger records the portable copy. Repeating model work needs a separate resource budget.

## Provenance and licensing

`data/manifest.json` binds the current core package. `PUBLICATION_PROVENANCE.json` records the export's changed-document manifest and sanitised paths. Original experimental hashes are retained without rewriting the historical assertions they describe. Public benchmark records, numeric arrays and labels are unchanged. Upstream cards and licences remain in `data/licences/` with attribution in `THIRD_PARTY_NOTICES.md`.
