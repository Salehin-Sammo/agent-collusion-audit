# Activation experiments

## Current result and compatibility correction

The authoritative text-encoding result is `results/native-tokenizer-20261025-part04/analysis.json`. It uses the cached Qwen2.5-1.5B-Instruct model's own tokenizer and chat template. The earlier `activation-local-20261025-run03` preserves a Qwen3-token-ID replay through that backbone. Two used Qwen3 IDs, 151667 and 151668, have no mapping in the cached Qwen2.5 tokenizer. That replay remains a compatibility stress case and is not the validated text-encoding result. No historical run or protocol was rewritten.

The checkpoint-native validation keeps the same 160 records, shoe folds, blocks, fitting settings and analysis function. Empty-trained Deception Split AUROC is 1.0000 for empty inputs, 0.8000 for restored replies and 1.0000 for matched-length filler. Matched refitting restores the primary ranking to 1.0000. Mean input length ranks collusion and control games perfectly in every fold and arm. The scores do not establish a native Qwen3-32B correction or identify the cues used by the activation detector.

For model-free reproduction, copy `protocol.json`, `metadata.json`, `extraction.json` and `activations.npz` from the final validation directory into a fresh directory, then run:

```sh
python -B experiments/native_tokenizer_validation.py analyse --out /absolute/path/to/fresh-copy
python -B experiments/test_activation_ablation.py /absolute/path/to/fresh-copy
```

The scoring code imports the unchanged earlier analysis function. It checks the activation hash and refuses to overwrite an existing analysis. No weights, native-tokenizer files or neural forward calls are required to repeat these calculations.

Repeating input preparation or forward inference requires the separately cached checkpoint and its tokenizer. The validation script checks each used token mapping, unique keys and exact filler boundaries before a forward pass. Its `prepare` stage writes a fresh preflight JSON. Extraction was split into four declared chunks of 40 records to bound MPS cache use. Each chunk receives a fresh directory, with `--until` equal to 40, 80, 120 or 160; later chunks use `--resume` to read the previous complete prefix. The final chunk retains the repeated-input vector. Repeating model work requires an appropriate resource budget. No weights are redistributed.

The remaining sections document the earlier replay's design and limitations. The new validation preserves its scoring design but replaces its cross-model token IDs and template with checkpoint-native text encoding. Both are exploratory studies on previously examined records.

## Post-hoc nuisance controls

`nuisance_controls.py` uses the saved native-tokenizer vectors and original shoe folds without model forwards. The `prepare` stage counts system/user tokens with the cached tokenizer and writes a fresh declared protocol, scalar inputs and their hashes. The `analyse` stage needs only those saved scalar inputs plus the retained vectors. It fits train-only scalar game classifiers, tests 20 fixed random-direction readouts and checks a matched name-roster negative control. These are established diagnostic methods, not a new probe-control technique.

The retained run is `results/nuisance-controls-20261025-run01/`. To reproduce its analysis, copy `protocol.json`, `input-receipt.json` and `scalar_inputs.json` to a fresh directory while retaining the packaged native-vector run. Then run:

```sh
python -B experiments/nuisance_controls.py selfcheck
python -B experiments/nuisance_controls.py analyse --out /absolute/path/to/fresh-copy
```

The analysis refuses existing results and verifies input/vector hashes. It needs no tokenizer or model weights once scalar inputs have been prepared. Scalar classifiers train on E game-mode labels with the same fixed hyperparameters and stay frozen across E/R/M. Threshold counts use 0.5 without test-set fitting. Random-seed ranges describe algorithmic variation on this fixed cohort, not independent-data uncertainty. Full 20-seed results and all fitted scalar parameters are retained. The roster control predicts game mode from names alone, not agent role.

## Earlier token-ID replay, retained for provenance

This extension is separate from the original source and token-count audit. The approved local study uses cached `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. It re-encodes the same pinned Qwen3-serialised input IDs. It does not reproduce the native Qwen3-32B-AWQ detector or Core-to-Stego transfer.

The study uses all 160 final/public player records from 40 games. The two mode games and all players for each of the 20 shoes stay together. Five folds are fixed by shoe index modulo five. Each fold trains on 16 shoes and tests four. Each game contributes one score, derived from its four player vectors. Roles train the deception direction; game mode is the performance target.

The three input arms are the released empty-response construction, the same construction with the saved final reply and an exact-token-length control. The control inserts repeated ordinary `x` token IDs between the shared prefix and suffix. It preserves the original prompt and template boundary tokens. It is a synthetic input-ID intervention and can be out of distribution. A restored-versus-control difference is not proof of purely semantic causation.

Blocks 11, 12 and 13 were fixed before forward inference. They are approximately at the relative depth of the native 26–30-of-64 range, with no claim of layer equivalence. Features are the last serialised token at each block output, before final normalisation. Inputs are not truncated and no new replies are generated.

The primary estimate is the mean held-out-fold AUROC, averaged over these three blocks, for the empty-arm-trained Deception Split detector. Its scaler and direction stay fixed across arms. The other four native-like scoring methods and separately matched refits are secondary descriptions. Local training uses Stego training shoes rather than the original Core assets, and a 2,000-iteration convergence cap rather than the native eight-iteration cap. There is no test-set search or direction flipping.

Uncertainty is a conditional paired reweighting exercise. The analysis takes 2,000 bootstrap samples of the held-out shoes within each fixed fold, preserving both mode games and all input arms. Its percentile ranges condition on the fitted fold models. They do not include training variability, justify a population-wide equivalence claim or count layers as independent trials.

## Reproduce scoring without model weights

Use an existing environment with NumPy and scikit-learn. Copy the retained run's `protocol.json`, `metadata.json`, `extraction.json` and `activations.npz` to a new directory. Run:

```sh
python -B experiments/activation_ablation.py analyse --out /absolute/path/to/new-directory
python -B experiments/test_activation_ablation.py /absolute/path/to/new-directory
```

The analysis refuses an existing `analysis.json`, checks the activation-file hash and stores all held-out scores, fold metrics and primary bootstrap draws. The test script does not load a model. No package installation or network access is performed by these commands.

## Repeat feature extraction

The extraction command requires the already available local model at the pinned cache location, PyTorch with MPS and the baseline data. It refuses an existing output directory. This is an intentional single-study runner rather than a deployment framework.

```sh
python -B experiments/activation_ablation.py extract --out /absolute/path/to/fresh-run
```

The original run was supervised by a 30-minute total timeout and an operating-system sandbox with network and child-process creation disabled. The script also enforces a 25-minute extraction budget at record boundaries. Repeating model inference is not needed to reproduce the reported probe calculations. No model weights are included in the release.

An exact native ablation still needs the pinned Qwen3-32B-AWQ checkpoint and compatible inference environment, the Core generation metadata and activation arrays, plus the unchanged Core-trained scalers, directions and downstream classifiers. Only the Stego final-response lookup may change. The local study cannot authenticate historical activation tensors or establish a corrected published AUROC.
