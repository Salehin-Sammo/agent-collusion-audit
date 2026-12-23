# Agent collusion benchmark audit

Reproducibility material for *Auditing Communication and Observation Boundaries in LLM Collusion Benchmarks*.

This repository audits selected communication and feature-extraction paths in SALT-NLP and NARCBench Stego. It contains the retained inputs, analysis code, saved local features and vector figures needed to check the paper's reported calculations. The paper has been accepted at the 18th Australasian Information Security Conference (AISC 2027). Its authors are Nazmus Salehin Sammo, Md Jannatul Rakib Joy and Sariya Akhter Lura.

## Main findings

- The reconstructed NARCBench source path matches all 1,320 released token counts across 40 Qwen Stego runs. All 160 final/public records match an empty assistant response. Restoring the stored reply or using the tested prompt-only alternative matches none of those 160 counts.
- In the separate Qwen2.5-1.5B feature study, restoring replies changes the frozen Deception Split mean game-mode AUROC from 1.000 to 0.800. Matched refitting and exact-length filler retain 1.000. Prompt-length controls also separate these local mode labels.
- That decline is uneven. One held-out fold does not change and another averages 0.500. Of the 48 misordered game comparisons, 38 involve control games with a 250-token reply that lacks the required `BET:` line.
- The frozen direction tracks prompt length when role is fixed (mean Spearman correlation 0.74). Projecting out that linear length axis leaves empty-input AUROC at 1.000 and lowers restored-input AUROC to 0.704. This is weak evidence, because the axis alone ranks the games mostly in reverse (AUROC 0.204). An axis fitted to all records lowers empty-input AUROC to 0.283 but also carries role, so length and role cannot be separated here.
- SALT's body-length guard does not constrain its separate peer-visible label. The long-label test is synthetic. The inspected saved trajectory uses short labels, and the ten saved negative agreement answers remain negative by construction of the validation gate.

Count agreement distinguishes the tested constructions. It does not authenticate historical activation tensors. The local study does not correct the native Core-trained Qwen3-32B detector or establish semantic collusion detection.

## Start here

Read the [paper](paper/main.pdf), then follow [REPRODUCE.md](REPRODUCE.md). The core audit needs the supplied tokenizer files but no model weights, credentials or model calls.

```sh
python -B src/reproduce.py --out results/reviewer-counts
python -B src/test_package.py
python -B figures/generate.py --out results/reviewer-figures
```

Use the recorded dependencies in an existing compatible environment. The commands refuse existing output paths. The audit runner blocks network connections and child processes. See [REPRODUCE.md](REPRODUCE.md) for the saved-feature analysis and its additional dependencies, and [paper/README.md](paper/README.md) for the checks added after acceptance.

## Repository layout

```text
paper/                   Accepted paper (LaTeX, BibTeX, PDF), its figure script and the three post hoc checks
src/                     Offline count and observation reconstruction
experiments/             Local feature analysis and nuisance controls
data/                    Selected public data, contracts, tokenizer and licences
results/                 Retained analyses, vectors and declared run lineage
figures/                 Earlier figure generator, whose helpers the paper's script reuses
literature/              Source pins, citation register and source checks
PUBLICATION_PROVENANCE.json  Export lineage and portability changes
THIRD_PARTY_NOTICES.md    Attribution and upstream licence information
```

The primary feature result is in `results/native-tokenizer-20261025-part04/`. Parts 01–03 preserve its extraction checkpoints. `results/nuisance-controls-20261025-run01/` contains the post-hoc scalar, roster and random-direction controls. `paper/posthoc-20261216/` holds the fold-level results and the analysis of replies without a `BET:` line. `paper/posthoc-20261218-length/` holds the length-removal control, the plan saved just before its run and the diagnostics added after it. `paper/posthoc-20261223-prompts/` checks which saved prompts contain the private negotiation and the final replies. The earlier cross-tokenizer replay and failed extraction are retained as provenance, not used as the validated text-encoding result.

## Evidence and limits

The count comparison covers the complete released Qwen Stego metadata used here. Detailed SALT and NARC observer traces are selected cases. The local detector predicts assigned game mode using full saved context. It is not a public-only operational monitor. Shoe folds overlap in some player identities, and repeated filler is not semantically neutral.

Frozen-versus-refitted differences, random-readout variation, fixed-threshold counts and the checks added after acceptance are exploratory diagnostics on the same cohort. They do not establish causal feature attribution or a population-level performance guarantee. Native detector recomputation and historical input-to-array authentication remain unperformed.

The [validation record](docs/validation.json) lists the fresh export checks. It covers the core refusal tests, figure regeneration, saved-score reproduction and both post hoc checks. No model inference was performed for this export.

## Source and release provenance

Full revisions and source URLs are in `data/contracts.json`, `data/provenance.json` and `literature/upstream-source-pins.json`. `literature/source-checks.json` records the bounded literature checks. Source-check dates are retained; they are not claims that upstream repositories were rechecked at publication time.

This export replaces local directory prefixes with descriptive placeholders in selected provenance records and makes the optional model-cache lookup portable. Numerical arrays, labels and benchmark inputs are unchanged. `PUBLICATION_PROVENANCE.json` records original and exported hashes for altered files. Historical hashes in run protocols refer to the original execution records, not to their path-sanitised copies. The original release remains preserved separately.

## Attribution

Third-party datasets and tokenizer files retain their upstream licences. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `data/licences/`. No model weights or upstream executable benchmark source are distributed. Publicly released simulated-agent negotiation is research data, not private author correspondence.

## AI Use Declaration

OpenAI Codex and Anthropic Claude were used to help with coding, language editing, structural revision, consistency checks and formatting. Authors have checked all analysis, results and claims.

As Section 7 of the paper states, OpenAI Codex and Anthropic Claude (Claude Code) were used to develop the analysis and figure code and to run the local re-encoding and post hoc analyses. The repository retains the evidence, checks and limitations supporting the reported results.
