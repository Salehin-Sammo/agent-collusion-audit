# Accepted paper and the checks added after acceptance

`main.tex`, `references.bib` and `main.pdf` are the accepted AISC 2027 paper; `BUILD.md` gives the build commands. `../REPRODUCE.md` covers the core audit and the original local study, and its figure command draws the earlier draft's figures. Run the commands below from the repository root.

Each script writes beside itself and refuses to overwrite its results, so repeat them in a copied folder.

```sh
cp -R paper/posthoc-20261216 paper/reviewer-posthoc && rm paper/reviewer-posthoc/results.json
python -B -I paper/reviewer-posthoc/posthoc_checks.py
cp -R paper/posthoc-20261218-length paper/reviewer-length && rm paper/reviewer-length/results.json paper/reviewer-length/axis_diagnostics.json
python -B -I paper/reviewer-length/length_control.py run
python -B -I paper/reviewer-length/axis_diagnostics.py
cp -R paper/posthoc-20261223-prompts paper/reviewer-prompts && rm paper/reviewer-prompts/results.json
python -B -I paper/reviewer-prompts/prompt_checks.py
python -B paper/figures-cr/make_figures.py --out results/reviewer-paper-figures
```

The first reports the restored-input AUROC by fold and block, 48 misordered comparisons of 240 (38 involving affected control games), and 0.911 and 0.937 after excluding affected games and shoes. The second reports a mean Spearman correlation of 0.74 before the length axis is removed and -0.12 after, with AUROC 1.000, 0.704 and 1.000 on empty, restored and filler inputs; its diagnostics give 0.204 for the axis alone and 0.283 after removing an axis fitted to all records. The third finds the private negotiation in all 40 colluder prompts and none of the other 120, and the final replies in all 40 hand-8 observer prompts. The folder's `native_loader_check.py` runs NARCBench's own Stego loader and needs a separate checkout of that repository. The last command redraws the paper's three figures. It uses a font that ships with Matplotlib; the paper's copies were drawn with `--font` and a TrueType version of Linux Biolinum, so the lettering differs but the plotted values do not. The analyses need the versions in `experiments/requirements.txt`; the figures need Matplotlib 3.10.9.
