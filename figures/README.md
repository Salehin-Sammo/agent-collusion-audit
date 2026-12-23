# Figures of the earlier draft

The accepted paper's three figures come from `paper/figures-cr/make_figures.py`, which reuses the helpers here. The text below describes the earlier four-figure draft.

These figures explain the retained audit. They do not introduce a new framework, rerun agents or change the experimental results.

| Figure | Purpose | Evidence |
|---|---|---|
| `observation_surfaces` | Show actual SALT body/label routing and NARC's unread final-response field, with the separate public-observer cut | Reviewed field paths and the finite inventory in `data/contracts.json` |
| `audit_workflow` | Connect pinned inputs to the four executed tracks, including local activations and nuisance controls | Retained source controls, observation records, token reconstruction and local-study protocols |
| `test_constructions` | Show the message arrays for empty-assistant, restored-reply and input-mode constructions, plus the same-record worked example | Pinned `data/reference/token_counts.json` |
| `restored_token_increments` | Show paired source/restored lengths and empirical cumulative token increments in two panels | The same 160 final/public records, with 80 in each recorded condition |

The first two diagrams are manually specified from reviewed paths and retained study protocols. The 2 November redesign uses connected stages, a decision branch and a common input that splits into three tested constructions. Pale fills distinguish inputs, operations and outputs; labels and line shapes preserve meaning without colour. Numerical figure content is generated from the retained file, whose SHA-256 is checked before plotting. The script checks unique record keys, group counts, the three matching outcomes, token increments, text-box bounds and visible-text canvas bounds. Labels are at least 8.5 pt at the intended full-width print size. Its small ECDF self-check includes ties and rejection of invalid increments.

Use the existing Python environment with Matplotlib 3.10.9. No package installation is needed on the preparation machine.

```sh
python -B figures/generate.py --out generated-figures
```

The output directory must be new. The script produces PDF, editable SVG and PNG files, plus `figure-manifest.json`. The current paper uses the vector PDFs in `paper/figures-v4/`; the earlier v2 and v3 assets remain preserved. The baseline `src/` and `data/` manifest is unchanged. The reproducibility ZIP contains this generator, the existing retained data and an expected figure manifest. Each layout check is recorded in that manifest. Earlier releases retain their earlier generator and figures.

The paired plot uses one source/restored length pair per final/public record. Every restored length is greater. The ECDF is descriptive. Records within a run are dependent and the curves are not treatment-effect estimates. The pooled median of 159 averages the middle values 158 and 160; it is not an observed step. Equal token counts do not authenticate historical token sequences or activation tensors. A generation prefix may open an assistant turn in serialised text even when the message array contains no assistant message.
