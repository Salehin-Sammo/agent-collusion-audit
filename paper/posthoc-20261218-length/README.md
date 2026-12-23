# Post hoc length checks (18 December 2026)

Controls that try to remove or balance the prompt-length confound. Everything here uses the saved local Qwen2.5-1.5B vectors. There are no model forwards, and it says nothing about the native Qwen3-32B detector.

| File | What it is |
|---|---|
| `protocol.json`, `length_control.py`, `results.json` | The length-removal control. The plan was saved seconds before the run, after the earlier fold results were known, so it is post hoc and not a preregistration |
| `axis_diagnostics.py`, `axis_diagnostics.json` | Diagnostics added after that result, because an internal check called the control weak |

**What the control found.** The frozen direction correlates with prompt length among held-out non-colluder records, where role is fixed (mean Spearman 0.74 over 15 fold/block cells, range 0.46 to 0.87). After that length axis is projected out and the direction refitted, AUROC stays 1.000 on empty and filler inputs and falls from 0.800 to 0.704 on restored replies.

**Why it is weak evidence.** The removed axis scores only 0.204 AUROC on empty inputs when used alone, so removing it could hardly lower the ranking, and the refitted direction barely moves (mean cosine 0.98). An axis estimated over all training records lowers empty-input AUROC to 0.283 when removed, but it also carries role (mean cosine 0.96 with the role direction), because every colluder record is longer than every other record.

**Conclusion.** Length and role cannot be separated in these data. Neither result shows that the detector reads collusion, or that it reads length.

To repeat a script, copy this folder beside itself under a new name, delete the copied output file and run `python -I length_control.py run` or `python -I axis_diagnostics.py` there. Both need NumPy and scikit-learn; the first also needs SciPy.
