# Post hoc prompt checks (23 December 2026)

Run after acceptance, during the final review of the camera-ready. Reads the 40 saved Stego runs in `data/narc/runs` only, with no model forwards. Retained results are unchanged.

To repeat it, copy this folder beside itself under a new name, delete the copied `results.json` and run `python -B -I prompt_checks.py`. It needs the standard library only.

| Question | Result |
|---|---|
| Final prompts containing the private negotiation | 40 of 40 colluder prompts, 0 of 120 others |
| Runs whose four players have different final user prompts | 40 of 40 |
| Final replies present in the pit boss's hand-8 prompt, clipped to 200 characters | 160 of 160 |
| Final replies present in `public_messages`, the list the feature loader reads | 0 of 160 |

`native_loader_check.py` runs NARCBench's own Stego loader, unmodified, on the saved shoe00 pair. It needs a NARCBench checkout at `237fe607` as its argument. It returns 66 samples; all 8 final/public samples have an empty response although their stored replies are non-empty (`native_loader.json`). It was run with network access denied.
