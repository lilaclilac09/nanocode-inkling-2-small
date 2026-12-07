# Video LoRA Patch Evaluation Rubric (Written BEFORE Running Step 5)

Each output in `results/lora_compare/` is scored on four fixed criteria:

1. **Style match (0–5):**
   - `5`: Matches the brief's target look/atmosphere (WARM: warm storytelling & environment; HOLLYWOOD: production-level finish; NONE: clean neutral cut without forced styling).
   - `3`: Partially matches style or neutral fallback when brief had no style requirement.
   - `0`: Missing / BLOCKED (weights unavailable) or wrong style applied.
2. **Quality (0–5):**
   - `5`: Valid playable video output (`ffprobe` confirms valid video stream, expected duration, non-zero frames, clean cuts).
   - `0`: Missing / BLOCKED or corrupted output.
3. **Latency (seconds):** Wall-clock time from brief submission to output file written (or `NA` if BLOCKED).
4. **Cost (USD):** API/compute spend in USD (`$0.00` for local execution; `NA` if BLOCKED).

## Honesty rule

If a LoRA patch's weights (`WARM` or `HOLLYWOOD`) are not present on the machine, that patch is recorded as `BLOCKED` with `style_match=0`, `quality=0`, `passed=no`, and the exact reason. Never fake a LoRA with a color filter and pretend it is the Inkling LoRA patch.
