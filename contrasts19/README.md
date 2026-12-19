# Paired decisions on MICCS

Run from the repository root with Python 3.11 or later.

    python -B contrasts19/replay.py

Each row of common.csv groups requests with the same registration budget, anonymous reference stratum and correctness pattern. A 1 indicates a correct prediction. The count is the multiplicity of that pattern. The 8,800 requests recur under both budgets. The two budgets are assessed separately. The counts preserve joint outcomes within a budget, including cases where two readouts have equal accuracy and different correct predictions. No request text, raw category or model input is included.

N selects the nearest three and R uses conditional segment improvement. E takes the best edge, S preserves the ratio of the first two weights and T refits all three. B4 scores the four triangle faces of the fixed quadruple. Line4 adjusts just the fourth weight starting at the T fit. H4 jointly fits all four. Seq4 continues the sequential path instead. The two four-point paths can select different fourth examples. Their comparison measures equal support budgets. Only B4, Line4 and H4 hold the quadruple fixed.

The interaction is (RT − RE) − (NT − NE) on the correctness scale. It is a signed contrast, not a count of distinct improved requests. The second file, draws.csv, groups six Cap-10 registrations in the same way. These draws share queries. They do not provide six independent tests.

From the unpacked numerical supplement, NumPy can reconstruct both public count files and check them against the evidence.

    python -B code/contrasts19/replay.py --supplement .

To export a separate copy, add --export NEW_DIRECTORY. This directory must be absent.
