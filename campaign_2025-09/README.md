Code and output for the final batch of suggestions (25 September 2025), copied unmodified from commit `a47b618` on the branch of PR #8, which was closed without merging. `suggestions_202509251930.csv` holds the six suggestions with their predicted ratios.

The script reads the live Google Sheet, so running it now uses different data. It passes each measurement to Ax with a standard error of 0. The later script at the top of this repository (`indophenine_bo.py`) lets the model infer the noise and uses wider bounds.
