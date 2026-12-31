Original scripts behind the held-out R² values posted in issue #13, unmodified except for the two added on 31 December 2026. Run from this folder with `ax-platform==0.5.0`. For a readable version that opens in Colab, use `../loco_cv_rf_vs_saasbo.ipynb`.

- `common.py`: loads `results.csv` (copied from PR #7), defines the 23 conditions, rescales volumes to 5 mL
- `rf.py`: random forest (R² = -0.40, mean of 5 seeds)
- `gp.py`: SAASBO GP through Ax. `for i in $(seq 0 11); do python gp.py cv $i 12; done` writes `out_cv_*.json`; pooling the `y` and `mu` values gives R² = -0.06, Pearson r = 0.22
- `gpshap2.py`: same GP. `python gpshap2.py cv fix learned $k` for k = 0..22 uses the corrected Feb 23 EDOT value (R² = -0.01); `rec` instead of `fix` uses the data as recorded and writes the files `corr.py` reads
- `corr.py`: Pearson r and the shuffled-condition check
- `gp_campaign_settings.py`: added 31 December 2026. The GP with the bounds and zero noise of the script that generated the final batch, and the same with noise inferred. 
- `make_predictions.py`: added 31 December 2026. Collects those fits (3 seeds), adds the random forest (5 seeds), and writes `../paper/data/loco_predictions.csv`
