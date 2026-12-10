# traffic-harvest
## Data split (locked Nov 24, 2026)
- Train: weekdays Nov 12, 13, 16-20
- Test: Nov 23, 24, Nov 30, Dec 1-3
- Excluded: weekends, Nov 25-27 (Thanksgiving)
- Data freeze: end of Dec 3
- Window: 12:00-17:50 ET, 10-minute slots
- Metric: mean absolute error (minutes), per pair and slot
- Baseline: same pair and slot, average over training days

## Reproducing the report (AM115)
Everything in the report comes from one notebook, run from this folder:

    pip install -r requirements.txt
    jupyter nbconvert --to notebook --execute --inplace final_project.ipynb
    # or open final_project.ipynb in Jupyter and Run All

About 8 minutes. Seed is recorded in the first cell (SEED = 0). Outputs go to results/.

- final_project.ipynb : the full analysis, sections 1-12
- analysis/congestion_model.py : pair model, fitting, baselines, bootstrap
- analysis/baseline.py : held-out scoring, baseline comparisons and their uncertainty (Eric Lee)
- analysis/construction.py : construction-zone natural experiment (Eric Lee)
- analysis/network_braess.py : network model, equilibrium, road add/remove
- analysis/fit_model.py, make_figures.py : command-line versions of sections 2-7 and the figures
- analysis/build_network.py : downloads the OSM network (output already committed in data/network/)
- data/travel_times.csv : harvested Mapbox durations (the notebook ignores rows after the Dec 3 freeze)
