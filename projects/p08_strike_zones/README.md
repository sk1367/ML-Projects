# 8. Predict Baseball Strike Zones

Learns each batter's called strike zone with an RBF support vector machine on real 2024 Statcast data, and compares the zones as an area in square feet. Only called pitches are used: the course counted swings and fouls as strikes, which say nothing about where the umpire sees the zone.

| | |
|---|---|
| **Topic** | Support vector machines |
| **Files** | [strike_zones.py](strike_zones.py), [svm_plot.py](svm_plot.py) |
| **Libraries** | NumPy, pandas, Matplotlib, scikit-learn, pybaseball |
| **Data** | MLB Statcast via pybaseball (synthetic pitches only with --synthetic) |
| **Changes from the course version** | Real data; called pitches only; zone area comparison; synthetic data can no longer be used silently. |

## Notes

- The question: do umpires call a bigger zone for some batters than others?
- C and gamma are tuned by cross-validation on training pitches only.
- Real data needs `pip install pybaseball`.

## Run it

From the top folder of the repo:

```bash
python -m projects.p08_strike_zones.strike_zones
python -m projects.p08_strike_zones.strike_zones --synthetic
```

[Back to all projects](../../README.md)
