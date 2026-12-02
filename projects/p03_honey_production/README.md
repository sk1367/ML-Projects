# 3. Honey Production

Fits a linear trend to US honey production, then tests it on years it has not seen (2009 to 2012) against a naive 'same as last year' forecast. The 2050 projection carries a 95% prediction interval, and the script reports when the straight line would reach zero.

| | |
|---|---|
| **Topic** | Linear regression |
| **Files** | [honey.py](honey.py) |
| **Libraries** | NumPy, pandas, SciPy, Matplotlib, scikit-learn |
| **Data** | honeyproduction.csv (downloaded and cached automatically) |
| **Changes from the course version** | Out-of-time test and naive baseline; prediction interval computed from the regression formula; figure saved to file. |

## Notes

- The model is fitted to 1998-2008 and tested on 2009-2012.

## Run it

From the top folder of the repo:

```bash
python -m projects.p03_honey_production.honey
```

[Back to all projects](../../README.md)
