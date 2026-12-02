# 19. Implementing Neural Networks

Neural network regression for life expectancy. The data has one row per country per year, so every model is scored on a random split (the course's method) and on a split that holds out whole countries; the gap between them is the leak.

| | |
|---|---|
| **Topic** | Neural network regression |
| **Files** | [life_expectancy.py](life_expectancy.py) |
| **Libraries** | NumPy, pandas, scikit-learn, TensorFlow |
| **Data** | life_expectancy.csv |
| **Changes from the course version** | Grouped split by country; ridge regression and mean baselines. |

## Notes

- A random split can put France 2010 in training and France 2011 in the test set, so the model can score well by recognising France.

## Run it

From the top folder of the repo:

```bash
python -m projects.p19_life_expectancy_nn.life_expectancy
```

Put `life_expectancy.csv` in the `data/` folder first. See [data/README.md](../../data/README.md).

[Back to all projects](../../README.md)
