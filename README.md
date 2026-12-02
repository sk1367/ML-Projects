# Machine Learning Projects

22 machine learning projects based on/from Codecademy's course projects, from Python classes to convolutional neural networks. Each project has its own folder with a short explanation and the code.

## Projects

### Part 1: Python and data preparation

| # | Project | Topic | Data |
|---|---|---|---|
| 1 | [Class Objects to Store Patient Information](projects/p01_patient_records/) | Python classes (OOP) | None |
| 2 | [Transforming Data into Features](projects/p02_review_features/) | Feature engineering | reviews.csv |

### Part 2: Regression and classification

| # | Project | Topic | Data |
|---|---|---|---|
| 3 | [Honey Production](projects/p03_honey_production/) | Linear regression | honeyproduction.csv (downloaded and cached automatically) |
| 4 | [Predicting Credit Card Fraud](projects/p04_fraud_detection/) | Logistic regression | transactions_modified.csv |
| 5 | [Cancer Classifier](projects/p05_cancer_knn/) | K-nearest neighbours | scikit-learn built-in breast cancer dataset |
| 6 | [Find the Flag!](projects/p06_flag_tree/) | Decision trees | UCI Flags dataset (downloaded and cached automatically) |
| 7 | [Email Similarity](projects/p07_email_similarity/) | Naive Bayes | 20 Newsgroups (downloaded by scikit-learn) |
| 8 | [Predict Baseball Strike Zones](projects/p08_strike_zones/) | Support vector machines | MLB Statcast via pybaseball (synthetic pitches only with --synthetic) |

### Part 3: Model tuning and feature selection

| # | Project | Topic | Data |
|---|---|---|---|
| 9 | [Predicting Wine Quality](projects/p09_wine_regularisation/) | Regularisation (L1 and L2) | wine_quality.csv |
| 10 | [Classifying Raisins with Hyperparameter Tuning](projects/p10_raisin_tuning/) | Grid search and random search | Raisin_Dataset.csv |
| 11 | [Wrapper Methods](projects/p11_feature_selection/) | Feature selection | obesity.csv |
| 12 | [Building ML Pipelines](projects/p12_ml_pipelines/) | scikit-learn pipelines | bone-marrow.arff |

### Part 4: Ensemble methods

| # | Project | Topic | Data |
|---|---|---|---|
| 13 | [Predicting Income over $50K with Random Forests](projects/p13_income_random_forest/) | Random forests | UCI Adult (downloaded and cached automatically) |
| 14 | [Predicting Income over $50K with Boosting](projects/p14_income_boosting/) | AdaBoost and gradient boosting | UCI Adult (downloaded and cached automatically) |

### Part 5: Unsupervised learning and recommenders

| # | Project | Topic | Data |
|---|---|---|---|
| 15 | [Handwriting Recognition with K-Means Clustering](projects/p15_handwriting_kmeans/) | K-means clustering | scikit-learn built-in digits dataset |
| 16 | [PCA on Telescope Data](projects/p16_pca_telescope/) | Principal component analysis | telescope_data.csv |
| 17 | [Book Recommender](projects/p17_book_recommender/) | Collaborative filtering | goodreads_ratings.csv |

### Part 6: Neural networks and deep learning

| # | Project | Topic | Data |
|---|---|---|---|
| 18 | [Perceptron Logic Gates](projects/p18_perceptron_gates/) | Perceptrons | None (truth tables) |
| 19 | [Implementing Neural Networks](projects/p19_life_expectancy_nn/) | Neural network regression | life_expectancy.csv |
| 20 | [Deep Learning Regression with Admissions Data](projects/p20_admissions_nn/) | Neural network regression and tuning | admissions_data.csv |
| 21 | [Deep Learning Classification with Heart Failure Data](projects/p21_heart_failure_nn/) | Neural network classification | heart_failure.csv |
| 22 | [Classifying Galaxies with Convolutional Neural Networks](projects/p22_galaxy_cnn/) | Convolutional neural networks | galaxydata.npz (downloaded and cached automatically) |

## Run a project

Install the libraries, then run any project from the top folder of the repo:

```bash
pip install -r requirements.txt
python -m projects.p05_cancer_knn.cancer_knn
```

Projects 1, 5, 15 and 18 need no data files or downloads. Others download their data on first run, or need a file placed in `data/` ([details](data/README.md)). Figures are saved to `outputs/`.

Some libraries are only needed by certain projects: TensorFlow (19 to 22), scikeras (20), Flask (22), scikit-surprise (17) and pybaseball (8).

## Folders

- `projects/`: one folder per project
- `mlf/`: helpers shared by the projects
- `data/`: where local datasets go

## Credits

The project ideas and several datasets come from [Codecademy](https://www.codecademy.com/).
