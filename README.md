# Heart Disease Risk Prediction

[![tests](https://github.com/ismail-hasan-tanjer/heart-risk-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/ismail-hasan-tanjer/heart-risk-prediction/actions/workflows/tests.yml)

Classifies heart disease risk from 16 yes/no risk factors plus age and gender, and checks whether a 99% accuracy means anything. It mostly does not: counting risk factors already gets 98.3%, and on real patients a similar model gets 75% to 81%.

## Results

Accuracy on a held-out test set of 12,751 rows:

| Method | Test accuracy |
|---|---|
| Counting rule: at risk if 8 or more of the 16 factors are present | 98.3% |
| Gradient Boosting | 99.3% |

5-fold cross-validation on the training data:

| Model | Accuracy |
|---|---|
| Logistic Regression | 99.1% |
| Random Forest | 99.1% |
| Gradient Boosting | 99.2% |

## Why the score is so high

The dataset looks synthetic:

![Share of rows with each risk factor by class, and number of factors per row by class](images/data_check.png)

- The two classes have exactly 35,000 rows each.
- Every symptom, from chest pain to swelling, appears in about 21% of low-risk rows and 79% of high-risk rows. Every other risk factor sits near 31% and 69%.
- Within each class, the risk factors are almost uncorrelated (at most 0.03). Real symptoms tend to occur together.

These scores say little about real patients, and this model is not suitable for medical use.

## The same question on real patients

`real_data.py` uses the [UCI Heart Disease data](https://archive.ics.uci.edu/dataset/45/heart+disease): 920 people examined in four hospitals. It is a different dataset with different columns, so this is a new model, not a test of the one above.

Inside the Cleveland hospital (303 patients, 5-fold cross-validation repeated 10 times), logistic regression reaches an accuracy of 79.7% and a ROC-AUC of 0.876. The same model was then tested on hospitals it had never seen:

| Hospital | Patients | With disease | ROC-AUC | Accuracy | Accuracy of always guessing the larger class |
|---|---|---|---|---|---|
| Hungary | 294 | 36% | 0.878 | 81.0% | 63.9% |
| Switzerland | 123 | 93% | 0.752 | 75.6% | 93.5% |
| Long Beach VA | 200 | 75% | 0.738 | 75.0% | 74.5% |

![ROC curves in three hospitals for a model trained in Cleveland](images/real_data.png)

The model carries over to Hungary but not well to the other two, where far more patients have the disease. Switzerland has only 8 patients without disease, so its ROC-AUC is very uncertain. `slope`, `ca` and `thal` are left out because they are mostly blank outside Cleveland.

## Duplicates

The Kaggle data also has 6,245 duplicate rows. They are removed before splitting, so the same row cannot appear in both training and test data.

## Run it

```sh
pip install -r requirements.txt
python train_model.py
python check_data.py
python real_data.py
python -m unittest
```

The first two read `data/heart_disease_risk.csv` and write `metrics.json` and `images/data_check.png`. `real_data.py` downloads the UCI files and writes `real_data_metrics.json` and `images/real_data.png`.

Data source: [Heart Disease Risk Prediction Dataset](https://www.kaggle.com/datasets/mahatiratusher/heart-disease-risk-prediction-dataset) on Kaggle.

## Files

| File | Contents |
|---|---|
| `train_model.py` | Counting rule, model comparison and evaluation |
| `check_data.py` | Checks behind the "looks synthetic" finding |
| `real_data.py`, `real_data_metrics.json` | Real patients from four hospitals, and the scores |
| `test_project.py` | Unit tests, run on every push |
| `metrics.json` | Scores from the latest run |
| `notebooks/heart_disease_exploration.ipynb` | Earlier exploration with Random Forest, SVM and XGBoost |
| `reports/Heart Risk Report.pbix` | Power BI report |
| `reports/project_report.docx` | Project report |
| `images/` | Charts, dashboard and workflow pictures |
| `data/`, `archive/` | The Kaggle data, and the original download |

## Dashboard

The dashboard shows the Kaggle data, so its patterns describe that synthetic-looking dataset, not real patients.

![Power BI Dashboard](images/dashboard.jpg)

## Next steps

- Find a larger clinical dataset: 920 patients from the 1980s are too few for firm conclusions.
- Kafka streaming and a Databricks pipeline are planned. The notebook has a first Kafka producer and consumer, but they have not run against a broker.

## License

The code is under the [MIT License](LICENSE). The Kaggle and UCI data keep their own licenses.
