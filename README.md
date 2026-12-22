# Heart Disease Risk Prediction

Classifies heart disease risk from 16 yes/no risk factors plus age and gender, and checks whether a 99% accuracy means anything. It mostly does not: counting risk factors already gets 98.3%.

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

![Share of rows with each risk factor by class, and number of factors per row by class](data_check.png)

- The two classes have exactly 35,000 rows each.
- Every symptom, from chest pain to swelling, appears in about 21% of low-risk rows and 79% of high-risk rows. Every other risk factor sits near 31% and 69%.
- Within each class, the risk factors are almost uncorrelated (at most 0.03). Real symptoms tend to occur together.

These scores say little about real patients, and this model is not suitable for medical use.

The data also has 6,245 duplicate rows. They are removed before splitting, so the same row cannot appear in both training and test data.

## Run it

```sh
pip install -r requirements.txt
python train_model.py
python check_data.py
```

Both read `heart_disease_risk_clean_dataset_.csv`. The first writes `metrics.json`, the second `data_check.png`.

Data source: [Heart Disease Risk Prediction Dataset](https://www.kaggle.com/datasets/mahatiratusher/heart-disease-risk-prediction-dataset) on Kaggle.

## Files

| File | Contents |
|---|---|
| `train_model.py` | Counting rule, model comparison and evaluation |
| `check_data.py` | Checks behind the "looks synthetic" finding |
| `metrics.json` | Scores from the latest run |
| `heart+disease_.ipynb` | Earlier exploration with Random Forest, SVM and XGBoost |
| `Picture of heart  risk analysis.pbix` | Power BI report |
| `documentation of this project-heart-disease--.docx` | Project report |

## Dashboard

![Power BI Dashboard](https://github.com/ismail-hasan-tanjer/heart-risk-prediction/blob/main/Picture%20of%20heart%20%20risk%20analysis_page-0001.jpg)

## Next steps

- Repeat the analysis on real clinical data.
- Kafka streaming and a Databricks pipeline are planned. The notebook has a first Kafka producer and consumer, but they have not run against a broker.
