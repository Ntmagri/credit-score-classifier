# Credit Score Classifier

A machine learning model that classifies bank customers into credit score categories (Good, Standard, Poor) to support automated credit line decisions.

## The Problem

A bank needs to decide how much credit to offer new customers, and whether to offer credit at all. Instead of manually reviewing each customer's financial history, this project builds a model that predicts a customer's credit score category based on their financial profile, so credit decisions can be automated and scaled.

## Approach

1. Loaded historical data for 100,000 customers, including salary, number of bank accounts/credit cards, loan interest rates, payment delays, credit mix, total debt, credit utilization, and monthly investment behavior.
2. Encoded categorical fields (profession, credit mix, payment behavior) into numeric values using Label Encoding.
3. Split the data into training and test sets.
4. Trained and compared two classification models:
   - **Random Forest / Decision Tree**
   - **K-Nearest Neighbors (KNN)**
5. Selected the best-performing model and used it to classify a new, unseen batch of customers.

## Results

| Model | Accuracy |
|---|---|
| **Random Forest (Decision Tree)** | **82.4%** |
| K-Nearest Neighbors (KNN) | 73.2% |

![Model Accuracy Comparison](screenshots/model_accuracy_comparison.png)

The Random Forest model was selected as the final model due to its higher accuracy and stronger resistance to overfitting on this dataset, and was used to classify new customers into Good, Standard, or Poor credit score categories.

## Tools

- Python, pandas
- scikit-learn (RandomForestClassifier, KNeighborsClassifier, LabelEncoder, train_test_split, accuracy_score)

## Run it yourself

```bash
pip install pandas scikit-learn
jupyter notebook CustomerScoreAnalyse.ipynb
```

`clientes.csv` (historical training data) and `novos_clientes.csv` (new customers to classify) are included in this repo.

## Data Source

This project uses a public educational dataset from Hashtag Programação's Python training material, commonly used for credit scoring classification exercises.
