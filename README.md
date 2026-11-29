# Data-Mining-Project
Data Mining course project (Sharif, Spring 2024): loan approval prediction with ML models

# Loan Approval Prediction

Predicting whether a loan application will be **approved or rejected** from the information an applicant provides, using exploratory data analysis and several classification models.

Course project for **Fundamentals of Data Mining**, Department of Industrial Engineering, Sharif University of Technology (Spring 2024, instructor: Dr. Meskar).

## Problem

A lending company wants to automate its loan eligibility decision based on the details customers enter in an online application form (gender, marital status, education, dependents, income, loan amount, credit history, property area and so on). The goal is a model that predicts whether an applicant's loan will be approved.

## Dataset

- **Source:** [Kaggle: DATASET NAME](https://www.kaggle.com/) <!-- TODO: paste the exact Kaggle dataset link -->
- **Training set:** 614 applicants, 11 features and the target `Status` (Y = approved, N = rejected). About 69% of loans are approved.
- **Test set:** 367 applicants, same features, no labels.

| Feature | Description |
|---|---|
| Gender, Married, Education, Self_Employed | Binary applicant attributes |
| Dependents | Number of dependents (0, 1, 2, 3+) |
| Applicant_Income, Coapplicant_Income | Income of the applicant and co-applicant |
| Loan_Amount | Requested loan amount |
| Term | Loan term in months |
| Credit_History | 1 = meets credit guidelines, 0 = does not |
| Area | Property area: Urban, Semiurban or Rural |
| Status | **Target:** Y = approved, N = rejected |

## Approach

1. **Exploratory data analysis:** distributions of every variable, missing values, correlations, and relationships with the target.
2. **Preprocessing:** missing-value imputation, encoding of categorical variables, outlier removal with the IQR rule, transformations to reduce skewness, SMOTE oversampling for class imbalance, and feature scaling.
3. **Models:** Logistic Regression, K-Nearest Neighbors, SVM, Naive Bayes, Decision Tree, Random Forest and Gradient Boosting, with hyperparameter tuning.
4. **Evaluation:** accuracy, precision, recall, F1 and ROC curves, then comparison of all models.

## Results

<!-- TODO: fill in the numbers from your notebook -->

| Model | Accuracy | F1 |
|---|---|---|
| Logistic Regression | | |
| KNN | | |
| SVM | | |
| Naive Bayes | | |
| Decision Tree | | |
| Random Forest | | |
| Gradient Boosting | | |

**Key findings:**
- Credit history is by far the most informative feature: most applicants with a good credit history are approved, and most with a bad one are rejected.
- <!-- TODO: e.g. "[Best model] achieved the highest accuracy ([xx]%)." -->

## Known limitations

This repository contains the original course version of the project. Looking back, the evaluation has some weaknesses, so the reported scores are likely **optimistic**:

- SMOTE oversampling was applied before the train/test split, so synthetic samples based on test data leaked into training.
- Imputation statistics and outlier rules were computed on the full dataset rather than on the training split only.
- The IQR outlier rule was also applied to discrete columns (`Credit_History`, `Term`), which removed most applicants with a bad credit history.
- Hyperparameters were tuned on the same data used for the final evaluation, instead of with cross-validation.

A corrected version would fit all preprocessing steps on the training data only (for example inside an `imblearn` pipeline) and tune models with cross-validation.

## How to run

1. Open `loan_approval_prediction.ipynb` in [Google Colab](https://colab.research.google.com/) (File → Upload notebook).
2. Download the dataset from the Kaggle link above and upload the CSV files with the Files panel on the left.
3. Run all cells (Runtime → Run all).

Main packages: pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn.

## Team

Team project by Amirhossein Shahrabi, Bardia Soltani Moakhar, Amir Abbas Donyadideh and Aylin Ayati.
