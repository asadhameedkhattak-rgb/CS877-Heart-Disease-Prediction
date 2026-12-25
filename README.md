# CS877-Heart-Disease-Prediction
CS877 AI and Machine Learning semester project: Reproduction and evaluation of explainable heart disease prediction models.
# CS877 – Heart Disease Prediction Using Machine Learning and Explainable AI

**Student Name:** Asad Hameed  
**Registration Number:** 624378  
**University:** National University of Sciences and Technology (NUST)  
**School:** School of Electrical Engineering and Computer Science  
**Course:** CS877 – Artificial Intelligence and Machine Learning  

---

## 1. Project Overview

This project focuses on reproducing and evaluating a research paper titled:

**"Optimized Ensemble Learning Approach with Explainable AI for Improved Heart Disease Prediction"**

The original paper was published by Mienye and Jere in *Information* (2024).

The main purpose of this project is to implement different machine learning models for heart disease prediction, optimize their hyperparameters using Bayesian optimization, and explain model predictions using SHAP (SHapley Additive exPlanations).

Three machine learning models were implemented:

- Random Forest
- XGBoost
- AdaBoost

The experiments were conducted on three datasets: Cleveland, Framingham, and Statlog Heart Disease.

In addition to reproducing the original research approach, this project evaluates model performance across three different random seeds to examine how results change with different training and testing data splits.

## 2. Research Objectives

The main objectives of this project are:

1. Reproduce the machine learning approach presented in the original research paper.
2. Implement Random Forest, XGBoost, and AdaBoost models.
3. Optimize model hyperparameters using Bayesian optimization.
4. Evaluate model performance using Accuracy, Sensitivity, Specificity, Precision, F1-score, and ROC-AUC.
5. Apply SHAP to understand the contribution of individual features to model predictions.
6. Evaluate performance across three different datasets.
7. Examine the variation in model performance using three random seeds.

## 3. Datasets

The project uses three heart disease datasets.

| Dataset | Total Records | Input Features |
|---|---:|---:|
| Cleveland | 303 | 13 |
| Framingham | 4,240 | 15 |
| Statlog Heart | 270 | 13 |

### Cleveland Dataset

The Cleveland dataset contains 303 patient records and 13 input features. It is used to reproduce and compare the performance reported in the original research paper.

### Framingham Dataset

The Framingham dataset contains 4,240 patient records and 15 input features. The target variable is `TenYearCHD`, which represents the ten-year coronary heart disease outcome.

The dataset contains an imbalanced target distribution:

- No heart disease (0): 3,596 records.
- Heart disease (1): 644 records.

### Statlog Heart Disease Dataset

The Statlog dataset contains 270 patient records and 13 input features. It is included as an additional external evaluation dataset to examine model performance on another benchmark.

## 4. Methodology

The following workflow was used:

1. Data inspection and preprocessing.
2. Stratified 80/20 training and testing split.
3. Implementation of Random Forest, XGBoost, and AdaBoost.
4. Bayesian hyperparameter optimization.
5. Five-fold cross-validation using ROC-AUC as the optimization objective.
6. Evaluation on held-out test data.
7. SHAP-based feature importance analysis.
8. Three-seed performance evaluation using fixed optimized hyperparameters.

### Data Preprocessing

For the Framingham dataset, missing numerical values were handled using median imputation, while missing categorical values were handled using the most frequent value.

The imputation procedure in the repeated experiments was fitted on the training portion of each split and then applied to the corresponding test portion.

Cleveland and Statlog datasets used in the reported experiments contained no missing values.

### Bayesian Optimization

Bayesian optimization was used to identify suitable hyperparameters for the three machine learning models.

The original optimization setup used:

- Optimization iterations: 20
- Cross-validation folds: 5
- Scoring metric: ROC-AUC
- Initial random state: 42

The optimized hyperparameters were retained for the subsequent three-seed evaluation. Bayesian optimization was not repeated for seeds 21 and 100.

### Three-Seed Evaluation

To examine variation across different data splits, three random seeds were used:

- Seed 42
- Seed 21
- Seed 100

For each seed, a new stratified 80/20 training and testing split was generated. The optimized hyperparameters were kept fixed, and the models were trained and evaluated again.

This produced:

- 9 evaluations for Cleveland.
- 9 evaluations for Framingham.
- 9 evaluations for Statlog.

**Total: 27 model evaluations.**

Mean and standard deviation were calculated for each performance metric across the three runs.

This experiment is a repeated stratified holdout evaluation with fixed hyperparameters, not repeated cross-validation or independent repetition of Bayesian optimization.

## 5. Optimized Hyperparameters

The following hyperparameters were obtained from the original Bayesian optimization experiments.

### Framingham

| Model | Optimized Parameters |
|---|---|
| Random Forest | n_estimators=183, max_depth=None, min_samples_split=10 |
| XGBoost | n_estimators=254, max_depth=3, learning_rate=0.01, subsample=0.20 |
| AdaBoost | n_estimators=645, learning_rate=0.12370 |

### Cleveland

| Model | Optimized Parameters |
|---|---|
| Random Forest | n_estimators=151, max_depth=None, min_samples_split=20 |
| XGBoost | n_estimators=100, max_depth=10, learning_rate=0.03773, subsample=0.20 |
| AdaBoost | n_estimators=670, learning_rate=0.01 |

### Statlog

| Model | Optimized Parameters |
|---|---|
| Random Forest | n_estimators=70, max_depth=20, min_samples_split=10 |
| XGBoost | n_estimators=532, max_depth=3, learning_rate=0.01, subsample=0.30492 |
| AdaBoost | n_estimators=820, learning_rate=0.01359 |

## 6. Performance Evaluation Metrics

The models were evaluated using the following metrics:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Sensitivity (Recall):** Measures how many patients with heart disease are correctly identified.
- **Specificity:** Measures how many patients without heart disease are correctly identified.
- **Precision:** Measures how many predicted positive cases are actually positive.
- **F1-score:** Represents the harmonic mean of precision and recall.
- **ROC-AUC:** Measures the ability of the model to distinguish between the positive and negative classes.

Training time was also recorded during the three-seed experiments.

## 7. Three-Seed Experimental Results

The following table presents the mean and standard deviation of the model performance across three random seeds.

All performance values are percentages. Results are reported as mean ± standard deviation.

| Dataset | Model | Accuracy | Sensitivity | Specificity | Precision | F1-score | AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Cleveland | Random Forest | 83.06 ± 6.21 | 77.38 ± 13.52 | 87.88 ± 3.03 | 84.34 ± 3.76 | 80.38 ± 8.04 | 91.59 ± 3.85 |
| Cleveland | XGBoost | 85.25 ± 4.34 | 79.76 ± 11.48 | 89.90 ± 3.50 | 87.19 ± 3.48 | 82.97 ± 5.80 | 91.74 ± 2.19 |
| Cleveland | AdaBoost | 84.15 ± 5.01 | 78.57 ± 10.71 | 88.89 ± 1.75 | 85.61 ± 2.75 | 81.75 ± 6.70 | 90.17 ± 4.88 |
| Framingham | Random Forest | 85.10 ± 0.18 | 4.65 ± 0.78 | 99.54 ± 0.21 | 65.32 ± 9.36 | 8.67 ± 1.36 | 67.25 ± 2.37 |
| Framingham | XGBoost | 84.87 ± 0.07 | 1.29 ± 1.61 | 99.86 ± 0.24 | 52.38 ± 50.17 | 2.47 ± 3.05 | 69.61 ± 1.18 |
| Framingham | AdaBoost | 84.87 ± 0.14 | 1.03 ± 0.90 | 99.91 ± 0.16 | 50.00 ± 50.00 | 2.02 ± 1.75 | 69.60 ± 1.00 |
| Statlog | Random Forest | 82.10 ± 3.85 | 79.17 ± 11.02 | 84.44 ± 3.85 | 80.37 ± 2.80 | 79.47 ± 5.86 | 88.84 ± 6.71 |
| Statlog | XGBoost | 83.95 ± 6.50 | 81.94 ± 10.49 | 85.56 ± 3.85 | 81.76 ± 5.58 | 81.78 ± 7.94 | 90.23 ± 6.97 |
| Statlog | AdaBoost | 84.57 ± 5.66 | 79.17 ± 15.02 | 88.89 ± 5.09 | 85.41 ± 4.69 | 81.53 ± 8.31 | 90.56 ± 6.61 |

### Main Findings

On the Cleveland dataset, XGBoost achieved the highest mean accuracy of 85.25% and the highest mean AUC of 91.74%.

On the Framingham dataset, XGBoost and AdaBoost achieved similar mean AUC values of 69.61% and 69.60%, respectively. However, all three models showed very low sensitivity and high specificity. This indicates that the models correctly identified most negative cases but missed many patients who actually had heart disease.

On the Statlog dataset, AdaBoost achieved the highest mean accuracy of 84.57% and mean AUC of 90.56%.

The results also show that model performance varied across random seeds, particularly on the Cleveland and Statlog datasets. This demonstrates the importance of reporting performance variation instead of relying on a single random split.

## 8. SHAP Explainability

SHAP was used to examine the contribution of individual features to the predictions made by the selected XGBoost models.

The SHAP feature importance plots were generated using the mean absolute SHAP value.

The analysis provides an explanation of which input features have a greater contribution to the model output.

For the Framingham dataset, age and systolic blood pressure (sysBP) were among the most important features in the generated SHAP analysis.

SHAP helps improve the interpretability of machine learning models. However, feature importance does not establish a causal relationship between a feature and heart disease.

## 9. Limitations

The project has several limitations.

First, the original research paper does not fully specify all implementation details, including the exact random seed, missing-value handling and complete data-splitting procedure. Therefore, some implementation choices were required during reproduction.

Second, the repeated experiments used three random seeds with fixed optimized hyperparameters. This measures the variation caused by different stratified train-test splits, but it does not measure the variability of the entire Bayesian optimization process.

Third, the Framingham dataset has an imbalanced target distribution. The models showed very low sensitivity at the default classification threshold, which is a serious limitation for practical heart disease screening.

Fourth, the Cleveland and Statlog datasets contain relatively small numbers of records. Their results may change when different training and testing splits are used.

Finally, results obtained from public datasets do not directly establish clinical performance. Further evaluation using independent clinical data is required before any real-world deployment.

## 10. Repository Structure

The repository contains the following main files:

```text
CS877-Heart-Disease-Prediction/
│
├── README.md
│
├── Understanding_Project (3).ipynb
│
├── CS877_Three_Seed_Final_Results.xlsx
├── CS877_Three_Seed_Individual_Results.csv
├── CS877_Three_Seed_Summary.csv
│
└── [Other project files, if uploaded]
```

The report, figures and LaTeX files were also prepared and shared separately.

## 11. How to Run the Project

The notebook was developed using Google Colab.

To run the project:

1. Open the notebook in Google Colab.
2. Make sure the required datasets are available.
3. Run the notebook cells from top to bottom.
4. Complete data preprocessing and model optimization.
5. Train and evaluate the optimized models.
6. Run the three-seed evaluation using seeds 42, 21 and 100.
7. Generate the result tables and SHAP plots.

The Python notebook contains the main implementation of the project.

The three-seed result files included in this repository provide the individual experimental outputs and the final mean and standard deviation summary.

For exact regeneration of the reported results, the three-seed evaluation code and figure-generation cells must be retained in the notebook along with the original implementation.

## 12. Result Files

The following files contain the experimental results:

| File | Description |
|---|---|
| `CS877_Three_Seed_Individual_Results.csv` | Individual model results for each seed and dataset |
| `CS877_Three_Seed_Summary.csv` | Mean and standard deviation of the evaluation metrics |
| `CS877_Three_Seed_Final_Results.xlsx` | Combined Excel workbook containing individual and summary results |

## 13. Original Research Paper

Mienye, I. D., & Jere, N. (2024). Optimized Ensemble Learning Approach with Explainable AI for Improved Heart Disease Prediction. *Information*, 15(7), 394.

https://doi.org/10.3390/info15070394

---

**Project completed as part of the CS877 Artificial Intelligence and Machine Learning course at NUST.**
