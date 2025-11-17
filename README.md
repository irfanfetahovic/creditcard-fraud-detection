# Credit Card Fraud Prediction

![Python](https://img.shields.io/badge/Python-3.12-blue)
![License](https://img.shields.io/badge/License-MIT-green)


**ML project for predicting credit card fraud using imbalanced dataset about credit card frauds.**  

This project demonstrates a complete machine learning workflow: data exploration, feature selection, multiple model training, hyperparameter tuning using Optuna and metaheuristic optimization techniques, model evaluation, predictions and interactive deployment via Streamlit.



## Motivation

Credit card fraud prediction system is valuable for banks and their customers. It may protect them from financial loss, reputation damage and trust issues.
This project demonstrates how machine learning techniques can support bussiness decision-making and prevent risks associated with possible credit card frauds.



## Use Cases

Banks can integrate this system to detect fraudulent transactions in real time, thus reducting financial losses and protecting customer trust.



## Features

- **Exploratory Data Analysis (EDA)**:  
  - Interactive visualizations of distributions and correlations
  - Plots for amount vs time and histogram for ammount feature 

- **Data Preprocessing & Feature Engineering**:  
  - Standard scaling of numerical features
  - Oversampling and undersampling using SMOTE and Tomes links for handling imbalanced dataset
  - Duplicate removal and optional outlier handling
  - Optional feature selection procedure using SelectKBest

- **Modeling & Evaluation**:  
  - Multiple algorithms: Logistic Regression, KNN, SVM, Random Forest, XGBoost, LightGBM, CatBoost, and Neural Network 
  - Hyperparameter tuning using **Optuna** and **metaheuristic algorithms** applied on XGBoost
  - Splitting data into training, validation and test set to ensure unbiased model performance estimates
  - Evaluation metrics: Accuracy, F1, Precision, Recall, PR and ROC curves and AUC

- **Interactive Prediction App**:  
  - Deploys various models in **Streamlit**
  - Users can view metrics about various models trained with different oversampling techniques and hyperparameter optimization techniques
  - Users can input single sample or upload CSVs for batch predictions  
  - Displays model information and evaluation for the best (XGBoost) model
  - Visualizes model metrics, PR and ROC curve



## Key Results
- Best model: XGBoost without oversampling technique
  
  <img src="images/models.png" width="700">


- Best model's hyperparameters are obtained using GWO algorithm
- Best model's evaluation metrics
    - Accuracy: 1.000
    - Precision: 0.982
    - Recall: 0.873
    - F1 Score: 0.921
    - PR AUC Score: 0.820
    - ROC AUC Score: 0.977
    
    <img src="images/prcurve.png" width="500"><img src="images/roccurve.png" width="500">



## Workflow Overview

### Exploratory Data Analysis (EDA)
- Basic data inspection
- Identifying data types
- Interactive visualizations of distributions and correlations
- Plots for amount vs time and histogram for ammount feature 

### Data Preprocessing
- Duplicate removal
- Optional detection and removal of outliers
- Standard scaling of numerical features
- Creating pipeline for data preprocessing
- Oversampling and undersampling using SMOTE and Tomes links for handling imbalanced dataset
- Optional feature selection procedure using SelectKBest

### Model Training & Comparison
- Models used: Logistic Regression, KNN, SVM, Random Forest, XGBoost, LightGBM, CatBoost, and Neural Network
- Oversampling and undersampling using SMOTE and Tomes links for handling imbalanced dataset
- Hyperparameter tuning using **Optuna** and metaheuristic algorithms: **Genetic Algorithm (GA)**, **Bat algorithm (BA)** and **Gray Wolf Optimization (GWO)**. Tuning is applied on the best performing (XGBoost algorithm).

### Best Model Selection & Evaluation
- Final model evaluation on unseen test set  
- Metrics: Accuracy, F1, Precision, Recall, PR, ROC & AUC  
- Model artifacts saved with **joblib** for reusability

### Deployment
- Streamlit dashboard for interactive predictions, EDA, model evaluation and tuning



## Technologies Used

- **Python & Libraries**: pandas, NumPy, scikit-learn, XGBoost, TensorFlow/Keras, Optuna, seaborn, matplotlib, pygad
- **Model Storage**: joblib for saving models and preprocessor  
- **Deployment**: Local execution using Streamlit



## Dataset

- **Source**: [Credit Card Fraud Detection Dataset (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Samples**: 284807 
- **Features**: 31 (including target variable). Original features are not provided, except features Time and Ammount. Other features: V1, V2, ... V28 are the principal components obtained with PCA.
- **Target**: Feature 'Class' is the response variable and it takes value 1 in case of fraud and 0 otherwise.



## Demo
Try the interactive Streamlit app for presenting EDA, model comparison, fine tuning and evaluation, and live prediction.

[Streamlit App](https://creditcard-fraud-detection-2fzjydjpymfnappjwntwt9d.streamlit.app/)


## How to Run
1. Clone the repository:

   ```bash
   git clone https://github.com/irfanfetahovic/creditcard-fraud-prediction.git
   cd creditcard-fraud-prediction
   ```
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
3. Download the dataset from Kaggle and place it in the data/ folder.
4. Open and run the Jupyter Notebook:

   ```bash
   jupyter notebook notebooks/creditcard_fraud_prediction.ipynb
   ```
5. Run all cells to explore data, visualizations, and model tuning, and evaluations.
6. Run the Streamlit dashboard:

   ```bash
   streamlit run app/app.py
   ```
 


## Project Structure

```bash
/creditcard-fraud-prediction
├── data/                    # dataset
├── notebooks/               # Jupyter notebooks
├── app/                     # Streamlit app
├── models/                  # saved models and preprocessor
├── README.md
└── requirements.txt
```


## License
This project is licensed under the MIT License.



👤 **Author:** Irfan Fetahović  
📧 **Email:** [irfanfetahovic@gmail.com](mailto:irfanfetahovic@gmail.com)  
💼 **Portfolio:** [GitHub](https://github.com/irfanfetahovic) | [LinkedIn](https://www.linkedin.com/in/irfan-fetahovic-28473923/)