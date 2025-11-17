import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import boto3
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, ConfusionMatrixDisplay, RocCurveDisplay, roc_auc_score
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder




# PAGE CONFIG
st.set_page_config(page_title="Credit Card Fraud Detection Dashboard", layout="wide")
st.title("💳 Credit Card Fraud Detection Dashboard")


# Data paths
base_path = os.path.dirname(__file__)
data_path = os.path.join(base_path, "../data")
models_path = os.path.join(base_path, "../models")


st.markdown("""
This interactive dashboard lets you:
1. Explore the dataset (EDA) used for building prediction model
2. Compare different classification models and their evaluation metrics
3. Fine-tune hyperparameters of the best model (XGBoost) using Optuna and metaheuristic optimization algorithms
4. View information and evaluation of the best fine-tuned model
5. Use selected model to predict credit card fraud for new data
""")

# LOAD DEFAULT DATA
# @st.cache_data
# def load_data():
#     df = pd.read_csv(os.path.join(data_path, "creditcard.csv"), encoding='ISO-8859-1')
#     return df

# df = load_data()


@st.cache_data
def load_data():
    s3 = boto3.client(
        "s3",
        aws_access_key_id=st.secrets["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=st.secrets["AWS_SECRET_ACCESS_KEY"],
        region_name=st.secrets["AWS_DEFAULT_REGION"]
    )

    obj = s3.get_object(
        Bucket=st.secrets["S3_BUCKET"],
        Key=st.secrets["S3_KEY"]
    )

    return pd.read_csv(BytesIO(obj["Body"].read()))

df = load_data()





# LOAD MODELS
@st.cache_resource
def load_artifacts():  
    knn_model_basic = joblib.load(os.path.join(models_path, "knn_model_basic.joblib"))
    knn_model_smote = joblib.load(os.path.join(models_path, "knn_model_smote.joblib"))
    knn_model_smotetomek = joblib.load(os.path.join(models_path, "knn_model_smote+tomek.joblib"))
    lr_model_basic = joblib.load(os.path.join(models_path, "logistic_regression_model_basic.joblib"))
    lr_model_smote = joblib.load(os.path.join(models_path, "logistic_regression_model_smote.joblib"))
    lr_model_smotetomek = joblib.load(os.path.join(models_path, "logistic_regression_model_smote+tomek.joblib"))
    rf_model_basic = joblib.load(os.path.join(models_path, "random_forest_model_basic.joblib"))
    rf_model_smote = joblib.load(os.path.join(models_path, "random_forest_model_smote.joblib"))
    rf_model_smotetomek = joblib.load(os.path.join(models_path, "random_forest_model_smote+tomek.joblib"))
    xgb_model_basic = joblib.load(os.path.join(models_path, "xgboost_model_basic.joblib"))
    xgb_model_smote = joblib.load(os.path.join(models_path, "xgboost_model_smote.joblib"))
    xgb_model_smotetomek = joblib.load(os.path.join(models_path, "xgboost_model_smote+tomek.joblib"))
    xgb_gwo = joblib.load(os.path.join(models_path, "xgb_gwo.joblib"))
    xgb_opt = joblib.load(os.path.join(models_path, "xgb_opt.joblib"))
    xgb_bat = joblib.load(os.path.join(models_path, "xgb_bat.joblib"))
    xgb_ga = joblib.load(os.path.join(models_path, "xgb_ga.joblib"))    

    return knn_model_basic, knn_model_smote, knn_model_smotetomek, \
           lr_model_basic, lr_model_smote, lr_model_smotetomek, \
           rf_model_basic, rf_model_smote, rf_model_smotetomek, \
           xgb_model_basic, xgb_model_smote, xgb_model_smotetomek, \
           xgb_gwo, xgb_opt, xgb_bat, xgb_ga

knn_model_basic, knn_model_smote, knn_model_smotetomek, \
lr_model_basic, lr_model_smote, lr_model_smotetomek, \
rf_model_basic, rf_model_smote, rf_model_smotetomek, \
xgb_model_basic, xgb_model_smote, xgb_model_smotetomek, \
xgb_gwo, xgb_opt, xgb_bat, xgb_ga = load_artifacts()

dfc = df.copy()
dfc = dfc.drop_duplicates()

# Separate features and target variable
X = dfc.drop("Class", axis=1).to_numpy()  # Feature matrix
y = dfc["Class"].to_numpy()  # Target vector

dfc = dfc.drop(columns=['Class'], errors='ignore')

# Identify numeric and categorical columns and their indices
num_cols = dfc.select_dtypes(include=[np.number, 'int64', 'float64']).columns
cat_cols = dfc.select_dtypes(include=['category', 'object']).columns

# Define column indices
num_cols_idx = dfc.columns.get_indexer(num_cols)
cat_cols_idx = dfc.columns.get_indexer(cat_cols)

# SPLITTING INTO TRAINING AND TEST DATA, AND TRANSFORMING DATA

# First split: 15% test
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y)

# Second split: 15% of total data for validation
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.1765,  # 0.1765 × 0.85 ≈ 0.15 of total
    random_state=42, stratify=y_trainval)

# Using ColumnTransformer and Pipelines for transformations
numeric_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
    ])
categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_pipeline, num_cols_idx),
        ('cat', categorical_pipeline, cat_cols_idx)
    ])
X_train= preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# --- SIDEBAR ---
st.sidebar.title("Dashboard Info")
st.sidebar.markdown("Explore the dataset, compare different models, fine-tune the best trained model, and make predictions using this model.")
st.sidebar.metric("Samples", len(df))
st.sidebar.metric("Features", df.shape[1])
st.sidebar.metric("Positive cases", int(df['Class'].sum()))


# --- TAB SETUP ---
tab_overview, tab_basic, tab_tuning, tab_eval, tab_predict = st.tabs(["Overview and EDA", "Basic Model Comparison", "Fine Tuning", "Evaluation", "Prediction"])

# TAB 1: OVERVIEW AND EDA

with tab_overview:
    st.header("Dataset Overview and EDA")
    st.subheader("Dataset Overview")
    st.write("Showing first 5 rows of the dataset used for training:")
    st.dataframe(df.head())
    st.write("**Shape:**", df.shape)
    
    st.markdown("---")
    st.subheader("Exploratory Data Analysis (EDA)")
    # --- Target distribution plot ---
    st.write("**Target distribution:**")
    st.bar_chart(df["Class"].value_counts())
    st.write("**Correlation Heatmap:**")
    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(dfc[num_cols].corr(), annot=False, cmap="coolwarm", ax=ax)
    st.pyplot(fig)


# TAB 2: BASIC MODEL COMPARISON 

with tab_basic:
    st.header("Basic Model Comparison")
    oversampling_technique = st.selectbox("Select the oversampling technique used during training:", 
                         ["Basic (No Oversampling)", "SMOTE", "SMOTE + Tomek Links"])
    match oversampling_technique:
        case "Basic (No Oversampling)":
            st.markdown("You have selected **Basic (No Oversampling)** technique. Below are the performance metrics and curves for models trained without any oversampling.")
            models = {
                "KNN Basic": knn_model_basic,
                "Logistic Regression Basic": lr_model_basic,
                "Random Forest Basic": rf_model_basic,
                "XGBoost Basic": xgb_model_basic
            }
        case "SMOTE":
            st.markdown("You have selected **SMOTE** technique. Below are the performance metrics and curves for models trained with SMOTE oversampling.")
            models = {
                "KNN SMOTE": knn_model_smote,
                "Logistic Regression SMOTE": lr_model_smote,
                "Random Forest SMOTE": rf_model_smote,
                "XGBoost SMOTE": xgb_model_smote
            }
        case "SMOTE + Tomek Links":
            st.markdown("You have selected **SMOTE + Tomek Links** technique. Below are the performance metrics and curves for models trained with SMOTE oversampling followed by Tomek Links undersampling.")
            models = {
                "KNN SMOTE+Tomek": knn_model_smotetomek,
                "Logistic Regression SMOTE+Tomek": lr_model_smotetomek,
                "Random Forest SMOTE+Tomek": rf_model_smotetomek,
                "XGBoost SMOTE+Tomek": xgb_model_smotetomek
            }

    models_metrics = {}

    for name, model in models.items():
        y_val_pred = model.predict(X_val)
        acc = accuracy_score(y_val, y_val_pred)
        pr = precision_score(y_val, y_val_pred, average='macro')
        re = recall_score(y_val, y_val_pred, average='macro')
        f1 = f1_score(y_val, y_val_pred, average='macro')
        models_metrics[name] = {"accuracy": acc, "precision": pr, "recall": re, "f1_score": f1}
        

    st.subheader("Model Performance Metrics")
    metrics_df = pd.DataFrame(models_metrics).T
    st.dataframe(metrics_df)
    
    # VISUALIZING ACCURACY, PRECISION, RECALL, F1-SCORE FOR EACH MODEL USING SEABORN
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    df_melted = metrics_df[metrics].reset_index().melt(id_vars='index', 
                                                      value_vars=metrics,
                                                      var_name='metric', 
                                                      value_name='score')
    df_melted.rename(columns={'index': 'model'}, inplace=True)

    plt.figure(figsize=(12, 8))
    sns.barplot(data=df_melted, x='model', y='score', hue='metric')
    plt.title('Metrics for Each Model')
    plt.xlabel('Model')
    plt.ylabel('Score')
    plt.tight_layout()
    st.pyplot(plt)

    # CREATING PR CURVE FOR ALL MODELS IN MODEL DICTIONARY
    st.subheader("Precision-Recall Curves")
    plt.figure(figsize=(10, 8))
    for name, model in models.items():
        y_val_probs = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_val) # Get probabilities or decision function because some models like SVM do not have predict_proba
        precision, recall, _ = precision_recall_curve(y_val, y_val_probs)
        avg_precision = average_precision_score(y_val, y_val_probs)

        plt.plot(recall, precision, label=f"{name} (AP = {avg_precision:.2f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend(loc="lower left")
    plt.grid(True)
    st.pyplot(plt)

    # CREATING ROC CURVE FOR ALL MODELS IN MODEL DICTIONARY
    st.subheader("ROC Curves")
    fig, ax = plt.subplots(figsize=(10, 8))

    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            y_val_probs = model.predict_proba(X_val)[:, 1]
        else:
            y_val_probs = model.decision_function(X_val)

        RocCurveDisplay.from_predictions(
            y_val, y_val_probs,
            name=name,
            ax=ax,        
            alpha=0.8,
            lw=2
        )

    # Random classifier
    ax.plot([0, 1], [0, 1], 'k--', label='No Skill')

    ax.set_title("ROC Curves")
    ax.legend(loc="lower right")
    ax.grid(True)
    st.pyplot(plt)

    # FINAL CONCLUSION
    st.markdown("### Conclusion")
    st.markdown("Based on the evaluation metrics and curves above, XGBoost model trained without oversampling performs the best among the basic models. We will proceed to fine-tune this model using hyperparameter optimization techniques.")

# TAB 3: FINE TUNING

with tab_tuning:
    st.header("Fine Tuning the Best Model (XGBoost)")
    st.markdown("⚠️ **Note:** Fine-tuning can take a significant amount of time depending on the technique and parameters chosen. We have saved the pre-tuned models for demonstration purposes and we will show their performance below.")

    st.subheader("Hyperparameter Fine-Tuning Options")
    optimization_technique = st.selectbox("Optimization Technique", 
                         ["Optuna", "Grey Wolf Optimization (GWO)", "Bat Algorithm", "Genetic Algorithm"])

    if optimization_technique == "Optuna":
        st.markdown("You have selected **Optuna** for hyperparameter optimization. In a real scenario, you would set up an Optuna study here to find the best hyperparameters for the XGBoost model.")
        model = xgb_opt
    elif optimization_technique == "Grey Wolf Optimization (GWO)":
        st.markdown("You have selected **Grey Wolf Optimization (GWO)** for hyperparameter optimization. In a real scenario, you would implement the GWO algorithm to optimize the hyperparameters of the XGBoost model.")
        model = xgb_gwo
    elif optimization_technique == "Bat Algorithm":
        st.markdown("You have selected **Bat Algorithm** for hyperparameter optimization. In a real scenario, you would implement the Bat Algorithm to optimize the hyperparameters of the XGBoost model.")
        model = xgb_bat
    elif optimization_technique == "Genetic Algorithm":
        st.markdown("You have selected **Genetic Algorithm** for hyperparameter optimization. In a real scenario, you would implement the Genetic Algorithm to optimize the hyperparameters of the XGBoost model.")
        model = xgb_ga

    st.subheader("Model Performance After Fine-Tuning")
    y_val_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_val_pred)
    pr = precision_score(y_val, y_val_pred, average='macro')
    re = recall_score(y_val, y_val_pred, average='macro')
    f1 = f1_score(y_val, y_val_pred, average='macro')
    st.markdown(f"""
    **Accuracy:** {acc:.3f}  
    **Precision:** {pr:.3f}  
    **Recall:** {re:.3f}  
    **F1 Score:** {f1:.3f}  
    """)
    st.markdown("#### PR Curve:")
    fig, ax = plt.subplots(figsize=(8, 6))
    y_val_probs = model.predict_proba(X_val)[:, 1]
    precision, recall, _ = precision_recall_curve(y_val, y_val_probs)
    avg_precision = average_precision_score(y_val, y_val_probs)
    ax.plot(recall, precision, label=f"Best XGB (AP = {avg_precision:.2f})")
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    ax.legend()
    st.pyplot(fig)

    st.markdown("#### ROC Curve:")
    fig, ax = plt.subplots(figsize=(8, 6)) 
    RocCurveDisplay.from_predictions(
        y_val, y_val_probs, ax=ax, name='XGBoost after Fine-Tuning'
    )
    ax.plot([0, 1], [0, 1], 'k--', label='No Skill')
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    st.pyplot(fig)


# TAB 4: MODEL EVALUATION

with tab_eval:
    st.header("Model Information and Evaluation")

    # MODEL INFORMATION
    st.subheader("Model Information")
    model = xgb_gwo
    params = model.get_params()
    st.markdown("#### Best model: XGBoost with hyperparameters obtained using Grey Wolf Optimization (GWO) algorithm")
    st.markdown("#### Hyperparameters:")
    for param, value in params.items():
        st.markdown(f"- **{param}**: {value}")
    
    # METRICS
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro')
    rec = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)

    st.subheader("Model Evaluation Metrics")
    st.markdown(f"""
    **Accuracy:** {acc:.3f}  
    **Precision:** {prec:.3f}  
    **Recall:** {rec:.3f}  
    **F1 Score:** {f1:.3f}  
    **PR AUC Score:** {pr_auc:.3f}  
    **ROC AUC Score:** {auc:.3f}  
    """)


    # DETAILED CLASSIFICATION REPORT
    st.markdown("#### Detailed Classification Report")
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    st.dataframe(report_df)

    col1, col2 = st.columns(2)
    with col1:
        # PRECISION-RECALL CURVE
        st.markdown("#### Precision-Recall Curve")
        fig, ax = plt.subplots(figsize=(4, 3))
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        avg_precision = average_precision_score(y_test, y_pred_proba)
        ax.plot(recall, precision, label=f"Best XGB (AP = {avg_precision:.2f})")
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve')
        ax.legend()
        st.pyplot(fig)

    with col2:
        # ROC CURVE
        st.markdown("#### ROC Curve")
        fig, ax = plt.subplots(figsize=(4, 3))
        RocCurveDisplay.from_predictions(y_test, model.predict_proba(X_test)[:, 1], ax=ax)
        st.pyplot(fig)


# TAB 5: PREDICTION

with tab_predict:
    st.header("Make Predictions")

    mode = st.radio("Select prediction mode:", ["Single Input", "Upload CSV"])

    if mode == "Upload CSV":
        st.subheader("Upload your dataset (same columns as training data)")
        uploaded_file = st.file_uploader("Choose CSV", type="csv")

        if uploaded_file is not None:
            user_df = pd.read_csv(uploaded_file)
            st.write("✅ Uploaded data preview:")
            st.dataframe(user_df.head())

            if not all(col in user_df.columns for col in df.drop("Class", axis=1).columns):
                st.error("❌ Uploaded file does not match expected columns.")
                st.stop()
            else:
                X = user_df.to_numpy()
                preprocessor = joblib.load(os.path.join(models_path, "preprocessor.joblib"))
                X = preprocessor.transform(X)
                preds = model.predict(X)
                user_df["prediction"] = preds
                st.subheader("Predictions:")
                st.dataframe(user_df)

                # Option to download results
                csv = user_df.to_csv(index=False).encode("utf-8")
                st.download_button("Download predictions", csv, "predictions.csv", "text/csv")

    elif mode == "Single Input":
        st.subheader("Enter feature values manually")
        input_data = {}
        for col in df.drop("Class", axis=1).columns:
            col_label = f"{col}"
            col_type = df[col].dtype

            if col_type == "object" or df[col].nunique() < 10:
                input_data[col] = st.selectbox(col_label, sorted(df[col].unique()))
            else:
                input_data[col] = st.number_input(
                    col_label,
                    float(df[col].min()),
                    float(df[col].max()),
                    float(df[col].mean())
                )

        if st.button("Predict"):
            user_df = pd.DataFrame([input_data])
            X = user_df.to_numpy()
            preprocessor = joblib.load(os.path.join(models_path, "preprocessor.joblib"))
            X = preprocessor.transform(X)
            pred = model.predict(X)

            st.success(f"**Prediction:** {'🟥 Credit Card Fraud (1)' if pred == 1 else '🟩 No Credit Card Fraud (0)'}")
            





st.markdown("<hr><center>Developed by Irfan Fetahovic</center>", unsafe_allow_html=True)
