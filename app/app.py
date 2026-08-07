from flask import Flask, render_template, send_from_directory, request
from src.data.load_data import load_data, get_summary
import os
import pickle
import pandas as pd

app = Flask(__name__)

# Load models and preprocessing pipelines
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Load fitted transformers and model
with open(os.path.join(MODELS_DIR, "imputer.pkl"), "rb") as f:
    imputer = pickle.load(f)
with open(os.path.join(MODELS_DIR, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)
with open(os.path.join(MODELS_DIR, "one_hot_encoder.pkl"), "rb") as f:
    one_hot_encoder = pickle.load(f)
with open(os.path.join(MODELS_DIR, "ordinal_encoder.pkl"), "rb") as f:
    ordinal_encoder = pickle.load(f)
with open(os.path.join(MODELS_DIR, "logistic_regression_model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(MODELS_DIR, "model_metrics.pkl"), "rb") as f:
    metrics = pickle.load(f)

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/dataset")
def dataset():
    # Load dataset
    df = load_data()
    summary = get_summary(df)

    # Pass summary + first rows to template
    return render_template(
        "load_dataset.html",
        summary=summary,
        first_rows=df.head().to_html(index=False)
    )

@app.route("/eda")
def eda():
    return render_template("eda.html")

@app.route("/preprocessing")
def preprocessing():
    train_path = os.path.join(PROJECT_ROOT, "data", "preprocessed_train.csv")
    if os.path.exists(train_path):
        df_train = pd.read_csv(train_path, nrows=5)
        train_sample = df_train.to_html(index=False, classes="table table-striped table-hover")
    else:
        train_sample = "<p style='color:red;'>Preprocessed training dataset sample not found. Run preprocess first.</p>"
    return render_template("preprocessing.html", train_sample=train_sample)

@app.route("/models")
def models():
    return render_template("models.html", hyperparameters=metrics["hyperparameters"])

@app.route("/evaluation")
def evaluation():
    return render_template("evaluation.html", metrics=metrics)

@app.route("/comparison")
def comparison():
    return render_template("comparison.html", metrics=metrics)

@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    prediction_result = None
    probability = None
    inputs = None
    
    if request.method == "POST":
        inputs = request.form.to_dict()
        
        # Build features dict
        feat_dict = {}
        
        # Categorical fields (one-hot and ordinal)
        for key in ["Gender", "City", "CollegeTier", "Stream", "Specialisation", "Hostel", "HistoryOfBacklogs", "CGPA_Tier"]:
            feat_dict[key] = inputs.get(key)
            
        # Numerical fields
        num_cols = [
            "SGPA_Sem1", "SGPA_Sem2", "SGPA_Sem3", "SGPA_Sem4", "SGPA_Sem5", "SGPA_Sem6", "SGPA_Sem7", "SGPA_Sem8",
            "CGPA", "AttendancePercent", "Internships", "Projects", "Workshops", "Certifications", "Publications",
            "AptitudeTestScore", "SoftSkillsRating", "CodingTestScore", "MockInterviewScore", "ExtraCurricular", "IsAnomaly"
        ]
        for col in num_cols:
            feat_dict[col] = float(inputs.get(col, 0))
            
        # Transform inputs into dataframe
        input_df = pd.DataFrame([feat_dict])
        
        # 1. Imputation
        numerical_features = num_cols.copy()
        input_df[numerical_features] = imputer.transform(input_df[numerical_features])
        
        # 2. Scaling
        input_df[numerical_features] = scaler.transform(input_df[numerical_features])
        
        # 3. One-hot encoding
        one_hot_features = ["Gender", "City", "Stream", "Specialisation", "Hostel", "HistoryOfBacklogs"]
        one_hot_encoded = one_hot_encoder.transform(input_df[one_hot_features])
        encoded_cols = one_hot_encoder.get_feature_names_out(one_hot_features)
        one_hot_df = pd.DataFrame(one_hot_encoded, columns=encoded_cols, index=input_df.index)
        
        # 4. Ordinal encoding
        ordinal_features = ["CollegeTier", "CGPA_Tier"]
        ordinal_encoded = ordinal_encoder.transform(input_df[ordinal_features])
        ordinal_df = pd.DataFrame(ordinal_encoded, columns=ordinal_features, index=input_df.index)
        
        # Combine
        final_df = input_df.drop(columns=one_hot_features + ordinal_features)
        final_df = pd.concat([final_df, one_hot_df, ordinal_df], axis=1)
        
        # Ensure column order matches training features exactly
        feature_order = [
            'SGPA_Sem1', 'SGPA_Sem2', 'SGPA_Sem3', 'SGPA_Sem4', 'SGPA_Sem5', 'SGPA_Sem6', 'SGPA_Sem7', 'SGPA_Sem8',
            'CGPA', 'AttendancePercent', 'Internships', 'Projects', 'Workshops', 'Certifications', 'Publications',
            'AptitudeTestScore', 'SoftSkillsRating', 'CodingTestScore', 'MockInterviewScore', 'ExtraCurricular', 'IsAnomaly',
            'Gender_Female', 'Gender_Male', 
            'City_Ahmedabad', 'City_Bangalore', 'City_Chennai', 'City_Delhi', 'City_Hyderabad', 'City_Jaipur', 'City_Kochi', 'City_Kolkata', 'City_Mumbai', 'City_Pune',
            'Stream_CS', 'Stream_Civil', 'Stream_ECE', 'Stream_EE', 'Stream_IT', 'Stream_Mechanical',
            'Specialisation_AI', 'Specialisation_DataScience', 'Specialisation_Embedded', 'Specialisation_Networking',
            'Hostel_No', 'Hostel_Yes', 
            'HistoryOfBacklogs_No', 'HistoryOfBacklogs_Yes',
            'CollegeTier', 'CGPA_Tier'
        ]
        final_df = final_df[feature_order]
        
        # Predict
        prediction_result = int(model.predict(final_df)[0])
        probability = float(model.predict_proba(final_df)[0][1])
        
    return render_template(
        "prediction.html",
        prediction_result=prediction_result,
        probability=probability,
        inputs=inputs
    )

# Serve images from results/images
@app.route("/results/images/<path:filename>")
def results_images(filename):
    base_dir = os.path.join(os.path.dirname(__file__), "..", "results", "images")
    return send_from_directory(base_dir, filename)

if __name__ == "__main__":
    app.run(debug=True)