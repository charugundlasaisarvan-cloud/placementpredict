import os
import pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_logistic_regression():
    # Dynamic paths
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(base_dir, "data")
    models_dir = os.path.join(base_dir, "models")
    
    train_path = os.path.join(data_dir, "preprocessed_train.csv")
    test_path = os.path.join(data_dir, "preprocessed_test.csv")
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("Preprocessed data not found. Please run preprocessing first.")
        
    print("Loading preprocessed training and testing data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Split features and target
    X_train = train_df.drop(columns=["PlacementStatus"])
    y_train = train_df["PlacementStatus"]
    X_test = test_df.drop(columns=["PlacementStatus"])
    y_test = test_df["PlacementStatus"]
    
    print(f"Training features shape: {X_train.shape}")
    print(f"Testing features shape: {X_test.shape}")
    
    # Instantiate and fit the model
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate model
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)
    
    print("\n========================================")
    print("LOGISTIC REGRESSION MODEL EVALUATION")
    print("========================================")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nConfusion Matrix:")
    print(conf_matrix)
    print("\nClassification Report:")
    print(class_report)
    print("========================================")
    
    # Save the trained model
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "logistic_regression_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
        
    print(f"Model saved successfully to: {model_path}")
    
    # Also save evaluation metrics to a metadata file for the web interface
    metrics = {
        "accuracy": accuracy,
        "confusion_matrix": conf_matrix.tolist(),
        "classification_report": class_report,
        "hyperparameters": model.get_params()
    }
    metrics_path = os.path.join(models_dir, "model_metrics.pkl")
    with open(metrics_path, "wb") as f:
        pickle.dump(metrics, f)
    print(f"Metrics saved successfully to: {metrics_path}")

if __name__ == "__main__":
    train_logistic_regression()