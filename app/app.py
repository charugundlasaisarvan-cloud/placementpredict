from flask import Flask, render_template, send_from_directory
from src.data.load_data import load_data, get_summary
import os

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/dataset")
def dataset():
    # Load your dataset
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
    return render_template("placeholder.html", title="Data Preprocessing")

@app.route("/models")
def models():
    return render_template("placeholder.html", title="Model Training")

@app.route("/evaluation")
def evaluation():
    return render_template("placeholder.html", title="Model Evaluation")

@app.route("/comparison")
def comparison():
    return render_template("placeholder.html", title="Model Comparison")

@app.route("/prediction")
def prediction():
    return render_template("placeholder.html", title="Placement Prediction")

# Serve images from results/images
@app.route("/results/images/<path:filename>")
def results_images(filename):
    # Use absolute path to be safe
    base_dir = os.path.join(os.path.dirname(__file__), "..", "results", "images")
    return send_from_directory(base_dir, filename)

if __name__ == "__main__":
    app.run(debug=True)