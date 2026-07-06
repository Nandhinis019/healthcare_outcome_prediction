from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load the model, scaler, and feature columns
model = pickle.load(open("D:/Projects/healthcare_outcome_prediction/models/healthcare_model.pkl", "rb"))
scaler = pickle.load(open("D:/Projects/healthcare_outcome_prediction/models/scaler.pkl", "rb"))
columns_after_preprocessing = pickle.load(open("D:/Projects/healthcare_outcome_prediction/models/columns.pkl", "rb"))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data
        input_data = {
            "id": 0,  # Placeholder for 'id', required for alignment with training columns
            "age": int(request.form["age"]),
            "gender": int(request.form["gender"]),
            "height": float(request.form["height"]),
            "weight": float(request.form["weight"]),
            "ap_hi": int(request.form["ap_hi"]),
            "ap_lo": int(request.form["ap_lo"]),
            "cholesterol": int(request.form["cholesterol"]),
            "gluc": int(request.form["gluc"]),
            "smoke": int(request.form["smoke"]),
            "alco": int(request.form["alco"]),
            "active": int(request.form["active"]),
        }

        # Custom logic for abnormal values
        abnormal_conditions = (
            input_data["ap_hi"] < 90 or input_data["ap_hi"] > 120 or
            input_data["ap_lo"] < 60 or input_data["ap_lo"] > 80 or
            input_data["cholesterol"] in [2, 3] or
            input_data["gluc"] in [2, 3] or
            input_data["smoke"] == 1 or
            input_data["alco"] == 1
        )

        # If any abnormal condition is met, classify as Positive
        if abnormal_conditions:
            return render_template("result.html", prediction="Positive")

        # Create a DataFrame for prediction
        input_df = pd.DataFrame([input_data])

        # Align the input data with the training data columns
        input_df = pd.get_dummies(input_df, columns=["gender", "smoke"], drop_first=True)
        input_df = input_df.reindex(columns=columns_after_preprocessing, fill_value=0)

        # Drop the target column if it exists in the preprocessed columns
        if 'cardio' in input_df.columns:
            input_df = input_df.drop(columns=['cardio'])

        # Scale the input data
        input_scaled = scaler.transform(input_df)

        # Make the prediction
        prediction = model.predict(input_scaled)[0]

        # Map the result to a readable output
        result = "Positive" if prediction == 1 else "Negative"
        return render_template("result.html", prediction=result)

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=False)
