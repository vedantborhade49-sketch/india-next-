from flask import Flask, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

model = pickle.load(open("disease_model.pkl", "rb"))

# Load training file just to get column names for the model features
train_data = pd.read_csv(r"D:\datasets\disease detection\Training.csv")
symptoms_cols = [col for col in train_data.columns if col not in ["prognosis", "Unnamed: 133"]]

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["symptoms"]
    
    # Convert input list to DataFrame to avoid feature name mismatch warning
    input_df = pd.DataFrame([data], columns=symptoms_cols)
    prediction = model.predict(input_df)
    
    return jsonify({"disease": prediction[0]})

if __name__ == "__main__":
    app.run(debug=True)