import pickle
import numpy as np
import pandas as pd

# Load model
model = pickle.load(open("disease_model.pkl", "rb"))

# Load training file just to get column names
data = pd.read_csv(r"D:\datasets\disease detection\Training.csv")
symptoms = [col for col in data.columns if col not in ["prognosis", "Unnamed: 133"]]

# Create empty input (all 0)
input_data = np.zeros(len(symptoms))

# Example: activate some symptoms
input_data[0] = 1
input_data[5] = 1
input_data[10] = 1

# Convert input to DataFrame to avoid feature names warning
input_df = pd.DataFrame([input_data], columns=symptoms)

# Predict
prediction = model.predict(input_df)

print("Predicted Disease:", prediction[0])