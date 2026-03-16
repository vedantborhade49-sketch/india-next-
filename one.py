import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load data
train = pd.read_csv(r"D:\datasets\disease detection\Training.csv")
test = pd.read_csv(r"D:\datasets\disease detection\Testing.csv")

# Separate features and labels
X_train = train.drop(["prognosis", "Unnamed: 133"], axis=1, errors='ignore')
y_train = train["prognosis"]

X_test = test.drop(["prognosis", "Unnamed: 133"], axis=1, errors='ignore')
y_test = test["prognosis"]

# Create model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Test accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# Save model
pickle.dump(model, open("disease_model.pkl", "wb"))
print("Model saved successfully!")