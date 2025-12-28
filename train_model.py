import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib
import os

# Define paths
DATA_DIR = 'data'
DATA_FILE = 'insurance.csv'
MODEL_DIR = '.' # Save model in the root of the app
MODEL_FILE = 'insurance_model.joblib'
COLUMNS_FILE = 'model_columns.joblib'

# Create model directory if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)

# Load the dataset
data_path = os.path.join(DATA_DIR, DATA_FILE)
df = pd.read_csv(data_path)

# Preprocess the data
# Convert categorical variables to dummy variables
df_processed = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)

# Define features (X) and target (y)
X = df_processed.drop('charges', axis=1)
y = df_processed['charges']

# Save the column list
joblib.dump(X.columns.tolist(), os.path.join(MODEL_DIR, COLUMNS_FILE))

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Model Mean Squared Error: {mse}")

# Save the trained model
joblib.dump(model, os.path.join(MODEL_DIR, MODEL_FILE))

print(f"Model and columns saved to {MODEL_DIR}")
