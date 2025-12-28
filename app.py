import os
import joblib
from flask import Flask, request, jsonify, render_template
import pandas as pd
import google.generativeai as genai

app = Flask(__name__)

# Configure the Gemini API key
# IMPORTANT: Set your API key as an environment variable
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

# Load the trained model and column list
MODEL_FILE = 'insurance_model.joblib'
COLUMNS_FILE = 'model_columns.joblib'

model = joblib.load(MODEL_FILE)
model_columns = joblib.load(COLUMNS_FILE)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Create a DataFrame from the input data
        input_df = pd.DataFrame([data])
        
        # One-hot encode the categorical features
        input_processed = pd.get_dummies(input_df)
        
        # Align the columns with the model's training columns
        input_aligned = input_processed.reindex(columns=model_columns, fill_value=0)
        
        # Make a prediction
        prediction = model.predict(input_aligned)[0]
        
        # Generate an explanation with Gemini
        prompt = f"""A health insurance cost prediction model estimated an annual cost of ${prediction:,.2f}. 
        The input details were: {data}.
        Briefly explain in a single, user-friendly sentence why the cost might be at this level, 
        focusing on the most influential factors like smoking, age, or BMI."""

        try:
            gemini_model = genai.GenerativeModel('gemini-2.5-pro')
            response = gemini_model.generate_content(prompt)
            explanation = response.text
        except Exception as e:
            explanation = f"Could not generate explanation: {e}"

        # Return the response according to MCP
        return jsonify({
            "predicted_cost": round(prediction, 2),
            "explanation": explanation
        })

    except Exception as e:
        return jsonify({
            "error_code": 500,
            "message": f"Prediction failed: {str(e)}"
        }), 500

if __name__ == '__main__':
    app.run(debug=True)
