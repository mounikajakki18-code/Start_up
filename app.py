from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load model
model_path = os.path.join(os.path.dirname(__file__), 'random_forest_model.pkl')
with open(model_path, 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
features = model_data['features']


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_data = []
        for feat in features:
            val = request.form.get(feat, 0)
            input_data.append(float(val))

        input_array = np.array(input_data).reshape(1, -1)
        prediction = model.predict(input_array)[0]
        probability = model.predict_proba(input_array)[0]

        status = 'Acquired / Successful' if prediction == 1 else 'Closed / Unsuccessful'
        success_prob = round(probability[1] * 100, 2)
        fail_prob = round(probability[0] * 100, 2)

        return render_template('result.html',
                               prediction=status,
                               success_prob=success_prob,
                               fail_prob=fail_prob,
                               color='green' if prediction == 1 else 'red')
    except Exception as e:
        return f"Error: {str(e)}", 400


if __name__ == '__main__':
    app.run(debug=True)
