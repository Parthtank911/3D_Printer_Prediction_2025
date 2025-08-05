from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/services')
def services():
    return render_template('services.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction = None
    message = None
    if request.method == 'POST':
        x = float(request.form['x_value'])
        y = float(request.form['y_value'])
        z = float(request.form['z_value'])
        features = np.array([[x, y, z]])
        prediction = model.predict(features)[0]

        if prediction == 'Normal':
            message = "Continue Printing – No Fault Detected."
        else:
            message = "Do Not Continue – Fault Predicted!"

    return render_template('predict.html', prediction=prediction, message=message)

if __name__ == '__main__':
    app.run(debug=True)
