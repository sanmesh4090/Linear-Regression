
from flask import Flask, request, render_template_string
import pickle
import pandas as pd
import os

app = Flask(__name__)

# Load ML Model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Linear_Regression.pkl")

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AutoValue | Car Price Prediction</title>

    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">

    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Inter', sans-serif;
            background: #f3f6fb;
            color: #172033;
            min-height: 100vh;
        }

        header {
            background: #101c35;
            color: white;
            padding: 22px 8%;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .logo {
            font-size: 23px;
            font-weight: 800;
            letter-spacing: -1px;
        }

        .logo span {
            color: #5b9cff;
        }

        .header-tag {
            font-size: 12px;
            color: #c4d1e5;
            background: #243653;
            padding: 9px 15px;
            border-radius: 20px;
        }

        .hero {
            background: linear-gradient(120deg, #101c35, #203e70);
            color: white;
            padding: 55px 8% 85px;
        }

        .hero h1 {
            font-size: 35px;
            margin-bottom: 12px;
        }

        .hero p {
            color: #c5d5ee;
            font-size: 14px;
            line-height: 1.7;
        }

        .main {
            max-width: 1050px;
            margin: -40px auto 50px;
            padding: 0 20px;
        }

        .card {
            background: white;
            border-radius: 18px;
            padding: 35px;
            box-shadow: 0 12px 40px rgba(25, 45, 80, 0.09);
        }

        .section-title {
            font-size: 20px;
            font-weight: 700;
            margin-bottom: 8px;
        }

        .subtitle {
            color: #8792a5;
            font-size: 13px;
            margin-bottom: 30px;
        }

        .form-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 22px;
        }

        .field label {
            display: block;
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 9px;
            color: #35415a;
        }

        .field input {
            width: 100%;
            padding: 14px;
            border: 1px solid #dce3ee;
            border-radius: 9px;
            background: #fafbfd;
            font-size: 14px;
            outline: none;
            transition: 0.2s;
        }

        .field input:focus {
            border-color: #3979e8;
            background: white;
            box-shadow: 0 0 0 3px rgba(57, 121, 232, 0.1);
        }

        .field input::placeholder {
            color: #aab3c2;
        }

        .predict-btn {
            width: 100%;
            margin-top: 30px;
            padding: 16px;
            border: none;
            border-radius: 9px;
            background: #2869db;
            color: white;
            font-size: 15px;
            font-weight: 700;
            cursor: pointer;
            transition: 0.2s;
        }

        .predict-btn:hover {
            background: #1755c0;
            transform: translateY(-2px);
        }

        .result {
            margin-top: 28px;
            background: #edf5ff;
            border: 1px solid #c9ddff;
            border-radius: 12px;
            padding: 25px;
            text-align: center;
        }

        .result p {
            color: #62728c;
            font-size: 13px;
            margin-bottom: 10px;
        }

        .result h2 {
            color: #1761ce;
            font-size: 30px;
        }

        .error {
            color: #c0392b;
            background: #fff0ef;
            padding: 14px;
            margin-top: 20px;
            border-radius: 8px;
            font-size: 13px;
        }

        footer {
            text-align: center;
            color: #8994a6;
            font-size: 12px;
            padding: 20px;
        }

        @media (max-width: 650px) {
            header {
                padding: 18px 5%;
            }

            .hero {
                padding: 40px 6% 75px;
            }

            .hero h1 {
                font-size: 27px;
            }

            .card {
                padding: 22px;
            }

            .form-grid {
                grid-template-columns: 1fr;
            }

            .header-tag {
                font-size: 10px;
            }
        }
    </style>
</head>

<body>

<header>
    <div class="logo">Auto<span>Value.</span></div>
    <div class="header-tag">MACHINE LEARNING PROJECT</div>
</header>

<section class="hero">
    <h1>Car Price Prediction</h1>
    <p>
        Estimate your vehicle's market value using
        Machine Learning and Linear Regression.
        Enter the vehicle details below to get a prediction.
    </p>
</section>

<div class="main">
    <div class="card">

        <h2 class="section-title">Vehicle Information</h2>
        <p class="subtitle">
            Enter all the required vehicle specifications.
        </p>

        <form method="POST">

            <div class="form-grid">

                <div class="field">
                    <label>Model (Encoded Value)</label>
                    <input type="number" step="any" name="Model"
                    placeholder="Enter model value" required>
                </div>

                <div class="field">
                    <label>Manufacturing Year</label>
                    <input type="number" step="any" name="Year"
                    placeholder="e.g. 2020" required>
                </div>

                <div class="field">
                    <label>Kilometers Driven</label>
                    <input type="number" step="any" name="Kilometers_Driven"
                    placeholder="Enter kilometers" required>
                </div>

                <div class="field">
                    <label>Fuel Type (Encoded Value)</label>
                    <input type="number" step="any" name="Fuel_Type"
                    placeholder="Enter fuel type value" required>
                </div>

                <div class="field">
                    <label>Transmission (Encoded Value)</label>
                    <input type="number" step="any" name="Transmission"
                    placeholder="Enter transmission value" required>
                </div>

                <div class="field">
                    <label>Owner Type (Encoded Value)</label>
                    <input type="number" step="any" name="Owner_Type"
                    placeholder="Enter owner type value" required>
                </div>

                <div class="field">
                    <label>Mileage</label>
                    <input type="number" step="any" name="Mileage"
                    placeholder="Enter mileage" required>
                </div>

                <div class="field">
                    <label>Engine</label>
                    <input type="number" step="any" name="Engine"
                    placeholder="Enter engine capacity" required>
                </div>

                <div class="field">
                    <label>Power</label>
                    <input type="number" step="any" name="Power"
                    placeholder="Enter power" required>
                </div>

                <div class="field">
                    <label>Number of Seats</label>
                    <input type="number" step="any" name="Seats"
                    placeholder="Enter number of seats" required>
                </div>

            </div>

            <button type="submit" class="predict-btn">
                Predict Vehicle Price →
            </button>

        </form>

        {% if prediction is not none %}
        <div class="result">
            <p>Estimated Vehicle Price</p>
            <h2>₹ {{ "{:,.2f}".format(prediction) }}</h2>
        </div>
        {% endif %}

        {% if error %}
        <div class="error">{{ error }}</div>
        {% endif %}

    </div>
</div>

<footer>
    AutoValue. | Powered by Linear Regression Machine Learning
</footer>

</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    if request.method == "POST":

        try:
            features = [
                "Model",
                "Year",
                "Kilometers_Driven",
                "Fuel_Type",
                "Transmission",
                "Owner_Type",
                "Mileage",
                "Engine",
                "Power",
                "Seats"
            ]

            values = [
                float(request.form[feature])
                for feature in features
            ]

            input_data = pd.DataFrame(
                [values],
                columns=features
            )

            result = model.predict(input_data)

            prediction = float(result[0])

        except Exception as e:
            error = f"Prediction Error: {str(e)}"

    return render_template_string(
        HTML,
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True, port=5003)
