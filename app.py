from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("titanic_model.pkl")

# Reproduced from the preprocessing in your notebook (fit on the 889-row
# cleaned dataset before train_test_split).
SCALER_MEANS = [32.09668087739032, 29.65344637067425, 2.3115860517435323]  # order: fare, age, pclass
SCALER_SCALES = [49.669545099689564, 12.961070462649968, 0.8342301865342121]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            pclass = int(request.form["pclass"])
            sex = 1 if request.form["sex"] == "male" else 0  # LabelEncoder: female=0, male=1
            age = float(request.form["age"])
            sibsp = int(request.form["sibsp"])
            parch = int(request.form["parch"])
            fare = float(request.form["fare"])
            embarked = request.form["embarked"]

            if pclass not in (1, 2, 3):
                raise ValueError("Choose a valid passenger class.")
            if age < 0 or fare < 0 or sibsp < 0 or parch < 0:
                raise ValueError("Age, fare and family counts cannot be negative.")

            # Match the notebook's StandardScaler transformations.
            fare_scaled = (fare - SCALER_MEANS[0]) / SCALER_SCALES[0]
            age_scaled = (age - SCALER_MEANS[1]) / SCALER_SCALES[1]
            pclass_scaled = (pclass - SCALER_MEANS[2]) / SCALER_SCALES[2]

            alone = 1 if sibsp == 0 and parch == 0 else 0
            embarked_c = 1 if embarked == "C" else 0
            embarked_q = 1 if embarked == "Q" else 0
            embarked_s = 1 if embarked == "S" else 0

            # Exact feature order from model.feature_names_in_.
            features = np.array([[
                pclass_scaled, sex, age_scaled, sibsp, parch, fare_scaled,
                alone, embarked_c, embarked_q, embarked_s
            ]])

            prediction = int(model.predict(features)[0])
            probability = float(model.predict_proba(features)[0][1]) * 100
        except (ValueError, KeyError) as exc:
            error = str(exc) or "Please check the values and try again."

    return render_template("index.html", prediction=prediction,
                           probability=probability, error=error)

if __name__ == "__main__":
    app.run(debug=True)
