# Titanic Survival Predictor

A Flask web app using the Logistic Regression model trained in `Titanic.ipynb`.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   python app.py
   ```

6. Open the local address printed in the terminal (usually http://127.0.0.1:5000).

## Files

- `app.py` — Flask backend and model preprocessing.
- `titanic_model.pkl` — your trained Logistic Regression model.
- `templates/index.html` — HTML page.
- `static/style.css` — dark dashboard styling.

## Important model note

The notebook scales `fare`, `age`, and `pclass` on the cleaned full dataset before splitting into train and test. This app reproduces those scaling statistics and the exact model feature order. For a future model retrain, fit preprocessing only on the training split (preferably with a scikit-learn Pipeline) to avoid test-set leakage.
