# Student Performance Prediction System

## Project overview
This project demonstrates both regression and classification:
- Regression: predicts a student's final examination score (0–100).
- Classification: predicts Pass or Fail.

## Inputs
1. Study hours per day
2. Attendance percentage
3. Previous examination score
4. Assignment completion percentage
5. Sleep hours per day

## Algorithms
- RandomForestRegressor
- RandomForestClassifier

## Important dataset note
The included CSV is a **synthetic, generated educational dataset** created for demonstrating the workflow. It is not real student information and must not be represented as a real institutional dataset. Model metrics on synthetic data are only demonstration metrics.

## Run locally
Install Python 3.10 or later, then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the models
```bash
python train_models.py
```

## Deploy online using Streamlit Community Cloud
1. Create a GitHub repository and upload all files in this folder.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select your repository, branch, and `app.py`.
4. Deploy the app. Streamlit will provide a public URL after a successful build.
5. Test the public URL in a private/incognito browser window.

Do not enter a made-up deployment URL in the college form. The live link only exists after the app has been successfully deployed.
