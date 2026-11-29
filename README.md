# Healthcare Insurance Cost Prediction & Risk Segmentation

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Production](https://img.shields.io/badge/Status-Production%20Live-brightgreen.svg)](https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/)

## Executive Overview
An actuarial healthcare intelligence platform predicting annual medical expenditures and segmenting patient cohorts based on risk profiles.

🔗 **Live Public Application:** [https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/](https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/)

---

## Key Features & Analytics Capabilities
- **Healthcare**: Healthcare Expenditure Dashboard tracking cost distributions across demographic tiers.
- **Patient**: Patient Risk Clustering (K-Means) segmenting individuals into health risk profiles.
- **Live**: Live Premium Cost Predictor providing real-time annual charge estimates.
- **Comparative**: Comparative Model Benchmarks comparing R-squared, MAE, and RMSE metrics.
- **Actuarial**: Actuarial Methodology documentation detailing the financial impact of smoking and lifestyle.

---

## Dataset & Model Specifications

- **Dataset Description:** Actuarial Medical Cost dataset (1,338 records, 7 features including age, BMI, smoking status, children, region, and annual insurance charges).
- **Model Architecture & Methodology:** Multivariate Linear and Polynomial Regression pipeline combined with K-Means clustering for patient health-risk tiering.
- **Interface & Framework:** Built with Python, Streamlit, Plotly Express, and Scikit-Learn / Ultralytics.

---

## Local Setup & Installation

To run this application locally on your workstation:

```bash
# 1. Clone repository
git clone https://github.com/sohailahmed-bsrh/medical-insurance-cost-prediction.git
cd medical-insurance-cost-prediction

# 2. Create and activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Streamlit application
streamlit run app.py
```

The application will launch in your browser at `http://localhost:8501`.

---

## Cloud Deployment

This repository is optimized for deployment on **Streamlit Community Cloud**:
- **Main file path:** `app.py`
- **Branch:** `main`
- **Python version:** 3.10+
- **Live Deployment URL:** [https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/](https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/)

---

## Author & Engineering Attribution

**Sohail Ahmed**  
AI & Data Science Engineer  
- **GitHub:** [@sohailahmed-bsrh](https://github.com/sohailahmed-bsrh)  
- **Portfolio:** [sohailahmed.devsil.com](https://sohailahmed.devsil.com)  
- **LinkedIn:** [sohail-ahmed-bsrh](https://linkedin.com/in/sohail-ahmed-bsrh)
