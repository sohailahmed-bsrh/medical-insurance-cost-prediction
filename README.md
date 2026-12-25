<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:152b45,100:2878a7&height=165&section=header&text=Healthcare%20Cost%20Analytics&fontSize=40&fontColor=ffffff&animation=fadeIn" alt="Healthcare cost analytics animated banner" />

### Interactive medical insurance cost analysis and regression benchmarking

[![Streamlit app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/Models-Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

[Source repository](https://github.com/sohailahmed-bsrh/medical-insurance-cost-prediction) · [Portfolio](https://sohail.devsil.com) · [LinkedIn](https://www.linkedin.com/in/sohail-ahmed-devsil/)

</div>

## Overview

This project explores medical insurance costs through an interactive Streamlit dashboard and a companion analysis notebook. The dashboard supports cohort filtering, descriptive analytics, and a held-out comparison of regression models.

## Dashboard

- Filter records by age, region, smoking status, and family coverage.
- Compare Linear Regression, Ridge, Random Forest, and Gradient Boosting models.
- Review R², mean absolute error, and root mean squared error on a holdout split.
- Download the filtered records for follow-up analysis.

## Data and method

The dashboard loads `streamlit_app/data/medical_insurance_data.csv`. The notebook uses `streamlit_app/data/insurance.csv`. Model scores describe this bundled dataset and split; they should not be treated as validated pricing guidance for real insurance decisions.

## Project structure

The root pp.py is a small compatibility entry point for the existing Streamlit deployment. The dashboard and its datasets live together under streamlit_app/.

```text
streamlit_app/app.py               Streamlit dashboard
streamlit_app/data/medical_insurance_data.csv  Dashboard dataset
streamlit_app/data/insurance.csv              Notebook dataset
notebooks/insurance.ipynb          Exploratory analysis notebook
requirements.txt                   Python dependencies
.streamlit/config.toml             Streamlit theme and server settings
README.md
.gitignore
```

## Run locally

Use Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app/app.py
```

## Author

<div align="center">
  <img src="https://avatars.githubusercontent.com/u/359389843?v=4" width="88" alt="Sohail Ahmed GitHub avatar" /><br />
  <strong>Sohail Ahmed · AI Engineer and Data Scientist</strong><br />
  <a href="mailto:sohail.bsrh@gmail.com">Email</a> ·
  <a href="https://sohail.devsil.com">Portfolio</a> ·
  <a href="https://github.com/sohailahmed-bsrh">GitHub</a>
</div>
