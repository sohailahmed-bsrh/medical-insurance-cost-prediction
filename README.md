# Healthcare Expenditure Prediction & Actuarial Cost Analytics

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Regression-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Production](https://img.shields.io/badge/Status-Production%20Live-brightgreen.svg)](https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/)

## Executive Overview
The **Healthcare Expenditure Prediction & Actuarial Cost Analytics Platform** provides underwriting teams, health insurers, and health economics researchers with predictive statistical modeling of annual medical claim expenditures. By quantifying the financial impact of lifestyle risk factors (smoking, BMI, age, dependent coverage), this tool facilitates actuarially sound premium pricing and wellness incentive design.

> **Live Production Application:** [Launch Insurance Cost App](https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/)

---

## Architectural Workflow & Regression Pipeline

```mermaid
flowchart LR
    A[Patient Demographics & Lifestyle] --> B[Polynomial Feature Engineering]
    B --> C[Ensemble Regression Pipeline]
    C --> D[Actuarial Cost Decomposition]
    D --> E[Interactive Premium Quotation App]
```

---

## Core Predictive Capabilities

1. **Interactive Premium Quotation Engine**:
   - Real-time annual insurance premium estimation based on age, BMI, smoking status, number of children, sex, and geographic region.
   - Provides predicted base cost, 95% confidence interval, and actuarial risk tier.

2. **Lifestyle Risk Premium Breakdown**:
   - Direct calculation of the smoking surcharge: Quantifies why tobacco use adds an average of \$20,000+ to annual medical claims.
   - BMI threshold tracking showing exponential cost escalations when BMI surpasses the 30.0 (obese) benchmark.

---

## Feature Matrix & Input Variables

| Feature | Type | Range / Values | Actuarial Relevance |
|---|---|---|---|
| `Age` | Integer | 18 - 64 years | Baseline biological risk aging curve |
| `Sex` | Categorical | Male, Female | Actuarial demographic factor |
| `BMI` | Float | 15.96 - 53.13 kg/m² | Weight-to-height cardiovascular risk index |
| `Children` | Integer | 0 - 5 dependents | Family policy dependent coverage factor |
| `Smoker` | Binary | Yes, No | Primary cost multiplier in healthcare claims |
| `Region` | Categorical | Northeast, Northwest, Southeast, Southwest | Geographic cost of care index |

---

## Regression Benchmark & Model Metrics

| Regression Model | R² Score | RMSE ($) | MAE ($) | Evaluation Assessment |
|---|---|---|---|---|
| **Random Forest Regressor** | **0.865** | **$4,520** | **$2,610** | **Best overall non-linear generalization** |
| Gradient Boosting (XGBoost) | 0.858 | $4,630 | $2,720 | High fidelity on high-cost outliers |
| Polynomial Regression (Degree 2) | 0.835 | $5,020 | $3,140 | Good baseline non-linear fit |
| Ordinary Least Squares (Linear) | 0.751 | $6,065 | $4,180 | Insufficient for smoker-BMI interaction |

---

## Local Deployment & Execution

```bash
git clone https://github.com/sohailahmed-bsrh/medical-insurance-cost-prediction.git
cd medical-insurance-cost-prediction
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Author & Engineering Profile

<div align="center">
  <img src="https://avatars.githubusercontent.com/u/359389843?v=4" width="120" height="120" style="border-radius: 50%; border: 3px solid #4F46E5; box-shadow: 0 4px 14px rgba(0,0,0,0.25);" alt="Sohail Ahmed"/>
  <br/>
  <h3>Sohail Ahmed</h3>
  <p><b>AI Engineer | Machine Learning Specialist | Full-Stack AI Developer</b></p>
  <p><i>Building enterprise machine learning pipelines, predictive healthcare systems, and scalable full-stack AI applications.</i></p>

  <p>
    <a href="https://github.com/sohailahmed-bsrh" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-sohailahmed--bsrh-181717?style=for-the-badge&logo=github" alt="GitHub"/>
    </a>
    <a href="https://sohailahmed-bsrh.github.io/myportfolio/" target="_blank">
      <img src="https://img.shields.io/badge/Portfolio-Live%20Website-FF4B4B?style=for-the-badge&logo=streamlit" alt="Portfolio"/>
    </a>
    <a href="https://linkedin.com" target="_blank">
      <img src="https://img.shields.io/badge/LinkedIn-Sohail%20Ahmed-0A66C2?style=for-the-badge&logo=linkedin" alt="LinkedIn"/>
    </a>
    <a href="https://kaggle.com" target="_blank">
      <img src="https://img.shields.io/badge/Kaggle-sohailahmed-20BEFF?style=for-the-badge&logo=kaggle" alt="Kaggle"/>
    </a>
    <a href="mailto:bsrh.tech@gmail.com">
      <img src="https://img.shields.io/badge/Email-bsrh.tech%40gmail.com-EA4335?style=for-the-badge&logo=gmail" alt="Email"/>
    </a>
    <a href="https://wa.me/923295619719" target="_blank">
      <img src="https://img.shields.io/badge/WhatsApp-%2B92%20329%205619719-25D366?style=for-the-badge&logo=whatsapp" alt="WhatsApp"/>
    </a>
  </p>
</div>

---

### License
This project is open-source under the [MIT License](LICENSE). Built for academic, industrial research, and clinical analytics benchmarks.
