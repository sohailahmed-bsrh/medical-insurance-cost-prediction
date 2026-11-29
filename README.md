# Healthcare Expenditure Prediction & Actuarial Cost Analytics

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Regression%20Engine-F7931E.svg)](https://scikit-learn.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Plotly](https://img.shields.io/badge/Visualization-Plotly%20Interactive-3F4F75.svg)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

<div align="center">
  <img src="https://raw.githubusercontent.com/sohailahmed-bsrh/myportfolio/main/assets/images/thumbnail/healthcare-cost-prediction.jpeg" width="850" alt="Healthcare Cost Prediction Preview" style="border-radius: 8px; box-shadow: 0 4px 16px rgba(0,0,0,0.2);"/>
</div>

## Executive Overview
The **Healthcare Expenditure Prediction & Actuarial Cost Analytics Platform** provides underwriting teams, health insurers, and health economics researchers with predictive statistical modeling of annual medical claim expenditures. By quantifying the financial impact of lifestyle risk factors (smoking, BMI, age, dependent coverage), this tool facilitates actuarially sound premium pricing and wellness incentive design.

> **Live Production Dashboard:** [Launch Insurance Cost App](https://sohailahmed-bsrh-medical-insurance-cost-prediction-app-ucawro.streamlit.app/)

---

## Actuarial Feature Matrix & Regression Factors

| Feature | Type | Range / Values | Actuarial Relevance |
|---|---|---|---|
| `Age` | Integer | 18 - 64 years | Baseline biological risk aging curve |
| `Sex` | Categorical | Male, Female | Actuarial demographic factor |
| `BMI` | Float | 15.96 - 53.13 kg/m² | Weight-to-height cardiovascular risk index |
| `Children` | Integer | 0 - 5 dependents | Family policy dependent coverage factor |
| `Smoker` | Binary | Yes, No | Primary cost multiplier in healthcare claims (+$20,000+ impact) |
| `Region` | Categorical | Northeast, Northwest, Southeast, Southwest | Geographic cost of care index |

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
  <img src="https://avatars.githubusercontent.com/u/359389843?v=4" width="115" height="115" style="border-radius: 50%; border: 3px solid #059669;" alt="Sohail Ahmed"/>
  <br/>
  <h3>Sohail Ahmed</h3>
  <p><strong>AI Engineer | Machine Learning Specialist | Full-Stack AI Developer</strong></p>
  <p>Specialized in computer vision pipelines, deep neural architectures, and scalable machine learning systems.</p>

  <p>
    <a href="https://github.com/sohailahmed-bsrh" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-sohailahmed--bsrh-181717?style=flat-square&logo=github" alt="GitHub"/>
    </a>
    <a href="https://sohailahmed-bsrh.github.io/myportfolio/" target="_blank">
      <img src="https://img.shields.io/badge/Portfolio-Live%20Website-0284C7?style=flat-square&logo=google-chrome&logoColor=white" alt="Portfolio"/>
    </a>
    <a href="https://wa.me/923295619719" target="_blank">
      <img src="https://img.shields.io/badge/WhatsApp-%2B92%20329%205619719-25D366?style=flat-square&logo=whatsapp" alt="WhatsApp"/>
    </a>
    <a href="mailto:bsrh.tech@gmail.com">
      <img src="https://img.shields.io/badge/Email-bsrh.tech%40gmail.com-EA4335?style=flat-square&logo=gmail" alt="Email"/>
    </a>
  </p>
</div>

---

### License
This repository is licensed under the [MIT License](LICENSE) - free for educational, commercial, and research benchmarking.
