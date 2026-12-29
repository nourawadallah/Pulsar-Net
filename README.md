# Pulsar-Net

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-4F46E5)

Pulsars are rapidly rotating neutron stars that emit beams of radio waves. Radio surveys produce thousands of pulsar candidates, and automatically distinguishing real pulsars from radio-frequency interference (RFI) and noise can help make these surveys easier to analyse.

Pulsar-Net classifies **pulsar candidates as real pulsars or non-pulsars** using statistical features extracted from their radio signals.

**[Try the live demo](https://pulsar-net.streamlit.app/)**

---

## The Data

I used the **[HTRU2 dataset](https://www.kaggle.com/datasets/charitarth/pulsar-dataset-htru2)**, which contains **17,898 candidates**, of which **1,639 (9.2%) are pulsars**. The class imbalance makes accuracy alone insufficient for evaluating a pulsar detector.

Each candidate is described by 8 statistical measurements from the **integrated pulse profile** and the **DM-SNR curve**. I also engineered 10 more features for practice, and kept them in the final model even though they made no meaningful difference.

---

## Results

The two models performed similarly during cross-validation (PR-AUC **0.929** for Logistic Regression, **0.928** for XGBoost).

On the test set, XGBoost achieved **90% recall**, **84% precision** and **0.934 PR-AUC**. Logistic Regression had similar recall (91%) with lower precision (76%), so the app uses XGBoost.

---

## How to Run

```bash
git clone https://github.com/nourawadallah/pulsar-net.git
cd pulsar-net
pip install -r requirements.txt
python -m streamlit run app.py
```

**To explore the notebook:**

Download the [HTRU2 dataset](https://www.kaggle.com/datasets/charitarth/pulsar-dataset-htru2), place it in the project directory, then:

```bash
jupyter notebook pulsar_net.ipynb
```
---

## Tools & Libraries

Python · XGBoost · scikit-learn · SHAP · pandas · NumPy · Matplotlib · Seaborn · Joblib · Streamlit
