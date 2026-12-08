# Telecom-Customer-Churn-Prediction
# 📊 Predictive Customer Churn Modeling & Revenue Retention Strategy

A data-driven consulting and machine learning solution developed as the Final Capstone Assignment for **GCI World 2026 (The University of Tokyo)**[cite: 1, 12]. This project identifies high-risk telecom subscribers using a 5-fold stratified **LightGBM** pipeline and translates model predictions into a targeted retention strategy projected to unlock **$2.15M in net annual value (7.17x ROI)**[cite: 2, 10, 12].

---

## 📌 Executive Summary & Business Impact

Telecom operators face severe margin erosion from customer churn, while untargeted retention discounts waste budget on loyal subscribers[cite: 3]. By analyzing **100,000 subscriber accounts** across 100 usage, billing, and demographic features[cite: 3, 4], this pipeline ranks customers by churn probability to focus outreach on the **top 20% highest-risk segment (20,000 accounts)**[cite: 2, 3, 10]:

| Metric | Value | Business Impact |
| :--- | :--- | :--- |
| **Baseline Portfolio Churn Rate** | `49.56%` (49,562 users) | High recurring revenue exposure at `$54.62` mean monthly ARPU[cite: 3, 4] |
| **Model Performance (5-Fold ROC-AUC)** | **`0.70622`** | **+0.08316 (+13.35%) lift** over Logistic Regression baseline (`0.62306`)[cite: 8] |
| **Top 20% Churn Capture Rate** | **`30.18%`** (14,958 churners) | **1.51x capture lift** compared to random targeting[cite: 2, 8, 10] |
| **Projected Accounts Retained** | **`3,740` subscribers** | Assuming a conservative 25% retention conversion rate[cite: 2, 10] |
| **Gross Annual Revenue Preserved** | **`$2,451,197.89`** | Based on `$54.62` monthly ARPU × 12 months[cite: 10] |
| **Net Annual Financial Benefit** | **`$2,151,197.89` (~$2.15M)** | After `$300,000` campaign cost (`$15` incentive/user) → **7.17x ROI**[cite: 2, 10] |

---

## 🔍 Key Exploratory & Behavioral Insights

1. **Aging Handsets Drive Attrition:** Subscribers using equipment older than 18 months (`eqpdays > 540`) exhibit a **54.7%–57.6% churn rate**, which is **+18.1 percentage points higher** than new-handset users (`<6m`: 39.5%)[cite: 5, 11].
2. **Early-Tenure Vulnerability:** Customers in their first 12 months show the highest tenure-based churn at **52.4%**, steadily declining to **42.8%** after 49+ months[cite: 5].
3. **Silent Disengagement Signal:** A sharp drop in monthly call minutes (`change_mou < -100m`) spikes churn to **56.4%**, serving as an actionable 30-day early warning indicator prior to account exit[cite: 6].

---

## ⚙️ Methodology & Feature Engineering

### 1. Domain-Specific Feature Engineering
Engineered **7 telecom friction ratios** capturing usage velocity, hardware lifecycle, and billing shocks[cite: 7, 13]:
- **Usage & Billing Velocity:** `MOU_CHANGE_RATIO`, `REV_CHANGE_RATIO`, `REV_PER_MINUTE`[cite: 7, 13]
- **Hardware Lifecycle:** `EQP_TO_TENURE_RATIO` (flags overdue device upgrades relative to account tenure)[cite: 7, 13]
- **Network & Tariff Fit:** `DROP_BLK_RATE`, `COMPLETION_RATE`, `OVERAGE_REV_SHARE`[cite: 7, 13]

### 2. Modeling & Validation Pipeline
- **Validation Scheme:** 5-Fold Stratified Cross-Validation (`StratifiedKFold`, `random_state=42`) to prevent data leakage[cite: 8, 13].
- **Baseline Benchmark:** Median-imputed & standardized `LogisticRegression` (`ROC-AUC: 0.62306`)[cite: 8, 13].
- **Production Model:** `LGBMClassifier` with native categorical handling (`area`, `crclscod`), L1/L2 regularization, and early stopping (`ROC-AUC: 0.70622`)[cite: 8, 9, 13].

---

## 🚀 Three-Pillar Retention Execution Roadmap

1. **Pillar 01 — Immediate (Behavioral Triggers):** Deploy automated bonus data/voice bundles when a subscriber's monthly minutes drop by more than 20% (`MOU_CHANGE_RATIO`)[cite: 11].
2. **Pillar 02 — Month 1–2 (Hardware Upgrade Subsidies):** Target high-risk subscribers exceeding **540+ equipment days** with proactive handset trade-in credits[cite: 11].
3. **Pillar 03 — Ongoing (Tariff Right-Sizing):** Identify customers with high `OVERAGE_REV_SHARE` and migrate them to better-fitted monthly plans to eliminate bill shock[cite: 7, 9, 11].

---

## 📂 Repository Structure

- `Telecom_Customer_Churn_Prediction.ipynb` — End-to-end Google Colab notebook covering data ingestion, EDA visualizations, feature engineering, 5-fold cross-validation, and ROI simulation.
- `Consulting_Proposal_Presentation.pdf` — Executive consulting slide deck summarizing insights, model validation, financial impact, and execution roadmap[cite: 1, 2, 8, 10, 11].

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Libraries:** `LightGBM`, `Scikit-Learn`, `Pandas`, `NumPy`, `Matplotlib`, `Seaborn`, `gdown`[cite: 13]

---

## 👤 Author

**Preeti** — [GitHub](https://github.com/kmpreeti875-bit) | [LinkedIn](https://www.linkedin.com/in/preeti-610799381)[cite: 1, 14]
