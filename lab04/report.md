# Laboratory 4 Report — Linear Regression & Logistic Regression

**Course:** Introduction to Artificial Intelligence (AI–101L)  
**Notebooks:** `Simple Linear Regression.ipynb`, `Multi Linear Regression.ipynb`, `diabetes-data-exploration-and-logistic-regressi.ipynb`

---

## 1. Simple Linear Regression (`Salary_dataset.csv`)
- **Features / Target:** `YearsExperience` $\rightarrow$ `Salary` (80/20 train-test split, `random_state=42`).
- **Fitted Parameters:**
  - Slope (`coef_`): `9423.82`
  - Intercept (`intercept_`): `24380.20`
- **Test Metrics:**
  - **MAE:** `6286.45`
  - **MSE:** `49830096.86`
  - **RMSE:** `7059.04`
  - **$R^2$ Score:** `0.9024`

---

## 2. Multiple Linear Regression (`house_price_regression_dataset.csv`)
- **Features / Target:** `['Square_Footage', 'Num_Bedrooms', 'Num_Bathrooms', 'Year_Built', 'Lot_Size', 'Garage_Size', 'Neighborhood_Quality']` $\rightarrow$ `House_Price` (80/20 train-test split, `random_state=42`).
- **Fitted Parameters:**
  - Coefficients (`coef_`): `[199.51, 10225.20, 8208.43, 993.54, 14885.38, 5146.15, 115.07]`
  - Intercept (`intercept_`): `-2010567.42`
- **Test Metrics:**
  - **MAE:** `8174.58`
  - **RMSE:** `10071.48`
  - **$R^2$ Score:** `0.9984`

---

## 3. Logistic Regression (`diabetes.csv`)
- **Features / Target:** `['Age', 'BMI', 'BloodPressure', 'Insulin', 'Glucose', 'DiabetesPedigreeFunction']` $\rightarrow$ `Outcome` (`LogisticRegression(max_iter=1000)`).
- **Fitted Parameters:**
  - Coefficients (`coef_`): `[[0.0456, 0.0939, -0.0096, 0.0044, 0.0301, 0.4852]]`
  - Intercept (`intercept_`): `[-9.2359]`
- **Test Accuracy:** `0.7597` (75.97%), with confusion matrix heatmap visualised.
