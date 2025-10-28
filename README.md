# Multiple Linear Regression

## Overview

This Jupyter notebook provides a comprehensive tutorial on implementing **Multiple Linear Regression** using scikit-learn. The notebook demonstrates how to build, train, and evaluate regression models to predict CO2 emissions from vehicle characteristics using a real-world dataset.

**Estimated Time:** 15 minutes

---

## Learning Objectives

After completing this notebook, you will be able to:

- ✅ Use scikit-learn to implement multiple linear regression
- ✅ Create, train, and test multiple linear regression models on real data
- ✅ Understand feature selection and correlation analysis
- ✅ Preprocess and standardize features for machine learning
- ✅ Visualize regression models in 2D and 3D
- ✅ Compare model performance between training and test data
- ✅ Build simple linear regression models as alternatives

---

## Project Structure

```
Mulitple-Linear-Regression/
├── Mulitple-Linear-Regression-v1.ipynb    # Main notebook
├── README.md                               # This file
```

---

## Dataset Description

### FuelConsumption.csv

The notebook uses the **FuelConsumption.csv** dataset, which contains model-specific fuel consumption ratings and estimated carbon dioxide emissions for new light-duty vehicles for retail sale in Canada.

**Dataset Source:** [Government of Canada Open Data](http://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64)

### Key Features in the Dataset

| Feature                                  | Description                      | Example              |
| ---------------------------------------- | -------------------------------- | -------------------- |
| **MODEL YEAR**                           | Year of vehicle model            | 2014                 |
| **MAKE**                                 | Vehicle manufacturer             | VOLVO                |
| **MODEL**                                | Vehicle model name               | S60 AWD              |
| **VEHICLE CLASS**                        | Classification of vehicle        | COMPACT              |
| **ENGINE SIZE**                          | Engine displacement in liters    | 3.0                  |
| **CYLINDERS**                            | Number of engine cylinders       | 6                    |
| **TRANSMISSION**                         | Type of transmission             | AS6                  |
| **FUEL TYPE**                            | Type of fuel used                | Z (Premium gasoline) |
| **FUEL CONSUMPTION in CITY (L/100 km)**  | City fuel consumption rate       | 13.2                 |
| **FUEL CONSUMPTION in HWY (L/100 km)**   | Highway fuel consumption rate    | 9.5                  |
| **FUEL CONSUMPTION COMBINED (L/100 km)** | Combined fuel consumption rate   | 11.5                 |
| **FUEL CONSUMPTION COMBINED MPG**        | Combined fuel consumption in MPG | 25                   |
| **CO2 EMISSIONS (g/km)**                 | Carbon dioxide emissions         | 182                  |

### Target Variable

**CO2 EMISSIONS (g/km)** - The primary prediction target. The notebook builds regression models to predict CO2 emissions based on selected vehicle features.

---

## Notebook Sections

### 1. **Import Required Packages**

The notebook installs and imports essential Python libraries:

- **NumPy** (v2.2.0) - Numerical computing and array operations
- **Pandas** (v2.2.3) - Data manipulation and analysis
- **Matplotlib** (v3.9.3) - Data visualization
- **Scikit-learn** (v1.6.0) - Machine learning library

### 2. **Load the Data**

The dataset is loaded directly from a cloud URL using Pandas:

```python
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%202/data/FuelConsumptionCo2.csv"
df = pd.read_csv(url)
```

### 3. **Explore and Select Features**

This critical section involves:

- **Descriptive Statistics**: Using `df.describe()` to understand numerical feature distributions
- **Feature Dropping**: Removing categorical variables (MAKE, MODEL, VEHICLE CLASS, TRANSMISSION, FUEL TYPE) and redundant columns (MODELYEAR)
- **Correlation Analysis**: Creating a correlation matrix to identify relationships between features
- **Feature Engineering**: Selecting the most predictive features while avoiding multicollinearity

**Key Insights from Correlation Analysis:**

- All remaining features show >85% correlation with the target (CO2 emissions)
- ENGINESIZE and CYLINDERS are highly correlated → keep ENGINESIZE (more predictive)
- Fuel consumption variables are highly correlated → keep only FUELCONSUMPTION_COMB_MPG
- **Final selected features:** ENGINESIZE and FUELCONSUMPTION_COMB_MPG

### 4. **Scatter Matrix Visualization**

A scatter matrix plot reveals:

- Pairwise relationships between all features
- Histograms on the diagonal
- **Non-linear relationship** between FUELCONSUMPTION_COMB_MPG and CO2EMISSIONS
- Three distinct curves in the data, suggesting categorical effects

### 5. **Extract Features and Labels**

Features (X) and target (y) are extracted and converted to NumPy arrays:

```python
X = df.iloc[:,[0,1]].to_numpy()  # ENGINESIZE, FUELCONSUMPTION_COMB_MPG
y = df.iloc[:,[2]].to_numpy()    # CO2EMISSIONS
```

### 6. **Feature Standardization**

Features are standardized to have mean=0 and standard deviation=1:

- Prevents features with larger magnitudes from dominating the model
- Uses scikit-learn's `StandardScaler`
- Produces standardized features with equal influence

```python
from sklearn.preprocessing import StandardScaler
std_scaler = StandardScaler()
X_std = std_scaler.fit_transform(X)
```

### 7. **Train-Test Split**

Data is split into training and testing sets:

- **Training set:** 80% of data (used to train the model)
- **Testing set:** 20% of data (used to evaluate model performance)
- Random seed (42) ensures reproducibility

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_std, y, test_size=0.2, random_state=42)
```

### 8. **Multiple Linear Regression Model**

A linear regression model is built using scikit-learn:

```python
from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(X_train, y_train)
```

**Model Equation (Standardized Space):**
$$CO2 = intercept + coef_1 \times ENGINESIZE_{std} + coef_2 \times FUELCONSUMPTION_{std}$$

**Transformation Back to Original Space:**
The coefficients and intercept are transformed back to the original feature space for interpretability:

$$coef_{original} = \frac{coef_{std}}{std\_dev}$$

$$intercept_{original} = intercept_{std} - \sum \frac{means \times coef_{std}}{std\_dev}$$

### 9. **3D Visualization**

A 3D surface plot shows:

- Regression plane fitted to test data
- Data points colored by position relative to the plane
- Non-planar surface indicates poor model fit (model assumes linearity)

### 10. **2D Projections**

Separate 2D scatter plots with regression lines show the relationship between:

- Engine size → CO2 emissions
- Fuel consumption → CO2 emissions

**Observation:** The multiple regression model provides a poor fit due to the non-linear relationship in the data.

### 11. **Exercise 1: Simple Linear Regression (Engine Size)**

Build a simple linear regression model using only ENGINESIZE:

```python
X_train_1 = X_train[:, 0]
regressor_1 = LinearRegression()
regressor_1.fit(X_train_1.reshape(-1, 1), y_train)
```

**Result:** This model provides a much better fit than the multiple regression approach.

### 12. **Exercise 2: Visualization**

Generate a scatter plot of the training data with the fitted regression line for engine size.

### 13. **Exercise 3: Test Set Evaluation**

Reproduce the scatter plot using test data to evaluate generalization performance.

### 14. **Exercise 4: Simple Linear Regression (Fuel Consumption)**

Build a simple linear regression model using only FUELCONSUMPTION_COMB_MPG as the independent variable.

### 15. **Exercise 5: Test Set Visualization**

Generate a scatter plot showing test data and the regression line for fuel consumption.

---

## Key Concepts & Insights

### Linear Regression

Linear regression finds the best-fit line (or hyperplane in multiple dimensions) that minimizes the sum of squared residuals.

### Feature Standardization

Standardization ensures all features contribute equally to the model by transforming them to have:

- **Mean (μ)** = 0
- **Standard Deviation (σ)** = 1

### Multicollinearity

High correlation between input features can cause numerical instability. The notebook demonstrates feature selection to reduce multicollinearity.

### Non-Linear Relationships

The scatter plots reveal that the relationship between fuel consumption and CO2 emissions is non-linear (curves), suggesting that a linear model may not be optimal.

### Model Limitations

The multiple regression model with a non-zero intercept (~329 g/km) suggests:

- The linear model doesn't fit the non-planar data well
- Outliers may exist in the dataset
- Non-linear transformations or regularization might improve performance

---

## Required Libraries & Installation

```bash
pip install numpy==2.2.0
pip install pandas==2.2.3
pip install scikit-learn==1.6.0
pip install matplotlib==3.9.3
```

---

## How to Run the Notebook

### Prerequisites

- Python 3.7 or higher
- Jupyter Notebook or JupyterLab

### Steps

1. **Clone or download the repository:**

   ```bash
   cd "c:\Users\LENOVO X1 CARBON\Desktop\Mulitple-Linear-Regression"
   ```

2. **Install required packages:**

   ```bash
   pip install -r requirements.txt
   ```

   Or install individually as shown above.

3. **Launch Jupyter Notebook:**

   ```bash
   jupyter notebook Mulitple-Linear-Regression-v1.ipynb
   ```

4. **Run cells sequentially** using Shift+Enter or the "Run All" button.

5. **View output:** Plots, statistics, and model coefficients will appear below each cell.

---

## Model Performance Evaluation

The notebook compares multiple regression vs. simple linear regression:

### Multiple Regression (2 features: Engine Size + Fuel Consumption)

- ❌ **Poor fit** - Assumes linear relationship (plane)
- ❌ Non-planar data poorly approximated
- ⚠️ Large residuals

### Simple Regression (1 feature: Engine Size)

- ✅ **Better fit** - Simpler model, better generalization
- ✅ Linear relationship visible in scatter plot
- ✅ Smaller residuals on test data

### Simple Regression (1 feature: Fuel Consumption)

- ⚠️ **Non-linear relationship** - Curved scatter plot
- ⚠️ Linear model cannot capture the pattern
- ⚠️ Potential for polynomial or other non-linear models

---

## Key Takeaways

1. **Feature Selection Matters**: Removing correlated features improves model interpretability and performance.

2. **Data Visualization is Essential**: Scatter plots and correlation matrices reveal non-linear patterns that summary statistics miss.

3. **Train-Test Split Prevents Overfitting**: Always evaluate models on unseen test data.

4. **Standardization Improves Numerical Stability**: Scaling features ensures all variables contribute fairly to the model.

5. **Model Fit Depends on Assumptions**: Linear models assume linear relationships; when data is non-linear, other techniques (polynomial regression, non-linear models) may be needed.

6. **Simpler Models Often Generalize Better**: The single-variable model outperformed the two-variable model, demonstrating Occam's Razor.

---

## Further Improvements

To enhance this analysis:

- ✨ **Polynomial Regression**: Try quadratic or cubic features for non-linear relationships
- ✨ **Feature Engineering**: Create interaction terms or derive new features
- ✨ **Regularization**: Use Ridge or Lasso regression to handle multicollinearity
- ✨ **Categorical Features**: Encode and include MAKE, MODEL, or VEHICLE CLASS
- ✨ **Cross-Validation**: Use k-fold cross-validation for more robust evaluation
- ✨ **Performance Metrics**: Compute R², RMSE, MAE for quantitative assessment
- ✨ **Residual Analysis**: Examine residuals to detect model violations

---

## Authors

**Jeff Grossman**  
LinkedIn: [jpgrossman](https://www.linkedin.com/in/jpgrossman/)

### Other Contributors

**Abhishek Gagneja**  
LinkedIn: [abhishek-gagneja](https://www.linkedin.com/in/abhishek-gagneja-23051987/)

---

## Copyright & License

© IBM Corporation. All rights reserved.

This notebook is part of the IBM Developer Skills Network Machine Learning course and is provided for educational purposes.

---

## Changelog

| Date       | Version | Author        | Description          |
| ---------- | ------- | ------------- | -------------------- |
| 2024-10-31 | 3.0     | Jeff Grossman | Rewrite              |
| 2020-11-03 | 2.1     | Lakshmi       | URL updates          |
| 2020-08-27 | 2.0     | Lavanya       | Moved to course repo |

---

## Additional Resources

- [Scikit-learn Linear Regression Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Tutorial](https://matplotlib.org/stable/tutorials/index.html)
- [Government of Canada Open Data Portal](http://open.canada.ca/)
# Mulitple-Linear-Regression
