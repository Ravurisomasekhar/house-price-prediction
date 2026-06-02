
# ==============================
# HOUSE PRICE PREDICTION PROJECT
# ==============================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# =====================================
# STEP 1 - LOAD DATASET
# =====================================

print("Loading dataset...")

# Load dataset
df = pd.read_csv("data/raw/housing.csv")

print("Dataset Loaded Successfully")

# Display first 5 rows
print(df.head())

# =====================================
# STEP 2 - DATA UNDERSTANDING
# =====================================

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Columns:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# =====================================
# STEP 3 - DATA CLEANING
# =====================================

print("\nCleaning data...")

# Remove duplicates
df.drop_duplicates(inplace=True)

# Fill numeric missing values with median
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical missing values with mode
categorical_cols = df.select_dtypes(include='object').columns

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("Missing values handled")

# =====================================
# STEP 4 - FEATURE ENGINEERING
# =====================================

print("\nCreating new features...")

# Create House Age feature
if 'Year Built' in df.columns:
    df['HouseAge'] = 2026 - df['Year Built']

# Create Total Bathrooms feature
if 'Bsmt Full Bath' in df.columns and 'Full Bath' in df.columns:
    df['TotalBathrooms'] = df['Full Bath'] + df['Bsmt Full Bath']

print("Feature engineering completed")

# =====================================
# STEP 5 - EXPLORATORY DATA ANALYSIS
# =====================================

print("\nGenerating charts...")

# 1. Sale Price Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['SalePrice'], kde=True)
plt.title('Sale Price Distribution')
plt.savefig('outputs/charts/price_distribution.png')
plt.close()

# 2. Correlation Heatmap
plt.figure(figsize=(12,10))
correlation = df.select_dtypes(include=np.number).corr()
sns.heatmap(correlation, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('outputs/charts/correlation_heatmap.png')
plt.close()

# 3. Living Area vs Sale Price
if 'Gr Liv Area' in df.columns:
    plt.figure(figsize=(8,5))
    sns.scatterplot(x=df['Gr Liv Area'], y=df['SalePrice'])
    plt.title('Living Area vs Sale Price')
    plt.savefig('outputs/charts/living_area_vs_price.png')
    plt.close()

# 4. Overall Quality vs Sale Price
if 'Overall Qual' in df.columns:
    plt.figure(figsize=(8,5))
    sns.boxplot(x=df['Overall Qual'], y=df['SalePrice'])
    plt.title('Overall Quality vs Sale Price')
    plt.savefig('outputs/charts/quality_vs_price.png')
    plt.close()

# 5. House Age vs Sale Price
if 'HouseAge' in df.columns:
    plt.figure(figsize=(8,5))
    sns.scatterplot(x=df['HouseAge'], y=df['SalePrice'])
    plt.title('House Age vs Sale Price')
    plt.savefig('outputs/charts/house_age_vs_price.png')
    plt.close()

print("Charts generated successfully")

# =====================================
# STEP 6 - ENCODING
# =====================================

print("\nEncoding categorical variables...")

# Convert text columns into numeric values
df = pd.get_dummies(df, drop_first=True)

print("Encoding completed")

# =====================================
# STEP 7 - PREPARE FEATURES AND TARGET
# =====================================

print("\nPreparing training data...")

# Target variable
y = df['SalePrice']

# Features
X = df.drop('SalePrice', axis=1)

# =====================================
# STEP 8 - TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Train-Test Split Completed")

# =====================================
# STEP 9 - MODEL 1
# LINEAR REGRESSION
# =====================================

print("\nTraining Linear Regression...")

lr_model = LinearRegression()

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

# Metrics
lr_mae = mean_absolute_error(y_test, lr_predictions)

lr_rmse = np.sqrt(mean_squared_error(y_test, lr_predictions))

lr_r2 = r2_score(y_test, lr_predictions)

print("\nLinear Regression Results")
print("MAE:", lr_mae)
print("RMSE:", lr_rmse)
print("R2 Score:", lr_r2)

# =====================================
# STEP 10 - MODEL 2
# RANDOM FOREST
# =====================================

print("\nTraining Random Forest...")

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

# Metrics
rf_mae = mean_absolute_error(y_test, rf_predictions)

rf_rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))

rf_r2 = r2_score(y_test, rf_predictions)

print("\nRandom Forest Results")
print("MAE:", rf_mae)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)

# =====================================
# STEP 11 - MODEL 3
# GRADIENT BOOSTING
# =====================================

print("\nTraining Gradient Boosting...")

gb_model = GradientBoostingRegressor(
    n_estimators=100,
    random_state=42
)

gb_model.fit(X_train, y_train)

gb_predictions = gb_model.predict(X_test)

# Metrics
gb_mae = mean_absolute_error(y_test, gb_predictions)

gb_rmse = np.sqrt(mean_squared_error(y_test, gb_predictions))

gb_r2 = r2_score(y_test, gb_predictions)

print("\nGradient Boosting Results")
print("MAE:", gb_mae)
print("RMSE:", gb_rmse)
print("R2 Score:", gb_r2)

# =====================================
# STEP 12 - RESIDUAL PLOT
# =====================================

print("\nGenerating residual plot...")

residuals = y_test - rf_predictions

plt.figure(figsize=(8,5))

sns.scatterplot(x=rf_predictions, y=residuals)

plt.axhline(y=0, color='red')

plt.xlabel('Predicted Prices')

plt.ylabel('Residual Errors')

plt.title('Residual Error Plot')

plt.savefig('outputs/charts/residual_plot.png')

plt.close()

# =====================================
# STEP 13 - FEATURE IMPORTANCE
# =====================================

print("\nCalculating feature importance...")

importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importance
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print(feature_importance.head(10))

# Save feature importance
feature_importance.to_csv(
    'outputs/predictions/feature_importance.csv',
    index=False
)

# =====================================
# STEP 14 - SAVE MODEL
# =====================================

print("\nSaving model...")

joblib.dump(
    rf_model,
    'outputs/models/house_price_model.pkl'
)

print("Model saved successfully")

# =====================================
# STEP 15 - SAVE PREDICTIONS
# =====================================

prediction_df = pd.DataFrame({
    'Actual Price': y_test,
    'Predicted Price': rf_predictions
})

prediction_df.to_csv(
    'outputs/predictions/predictions.csv',
    index=False
)

print("Predictions saved successfully")

# =====================================
# FINAL MODEL COMPARISON
# =====================================

print("\n==============================")
print("PROJECT COMPLETED SUCCESSFULLY")
print("==============================")

results = pd.DataFrame({
    'Model': [
        'Linear Regression',
        'Random Forest',
        'Gradient Boosting'
    ],
    'MAE': [
        lr_mae,
        rf_mae,
        gb_mae
    ],
    'RMSE': [
        lr_rmse,
        rf_rmse,
        gb_rmse
    ],
    'R2 Score': [
        lr_r2,
        rf_r2,
        gb_r2
    ]
})

print("\nFinal Model Comparison")
print(results)

# Save model comparison
results.to_csv(
    'outputs/predictions/model_results.csv',
    index=False
)

print("\nAll outputs saved inside outputs folder")
