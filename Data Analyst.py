# -*- coding: utf-8 -*-
"""
Data Analyst Jobs: Analysis and Salary Prediction

This script provides a professional solution for the "Data Analyst Jobs" project.
It performs data analysis, exploratory data visualization, and a machine learning
model proof-of-concept for salary prediction using the provided job listings data.

The project is divided into the following key sections:
1. Data Loading and Preparation
2. Exploratory Data Analysis (EDA)
3. Feature Engineering
4. Machine Learning Model for Salary Prediction
"""

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Set plot styles for better visualization
sns.set_style("whitegrid")
plt.style.use('fivethirtyeight')

# 1. Data Loading and Preparation
print("--- Section 1: Data Loading and Preparation ---")
try:
    # Load the dataset from the CSV file
    df = pd.read_csv('DataAnalyst.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'DataAnalyst.csv' not found. Please ensure the file is in the same directory.")
    exit()

# Display the initial information about the dataset
print("\nDataset Info:")
df.info()

# Handle missing values, identified as '-1'
df.replace('-1', np.nan, inplace=True)
df.replace(-1, np.nan, inplace=True)

# Clean and parse the 'Salary Estimate' column to get average salary
df = df.dropna(subset=['Salary Estimate'])
df['Salary Estimate'] = df['Salary Estimate'].apply(lambda x: x.split('(')[0])
df['Salary Estimate'] = df['Salary Estimate'].str.replace('$', '').str.replace('K', '')

# Create new 'min_salary', 'max_salary', and 'avg_salary' features
df[['min_salary', 'max_salary']] = df['Salary Estimate'].str.split('-', expand=True).astype(float)
df['avg_salary'] = (df['min_salary'] + df['max_salary']) / 2

# Clean the 'Company Name' column by removing the rating
# This updated line checks if the value is a string before splitting it.
df['Company Name'] = df['Company Name'].apply(lambda x: x.split('\n')[0] if isinstance(x, str) else x)

print("\nData preparation complete. Average salary calculated and company names cleaned.")
print("\nFirst 5 rows of the prepared data:")
print(df.head())

# 2. Exploratory Data Analysis (EDA)
print("\n\n--- Section 2: Exploratory Data Analysis (EDA) ---")

# a) Distribution of Average Salary
print("\nAverage Salary Distribution:")
plt.figure(figsize=(12, 7))
sns.histplot(df['avg_salary'], kde=True, bins=30, color='skyblue')
plt.title('Distribution of Average Salary for Data Analyst Jobs', fontsize=16)
plt.xlabel('Average Salary ($K)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.tight_layout()
plt.show()

# b) Top 10 Locations by Job Count
print("\nTop 10 Locations by Job Postings:")
top_locations = df['Location'].value_counts().head(10)
print(top_locations)

plt.figure(figsize=(12, 7))
# Updated barplot to resolve the FutureWarning
sns.barplot(x=top_locations.values, y=top_locations.index, palette='magma', hue=top_locations.index, legend=False)
plt.title('Top 10 Locations with the Most Data Analyst Job Postings', fontsize=16)
plt.xlabel('Number of Job Postings', fontsize=12)
plt.ylabel('Location', fontsize=12)
plt.tight_layout()
plt.show()

# c) Average Salary by Sector
print("\nAverage Salary by Top 10 Sectors:")
avg_salary_sector = df.groupby('Sector')['avg_salary'].mean().sort_values(ascending=False).head(10)
print(avg_salary_sector)

plt.figure(figsize=(14, 8))
# Updated barplot to resolve the FutureWarning
sns.barplot(x=avg_salary_sector.values, y=avg_salary_sector.index, palette='viridis', hue=avg_salary_sector.index, legend=False)
plt.title('Average Salary by Sector', fontsize=16)
plt.xlabel('Average Salary ($K)', fontsize=12)
plt.ylabel('Sector', fontsize=12)
plt.tight_layout()
plt.show()

# 3. Feature Engineering
print("\n\n--- Section 3: Feature Engineering ---")

# Extract key skills from the Job Description for a simple analysis
# This is a proof-of-concept; a more robust solution would use NLP techniques.
df['job_description_lower'] = df['Job Description'].str.lower()
df['has_python'] = df['job_description_lower'].apply(lambda x: 1 if 'python' in str(x) else 0)
df['has_sql'] = df['job_description_lower'].apply(lambda x: 1 if 'sql' in str(x) else 0)
df['has_tableau'] = df['job_description_lower'].apply(lambda x: 1 if 'tableau' in str(x) else 0)
df['has_excel'] = df['job_description_lower'].apply(lambda x: 1 if 'excel' in str(x) else 0)

print("\nEngineered features for key skills.")
print("Sample of skill flags:")
print(df[['Job Title', 'has_python', 'has_sql', 'has_tableau', 'has_excel']].head())

# 4. Machine Learning Model for Salary Prediction
print("\n\n--- Section 4: Machine Learning Model for Salary Prediction ---")
print("Building a Linear Regression model to predict average salary.")

# Define features and target variable
features = ['Rating', 'Size', 'Sector', 'has_python', 'has_sql', 'has_tableau', 'has_excel']
target = 'avg_salary'

# Drop rows with missing values in selected features
df_ml = df.dropna(subset=features + [target]).copy()

# Convert categorical features to numerical using one-hot encoding
X = pd.get_dummies(df_ml[['Rating', 'Size', 'Sector', 'has_python', 'has_sql', 'has_tableau', 'has_excel']],
                  columns=['Size', 'Sector'], drop_first=True)
y = df_ml[target]

# Drop the original categorical columns that were one-hot encoded
X = X.drop(columns=['Rating'])

# Convert 'Rating' to float and add to X
X['Rating'] = df_ml['Rating'].astype(float)


# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# Initialize and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)
print("\nLinear Regression model trained successfully.")

# Make predictions and evaluate the model
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Evaluation:")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}K")
print(f"R-squared (R2) Score: {r2:.2f}")

# Display the coefficients to see feature importance
print("\nModel Coefficients (Impact on Salary):")
coefficients = pd.Series(model.coef_, index=X.columns)
print(coefficients.sort_values(ascending=False).head(10))

print("\n--- Project Complete ---")