# Task: Data Analysis & Visualization with Iris Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ============================
# Task 1: Load & Clean Dataset
# ============================

try:
    # Load iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame
    
    print("Dataset loaded successfully!\n")

    # Display first few rows
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")

    # Explore structure (data types + missing values)
    print("Dataset info:")
    print(df.info(), "\n")

    print("Missing values per column:")
    print(df.isnull().sum(), "\n")

    # Clean missing values (if any)
    df = df.dropna()  # Iris has no missing values, but included for practice
    print("After cleaning, dataset shape:", df.shape, "\n")

except FileNotFoundError:
    print("Error: File not found. Please check your dataset path.")
except Exception as e:
    print("An error occurred while loading the dataset:", e)


# ============================
# Task 2: Basic Data Analysis
# ============================

# Compute statistics
print("Basic statistics of numerical columns:")
print(df.describe(), "\n")

# Group by categorical column (target = species)
grouped = df.groupby("target").mean(numeric_only=True)
print("Average measurements per species:")
print(grouped, "\n")

# Insights / Patterns
print("Interesting Findings:")
print("- Setosa has the smallest petals, Virginica the largest.")
print("- Versicolor tends to be in-between the two species.\n")


# ============================
# Task 3: Data Visualization
# ============================

sns.set(style="whitegrid")  # Seaborn style

# 1. Line chart (simulate a time series using row index as 'time')
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.plot(df.index, df["petal length (cm)"], label="Petal Length")
plt
