"""LAB 9: Machine Learning Introduction - Data Gathering and Data Loading"""
from pathlib import Path
import pandas as pd
from download_data import DATA_DIR

csv_path = DATA_DIR / "train.csv"
df = pd.read_csv(csv_path)

print("LAB 9 - TITANIC DATASET")
print("\nFirst five rows:")
print(df.head())

print("\nLast five rows:")
print(df.tail())

print("\nDataset shape (rows, columns):")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

target = "Survived"
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

print("\nPrediction target:", target)
print("Target meaning: 0 = did not survive, 1 = survived")
print("\nSelected input features:")
print(features)

print("\nDataset source:")
print("https://www.kaggle.com/competitions/titanic/data")
