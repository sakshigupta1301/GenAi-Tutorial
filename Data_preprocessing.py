import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd

# Importing the dataset
dataset = pd.read_csv(r"C:\Users\Sakshi\Downloads\Data.csv")
x = dataset.iloc[:, :-1].values
y = dataset.iloc[:, 3].values

print(dataset)

# Taking care of the missing data
from sklearn.impute import SimpleImputer
impute = SimpleImputer(missing_values=np.nan, strategy="mean")  # use mean, median, or most_frequent
impute = impute.fit(x[:, 1:3])   # example: fitting only numeric columns
x[:, 1:3] = impute.transform(x[:, 1:3])
