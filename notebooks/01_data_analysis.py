import pandas as pd

data = pd.read_csv("../dataset/call_data.csv")

print(data.head())
print(data.info())
print(data.isnull().sum())
