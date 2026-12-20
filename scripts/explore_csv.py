import pandas as pd

df = pd.read_csv(
    "data/companies_house/BasicCompanyData-2026-12-19-part1_7.csv", nrows=10
)

df.describe()

df.info()
