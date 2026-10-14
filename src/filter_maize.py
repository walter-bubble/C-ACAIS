import pandas as pd

file = "data/raw/Maize-Production-2012-2020-Combined.xlsx"

df = pd.read_excel(file, sheet_name="Sheet4")

df = df[df["County"].isin(["Murang'a", "Machakos"])]

output = "data/processed/maize_muranga_machakos.csv"

df.to_csv(output, index=False)

print("Saved:", len(df), "records")
print(df["County"].value_counts())
print()
print(df.head())