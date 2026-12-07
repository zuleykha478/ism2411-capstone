# AI USE: I used ChatGPT for Python syntax, cleaning, charts,
# interpreting results.
# Business questions:
# 1. Which product categories bring in the most revenue?
# 2. Are sales stronger in some months than others?
# 3. Do some product categories have higher return rates than others?
import pandas as pd
import matplotlib.pyplot as plt

# 1. LOAD AND INSPECT
df = pd.read_csv("data/capstone_retail.csv")

print("Shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Initial observations:
# The dataset has 5,000 rows and 6 columns.
# 17 order dates are missing.
# 134 regions are missing.
# 107 quantities are missing.
# Unit prices are stored as text with dollar signs.
# A quantity of 9,999 looks unusually high and needs checking.
# There are 40 exact duplicate rows.
# Product categories have inconsistent capitalization and extra spaces.
# Electronix and furnitu re are misspelled category names.
print("Duplicate rows:", df.duplicated().sum())
print(df["Product Category"].value_counts())
# CLEAN: Standardize column names so they are easier to use.
df.columns = df.columns.str.lower().str.replace(" ", "_")
print("Clean column names:", df.columns.tolist())
# Clean category names so the same products are grouped together.
df["product_category"] = df["product_category"].str.strip().str.title()

# Correct the two misspellings found in the original data.
df["product_category"] = df["product_category"].replace({
    "Electronix": "Electronics",
    "Furnitu Re": "Furniture"
})

print("Clean categories:")
print(df["product_category"].value_counts())
# Remove exact duplicate rows to avoid counting the same record twice.
df = df.drop_duplicates()

print("Rows after removing duplicates:", len(df))
# Remove currency symbols and commas so prices can be used in calculations.
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False)
df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")

print("Price summary:")
print(df["unit_price"].describe())
print("Missing or unconvertible prices:", df["unit_price"].isna().sum())
# Convert different date formats; invalid or missing dates become NaT.
df["order_date"] = pd.to_datetime(
    df["order_date"], format="mixed", errors="coerce"
)

print("Missing or invalid dates:", df["order_date"].isna().sum())
print("Missing quantities:", df["quantity_sold"].isna().sum())
print("Rows with quantity 9999:", (df["quantity_sold"] == 9999).sum())
print("Rows with quantity 0:", (df["quantity_sold"] == 0).sum())
# Remove the 9999 placeholder because it is not a real order quantity.
df = df[df["quantity_sold"] != 9999].copy()

print("Rows after removing 9999:", len(df))
# Fill missing quantities with the median as an estimate.
median_quantity = df["quantity_sold"].median()
df["quantity_sold"] = df["quantity_sold"].fillna(median_quantity)

print("Median quantity used:", median_quantity)
print("Missing quantities now:", df["quantity_sold"].isna().sum())
print("Examples of zero-quantity rows:")
print(df[df["quantity_sold"] == 0].head())
# Remove rows without a usable date from the analysis.
df = df.dropna(subset=["order_date"])

print("Rows with valid dates:", len(df))
print("Missing regions:", df["region"].isna().sum())
print(df["region"].value_counts())
# Label missing regions as Unknown because we cannot determine their location.
df["region"] = df["region"].fillna("Unknown")

print("Regions after cleaning:")
print(df["region"].value_counts())
# Exclude zero-quantity rows from sales analysis.
# 3. DERIVED COLUMNS
sales = df[df["quantity_sold"] > 0].copy()

# Calculate each order line's value.
sales["revenue"] = sales["unit_price"] * sales["quantity_sold"]

# 4. DESCRIPTIVE SUMMARY
print("Rows in sales analysis:", len(sales))
print(sales[["unit_price", "quantity_sold", "revenue"]].head())
# 5. BUSINESS QUESTION 1
print(sales.groupby("product_category")["revenue"].sum().sort_values(ascending=False))
category_revenue = sales.groupby("product_category")["revenue"].sum().sort_values(ascending=False)
category_revenue.plot(kind="bar", color="steelblue")
plt.title("Net Revenue by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Net Revenue ($)")
plt.tight_layout()
plt.savefig("charts/category_revenue.png")
plt.show()
# Extract the month from each order date.
# 6. BUSINESS QUESTION 2
sales["month"] = sales["order_date"].dt.month

print("First five order months:")
print(sales["month"].head())
monthly_revenue = sales.groupby("month")["revenue"].sum()

print("Net revenue by month:")
print(monthly_revenue)
monthly_revenue.plot(kind="line", marker="o", color="darkgreen")
plt.title("Monthly Net Revenue")
plt.xlabel("Month")
plt.ylabel("Net Revenue ($)")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.savefig("charts/monthly_revenue.png")
plt.show()
# Identify rows where the negative price represents a return.
# 7. BUSINESS QUESTION 3
sales["is_return"] = sales["unit_price"] < 0

print("Return records:", sales["is_return"].sum())
return_rates = sales.groupby("product_category")["is_return"].mean() * 100

print("Return rate by category (%):")
print(return_rates.sort_values(ascending=False))
return_rates.sort_values(ascending=False).plot(kind="bar", color="coral")
plt.title("Return Rate by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Return Records (%)")
plt.tight_layout()
plt.savefig("charts/return_rates.png")
plt.show()
# Save the cleaned dataset for review.
# 8. SAVE CLEAN DATA
df.to_csv("data/clean_data.csv", index=False)

print("Cleaned data saved.")

