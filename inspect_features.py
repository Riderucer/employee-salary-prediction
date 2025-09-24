import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
import joblib

# Load the dataset
df = pd.read_csv("Dataset.csv")
df = df.drop(['salary', 'salary_currency'], axis=1)

# Data preprocessing
# Convert work_year to numeric
df['work_year'] = df['work_year'].astype(str)
df['work_year'] = df['work_year'].str.extract(r'(\d{4})')
df['work_year'] = pd.to_numeric(df['work_year'], errors='coerce')
df['work_year'] = df['work_year'].fillna(df['work_year'].mode()[0]).astype(int)

# Label encode ordinal columns
for col in ['experience_level', 'company_size', 'job_title']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# One-hot encode nominal columns
df = pd.get_dummies(df, columns=['employment_type', 'employee_residence', 'company_location'], drop_first=True)

# Define features and target
X = df.drop('salary_in_usd', axis=1)
y = df['salary_in_usd']

# Print the column names
print("Feature columns in training data:")
for col in X.columns:
    print(col)

# Save the column names to a file
with open('feature_columns.txt', 'w') as f:
    for col in X.columns:
        f.write(col + '\n')

print("\nFeature columns saved to feature_columns.txt")
