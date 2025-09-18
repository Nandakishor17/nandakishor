import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns




df = pd.read_csv(r"C:\Users\user 2\Desktop\nandakishor\50_startups_sample.csv", encoding='latin1')


X = df.drop(columns=["Profit"])
y = df["Profit"]



categorical_features = ["State"]
numeric_features = [col for col in X.columns if col not in categorical_features]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])


model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("Model R² Score:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

plt.figure(figsize=(6,5))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Profit")
plt.ylabel("Predicted Profit")
plt.title("Actual vs Predicted Profit")
plt.show()


print("\n--- Startup Profit Prediction ---")

rd_spend = float(input("Enter R&D Spend: "))
admin = float(input("Enter Administration Spend: "))
marketing = float(input("Enter Marketing Spend: "))
state = input("Enter State (e.g. 'New York', 'California', 'Florida'): ")


user_data = {
    "R&D Spend": rd_spend,
    "Administration": admin,
    "Marketing Spend": marketing,
    "State": state
}
user_df = pd.DataFrame([user_data])

predicted_profit = model.predict(user_df)[0]
print(f"\n Predicted Profit: ${predicted_profit:.2f}")
