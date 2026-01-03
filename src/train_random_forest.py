from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# import joblib
import matplotlib.pyplot as plt
import numpy as np

from preprocessing import load_and_preprocess
from split_data import split_data

df = load_and_preprocess("data/GoogleAds.csv")
X_train, X_test, y_train, y_test = split_data(df)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred) * 100

print("Model: Random Forest Regression (Conversions)")
print("MAE :", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2  :", r2_score(y_test, y_pred))
print(f"Akurasi  : {accuracy:.2f}%")

plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Conversions")
plt.ylabel("Predicted Conversions")
plt.title("Actual vs Predicted Conversions (Random Forest)")
plt.show()

# CHART 2: Residual Plot
residuals = y_test - y_pred

plt.figure()
plt.scatter(y_pred, residuals)
plt.axhline(0)
plt.xlabel("Predicted Conversions")
plt.ylabel("Residuals")
plt.title("Residual Plot (Random Forest)")
plt.show()

# joblib.dump(model, "models/random_forest.pkl")
