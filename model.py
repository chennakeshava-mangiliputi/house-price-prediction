import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# SAMPLE TRAINING DATA
data = {
    "area": [1000, 1500, 2000, 2500, 3000],
    "bedrooms": [2, 3, 3, 4, 4],
    "bathrooms": [1, 2, 2, 3, 3],
    "price": [50, 80, 100, 150, 180]  # in Lakhs
}

df = pd.DataFrame(data)

X = df[["area", "bedrooms", "bathrooms"]]
y = df["price"]

model = LinearRegression()
model.fit(X, y)

# save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved as model.pkl")
