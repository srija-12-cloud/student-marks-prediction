sklearn.linear_model import LinearRegression
import numpy as np

# Hours studied vs Marks obtained
hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)
marks = np.array([35, 42, 47, 53, 61, 67, 76, 82, 89, 96])

# Create the prediction model
model = LinearRegression()
model.fit(hours, marks)

# Predict marks for 12 hours of study
prediction = model.predict([[12]])
print(f"Predicted Mark for 12 hours: {prediction[0]:.2f}")
