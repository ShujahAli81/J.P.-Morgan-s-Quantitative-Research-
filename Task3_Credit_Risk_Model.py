import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# -------------------------------------------------
# Load Dataset
# -------------------------------------------------

df = pd.read_csv("loan_data.csv")

print(df.head())


# -------------------------------------------------
# Features and Target
# -------------------------------------------------

# Target column
y = df["default"]

# Remove target column
X = df.drop("default", axis=1)


# -------------------------------------------------
# Split Dataset
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -------------------------------------------------
# Train Logistic Regression
# -------------------------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)


# -------------------------------------------------
# Evaluate
# -------------------------------------------------

predictions = model.predict(X_test)

print("\nAccuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))


# -------------------------------------------------
# Function to Predict PD
# -------------------------------------------------

def predict_probability(features):
    """
    features should be a list:
    [income, loan_outstanding, credit_lines, years_employed, fico_score, ...]
    """

    probability = model.predict_proba([features])[0][1]

    return probability


# -------------------------------------------------
# Expected Loss Function
# -------------------------------------------------

def expected_loss(features, loan_amount):

    recovery_rate = 0.10

    lgd = 1 - recovery_rate

    pd_probability = predict_probability(features)

    loss = pd_probability * lgd * loan_amount

    return loss


# -------------------------------------------------
# Example
# -------------------------------------------------

sample_customer = X.iloc[0].tolist()

loan_amount = sample_customer[1]

pd_probability = predict_probability(sample_customer)

loss = expected_loss(sample_customer, loan_amount)

print("\nProbability of Default:", round(pd_probability,4))
print("Expected Loss: $", round(loss,2))