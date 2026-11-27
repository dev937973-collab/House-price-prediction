
# ============================================================
# HOUSE PRICE PREDICTION
# LINEAR REGRESSION FROM SCRATCH USING NUMPY
# No Scikit-learn model implementation
# ============================================================


# %% 1. IMPORT LIBRARIES

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")


# %% 2. CONFIGURATION

DATA_PATH = "train.csv"
TARGET = "SalePrice"

TEST_SIZE = 0.20
RANDOM_STATE = 42

LEARNING_RATE = 0.01
EPOCHS = 3000

sns.set_theme(style="whitegrid")


# %% 3. LOAD DATASET

print("\n========== DATASET LOADING ==========")

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())


# %% 4. DATA EXPLORATION

print("\n========== DATA EXPLORATION ==========")

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe().T)

print("\nMissing Values:")
print(df.isnull().sum().sort_values(ascending=False).head(15))


# %% 5. FEATURE SELECTION

print("\n========== FEATURE SELECTION ==========")

# Select numerical features only
numeric_df = df.select_dtypes(include=np.number)

# Remove target and ID
X_df = numeric_df.drop(
    columns=[TARGET, "Id"],
    errors="ignore"
)

y = df[TARGET].to_numpy(dtype=float)

# Remove duplicate rows and rows with missing target
df = df.drop_duplicates().dropna(subset=[TARGET])

numeric_df = df.select_dtypes(include=np.number)

X_df = numeric_df.drop(
    columns=[TARGET, "Id"],
    errors="ignore"
)

y = df[TARGET].to_numpy(dtype=float)

print("Selected Features:", X_df.shape[1])
print("Target:", TARGET)


# %% 6. TRAIN-TEST SPLIT FROM SCRATCH

print("\n========== TRAIN TEST SPLIT ==========")

np.random.seed(RANDOM_STATE)

indices = np.random.permutation(len(X_df))

test_size = int(len(X_df) * TEST_SIZE)

test_indices = indices[:test_size]
train_indices = indices[test_size:]

X = X_df.to_numpy(dtype=float)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# %% 7. HANDLE MISSING VALUES

print("\n========== MISSING VALUE HANDLING ==========")

# Calculate medians using training data only
medians = np.nanmedian(X_train, axis=0)

# Replace missing values in training and test data
missing_train = np.where(np.isnan(X_train))
X_train[missing_train] = medians[missing_train[1]]

missing_test = np.where(np.isnan(X_test))
X_test[missing_test] = medians[missing_test[1]]

print("Missing values handled successfully!")


# %% 8. FEATURE SCALING FROM SCRATCH

print("\n========== FEATURE SCALING ==========")

# Calculate mean and standard deviation from training data

X_mean = np.mean(X_train, axis=0)
X_std = np.std(X_train, axis=0)

# Avoid division by zero

X_std[X_std == 0] = 1

# Standardization

X_train_scaled = (X_train - X_mean) / X_std
X_test_scaled = (X_test - X_mean) / X_std

# Scale target variable too

y_mean = np.mean(y_train)
y_std = np.std(y_train)

y_train_scaled = (y_train - y_mean) / y_std

print("Feature Scaling Completed!")


# %% 9. ADD BIAS COLUMN

print("\n========== ADD BIAS ==========")

# Add a column of ones for intercept/bias

X_train_bias = np.c_[
    np.ones(X_train_scaled.shape[0]),
    X_train_scaled
]

X_test_bias = np.c_[
    np.ones(X_test_scaled.shape[0]),
    X_test_scaled
]

print("Training Matrix Shape:", X_train_bias.shape)
print("Testing Matrix Shape:", X_test_bias.shape)


# %% 10. INITIALIZE MODEL PARAMETERS

print("\n========== MODEL INITIALIZATION ==========")

n_samples, n_features = X_train_bias.shape

# Initialize weights with zeros

theta = np.zeros(n_features)

print("Initial Parameters:", theta)


# %% 11. HYPOTHESIS FUNCTION

def hypothesis(X, theta):

    # Linear Regression Prediction

    return np.dot(X, theta)


# %% 12. COST FUNCTION

def compute_cost(X, y, theta):

    m = len(y)

    predictions = hypothesis(X, theta)

    errors = predictions - y

    cost = (1 / (2 * m)) * np.sum(errors ** 2)

    return cost


# %% 13. GRADIENT DESCENT FROM SCRATCH

print("\n========== GRADIENT DESCENT ==========")

def gradient_descent(
    X,
    y,
    theta,
    learning_rate,
    epochs
):

    m = len(y)

    cost_history = []

    for epoch in range(epochs):

        # Step 1: Predictions

        predictions = hypothesis(X, theta)

        # Step 2: Calculate errors

        errors = predictions - y

        # Step 3: Calculate gradients

        gradients = (1 / m) * np.dot(
            X.T,
            errors
        )

        # Step 4: Update parameters

        theta = theta - learning_rate * gradients

        # Step 5: Calculate cost

        cost = compute_cost(X, y, theta)

        cost_history.append(cost)

        # Print progress

        if epoch % 500 == 0:

            print(
                f"Epoch {epoch}: Cost = {cost:.6f}"
            )

    return theta, cost_history


# Train the model

theta, cost_history = gradient_descent(
    X_train_bias,
    y_train_scaled,
    theta,
    LEARNING_RATE,
    EPOCHS
)

print("\nTraining Completed!")
print("Learned Parameters:", theta)


# %% 14. VISUALIZE COST FUNCTION

print("\n========== COST FUNCTION GRAPH ==========")

plt.figure(figsize=(8, 5))

plt.plot(cost_history)

plt.xlabel("Epochs")
plt.ylabel("Cost (MSE / 2)")

plt.title("Gradient Descent Cost Reduction")

plt.tight_layout()
plt.show()


# %% 15. MAKE PREDICTIONS

print("\n========== MODEL PREDICTIONS ==========")

# Predict scaled values

y_pred_scaled = hypothesis(
    X_test_bias,
    theta
)

# Convert predictions back to original price scale

y_pred = (
    y_pred_scaled * y_std + y_mean
)

print("\nFirst 10 Predictions:")

for actual, predicted in zip(
    y_test[:10],
    y_pred[:10]
):

    print(
        f"Actual: {actual:,.2f} | "
        f"Predicted: {predicted:,.2f}"
    )


# %% 16. EVALUATION METRICS FROM SCRATCH

print("\n========== MODEL EVALUATION ==========")

def evaluate_model(y_true, y_pred):

    # Mean Absolute Error

    mae = np.mean(
        np.abs(y_true - y_pred)
    )

    # Mean Squared Error

    mse = np.mean(
        (y_true - y_pred) ** 2
    )

    # Root Mean Squared Error

    rmse = np.sqrt(mse)

    # R2 Score

    ss_res = np.sum(
        (y_true - y_pred) ** 2
    )

    ss_total = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )

    r2 = 1 - (ss_res / ss_total)

    print("MAE:", round(mae, 2))
    print("MSE:", round(mse, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    return mae, mse, rmse, r2


mae, mse, rmse, r2 = evaluate_model(
    y_test,
    y_pred
)


# %% 17. ACTUAL VS PREDICTED GRAPH

plt.figure(figsize=(7, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.5
)

min_price = min(y_test.min(), y_pred.min())
max_price = max(y_test.max(), y_pred.max())

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    "r--"
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")

plt.title("Actual vs Predicted Prices")

plt.tight_layout()
plt.show()


# %% 18. RESIDUAL ANALYSIS

residuals = y_test - y_pred

plt.figure(figsize=(8, 5))

sns.histplot(
    residuals,
    kde=True
)

plt.title("Residual Distribution")
plt.xlabel("Prediction Error")

plt.tight_layout()
plt.show()


# %% 19. FEATURE WEIGHTS

print("\n========== FEATURE WEIGHTS ==========")

weights = pd.Series(
    theta[1:],
    index=X_df.columns
)

weights = weights.sort_values(
    key=abs,
    ascending=False
)

print(weights.head(15))


plt.figure(figsize=(9, 6))

weights.head(15).sort_values().plot(
    kind="barh"
)

plt.title("Top 15 Feature Weights")

plt.xlabel("Standardized Weight")

plt.tight_layout()
plt.show()


# %% 20. FINAL RESULTS

print("\n========== FINAL RESULTS ==========")

print("Algorithm: Linear Regression")
print("Implementation: NumPy From Scratch")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Features:", X_train_scaled.shape[1])

print("\nFinal MAE:", round(mae, 2))
print("Final RMSE:", round(rmse, 2))
print("Final R2:", round(r2, 4))

print("\nHouse Price Prediction Completed!")

# ============================================================
# END OF PROJECT
# ============================================================

