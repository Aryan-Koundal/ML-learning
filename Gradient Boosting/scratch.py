import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import plot_tree

np.random.seed(42)

# Generate dataset
X = np.random.rand(100, 1) - 0.5
y = 3 * X[:, 0]**2 + 0.05 * np.random.randn(100)

df = pd.DataFrame()

df['X'] = X.reshape(100)
df['y'] = y

print(df)

# Visualize dataset
plt.scatter(df['X'], df['y'])
plt.title('X vs Y')
plt.show()


# Step 1 - Initial prediction
df['pred1'] = df['y'].mean()

print(df)


# Step 2 - Calculate residuals
df['res1'] = df['y'] - df['pred1']

print(df)

plt.scatter(df['X'], df['y'])
plt.plot(df['X'], df['pred1'], color='red')
plt.show()


# Step 3 - Train first decision tree
tree1 = DecisionTreeRegressor(max_leaf_nodes=8)

tree1.fit(
    df['X'].values.reshape(100, 1),
    df['res1'].values
)

# Visualize first tree
plot_tree(tree1)
plt.show()


# Generate X_test
X_test = np.linspace(-0.5, 0.5, 500)

y_pred = 0.265458 + tree1.predict(
    X_test.reshape(500, 1)
)

plt.figure(figsize=(14, 4))
plt.subplot(121)
plt.plot(X_test, y_pred, linewidth=2, color='red')
plt.scatter(df['X'], df['y'])
plt.show()


# Step 4 - Calculate updated predictions
df['pred2'] = 0.265458 + tree1.predict(
    df['X'].values.reshape(100, 1)
)

print(df)


# Step 5 - Calculate new residuals
df['res2'] = df['y'] - df['pred2']

print(df)


# Step 6 - Train second decision tree
tree2 = DecisionTreeRegressor(max_leaf_nodes=8)

tree2.fit(
    df['X'].values.reshape(100, 1),
    df['res2'].values
)


# Combine predictions of both trees
y_pred = 0.265458 + sum(
    regressor.predict(X_test.reshape(-1, 1))
    for regressor in [tree1, tree2]
)

plt.figure(figsize=(14, 4))
plt.subplot(121)
plt.plot(X_test, y_pred, linewidth=2, color='red')
plt.scatter(df['X'], df['y'])
plt.title('X vs y')
plt.show()


# Gradient Boosting using recursion
def gradient_boost(X, y, number, lr, count=1, regs=[], foo=None):

    if number == 0:
        return

    else:

        # Calculate residuals
        if count > 1:
            y = y - regs[-1].predict(X)
        else:
            foo = y

        # Train decision tree
        tree_reg = DecisionTreeRegressor(
            max_depth=5,
            random_state=42
        )

        tree_reg.fit(X, y)

        regs.append(tree_reg)

        x1 = np.linspace(-0.5, 0.5, 500)

        # Combine predictions
        y_pred = sum(
            lr * regressor.predict(x1.reshape(-1, 1))
            for regressor in regs
        )

        print(number)

        plt.figure()
        plt.plot(x1, y_pred, linewidth=2)
        plt.plot(X[:, 0], foo, "r.")
        plt.show()

        gradient_boost(
            X, y, number-1, lr,
            count+1, regs, foo=foo
        )


# Generate dataset again
np.random.seed(42)

X = np.random.rand(100, 1) - 0.5
y = 3 * X[:, 0]**2 + 0.05 * np.random.randn(100)

# Train Gradient Boosting
gradient_boost(X, y, 5, lr=1)