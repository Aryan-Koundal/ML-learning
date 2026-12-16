import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mpl_toolkits import mplot3d
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_circles
from sklearn.metrics import accuracy_score


# Generate dataset
X, y = make_circles(100, factor=.1, noise=.1)

# Visualize original dataset
plt.scatter(X[:, 0], X[:, 1], c=y, s=50, cmap='bwr')
plt.title("Original Dataset")
plt.show()


# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20
)


# Linear SVM
classifier = SVC(kernel="linear")
classifier.fit(X_train, y_train.ravel())

y_pred = classifier.predict(X_test)

print("Linear Kernel Accuracy:", accuracy_score(y_test, y_pred))


zero_one_colourmap = ListedColormap(('blue', 'red'))


# Function to plot decision boundary
def plot_decision_boundary(X, y, clf):

    plt.figure()

    X_set, y_set = X, y

    X1, X2 = np.meshgrid(
        np.arange(
            start=X_set[:, 0].min() - 1,
            stop=X_set[:, 0].max() + 1,
            step=0.01
        ),
        np.arange(
            start=X_set[:, 1].min() - 1,
            stop=X_set[:, 1].max() + 1,
            step=0.01
        )
    )

    plt.contourf(
        X1, X2,
        clf.predict(
            np.array([X1.ravel(), X2.ravel()]).T
        ).reshape(X1.shape),
        alpha=0.75,
        cmap=zero_one_colourmap
    )

    plt.xlim(X1.min(), X1.max())
    plt.ylim(X2.min(), X2.max())

    for i, j in enumerate(np.unique(y_set)):
        plt.scatter(
            X_set[y_set == j, 0],
            X_set[y_set == j, 1],
            color=zero_one_colourmap(i),
            label=j
        )

    plt.title(f'SVM Decision Boundary ({clf.kernel})')
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.legend()

    return plt.show()


# Linear kernel decision boundary
plot_decision_boundary(X, y, classifier)


# Function to visualize data in 3D
def plot_3d_plot(X, y):

    r = np.exp(-(X ** 2).sum(1))

    plt.figure()

    ax = plt.subplot(projection='3d')

    ax.scatter3D(
        X[:, 0], X[:, 1], r,
        c=y, s=100, cmap='bwr'
    )

    ax.set_xlabel('X1')
    ax.set_ylabel('X2')
    ax.set_zlabel('y')

    return ax


plot_3d_plot(X, y)
plt.show()


# RBF Kernel
rbf_classifier = SVC(kernel="rbf")
rbf_classifier.fit(X_train, y_train)

y_pred = rbf_classifier.predict(X_test)

print("RBF Kernel Accuracy:", accuracy_score(y_test, y_pred))

plot_decision_boundary(X, y, rbf_classifier)


# Polynomial Kernel
poly_classifier = SVC(kernel="poly", degree=2)
poly_classifier.fit(X_train, y_train)

y_pred = poly_classifier.predict(X_test)

print("Polynomial Kernel Accuracy:", accuracy_score(y_test, y_pred))

plot_decision_boundary(X, y, poly_classifier)


# Display original data
print(X)


# Exponential transformation
print(np.exp(-(X**2)).sum(1))


# Transform original features
X_new = np.exp(-(X**2))


# Visualize transformed dataset
plt.figure()

plt.scatter(
    X_new[:, 0], X_new[:, 1],
    c=y, s=50, cmap='bwr'
)

plt.title("Transformed Dataset")
plt.xlabel("X1")
plt.ylabel("X2")
plt.show()