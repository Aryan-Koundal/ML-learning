import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import dtreeviz

from sklearn import tree
from sklearn.datasets import load_iris, load_diabetes
from sklearn.tree import plot_tree, DecisionTreeRegressor


# Train classification model

clas = tree.DecisionTreeClassifier()

iris = load_iris()

X_train = iris.data
y_train = iris.target

clas.fit(X_train, y_train)


# Normal Decision Tree visualization

plt.figure(figsize=(20, 10))

plot_tree(
    clas,
    feature_names=iris.feature_names,
    class_names=iris.target_names.tolist(),
    filled=True
)

plt.show()


# 1. Classification

viz = dtreeviz.model(
    clas,
    X_train=X_train,
    y_train=y_train,
    feature_names=iris.feature_names,
    target_name="species",
    class_names=["setosa", "versicolor", "virginica"]
)

viz.view().show()


# 2. Regression

regr = tree.DecisionTreeRegressor(max_depth=1)

diabetes = load_diabetes()

X_reg = diabetes.data
y_reg = diabetes.target

regr.fit(X_reg, y_reg)

reg_viz = dtreeviz.model(
    regr,
    X_train=X_reg,
    y_train=y_reg,
    target_name="disease_progression",
    feature_names=diabetes.feature_names
)

reg_viz.view(scale=2).show()


# 3. Horizontal Decision Tree

viz.view(
    scale=1.5,
    orientation="LR"
).show()


# 4. Show prediction path

X = iris.data[np.random.randint(0, len(iris.data)), :]

viz.view(
    x=X
).show()

print(X)


# 5. Show node numbers

viz.view(
    histtype="barstacked",
    scale=1.5,
    orientation="LR",
    show_node_labels=True
).show()


# 6. Without any graphs

viz.view(
    histtype="barstacked",
    scale=1.5,
    orientation="LR",
    fancy=False
).show()


# 7. Show just prediction path

X = iris.data[np.random.randint(0, len(iris.data)), :]

viz.view(
    x=X,
    show_just_path=True
).show()


# 8. Prediction path in plain English

print(viz.explain_prediction_path(X))


# 9. Feature importance for the prediction path

viz.instance_feature_importance(X)

plt.show()


# 10. Univariate Regression

df_cars = pd.read_csv("csv_files/cars.csv")

X = df_cars[["WGT"]]
y = df_cars["MPG"]

dt = DecisionTreeRegressor(
    max_depth=3,
    criterion="absolute_error"
)

dt.fit(X, y)

car_viz = dtreeviz.model(
    dt,
    X_train=X,
    y_train=y,
    feature_names=["WGT"],
    target_name="MPG"
)

fig, ax = plt.subplots()

car_viz.rtree_feature_space(
    features=["WGT"],
    ax=ax
)

plt.show()


# 11. 3-D Regression

X = df_cars[["WGT", "ENG"]]
y = df_cars["MPG"]

dt = DecisionTreeRegressor(
    max_depth=3,
    criterion="absolute_error"
)

dt.fit(X, y)

car_viz = dtreeviz.model(
    dt,
    X_train=X,
    y_train=y,
    feature_names=["Vehicle Weight", "Horse Power"],
    target_name="MPG"
)

fig = plt.figure(figsize=(6, 5))

ax = fig.add_subplot(111, projection="3d")

car_viz.rtree_feature_space3D(
    features=["Vehicle Weight", "Horse Power"],
    fontsize=14,
    elev=20,
    azim=25,
    show={"splits", "title"},
    ax=ax
)

plt.show()