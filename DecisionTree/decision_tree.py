import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,accuracy_score
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
import dtreeviz

df = pd.read_csv("csv_files/wine_classification.csv")

# print(df.head())
x_train,x_test,y_train,y_test = train_test_split(df.drop("wine_class",axis=1),df["wine_class"],test_size=0.1)

dtc = DecisionTreeClassifier()
# dtr = DecisionTreeRegressor()

dtc.fit(x_train,y_train)
# dtr.fit(x_train,y_train)

prediction = dtc.predict(x_test)
# prediction2 = dtr.predict(x_test)

print("Accuracy = ",accuracy_score(y_test,prediction))
print("r2_score = ",r2_score(y_test,prediction))

# plt.figure(figsize=(20, 10))

# plot_tree(dtr,
#           feature_names=x_train.columns,
#           class_names=["0", "1", "2"],
#           filled=True)

# plt.show()

viz = dtreeviz.model(
    dtc,
    X_train=x_train,
    y_train=y_train,
    feature_names=x_train.columns.tolist(),
    class_names=["0", "1", "2"]
)

viz.view().show()