import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge,LinearRegression,Lasso,ElasticNet,LogisticRegression
from sklearn.metrics import r2_score,roc_curve,auc,confusion_matrix
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification


x, y = make_classification(n_samples=100, n_features=2, n_informative=1,n_redundant=0,
                           n_classes=2, n_clusters_per_class=1, random_state=41,hypercube=False,class_sep=10)

# plt.scatter(x[:, 0], x[:, 1], c=y, cmap="bwr")
# plt.show()

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.1)


lr = LogisticRegression()

lr.fit(x_train,y_train)

# prediction = lr.predict(x_test)
prediction = lr.predict_proba(x_test)[:, 1]

fpr,tpr,thresholds = roc_curve(y_test,prediction)

plt.style.use("ggplot")
plt.figure(figsize=(10, 8))

# ROC curve
plt.plot(fpr, tpr, color="blue", label="ROC Curve")

# Random classifier line
plt.plot([0, 1], [0, 1], "--", color="green")

# Display thresholds at 6 different points
indices = np.linspace(1, len(thresholds)-1, 6, dtype=int)

for i in indices:
    plt.scatter(fpr[i], tpr[i], color="red")

    plt.annotate(
        f"Thr={thresholds[i]:.2f}",
        (fpr[i], tpr[i]),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center"
    )

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve (AUC = {auc(fpr, tpr):.3f})")
plt.legend()
plt.show()