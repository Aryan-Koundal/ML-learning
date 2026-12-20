import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,r2_score
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import VotingClassifier

from sklearn.base import BaseEstimator, TransformerMixin

class IQRCapper(BaseEstimator, TransformerMixin):

    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):

        q1 = X.quantile(0.25)
        q3 = X.quantile(0.75)

        iqr = q3 - q1

        self.upper_limit = q3 + self.factor * iqr
        self.lower_limit = q1 - self.factor * iqr

        return self

    def transform(self, X):

        X = X.copy()

        X = X.clip(
            lower=self.lower_limit,
            upper=self.upper_limit,
            axis=1
        )

        return X


df = pd.read_csv("csv_files/voting_ensemble_challenge.csv")
# print(df.describe())
# print(df.nunique())
# print(df.dtypes)
# print(df.select_dtypes(include="number").std())

# for col in new_df.columns:

#     sns.histplot(new_df[col], kde=True)
#     plt.title(f"Distribution of {col}")
#     plt.show()

#     sns.boxplot(x=new_df[col])
#     plt.show()
# print(df.corr(numeric_only=True))
# print(df.corr(numeric_only=True)["target"])

x_train,x_test,y_train,y_test = train_test_split(df.drop("target",axis=1),df["target"],test_size=0.2,random_state=42,stratify=df["target"])


# new_df = df.copy()
# for col in x_train:
#     percentile_25 = x_train[col].quantile(0.25)
#     percentile_75 = x_train[col].quantile(0.75)

#     iqr = percentile_75 - percentile_25

#     upper_limit = percentile_75 + 1.5 * iqr
#     lower_limit = percentile_25 - 1.5 * iqr

#     # Trimming
#     # new_df = new_df[
#     #     (new_df[col] >= lower_limit) &
#     #     (new_df[col] <= upper_limit)
#     # ]

#     x_train[col] = np.where(
#     x_train[col] > upper_limit,
#     upper_limit,
#     np.where(
#         x_train[col] < lower_limit,
#         lower_limit,
#         x_train[col]
#         )
#     )
#     x_test[col] = np.where(
#         x_test[col] > upper_limit,
#         upper_limit,
#         np.where(
#             x_test[col] < lower_limit,
#             lower_limit,
#             x_test[col]
#             )
#         )

# sd = StandardScaler()
# x_train = sd.fit_transform(x_train)
# x_test = sd.transform(x_test)


# pca = PCA(n_components=0.95)

# x_train = pca.fit_transform(x_train)
# x_test = pca.transform(x_test)


lr = LogisticRegression(max_iter=1000,C=0.01,solver="saga",l1_ratio=0.5,random_state=42)
# lr.fit(x_train,y_train)
# prediction = lr.predict(x_test)
# print("lr Accuracy = ",accuracy_score(y_test,prediction))
# print(np.mean(cross_val_score(lr,x_train,y_train,scoring="accuracy")))


knn = KNeighborsClassifier(n_neighbors=9,weights="uniform",p=1)
# knn.fit(x_train,y_train)
# prediction = knn.predict(x_test)
# print("knn Accuracy = ",accuracy_score(y_test,prediction))
# print(np.mean(cross_val_score(knn,x_train,y_train,scoring="accuracy")))


# svc = SVC(kernel="rbf",probability=True)

svc = CalibratedClassifierCV(
    SVC(C=10,kernel="rbf"),
    ensemble=False
)
# svc.fit(x_train,y_train)
# prediction = svc.predict(x_test)
# print("svc Accuracy = ",accuracy_score(y_test,prediction))
# print(np.mean(cross_val_score(svc,x_train,y_train,scoring="accuracy")))


dt = DecisionTreeClassifier(max_depth=11,min_samples_leaf=9,min_samples_split=9,random_state=42)
# dt.fit(x_train,y_train)
# prediction = dt.predict(x_test)
# print("dt Accuracy = ",accuracy_score(y_test,prediction))
# print(np.mean(cross_val_score(dt,x_train,y_train,scoring="accuracy")))

vc = VotingClassifier(estimators=[("lr", lr),("dt", dt),("svc", svc),("knn",knn)],
    voting="soft",weights=[1,1,3,2])

pipe = Pipeline([
    ("iqr",IQRCapper()),
    ("pca", PCA(n_components=0.95)),
    ("model", vc)
])
print(np.mean(cross_val_score(
    pipe,
    x_train,
    y_train,
    cv=5,
    scoring="accuracy"
)))
pipe.fit(x_train,y_train)
prediction = pipe.predict(x_test)
print("pipe Accuracy = ",accuracy_score(y_test,prediction))