import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,r2_score
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression,LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import VotingClassifier


df = pd.read_csv("csv_files/voting_ensemble_challenge.csv")

# print(df.head())
# print(df.tail())
# print(df.sample(5))
# print(df.shape)
# print(df.columns)
# print(df.info())
# print(df.describe())
# print(df.isnull().sum())
# print(df.duplicated().sum())
x_train,x_test,y_train,y_test = train_test_split(df.drop("target",axis=1),df["target"],test_size=0.2,random_state=0)

# # sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
# # plt.show()
# # sns.pairplot(df, hue="target")
si = StandardScaler()
x_train = si.fit_transform(x_train)
x_test = si.transform(x_test)
# # plt.show()
# num_cols = x_train.select_dtypes(include="number").columns
# print(x_train.shape)
# for col in range(x_train.shape[1]):
#     # percentile_25 = df[col].quantile(0.25)
#     # percentile_75 = df[col].quantile(0.75)

#     # iqr = percentile_75 - percentile_25

#     # upper_limit = percentile_75 + 1.5 * iqr
#     # lower_limit = percentile_25 - 1.5 * iqr

#     # print("Upper Limit = ",upper_limit)
#     # print("Lower Limit = ",lower_limit)

#     # print(df[df[col]>upper_limit])

#     # # # ===trimming===
#     # new_df = df[df[col]<upper_limit]


#     sns.histplot(x_train[col], kde=True)
#     plt.title(f"Distribution of {col}")
#     plt.show()

#     sns.boxplot(x=x_train[col])
#     plt.show()
 

pca = PCA(n_components=0.95)
x_train = pca.fit_transform(x_train)
x_test = pca.transform(x_test)

print(x_train.shape)

lr = LogisticRegression()
lr.fit(x_train,y_train)
prediction = lr.predict(x_test)
print("lr Accuracy = ",accuracy_score(y_test,prediction))

knn = KNeighborsClassifier()
knn.fit(x_train,y_train)
prediction = knn.predict(x_test)
print("knn Accuracy = ",accuracy_score(y_test,prediction))

svc = SVC(kernel="rbf",probability=True)
svc.fit(x_train,y_train)
prediction = svc.predict(x_test)
print("svc Accuracy = ",accuracy_score(y_test,prediction))

dt = DecisionTreeClassifier()
dt.fit(x_train,y_train)
prediction = dt.predict(x_test)
print("dt Accuracy = ",accuracy_score(y_test,prediction))

vc = VotingClassifier(estimators=[("lr", lr),("dt", dt),("svc", svc),("knn",knn)],
    voting="soft",weights=[1,1,2,1])

vc.fit(x_train,y_train)
prediction = vc.predict(x_test)
# print("vc Accuracy = ",accuracy_score(y_test,prediction))

print(np.mean(cross_val_score(
    vc,
    x_train,
    y_train,
    cv=5,
    scoring="accuracy"
)))