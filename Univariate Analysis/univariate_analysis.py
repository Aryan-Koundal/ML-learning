# # ===working with titanic dataset===
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from data_profiling import ProfileReport
# # =====univariate analysis=====
df = pd.read_csv("csv_files/titanic.csv")
print(df["Survived"].value_counts())
plt.figure()
df["Survived"].value_counts().plot(kind="pie",autopct="%.2f")# sns.countplot(df["Survived"])
plt.show()
plt.figure()
y = sns.countplot(x=df["Survived"])
plt.show()
plt.hist(df["Age"])
sns.displot(df["Age"])
sns.boxplot(x=df["Fare"])
plt.show()
print(df["Age"].min())
print(df["Age"].max())
print(df["Age"].skew())

# # ======================================
titanic = pd.read_csv("csv_files/titanic.csv")
iris = pd.read_csv("csv_files/iris_dataset.csv")
passengers = pd.read_csv("csv_files/air_passengers.csv")

sns.scatterplot(x=passengers["Passengers"],y=passengers["Month"],hue=passengers["Year"])
plt.show()
sns.barplot(x=titanic["Pclass"],y=titanic["Age"],hue=titanic["Sex"])
plt.show()
sns.boxplot(x=titanic["Age"],y=titanic["Sex"],hue=titanic["Survived"])
plt.show()
sns.histplot(x=titanic[titanic["Survived"]==0]["Age"],kde=True)
sns.histplot(x=titanic[titanic["Survived"]==1]["Age"],kde=True)
plt.show()
sns.heatmap(pd.crosstab(titanic["Pclass"],titanic["Survived"]))
plt.show()
(titanic.groupby("Pclass")["Survived"].mean()*100).plot(kind="bar")
plt.show()
sns.clustermap(pd.crosstab(titanic["Parch"],titanic["Survived"]))
plt.show()
sns.pairplot(iris)
plt.show()
sns.pairplot(iris,hue="species")
plt.show()
sns.lineplot(x=passengers["Year"],y=passengers["Passengers"])
plt.show()
sns.heatmap(passengers.pivot_table(values="Passengers",index="Month",columns="Year"))
plt.show()

sns.clustermap(passengers.pivot_table(values="Passengers",index="Month",columns="Year"))
plt.show()
# ================================================================

titanic = pd.read_csv("csv_files/titanic.csv")
y = ProfileReport(titanic,title="Titanic EDA Report")
y.to_file("titanic_report.html")