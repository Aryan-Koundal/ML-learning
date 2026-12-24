# =================================== feature scaling standardization ==================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from  sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report

df = pd.read_csv("csv_files/customer_purchase_10000.csv")

x_train,x_test,y_train,y_test = train_test_split(df.drop("Purchased",axis=1),df["Purchased"],test_size=0.2,random_state=0)
print(x_train.shape,x_test.shape)
print(y_test)
scaler = StandardScaler()
scaler.fit(x_train)
x_train_scaled = scaler.transform(x_train)
x_test_scaled = scaler.transform(x_test)

x_train_scaled = pd.DataFrame(x_train_scaled,columns=x_train.columns)
x_test_scaled = pd.DataFrame(x_test_scaled,columns=x_test.columns)

print(x_train_scaled.describe())

sns.kdeplot(x_train_scaled["Age"])
sns.kdeplot(x_train_scaled["EstimatedSalary"])
plt.show()

lr_scaled = LogisticRegression()
lr_scaled.fit(x_train_scaled,y_train)

y_test_prediction = lr_scaled.predict(x_test_scaled)
print(y_test)
print("Accuracy = ",accuracy_score(y_test,y_test_prediction))
print(confusion_matrix(y_test,y_test_prediction))
print(classification_report(y_test,y_test_prediction))