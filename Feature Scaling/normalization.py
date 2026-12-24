# # =================================== feature scaling Normalization ==================================
import pandas as pd
from  sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report

df = pd.read_csv("csv_files/wine_data.csv",header=None,usecols=[0,1,2])
df.columns = ["Class label","Alcohol","Malic acid"]
# print(df)

x_train,x_test,y_train,y_test = train_test_split(df.drop("Class label",axis=1),df["Class label"],test_size=0.1,random_state=0,stratify=df["Class label"])

scaler = MinMaxScaler()
scaler.fit(x_train)
x_train_scaled = scaler.transform(x_train)
x_test_scaled = scaler.transform(x_test)

x_train_scaled = pd.DataFrame(x_train_scaled,columns=x_train.columns)
x_test_scaled = pd.DataFrame(x_test_scaled,columns=x_test.columns)

lr_scaled = LogisticRegression()
lr_scaled.fit(x_train_scaled,y_train)

y_test_prediction = lr_scaled.predict(x_test_scaled)
# print(y_test)
print("Accuracy = ",accuracy_score(y_test,y_test_prediction))
print(confusion_matrix(y_test,y_test_prediction))
print(classification_report(y_test,y_test_prediction))