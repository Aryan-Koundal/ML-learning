import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("csv_files/wine_classification.csv")

x_train, x_test, y_train, y_test = train_test_split(
    df.drop("wine_class", axis=1),
    df["wine_class"],
    test_size=0.2,
    random_state=42
)

nb = GaussianNB()

nb.fit(x_train, y_train)

prediction = nb.predict(x_test)

print("Accuracy =", accuracy_score(y_test, prediction))