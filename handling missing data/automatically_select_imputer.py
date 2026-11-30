# # =================================== Handling Missing Data automatically-select-imputer ==================================
import pandas as pd
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression


df = pd.read_csv("csv_files/titanic.csv")
df.drop(columns=['PassengerId','Name','Ticket','Cabin'],inplace=True)

x_train,x_test,y_train,y_test = train_test_split(df.drop("Survived",axis=1),df["Survived"],test_size=0.1,random_state=0)

num_features = ["Age","Fare"]
num_transformer = Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler())
])

cat_features = ["Sex","Embarked"]
cat_transformer = Pipeline([
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("onehotencoder",OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num",num_transformer,num_features),
    ("cat",cat_transformer,cat_features)
])

clf = Pipeline([
    ("preprocessor",preprocessor),
    ("classifier",LogisticRegression())
])

param_grid = {
    'preprocessor__num__imputer__strategy': ['mean', 'median'],
    'preprocessor__cat__imputer__strategy': ['most_frequent', 'constant'],
    'classifier__C': [0.1, 1.0, 10, 100]
}

grid_search = GridSearchCV(clf, param_grid, cv=10)
grid_search.fit(x_train, y_train)

print(f"Best params:")
print(grid_search.best_params_)
cv_results = pd.DataFrame(grid_search.cv_results_)
cv_results = cv_results.sort_values("mean_test_score", ascending=False)
print(cv_results[['param_classifier__C','param_preprocessor__cat__imputer__strategy','param_preprocessor__num__imputer__strategy','mean_test_score']])