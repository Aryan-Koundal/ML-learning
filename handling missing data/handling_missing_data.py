# # =================================== Handling Missing Data ==================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer


df = pd.read_csv("csv_files/data_science_job.csv")

# print(df.isnull().mean()*100)

cols = [var for var in df.columns if df[var].isnull().mean() < 0.05 and df[var].isnull().mean() > 0]
# print(cols)
new_df = df[cols].dropna()

temp = pd.concat([
            # percentage of observations per category, original data
            df['enrolled_university'].value_counts() / len(df),

            # percentage of observations per category, cca data
            new_df['enrolled_university'].value_counts() / len(new_df)
        ],
        axis=1)

# add column names
temp.columns = ['original', 'cca']

print(temp)

temp = pd.concat([
            # percentage of observations per category, original data
            df['education_level'].value_counts() / len(df),

            # percentage of observations per category, cca data
            new_df['education_level'].value_counts() / len(new_df)
        ],
        axis=1)

# add column names
temp.columns = ['original', 'cca']
print(temp)

# # =================================== Handling Missing Categorical Data ==================================

df = pd.read_csv('csv_files/train.csv',usecols=['GarageQual','FireplaceQu','SalePrice'])
# df['GarageQual'].fillna("missing",inplace=True)
x_train,x_test,y_train,y_test = train_test_split(df.drop("SalePrice",axis=1),df["SalePrice"],test_size=0.1,random_state=0)
si = SimpleImputer(strategy="most_frequent")
# si = SimpleImputer(strategy="constant",fill_value="missing")
x_train = si.set_fit_request(x_train)
x_test = si.transform(x_test)