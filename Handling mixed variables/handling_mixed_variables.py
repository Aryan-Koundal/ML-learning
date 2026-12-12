# # =================================== Handling Mixed Variables ==================================
import pandas as pd
import numpy as np


df = pd.read_csv("csv_files/mixed_variables.csv")
# print(df.head())

df['number_numerical'] = pd.to_numeric(df["number"],errors='coerce',downcast='integer')

df['number_categorical'] = np.where(df['number_numerical'].isnull(),df['number'],np.nan)

print(df.head())
print("//////////////////////////////////////////")
df['cabin_num'] = df['Cabin'].str.extract(r'(\d+)') # captures numerical part
# df['cabin_cat'] = df['Cabin'].str[0] # captures the first letter
df['cabin_cat'] = df['Cabin'].str.extract(r'([A-Za-z]+)')

print(df.head())

# extract the last bit of ticket as number
df['ticket_num'] = df['Ticket'].apply(lambda s: s.split()[-1])
df['ticket_num'] = pd.to_numeric(df['ticket_num'],errors='coerce',downcast='integer')

# extract the first part of ticket as category
df['ticket_cat'] = df['Ticket'].apply(lambda s: s.split()[0])
df['ticket_cat'] = np.where(df['ticket_cat'].str.isdigit(),np.nan,df['ticket_cat'])
print("//////////////////////////////////////////")
print(df.head(20))

# # =================================== Handling Date and Time Variables ==================================

df = pd.read_csv("csv_files/messages.csv")
print(df.head())
df["date"] = pd.to_datetime(df["date"])
print(df.info())

df["date_year"] = df["date"].dt.year
df["date_month_no"] = df["date"].dt.month
df["date_month"] = df["date"].dt.month_name()
df["date_day_no"] = df["date"].dt.day
df["date_day"] = df["date"].dt.day_name()
df["date_day_no_of_week"] = df["date"].dt.day_of_week
df["date_weekend"] = np.where(df["date_day"].isin(["Saturday","Sunday"]),"yes","no")
df["date_quarter"] = df["date"].dt.quarter
print(df.sample(10))


import datetime

today = datetime.datetime.today()1
print(today - df['date'])
print((today - df['date']).dt.days)
print(np.round((today -df['date']) / np.timedelta64(1, 'M'),0))
df["time"] = df["date"].dt.time
df["hour"] = df["date"].dt.hour
df["second"] = df["date"].dt.second
df["minute"] = df["date"].dt.minute
df["microsecond"] = df["date"].dt.microsecond
print(df.sample(5))
print((today - df['date'])/np.timedelta64(1,'s'))
print((today - df['date'])/np.timedelta64(1,'m'))
print((today - df['date'])/np.timedelta64(1,'h'))