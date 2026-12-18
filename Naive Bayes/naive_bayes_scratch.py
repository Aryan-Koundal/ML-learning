import pandas as pd
import numpy as np

data = pd.read_csv("csv_files/play_tennis.csv")

# Calculate the number of Yes and No values
data['play'].value_counts()

# Prior probabilities
py=9/14
pn=5/14

print(py)
print(pn)

# Outlook

pd.crosstab(data['outlook'], data['play'])

# Conditional probabilities of Outlook given No
Pon=0
Prn=2/5
Psn=3/5

# Conditional probabilities of Outlook given Yes
Poy=4/9
Pry=3/9
Psy=2/9

# temp

pd.crosstab(data['temp'], data['play'])

# Conditional probabilities of Temperature given No
PCoolNo=1/5
PHotNo=2/5
PMildNo=2/5

# Conditional probabilities of Temperature given Yes
PCoolYes=3/9
PHotYes=2/9
PMildYes=4/9

# Humidity

pd.crosstab(data['humidity'], data['play'])

# Conditional probabilities of Humidity given No
PHighNo=4/5
PNormalNo=1/5

# Conditional probabilities of Humidity given Yes
PHighYes=3/9
PNormalYes=6/9

# wind

pd.crosstab(data['wind'], data['play'])

# Conditional probabilities of Wind given No
PStrongNo=3/5
PWeakNo=2/5

# Conditional probabilities of Wind given Yes
PStrongYes=3/9
PWeakYes=6/9

# Outlook=Sunny, Temp=Hot, Humidity=High, Wind=Weak

# Calculate Naive Bayes score for Yes
Pyes=py*Psy*PHotYes*PHighYes*PWeakYes
print(Pyes)

# Calculate Naive Bayes score for No
Pno=pn*Psn*PHotNo*PHighNo*PWeakNo
print(Pno)