#-------------------------------------------------------------------------
# AUTHOR: Livia Inojoza
# FILENAME: naive_bayes.py
# SPECIFICATION: This program uses weather_training.csv and prints the instances from weather_test.csv that have a classification confidence of 0.75 or greater
# FOR: CS 4210- Assignment #2
# TIME SPENT: 30 minutes
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.naive_bayes import GaussianNB
import pandas as pd

dbTraining = []
dbTest = []

#Reading the training data using Pandas
df = pd.read_csv('weather_training.csv')
for _, row in df.iterrows():
    dbTraining.append(row.tolist())


#Transform the original training features to numbers and add them to the 4D array X.
#For instance Sunny = 1, Overcast = 2, Rain = 3, X = [[3, 1, 1, 2], [1, 3, 2, 2], ...]]
#--> add your Python code here
outlook = {"Sunny": 1, "Overcast": 2, "Rain": 3}
temp = {"Cool": 1, "Mild": 2, "Hot": 3}
humidity = {"Normal": 1, "High": 2}
wind = {"Weak": 1, "Strong": 2}
X = []
for row in dbTraining:
    X.append([outlook[row[1]], temp[row[2]], humidity[row[3]], wind[row[4]]])


#Transform the original training classes to numbers and add them to the vector Y.
#For instance Yes = 1, No = 2, so Y = [1, 1, 2, 2, ...]
#--> add your Python code here
play = {"Yes": 1, "No": 2}
Y = []
for row in dbTraining:
    Y.append(play[row[5]])

#Fitting the naive bayes to the data using smoothing
#--> add your Python code here
clf = GaussianNB()
clf.fit(X, Y)

#Reading the test data using Pandas
df = pd.read_csv('weather_test.csv')
for _, row in df.iterrows():
    dbTest.append(row.tolist())

#Printing the header os the solution
print("Day\t\t Outlook Temperature Humidity Wind PlayTennis Confidence")


#Use your test samples to make probabilistic predictions. For instance: clf.predict_proba([[3, 1, 2, 1]])[0]
#--> add your Python code here
for row in dbTest:
    xtest = [[outlook[row[1]], temp[row[2]], humidity[row[3]], wind[row[4]]]]
    prediction = clf.predict(xtest)[0]
    probability = max(clf.predict_proba(xtest)[0])
    if probability >= 0.75:
        print(row[0], "\t", row[1], "\t", row[2], "\t\t", row[3], "\t", row[4], "\t", "Yes" if prediction == 1 else "No", "\t", round(probability,2))



