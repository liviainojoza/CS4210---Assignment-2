#-------------------------------------------------------------------------
# AUTHOR: Livia Inojoza
# FILENAME: knn.py
# SPECIFICATION: This program uses the email_classification csv and computes the LOO-CV error rate for a 1NN classifier
# FOR: CS 4210- Assignment #2
# TIME SPENT: 45 minutes
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

#Reading the data in a csv file using pandas
db = []
df = pd.read_csv('email_classification.csv')
for _, row in df.iterrows():
    db.append(row.tolist())

incorrect = 0
total = 0
#Loop your data to allow each instance to be your test set
for i in db:
    #Add the training features to the 20D array X removing the instance that will be used for testing in this iteration.
    #For instance, X = [[1, 2, 3, 4, 5, ..., 20]].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here
    X = []
    for r in db:
        if not(r == i):
            X.append([float(n) for n in r[0:20]])

    #Transform the original training classes to numbers and add them to the vector Y.
    #Do not forget to remove the instance that will be used for testing in this iteration.
    #For instance, Y = [1, 2, ,...].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here
    Y = []
    for r in db:
        if not(r == i):
            if r[20] == "ham":
                Y.append(0.0)
            else:
                Y.append(1.0)

    #Store the test sample of this iteration in the vector testSample
    #--> add your Python code here
    testSample = [float(n) for n in i[0:20]]
    if i[20] == "ham":
        trueLabel = 0.0
    else:
        trueLabel = 1.0

    #Fitting the knn to the data using k = 1 and Euclidean distance (L2 norm)
    #--> add your Python code here
    clf = KNeighborsClassifier(n_neighbors = 1, p = 2)
    clf.fit(X, Y)

    #Use your test sample in this iteration to make the class prediction. For instance:
    #class_predicted = clf.predict([[1, 2, 3, 4, 5, ..., 20]])[0]
    classPrediction = clf.predict([testSample])[0]

    #Compare the prediction with the true label of the test instance to start calculating the error rate.
    #--> add your Python code here
    if classPrediction != trueLabel:
        incorrect += 1
    total += 1

#Print the error rate
#--> add your Python code here
errorRate = incorrect/total
print("The error rate is", errorRate)





