#-------------------------------------------------------------------------
# AUTHOR: Livia Inojoza
# FILENAME: decision_tree_2.py
# SPECIFICATION: This program takes 3 training sets of different lengths and produces a depth 5 decision tree and tests the accuracy.
# FOR: CS 4210- Assignment #2
# TIME SPENT: 2.5 hours
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn import tree
import pandas as pd

dataSets = ['contact_lens_training_1.csv', 'contact_lens_training_2.csv', 'contact_lens_training_3.csv']

#Reading the test data in a csv file using pandas
dbTest = []
df_test = pd.read_csv('contact_lens_test.csv')
for _, row in df_test.iterrows():
    dbTest.append(row.tolist())

for ds in dataSets:
    accuracy = []
    dbTraining = []
    X = []
    Y = []

    #Reading the training data in a csv file using pandas
    df = pd.read_csv(ds)
    for _, row in df.iterrows():
        dbTraining.append(row.tolist())

    #Transform the original categorical training features to numbers and add to the 4D array X.
    #For instance Young = 1, Prepresbyopic = 2, Presbyopic = 3, X = [[1, 1, 1, 1], [2, 2, 2, 2], ...]]
    age_dict = {"Young": 0, "Prepresbyopic": 1, "Presbyopic": 2}
    spec_dict = {"Hypermetrope": 0, "Myope": 1}
    ast_dict = {"No": 0, "Yes": 1}
    tear_dict = {"Reduced": 0, "Normal": 1}
    for row in dbTraining:
        X.append([age_dict[row[0]], spec_dict[row[1]], ast_dict[row[2]], tear_dict[row[3]]])

    #Transform the original categorical training classes to numbers and add to the vector Y.
    #For instance Yes = 1 and No = 2, Y = [1, 1, 2, 2, ...]
    rec_dict = {"Yes": 0, "No": 1}
    for row in dbTraining:
        Y.append(rec_dict[row[4]])

    #Loop your training and test tasks 10 times here
    for i in range (10):

       # fitting the decision tree to the data using entropy as your impurity measure and maximum depth = 5
       # --> add your Python code here
       clf = tree.DecisionTreeClassifier(criterion="entropy", max_depth=5)
       clf.fit(X, Y)

       #Read the test data and add this data to dbTest
       #--> add your Python code here
       correct = 0
       total = 0

       for data in dbTest:
           # Transform the features of the test instances to numbers following the same strategy done during training,
           # and then use the decision tree to make the class prediction. For instance: class_predicted = clf.predict([[3, 1, 2, 1]])[0]
           # where [0] is used to get an integer as the predicted class label so that you can compare it with the true label
           # --> add your Python code here
           testX = [[age_dict[data[0]], spec_dict[data[1]], ast_dict[data[2]], tear_dict[data[3]]]]
           class_prediction = clf.predict(testX)[0]

           #Compare the prediction with the true label (located at data[4]) of the test instance to start calculating the accuracy.
           #--> add your Python code here
           testY = [rec_dict[data[4]]]
           if class_prediction == testY:
               correct += 1
           total += 1
       accuracy.append(correct/total)

    #Find the average of this model during the 10 runs (training and test set)
    #--> add your Python code here
    avg = sum(accuracy)/(len(accuracy))

    #Print the average accuracy of this model during the 10 runs (training and test set).
    #Your output should be something like that: final accuracy when training on contact_lens_training_1.csv: 0.2
    #--> add your Python code here
    print("Final accuracy when training on", ds + ":", avg)




