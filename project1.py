# Predict whether a student will pass or fail 
# Based on study hours, attendance, and previous marks

import pandas as pd
data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,11,12,13],
    "attendance": [40, 45, 50, 55, 60, 65, 70, 75, 80, 85,90,95,100],
    "previous_marks": [35, 40, 45, 50, 55, 60, 65, 70, 75, 80,85,90,95],
    "result": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1,1,1,1]  # 0 = Fail, 1 = Pass
}
df = pd.DataFrame(data)

#Data cleaning
print(df.info())
print(df.isnull().sum())

#FEature selection and split
X = df[['study_hours','attendance','previous_marks']]
y = df['result']


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

# model import 
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score, confusion_matrix
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


# Predict for a new student:
study_hours = float(input("Enter study_hours :"))
attendance = float(input("Enter attendance :"))
previous_marks = float(input("Enter previous marks :"))
# new_data = [[6, 70, 60]]
new_data = [[study_hours,attendance,previous_marks]]
prediction = model.predict(new_data)

if study_hours < 0 or study_hours > 24 or attendance > 100 or attendance < 0 or previous_marks > 100:
    print("Invalid input")

elif prediction[0] == 1:
    print("Student will pass!")
else:
    print("Student will fail...!")

import seaborn as sns
import matplotlib.pyplot as plt
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()