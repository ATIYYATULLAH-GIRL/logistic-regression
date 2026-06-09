import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

#get data
x=np.arange(10).reshape(-1,1)   #independent variable
y=np.array([0,1,0,0,1,1,1,1,1,1])   #target variable

#create the model and train it
model=LogisticRegression(solver="liblinear", random_state=0)
model.fit(x,y)

#evaluate the model
p_pred=model.predict_proba(x)
y_pred=model.predict(x)
score=model.score(x,y)
conf_m=confusion_matrix(y,y_pred)
report=classification_report(y,y_pred)                

print("x: ", x)
print("y: ", y)
print("Intercept: ",model.intercept)
print("Coef:", model.coef)
print("p_pred:", p_pred)
print("y_pred:",y_pred)