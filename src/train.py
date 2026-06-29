from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import joblib
# load the dataset
iris = load_iris()
# Extract features (x) and lables (y)
x = iris.data # shape (150,4)
y = iris.target # shape (150,)
#print(iris.feature_names,iris.target_names)
import pandas as pd
# 1. create the dataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)
# 2. now you can print it using the column name!
# print(df['sepal length (cm)'])
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
from sklearn.neighbors import KNeighborsClassifier
model_knn=KNeighborsClassifier(n_neighbors=5)
model_knn.fit(x_train, y_train)
y_pred_knn=model_knn.predict(x_test)
from sklearn.metrics import accuracy_score
print("k-NN accuracy:",accuracy_score(y_test,y_pred_knn))
# Plot confusion matrix
cm = confusion_matrix(y_test, y_pred_knn)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)
disp.plot()
plt.savefig('outputs/confusion_matrix_knn.png')
# Save the trained model
joblib.dump(model_knn, 'outputs/model_knn.joblib')