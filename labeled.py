from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score 
import numpy as np 
import random 
# First import librarys for accuracy and to see errors and the load data

iris = load_iris()
x = iris.data
y = iris.target

# train and test
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

#Model
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("Accuracy WITHOUT label errors:", accuracy_score(y_test, y_pred))

#error in labels
y_train_corrupted = y_train.copy()

num_errors = int(0.2 * len(y_train_corrupted))  # errores
indices = random.sample(range(len(y_train_corrupted)), num_errors)

for i in indices:
    # Change the label
    options = [0, 1, 2]
    options.remove(y_train_corrupted[i])
    y_train_corrupted[i] = random.choice(options)

# how many mistakes
errors = (y_train != y_train_corrupted).sum()
print(f"Introduced errors: {errors} ({errors/len(y_train)*100:.2f}%)")

# Paso 4: error model
clf.fit(X_train, y_train_corrupted)
y_pred_corrupted = clf.predict(X_test)

print("Accuracy WITH label errors:", accuracy_score(y_test, y_pred_corrupted))