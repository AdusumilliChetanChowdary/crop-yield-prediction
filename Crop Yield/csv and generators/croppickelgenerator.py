import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle


data = pd.read_csv('cpdata.csv')

X = data[['temperature', 'humidity', 'ph', 'rainfall']]  # Features
y = data['label']  # Target variable (crop label)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='linear', random_state=42),
    "LogisticRegression": LogisticRegression(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

for model_name, model in models.items():
    # Train the model
    model.fit(X_train, y_train)

    with open(f'{model_name}_model.pkl', 'wb') as model_file:
        pickle.dump(model, model_file)


    with open(f'{model_name}_label_encoder.pkl', 'wb') as label_file:
        pickle.dump(label_encoder, label_file)

    print(f"{model_name} model and label encoder have been saved successfully.")
