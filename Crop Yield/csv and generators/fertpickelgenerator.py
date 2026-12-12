import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
import pickle


file_path = 'fert.csv'  # Path to your fert.csv file
data = pd.read_csv(file_path)


features = ['Temperature', 'Humidity', 'Moisture', 'Crop Type']
target = 'Fertilizer Name'


crop_encoder = LabelEncoder()
fertilizer_encoder = LabelEncoder()

data['Crop Type'] = crop_encoder.fit_transform(data['Crop Type'])
data['Fertilizer Name'] = fertilizer_encoder.fit_transform(data['Fertilizer Name'])


X = data[features]
y = data[target]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(random_state=42, probability=True),
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "KNN": KNeighborsClassifier()
}

for model_name, model in models.items():
  
    model.fit(X_train, y_train)
    
    model_file_name = f"{model_name.replace(' ', '_').lower()}_model.pkl"
    with open(model_file_name, 'wb') as model_file:
        pickle.dump(model, model_file)
    print(f"Saved {model_name} as {model_file_name}")

with open('crop_encoder.pkl', 'wb') as crop_encoder_file:
    pickle.dump(crop_encoder, crop_encoder_file)

with open('fertilizer_encoder.pkl', 'wb') as fert_encoder_file:
    pickle.dump(fertilizer_encoder, fert_encoder_file)

print("\nAll models and encoders saved successfully.")
