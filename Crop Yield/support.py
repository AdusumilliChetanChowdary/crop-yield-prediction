import pandas as pd
import csv
from collections import Counter
import pickle
import numpy as np
import pandas as pd
import hashlib
import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent



def hisdata(email, file_path):

    try:
        # Load the CSV file into a pandas DataFrame
        df = pd.read_csv(BASE_DIR / file_path if not os.path.isabs(file_path) else file_path)
        print(email)

        if df.empty or df.columns.size == 0:
            return "<p>There is No History</p>"

        first_column = df.columns[1]
        matching_rows = df[df[first_column] == email]
        
        matching_rows = matching_rows.drop(matching_rows.columns[1], axis=1)

        # Convert matching rows to an HTML table
        if not matching_rows.empty:
            table_html = matching_rows.to_html(classes='table table-striped', index=False)
            return table_html
        else:
            return "<p>No matching rows found for the provided email.</p>"
    except FileNotFoundError:
        return f"<p>Error: File not found at {file_path}</p>"
    except Exception as e:
        return f"<p>Error: {str(e)}</p>"
    
    
    
def getmail(file_path):
    try:
        resolved_path = BASE_DIR / file_path if not os.path.isabs(file_path) else file_path
        with open(resolved_path, mode='r') as file:
            reader = csv.reader(file)
            em = next(reader)  
            return em[0]  
    except FileNotFoundError:
        return {"error": "File not found"}
    except Exception as e:
        return {"error": str(e)}
    
    
import csv

def set_csv(email):
    file_path = BASE_DIR / "user.csv"
    try:
        
        with open(file_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([email])  

        print(f"CSV file has been cleared and updated with email: {email}")
    
    except FileNotFoundError:
        print(f"Error: {file_path} not found.")
    except Exception as e:
        print(f"Error: {str(e)}")
def cleardata(email):
    
        email_to_remove = email
        if not email_to_remove:
            return {"error": "Email address is required"}, 400

        try:
            df_his = pd.read_csv(BASE_DIR / 'his.csv')
            if 'Email' not in df_his.columns:
                return {"error": "'email' column not found in 'his.csv'"}, 400
            df_his_cleaned = df_his[df_his['Email'] != email_to_remove]
            df_his_cleaned.to_csv(BASE_DIR / 'his.csv', index=False)
            
        except Exception as his_error:
            return {"error": f"Error processing 'his.csv': {str(his_error)}"}, 500

        return True

# Helper function to get the current email
def get_email(file_path):
    try:
        with open(file_path, 'r') as file:
            reader = csv.DictReader(file)
            for row in reader:
                return row.get('email')  # Return the first email found
        return None
    except FileNotFoundError:
        return None





def update_email(new_email, old_mail):
    file_path = BASE_DIR / "his.csv"
    try:
        rows = []
        updated = False
        with open(file_path, 'r') as file:
            reader = csv.DictReader(file)
            for row in reader:
                # Update the email field only if it matches old_mail
                if row['Email'] == old_mail:
                    row['Email'] = new_email
                    updated = True
                rows.append(row)

        if updated: 
            with open(file_path, 'w', newline='') as file:
                fieldnames = rows[1].keys()
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        
        return updated
    except Exception as e:
        print(f"An error occurred1: {e}")
        return False



def update_email_hash(new_email, old_mail):
    
    file_path = BASE_DIR / "usedata.csv"
    updated = False

    try:
        # Hash the new and old email addresses
        new_hash = hash_with_sha512(new_email)
        old_hash = hash_with_sha512(old_mail)
        updated = old_hash
        
        rows = []
        with open(file_path, 'r') as infile:
            reader = csv.DictReader(infile)
            fieldnames = reader.fieldnames
            for row in reader:
                if row['Email'] == old_hash:
                    # Update the email hash
                    row['Email'] = new_hash
                    updated = old_hash+"True"
                  
                rows.append(row)

        # Write the updated rows back to the file
        if updated:
            with open(file_path, 'w', newline='') as outfile:
                writer = csv.DictWriter(outfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

    except Exception as e:
        print(f"An error occurred while updating email hash: {e}")
        return "mistake"

    return updated




def hash_with_sha512(value):
    return hashlib.sha512(value.encode()).hexdigest()





def predict_fertilizer(temperature, humidity, moisture, crop):
   
    valid_crops = ['Cotton', 'Ground Nuts', 'Maize', 'Millets', 'Oil seeds', 'Paddy', 'Pulses', 'Sugarcane', 'Tobacco', 'Wheat']
    crop_lower = crop.lower()

    crop_found = False

    for valid_crop in valid_crops:
        if crop_lower == valid_crop.lower():
            crop = valid_crop  # Use the exact case-sensitive crop name from the list
            crop_found = True
            break
    if not crop_found:
        crop = "Maize" 
    try:
     
        with open(BASE_DIR / 'models' / 'crop_encoder.pkl', 'rb') as f:
            crop_encoder = pickle.load(f)

        with open(BASE_DIR / 'models' / 'fertilizer_encoder.pkl', 'rb') as f:
            fertilizer_encoder = pickle.load(f)

        with open(BASE_DIR / 'models' / 'random_forest_model1.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        with open(BASE_DIR / 'models' / 'svm_model1.pkl', 'rb') as f:
            svm_model = pickle.load(f)
        with open(BASE_DIR / 'models' / 'logistic_regression_model1.pkl', 'rb') as f:
            lr_model = pickle.load(f)
        with open(BASE_DIR / 'models' / 'knn_model1.pkl', 'rb') as f:
            knn_model = pickle.load(f)
    except FileNotFoundError as e:
        return f"Error: {e}. Ensure all model and encoder files are in the 'models' folder."

    try:
        crop_encoded = crop_encoder.transform([crop])[0]
    except ValueError as e:
        return f"Error: {e}. Ensure the crop name is valid and matches the encoder training data."

    input_data = np.array([[temperature, humidity, crop_encoded, moisture]])

    try:
        rf_prediction = rf_model.predict(input_data)[0]
        svm_prediction = svm_model.predict(input_data)[0]
        lr_prediction = lr_model.predict(input_data)[0]
        knn_prediction = knn_model.predict(input_data)[0]
    except Exception as e:
        return f"Prediction error: {e}"

    try:
        fertilizer_rf = fertilizer_encoder.inverse_transform([rf_prediction])[0]
        fertilizer_svm = fertilizer_encoder.inverse_transform([svm_prediction])[0]
        fertilizer_lr = fertilizer_encoder.inverse_transform([lr_prediction])[0]
        fertilizer_knn = fertilizer_encoder.inverse_transform([knn_prediction])[0]
    except ValueError as e:
        return f"Decoding error: {e}"

    return {
        'input_crop': crop,
        'Random Forest': fertilizer_rf,
        'SVM': fertilizer_svm,
        'Logistic Regression': fertilizer_lr,
        'KNN': fertilizer_knn
    }



def save_to_csv( row_data):
    if len(row_data) != 14:
        raise ValueError("Row data must contain exactly 14 values.")
    filename = BASE_DIR / "his.csv"
    # Check if the file exists
    file_exists = os.path.isfile(filename)

  
    with open(filename, mode='a', newline='') as file:
        writer = csv.writer(file)

      
        if not file_exists:
           writer.writerow([
            "Timestamp", "Email", "Temperature", "Humidity", "PH", "Rainfall",
            "Crop1", "Crop2", "Crop3", "Crop4", 
            "Fertilizer1", "Fertilizer2", "Fertilizer3", "Fertilizer4", 
            "Final Crop", "Final Fertilizer"])

        
        crop_data = row_data[6:10]
        final_crop = Counter(crop_data).most_common(1)[0][0]

    
        fertilizer_data = row_data[10:14]
        final_fertilizer = Counter(fertilizer_data).most_common(1)[0][0]


        row_data.append(final_crop)
        row_data.append(final_fertilizer)
        writer.writerow(row_data)
