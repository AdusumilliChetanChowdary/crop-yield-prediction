import pickle
import numpy as np
from flask import Flask, render_template, request, redirect, Response
import os
import csv
import hashlib
import pandas as pd
from datetime import datetime
import support


app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_file_path = os.path.join(BASE_DIR, 'usedata.csv')
USER_DATA_FIELDS = ('Timestamp', 'FullName', 'Email', 'Password')

MODELS_FOLDER = os.path.join(BASE_DIR, 'models')

email=support.getmail("user.csv")


current_time = datetime.now()


def load_model(file_name):
    with open(os.path.join(MODELS_FOLDER, file_name), 'rb') as file:
        return pickle.load(file)

rf_model = load_model('RandomForest_model.pkl')
svm_model = load_model('SVM_model.pkl')
lr_model = load_model('LogisticRegression_model.pkl')
knn_model = load_model('KNN_model.pkl')

rf_label_encoder = load_model('RandomForest_label_encoder.pkl')
svm_label_encoder = load_model('SVM_label_encoder.pkl')
lr_label_encoder = load_model('LogisticRegression_label_encoder.pkl')
knn_label_encoder = load_model('KNN_label_encoder.pkl')
message="111"
def hash_with_sha512(value):
    return hashlib.sha512(value.encode('utf-8')).hexdigest()


def load_user_data():
    try:
        with open(csv_file_path, mode='r', newline='', encoding='utf-8') as file:
            rows = list(csv.reader(file))
    except FileNotFoundError:
        return []

    if not rows:
        return []

    has_header = tuple(rows[0]) == USER_DATA_FIELDS
    records = rows[1:] if has_header else rows
    if any(len(row) != len(USER_DATA_FIELDS) for row in records):
        raise csv.Error("User data file contains an invalid row.")

    if not has_header:
        with open(csv_file_path, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(USER_DATA_FIELDS)
            writer.writerows(records)

    return [dict(zip(USER_DATA_FIELDS, row)) for row in records]


def save_user_data(row):
    load_user_data()
    with open(csv_file_path, mode='a+', newline='', encoding='utf-8') as file:
        file.seek(0, os.SEEK_END)
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(USER_DATA_FIELDS)
        writer.writerow(row)





@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'GET':
        return render_template('index.html')
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '').strip()
        if not email or not password:
            return render_template('index.html', errormsg="Enter both your email address and password.")

        ee = hash_with_sha512(email)
        ep = hash_with_sha512(password)
        try:
            for row in load_user_data():
                if row.get('Email') == ee and row.get('Password') == ep:
                    support.set_csv(email)
                    return render_template('home.html', email=email)
        except (FileNotFoundError, csv.Error, OSError):
            return render_template('index.html', errormsg="Unable to access user data")

        return render_template('index.html', errormsg="Invalid email or password.")





@app.route('/home')
def home():
    email=support.getmail("user.csv")
    return render_template('home.html',email=email)




@app.route('/history')
def history():
    if support.getmail("user.csv") !="":
        return render_template('history.html',  email=support.getmail("user.csv"), table_html=support.hisdata(support.getmail("user.csv"),"his.csv"))
    else:
        return render_template('index.html')







@app.route('/user_settings', methods=['GET', 'POST'])
def user_settings():
    if request.method == 'GET':
        # Render the current email on the settings page
        current_email = support.getmail("user.csv")
        if current_email:
            return render_template('usersettings.html', email=current_email)
        else:
            return render_template(
                'usersettings.html',
                email=None,
                error="Failed to retrieve current email. Please try again later."
            )
    
    else:
        # Retrieve the new email from the form
        new_email = request.form.get('emailid')

        if new_email:  # Ensure the new email is not empty
            # Check if the new email already exists in "his.csv"
            with open(os.path.join(BASE_DIR, 'his.csv'), 'r') as file:
                if new_email in file.read():
                    return render_template(
                        'usersettings.html',
                        email=new_email,
                        error="The provided email is already in use."
                    )

            
            old_email = support.getmail("user.csv")
            
            nm = support.update_email(new_email, old_email)
            hm = support.update_email_hash(new_email, old_email)
            
            

            if nm or hm:
                support.set_csv(new_email)
                
                return render_template(
                    'usersettings.html',
                    email=new_email,
                    message="Email updated successfully!"+str(nm )
                )
            elif nm:
                return render_template(
                    'usersettings.html',
                    email=None,
                    error="Error updating email name. Please try again."
                )
            elif hm:
                return render_template(
                    'usersettings.html',
                    email=None,
                    error="Error updating email hash. Please try again."
                )
        else:
            return render_template(
                'usersettings.html',
                email=None,
                error="No email provided. Please enter a valid email."
            )
    
   
    return render_template(
        'usersettings.html',
        email=None,
        error="Unexpected error occurred while processing your request."
    )


    
    
    
    
    
    
@app.route('/clear_history')
def clear_history():
    support.cleardata(support.getmail("user.csv"))
    return render_template('history.html',  email=support.getmail("user.csv"), table_html=support.hisdata(support.getmail("user.csv"),"his.csv"))




@app.route('/delete_account')
def delete_account():
    
    try:
        # Read email to remove from the request
        email_to_remove = support.getmail("user.csv")
        if not email_to_remove:
            return {"error": "Email address is required"}, 400
        try:
            df_his = pd.read_csv(os.path.join(BASE_DIR, 'his.csv'))
            if 'Email' not in df_his.columns:
                return {"error": "'Email' column not found in 'his.csv'"}, 400
            df_his_cleaned = df_his[df_his['Email'] != email_to_remove]
            df_his_cleaned.to_csv(os.path.join(BASE_DIR, 'his.csv'), index=False)
           
        except Exception as his_error:
            return {"error": f"Error processing 'his.csv': {str(his_error)}"}, 500
        try:
            df_usedata = pd.read_csv(os.path.join(BASE_DIR, 'usedata.csv'))
            if 'Email' not in df_usedata.columns:
                return {"error": "'email' column not found in 'usedata.csv'"}, 400
            emailx=hash_with_sha512(email_to_remove)
            df_usedata_cleaned = df_usedata[df_usedata['Email'] != emailx]
            df_usedata_cleaned.to_csv(os.path.join(BASE_DIR, 'usedata.csv'), index=False)
            
        except Exception as usedata_error:
            return {"error": f"Error processing 'usedata.csv': {str(usedata_error)}"}, 500
        message = f"Email '{email_to_remove}' has been successfully deleted."
        support.set_csv("")
        return render_template('index.html', errormsg=message)

    except Exception as e:
        return {"error": f"An unexpected error occurred: {str(e)}"}, 500



@app.route('/pass_update', methods=['POST'])
def pass_updat():
    csv_file = os.path.join(BASE_DIR, 'usedata.csv')
    current_password = request.form.get('current_password')
    new_password = request.form.get('new_password')
    try:
        data = pd.read_csv(csv_file)
    except FileNotFoundError:
        return render_template('usersettings.html', error="User data file not found!",  email=support.getmail("user.csv"))

    if hash_with_sha512(current_password) not in data['Password'].values:
        return render_template('usersettings.html', error1="Current password is incorrect!",  email=support.getmail("user.csv")) 
    data.loc[data['Password'] == hash_with_sha512(current_password), 'Password'] = hash_with_sha512(new_password)
    data.to_csv(csv_file, index=False)

    return render_template('usersettings.html', message1="Password updated successfully!",  email=support.getmail("user.csv"))





@app.route('/logout')
def logout():
    support.set_csv("")
    return redirect('/')


@app.route('/favicon.ico')
def favicon():
    return Response(status=204)




@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'GET':
        return render_template('register.html')
    if request.method == 'POST':
        full_name = request.form.get('fullname', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm-password', '')

        if not full_name or not email or not password:
            return render_template(
                'register.html',
                error_message="Please complete all fields."
            )
        if password != confirm_password:
            return render_template(
                'register.html',
                error_message="The passwords do not match. Please try again."
            )

        dt = [
            current_time.strftime("%Y-%m-%d %H:%M:%S"),
            full_name,
            hash_with_sha512(email),
            hash_with_sha512(password)
        ]
        save_user_data(dt)

        return render_template(
            'index.html',
            successmsg="Account created successfully. Please sign in."
        )
        
        
        

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template('predict.html',email=support.getmail("user.csv"))

    try:
        # Get input values from the form
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        # Prepare the input data for prediction
        input_data = np.array([[temperature, humidity, ph, rainfall]])

        # Make predictions with all four models
        rf_prediction = rf_model.predict(input_data)
        svm_prediction = svm_model.predict(input_data)
        lr_prediction = lr_model.predict(input_data)
        knn_prediction = knn_model.predict(input_data)

  
        rf_predicted_crop = rf_label_encoder.inverse_transform(rf_prediction)[0]
        svm_predicted_crop = svm_label_encoder.inverse_transform(svm_prediction)[0]
        lr_predicted_crop = lr_label_encoder.inverse_transform(lr_prediction)[0]
        knn_predicted_crop = knn_label_encoder.inverse_transform(knn_prediction)[0]
        result=support.predict_fertilizer(temperature, humidity, ph,knn_predicted_crop)
    
        row_data = [current_time.strftime("%Y-%m-%d %H:%M:%S"), support.getmail("user.csv"), temperature, humidity, ph, rainfall,rf_predicted_crop, svm_predicted_crop,lr_predicted_crop, knn_predicted_crop,result['Random Forest'],result['SVM'],result['Logistic Regression'], result['KNN']]
        support.save_to_csv(row_data)
        return render_template(
            'predict.html',
            rf_prediction=rf_predicted_crop,
            svm_prediction=svm_predicted_crop,
            lr_prediction=lr_predicted_crop,
            knn_prediction=knn_predicted_crop,
            rf_prediction1 = result['Random Forest'],
            svm_prediction1 = result['SVM'],
            lr_prediction1 = result['Logistic Regression'],
            knn_prediction1 = result['KNN'],
            email=support.getmail("user.csv")
        )
    except Exception as e:
        return f"An error occurred: {e}"




@app.route('/temp', methods=['GET', 'POST'])
def get_user_input():
    message = ""
    username = ""
    password = ""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
       
        if not username or not password:
            message = "Error: Both username and password are required."
        else:
            message = f"Received Username: {username}, Password: {password}"

    return render_template('temp.html', message=message, username=username, password=password)

if __name__ == '__main__':
    from waitress import serve
    serve(app, host='127.0.0.1', port=5000)
