from flask import Flask, render_template, request, redirect
from flask_cors import CORS, cross_origin
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)
cors = CORS(app)
price_model = pickle.load(open('VotingRegressorModel.pkl', 'rb'))
cleaned_cars_df = pd.read_csv('cleaned_cars.csv.csv')


@app.route('/', methods=['GET', 'POST'])
def index():
    companies = sorted(cleaned_cars_df['company'].unique())
    car_models = sorted(cleaned_cars_df['name'].unique())
    years = sorted(cleaned_cars_df['year'].unique(), reverse=True)
    fuel_types = cleaned_cars_df['fuel_type'].unique()

    companies.insert(0, 'Select Company')
    return render_template('index2.html', companies=companies, car_models=car_models, years=years, fuel_types=fuel_types)


@app.route('/predict', methods=['POST'])
@cross_origin()
def predict():

    selected_company = request.form.get('company')

    selected_model = request.form.get('car_models')
    selected_year = request.form.get('year')
    selected_fuel_type = request.form.get('fuel_type')
    kms_driven = request.form.get('kilo_driven')

    prediction = price_model.predict(pd.DataFrame(columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'],
                              data=np.array([selected_model, selected_company, selected_year, kms_driven, selected_fuel_type]).reshape(1, 5)))
    print(prediction)

    return str(np.round(prediction[0], 2))



if __name__ == '__main__':
    app.run()