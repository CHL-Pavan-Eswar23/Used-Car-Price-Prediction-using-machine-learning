from flask import Flask,render_template,request,redirect
from flask_cors import CORS,cross_origin
import pickle
import pandas as pd
import numpy as np

app=Flask(__name__)
cors=CORS(app)
price_prediction_model=pickle.load(open('VotingRegressorModel.pkl','rb'))
car_data=pd.read_csv('cleaned_cars.csv.csv')


@app.route('/',methods=['GET','POST'])
def index():
    companies=sorted(car_data['company'].unique())
    car_models=sorted(car_data['name'].unique())
    years=sorted(car_data['year'].unique(),reverse=True)
    fuel_types=car_data['fuel_type'].unique()

    companies.insert(0,'Select Company')
    return render_template('index2.html',companies=companies, car_models=car_models, years=years,fuel_types=fuel_types)


@app.route('/predict',methods=['POST'])
@cross_origin()
def predict():

    company=request.form.get('company')

    car_name=request.form.get('car_models')
    year=request.form.get('year')
    fuel_type=request.form.get('fuel_type')
    kilometers_driven=request.form.get('kilo_driven')

    predicted_price=price_prediction_model.predict(pd.DataFrame(columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'],
                              data=np.array([car_name,company,year,kilometers_driven,fuel_type]).reshape(1, 5)))
    print(predicted_price)

    return str(np.round(predicted_price[0],2))



if __name__=='__main__':
    app.run()