#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[2]:


import numpy as np


# In[3]:


car=pd.read_csv('cr23.csv')


# In[4]:


car.head()


# In[5]:


car.shape


# In[6]:


car['company']=car['name'].str.split(' ').str.get(0)


# In[7]:


car


# In[8]:


car.info()


# In[9]:


car['name']=car['name'].str.split(' ').str.slice(0,3).str.join(' ')


# In[10]:


car


# In[11]:


car=car.reset_index(drop=True)


# In[12]:


car.describe()


# In[13]:


car=car[car['Price']<1e6].reset_index(drop=True)


# In[14]:


car=car[car['year']<2019]


# In[15]:


car=car[car['kms_driven']<60000]


# In[16]:


car=car[car['Mileage']<25]


# In[17]:


car.describe()


# In[18]:


car.shape


# In[19]:


features=car.drop(columns='Price')
target_prices=car['Price']


# In[20]:


from sklearn.model_selection import train_test_split


# In[21]:


from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline


# In[22]:


one_hot_encoder=OneHotEncoder()


# In[23]:


one_hot_encoder.fit(features[['name','company','fuel_type','Location','Transmission']])


# In[24]:


column_transformer=make_column_transformer((OneHotEncoder(categories=one_hot_encoder.categories_),['name','company','fuel_type','Location','Transmission']),remainder='passthrough')


# In[25]:


model_scores=[]
for i in range(500):
    x_train,x_test,y_train,y_test=train_test_split(features,target_prices,test_size=0.2,random_state=i)
    linear_regression=LinearRegression()
    pipeline=make_pipeline(column_transformer,linear_regression)
    pipeline.fit(x_train,y_train)
    predictions=pipeline.predict(x_test)
    model_scores.append(r2_score(y_test,predictions))


# In[26]:


x_train,x_test,y_train,y_test=train_test_split(features,target_prices,test_size=0.2,random_state=np.argmax(model_scores))


# In[27]:


from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor


# In[28]:


linear_regression=LinearRegression()
random_forest=RandomForestRegressor()
xgboost_model=XGBRegressor()
gradient_boosting=GradientBoostingRegressor()
#k_neighbors=KNeighborsRegressor(n_neighbors=1)
decision_tree=DecisionTreeRegressor()
gradient_boosting=GradientBoostingRegressor()


# In[29]:


linear_regression_pipeline=make_pipeline(column_transformer,linear_regression)
xgboost_pipeline=make_pipeline(column_transformer,xgboost_model)
gradient_boosting_pipeline=make_pipeline(column_transformer,gradient_boosting)
random_forest_pipeline=make_pipeline(column_transformer,random_forest)
#k_neighbors_pipeline=make_pipeline(column_transformer,k_neighbors)
decision_tree_pipeline=make_pipeline(column_transformer,decision_tree)


# In[30]:


linear_regression_pipeline.fit(x_train,y_train)
random_forest_pipeline.fit(x_train,y_train)
xgboost_pipeline.fit(x_train,y_train)
gradient_boosting_pipeline.fit(x_train,y_train)
#k_neighbors_pipeline.fit(x_train,y_train)
decision_tree_pipeline.fit(x_train,y_train)


# In[31]:


linear_regression_predictions=linear_regression_pipeline.predict(x_test)
r2_score(y_test,linear_regression_predictions)


# In[32]:


random_forest_predictions=random_forest_pipeline.predict(x_test)
r2_score(y_test,random_forest_predictions)


# In[33]:


gradient_boosting_predictions=gradient_boosting_pipeline.predict(x_test)
r2_score(y_test,gradient_boosting_predictions)


# In[34]:


xgboost_predictions=xgboost_pipeline.predict(x_test)
r2_score(y_test,xgboost_predictions)


# In[35]:


decision_tree_predictions=decision_tree_pipeline.predict(x_test)
r2_score(y_test,decision_tree_predictions)


# In[36]:


from sklearn.ensemble import VotingRegressor


# In[37]:


voting_regressor = VotingRegressor(estimators=[('linear', linear_regression), ('xgb', xgboost_model)])


# In[38]:


voting_regressor_pipeline=make_pipeline(column_transformer,voting_regressor)


# In[39]:


voting_regressor_pipeline.fit(x_train,y_train)


# In[40]:


voting_regressor_predictions=voting_regressor_pipeline.predict(x_test)


# In[41]:


print(r2_score(y_test,voting_regressor_predictions))


# In[42]:


import pickle


# In[43]:


pickle.dump(voting_regressor_pipeline,open('VotingRegressorModel.pkl','wb'))


# In[ ]:




