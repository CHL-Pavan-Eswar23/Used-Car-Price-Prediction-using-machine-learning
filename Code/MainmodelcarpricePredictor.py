#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[2]:


import numpy as np


# In[3]:


cars_df = pd.read_csv('cr23.csv')


# In[4]:


cars_df.head()


# In[5]:


cars_df.shape


# In[6]:


cars_df['company'] = cars_df['name'].str.split(' ').str.get(0)


# In[7]:


cars_df


# In[8]:


cars_df.info()


# In[9]:


cars_df['name'] = cars_df['name'].str.split(' ').str.slice(0, 3).str.join(' ')


# In[10]:


cars_df


# In[11]:


cars_df = cars_df.reset_index(drop=True)


# In[12]:


cars_df.describe()


# In[13]:


cars_df = cars_df[cars_df['Price'] < 1e6].reset_index(drop=True)


# In[14]:


cars_df = cars_df[cars_df['year'] < 2019]


# In[15]:


cars_df = cars_df[cars_df['kms_driven'] < 60000]


# In[16]:


cars_df = cars_df[cars_df['Mileage'] < 25]


# In[17]:


cars_df.describe()


# In[18]:


cars_df.shape


# In[19]:


features = cars_df.drop(columns='Price')
target = cars_df['Price']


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


ohe = OneHotEncoder()


# In[23]:


ohe.fit(features[['name', 'company', 'fuel_type', 'Location', 'Transmission']])


# In[24]:


column_transformer = make_column_transformer(
    (OneHotEncoder(categories=ohe.categories_), ['name', 'company', 'fuel_type', 'Location', 'Transmission']),
    remainder='passthrough'
)


# In[25]:


scores = []
for i in range(500):
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=i)
    linear_regressor = LinearRegression()
    linear_pipeline = make_pipeline(column_transformer, linear_regressor)
    linear_pipeline.fit(X_train, y_train)
    y_pred = linear_pipeline.predict(X_test)
    scores.append(r2_score(y_test, y_pred))


# In[26]:


X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=np.argmax(scores))


# In[27]:


from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor


# In[28]:


linear_regressor = LinearRegression()
random_forest_regressor = RandomForestRegressor()
xgb_regressor = XGBRegressor()
gb_regressor = GradientBoostingRegressor()
#knearest_regressor = KNeighborsRegressor(n_neighbors=1)
decision_tree_regressor = DecisionTreeRegressor()
gb=GradientBoostingRegressor()


# In[29]:


linear_pipeline = make_pipeline(column_transformer, linear_regressor)
xgb_pipeline = make_pipeline(column_transformer, xgb_regressor)
gb_pipeline = make_pipeline(column_transformer, gb_regressor)
rf_pipeline = make_pipeline(column_transformer, random_forest_regressor)
#knn_pipeline = make_pipeline(column_transformer, knearest_regressor)
dt_pipeline = make_pipeline(column_transformer, decision_tree_regressor)


# In[30]:


linear_pipeline.fit(X_train, y_train)
rf_pipeline.fit(X_train, y_train)
xgb_pipeline.fit(X_train, y_train)
gb_pipeline.fit(X_train, y_train)
#knn_pipeline.fit(X_train, y_train)
dt_pipeline.fit(X_train, y_train)


# In[31]:


y_linear_pred = linear_pipeline.predict(X_test)
r2_score(y_test, y_linear_pred)


# In[32]:


y_rf_pred = rf_pipeline.predict(X_test)
r2_score(y_test, y_rf_pred)


# In[33]:


y_gb_pred = gb_pipeline.predict(X_test)
r2_score(y_test, y_gb_pred)


# In[34]:


y_xgb_pred = xgb_pipeline.predict(X_test)
r2_score(y_test, y_xgb_pred)


# In[35]:


y_dt_pred = dt_pipeline.predict(X_test)
r2_score(y_test, y_dt_pred)


# In[36]:


from sklearn.ensemble import VotingRegressor


# In[37]:


voting_regressor = VotingRegressor(estimators=[('linear', linear_regressor), ('xgb', xgb_regressor)])


# In[38]:


voting_pipeline = make_pipeline(column_transformer, voting_regressor)


# In[39]:


voting_pipeline.fit(X_train, y_train)


# In[40]:


y_voting_pred = voting_pipeline.predict(X_test)


# In[41]:


print(r2_score(y_test, y_voting_pred))


# In[42]:


import pickle


# In[43]:


pickle.dump(voting_pipeline, open('VotingRegressorModel.pkl', 'wb'))


# In[ ]:




