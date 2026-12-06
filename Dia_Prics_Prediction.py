import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OrdinalEncoder,PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import AdaBoostRegressor
from xgboost import XGBRegressor

from sklearn.metrics import mean_absolute_error,root_mean_squared_error, mean_squared_error, r2_score


st.set_page_config(
        page_title="My Widdee App",
        layout="wide",
        initial_sidebar_state="expanded"
    )


df = pd.read_csv("diamonds.csv")
df = df.drop(columns=['Unnamed: 0'])

num_col_name = ['carat','depth','table','x','y','z','price']
cal_col_eda = ['cut','color', 'clarity']

# st.write(df.head())
# st.table(df.head())
# st.dataframe(df.head())

st.title("Diamonds Price Predition")

st.sidebar.write("MENU")

b1 = st.sidebar.checkbox("show dataset")
if b1:
    st.write(df.head())
    
    
col1,col2 = st.columns([1,1])
b2 = st.sidebar.checkbox("EDA")
if b2: 
    st.write("EDA")
    s1 = st.sidebar.selectbox("Types of EDA",['Univaritate','Biavrite','Multivrite'])
    if s1 == 'Univaritate':
        col_name = st.sidebar.selectbox("select column",df.columns)
        if col_name in num_col_name:
            chart1 = plt.histogram(df[col_name])
            col1.plotly_chart(chart1)
            
            chart2 = plt.box(df[col_name])
            col2.plotly_chart(chart2)
        
        elif col_name in cal_col_eda:
            df_cat_eda = df.groupby(col_name)['price'].count().reset_index()
            # df_cat_eda.rename(columns={'price':'count'},inplace=True)
            st.write(df_cat_eda)  
            chart1 = plt.bar(df_cat_eda,col_name,'price')
            col1.plotly_chart(chart1)
            
            char2 = plt.pie(df_cat_eda,col_name,'price')          
            col2.plotly_chart(char2)
            
            
    elif s1 == 'Biavrite':
        col_name = st.sidebar.selectbox("select column",df.columns)
        Target_col = df['price']
        
        if col_name in num_col_name:
            chart1 = plt.scatter(df,col_name,Target_col)
            col1.plotly_chart(chart1)
            
            df_num_eda = df.groupby(col_name)['price'].mean().reset_index()
            chart2 = plt.line(df_num_eda,col_name,'price')
            col2.plotly_chart(chart2)
            
            # st.line_chart(df_num_eda,col_name,'price')
            
            
    else:
        pass
    
X = df.drop(columns=['price'])
Y = df['price']

test_size=st.sidebar.slider("select text size",0.10,0.95,0.20)

X_train, X_test,Y_train,Y_test = train_test_split(X,Y,test_size=test_size,random_state=47)

# st.write(X_train.shape)

b3 = st.checkbox("check shape")
if b3:
    st.write(X_train.shape)
    st.write(X_test.shape)
    st.write(Y_train.shape)
    st.write(Y_test.shape)
    
# st.write(X_train)

cat_col = ['cut','color','clarity']
num_col = ['carat','depth','table','x','y','z']

Num_train = X_train.drop(columns=cat_col)
Num_test = X_test.drop(columns=cat_col)

scaler = StandardScaler()
Num_train_s = scaler.fit_transform(Num_train)
Num_train_s = pd.DataFrame(Num_train_s,columns=['carat','depth','table','x','y','z'],index=Num_train.index)

Num_test_s = scaler.transform(Num_test)
Num_test_s = pd.DataFrame(Num_test_s,columns=['carat','depth','table','x','y','z'],index=Num_test.index)

# st.dataframe(Num_train)
# st.dataframe(Num_train_s)

Cat_train = X_train[cat_col]
Cat_test = X_test[cat_col]

Encoder= OrdinalEncoder(categories=[['Fair', 'Good', 'Very Good', 'Premium', 'Ideal'],
                                        ['D', 'E', 'F', 'G', 'H', 'I', 'J'],
                                        ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']])

cat_train_e = Encoder.fit_transform(Cat_train)
cat_train_e = pd.DataFrame(cat_train_e,columns=['cut','color','clarity'],index=Cat_train.index)
cat_test_e = Encoder.transform(Cat_test)
cat_test_e = pd.DataFrame(cat_test_e,columns=['cut','color','clarity'],index=Cat_test.index)

final_train = Num_train_s.join(cat_train_e)
final_test = Num_test_s.join(cat_test_e)

# st.write(final_test)


model_list = [
    'DecisionTreeRegressor',
    'RandomForestRegressor',
    'GradientBoostingRegressor',
    'LinearRegression',
    'Ridge',
    'Lasso',
    'KNeighborsRegressor',
    'XGBRegressor',
    'PolynomialFeatures',
    'SVR'
]

model_name = st.sidebar.selectbox("Select model", model_list)

if model_name == 'DecisionTreeRegressor':
    model = DecisionTreeRegressor()
    model = model.fit(final_train, Y_train)

elif model_name == 'RandomForestRegressor':
    model = RandomForestRegressor()
    model = model.fit(final_train, Y_train)

elif model_name == 'GradientBoostingRegressor':
    model = GradientBoostingRegressor()
    model = model.fit(final_train, Y_train)

elif model_name == 'LinearRegression':
    model = LinearRegression()
    model = model.fit(final_train, Y_train)

elif model_name == 'Ridge':
    model = Ridge()
    model = model.fit(final_train, Y_train)

elif model_name == 'Lasso':
    model = Lasso()
    model = model.fit(final_train, Y_train)

elif model_name == 'KNeighborsRegressor':
    model = KNeighborsRegressor()
    model = model.fit(final_train, Y_train)

elif model_name == 'XGBRegressor':
    model = XGBRegressor()
    model = model.fit(final_train, Y_train)

elif model_name == 'PolynomialFeatures':
    poly = PolynomialFeatures(degree=2)
    final_train_poly = poly.fit_transform(final_train)

    model = LinearRegression()
    model = model.fit(final_train_poly, Y_train)

elif model_name == 'SVR':
    model = SVR()
    model = model.fit(final_train, Y_train)
    
    
b5 = st.checkbox("Show result")
if b5:
    Y_pred = model.predict(final_test)
    mse = mean_absolute_error(Y_pred,Y_test)
    rmse = root_mean_squared_error(Y_pred,Y_test)
    mae = mean_absolute_error(Y_pred,Y_test)
    r2 = r2_score(Y_pred,Y_test)
    
    st.write(f"MSE :-{mse}")
    st.write(f"RMSE :- {rmse}")
    st.write(f" MAE :- {mae}")
    st.write(f"R2 Score :- {r2}")
    
    
models = {
    'pred_model': model,
    'scaler': scaler,
    'encoder': Encoder
}

b7 = st.button("Download models")

if b7:
    model_pkl = pickle.dumps(models)

    st.download_button(
        label="Download",
        data=model_pkl,
        file_name="models.pkl",
        mime="application/octet-stream"
    )