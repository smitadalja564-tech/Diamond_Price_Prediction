import streamlit as st
import pickle

st.title("price prediction")

models = pickle.load("D:\\Data Science\\Streamlit_Model\\Diamond_Price_PRD\\models.pkl")
c1,c2,c3 = st.columns([1,1,1])

carat1 = c1.number_input("enter carat",0.20,5.0,0.35,.01)
cat1 = c2.selectbox("enter text", ['ideal','premium','good'])
color1 = c3.selectbox("enter color",['D','E','F','G','H','I','J'])
clarity1 = c1.selectbox("enter clarity",['FL','VVS1','VVS2','VS1','VS2','SI1','SI2'])
depth1 = c2.number_input("enter depth",0.20,5.0,0.35,.01)
table1 = c3.number_input("enter table",0.20,5.0,0.35,.01)
x1 = c1.number_input("enter x",0.20,5.0,0.35,.01)
y1 = c2.number_input("enter y",0.20,5.0,0.35,.01)
z1 = c3.number_input("enter z",0.20,5.0,0.35,.01)


b1 = st.button("predict value")
if b1:
    st.write("20000")