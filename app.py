import pandas as pd
import numpy as np
import joblib
import streamlit as st
import pickle

model= joblib.load("water_quality_prediction_model.pkl")
model_cols=joblib.load("model_columns.pkl")

st.title("Water Quality Prediction Tool")
st.write("Predict the components of water based on Year and Station ID ")

year_input = st.number_input(" Enter year", min_value=2000, max_value= 2099,value=2022)
station_id=st.number_input("Enter Station ID",value=1)

if st.button("Predict"):
    if not station_id:
        st.warning(" Please Enter Satation ID ")
    if not year_input:
        st.warning(" Please Enter the year ")
    else:
        input_df= pd.DataFrame({'year':[year_input] ,'id':[station_id]})
        input_encoded= pd.get_dummies(input_df, columns=['id'])

        for col in model_cols:
            if col not in input_encoded.columns:
                input_encoded[col]=0
        input_encoded = input_encoded[model_cols]

        predicted_components= model.predict(input_encoded)[0]
        components_of_water=['BSK5', 'CL', 'NH4', 'NO2', 'NO3', 'O2','PO4', 'SO4', 'Suspended']

        st.subheader(f"Predicted components of water for the station {station_id} in {year_input}: ")            
       
        # Create a DataFrame from predictions
        result_df = pd.DataFrame({'Component': components_of_water,'Predicted Value (mg/L)': [f"{val:.2f}" for val in predicted_components]})

            # Sample threshold dictionary
        thresholds = {'BSK5': 2.0,'CL': 60.0,'NH4': 0.5,'NO2': 0.1,'NO3': 10.0,'O2': 6.0,'PO4': 0.4,'SO4': 150.0,'Suspended': 20.0}

        # Convert predicted values back to float for comparison
        result_df['Predicted Value (mg/L)'] = result_df['Predicted Value (mg/L)'].astype(float)

        # Add Status column based on thresholds
        def get_status(comp, val):
            if val > thresholds.get(comp, float('inf')):
                return '❌'
            else:
                return '✅'

        result_df['Safe for Drinking'] = result_df.apply(lambda row: get_status(row['Component'], row['Predicted Value (mg/L)']), axis=1)


        st.table(result_df)

        # Centering CSS + HTML table
        styled_table = result_df.to_html(index=False, escape=False)
        centered_css = """
            <style>
                footer { visibility: hidden; }
                table { width: 100%; border-collapse: collapse; }
                th, td { text-align: center !important; padding: 8px; }
            </style>
            """
        st.markdown(centered_css + styled_table, unsafe_allow_html=True)