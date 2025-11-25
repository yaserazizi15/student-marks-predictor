import streamlit as st
import pickle
import numpy as np
import warnings
warnings.filterwarnings("ignore")


st.set_page_config(page_title='Marks predictor',page_icon="🐼")
st.title("🐶 student marks Predictor")
st.write('Enter the number of hours (1-10) studied in a day and **click predict** to see the predicted marks')

# Load the model
def load_model(path:str="model.pkl"):   #path = "model.pkl"
    with open(path,"rb") as f:
        model = pickle.load(f)
    return model 

try:
    model = load_model("model.pkl")   
except Exception as e:
    st.write(e)
    st.stop()

hours = st.number_input(label="Hours_Studied",
                        min_value=1.0,
                        max_value=10.0,
                        value=1.0,
                        step=0.1,
                        format="%.1f")

# Predict Button
if st.button("predict Button"):
    try:
        X = np.array([[hours]])
        prediction = model.predict(X)
        predicted_marks = prediction[0]
        st.success(f"predicted marks: {predicted_marks:.1f}")
        st.balloons()
    except Exception as e:
        st.error('Prediction failed:{e}')    