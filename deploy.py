import streamlit as st
import pickle
from PIL import Image

#create a function
def main():
    #to add title (st means streamlit)
    st.title('red[HEART FAILURE PREDICTION]')
    #to read image
    image=Image.open(r'C:\Users\user\Desktop\deploy\WhatsApp Image 2025-10-03 at 10.20.49 AM.jpeg')
    st.image(image,width=600)

    #identify the features

    #input features
    age=st.text_input('Age','Type Here')
    #to add a radio button
    sex=st.radio('Sex',['Male','Female'])
    if(sex=='Male'):
        sex=1
    else:
        sex=0
    cp=st.text_input('cp','Type Here')
    trestbps=st.text_input('trestbps','Type Here') 
    chol=st.text_input('chol','Type Here') 
    fbs=st.text_input('fbs','Type Here') 
    restecg=st.text_input('restecg','Type Here') 
    thalach=st.text_input('thalach','Type Here') 
    exang=st.text_input('exang','Type Here')     
    oldpeak=st.text_input('oldpeak','Type Here')
    slope=st.text_input('slope','Type Here')
    ca=st.text_input('ca','Type Here')
    thal=st.text_input('thal','Type Here')

    #store all features in a variable
    f=[age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]
    #load the stored model and scalar
    model1 = pickle.load(open(r"C:\Users\user\Desktop\deploy\models_knn.sav1", "rb"))
    scaler1 = pickle.load(open(r"C:\Users\user\Desktop\deploy\scalers_knn.sav1", "rb"))


    #to predict we add a button

    pred=st.button('PREDICT')


    #enable button
    prediction = None  # default value

    if pred:
        prediction=model1.predict(scaler1.transform([f]))#single squre bracket bcz features already in list format
        if prediction==0:
        #to print use write
            st.write('not suffering heart disease')
            st.balloons()
        else:
            st.write('suffering heart disease')

main()
           







