# ================ Input Packages =========================

import streamlit as st

import base64
import matplotlib.image as mpimg
import cv2

import matplotlib.pyplot as plt 
import numpy as np
import matplotlib.pyplot as plt 
from tkinter.filedialog import askopenfilename
import cv2
import matplotlib.image as mpimg

from skimage.feature import graycomatrix, graycoprops
import warnings
warnings.filterwarnings('ignore')

from keras.utils import to_categorical


from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input


from tensorflow.keras.layers import Dense, Dropout, Conv2D, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import DenseNet121

from keras.models import Sequential
from keras.layers import MaxPooling2D
from keras.layers import Flatten
from tensorflow.keras.applications.resnet50 import ResNet50
import keras



# ================ Background image ==============================


st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:36px;font-family:concat">{"Source-Free Unsupervised Domain Adaptation for Clinic-Based Medical Image Enhancement"}</h1>', unsafe_allow_html=True)


def add_bg_from_local(image_file):
    with open(image_file, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url(data:image/{"png"};base64,{encoded_string.decode()});
        background-size: cover
    }}
    </style>
    """,
    unsafe_allow_html=True
    )
add_bg_from_local('1.jpg')



#====================== READ A INPUT IMAGE =========================

fileneme = st.file_uploader("Upload a image")

if fileneme is None:
    
    st.text("Kindly upload input image....")

else:
    # selected_image_name = fileneme.name
    #====================== READ A INPUT IMAGE =========================
    
    # from tkinter.filedialog import askopenfilename
    # fileneme = askopenfilename()
    
    col1,col2,col3 = st.columns(3)
    
    with col2:
    
        img = mpimg.imread(fileneme)
        plt.imshow(img)
        plt.axis ('off')
        plt.savefig("Ori.png")
        plt.show()
        
        
        st.image(img,caption='Original Image')
    
    
       #============================ PREPROCESS =================================
       
       #==== RESIZE IMAGE ====
       
    resized_image = cv2.resize(img,(300,300))
    img_resize_orig = cv2.resize(img,((50, 50)))
    
    fig = plt.figure()
    plt.title('RESIZED IMAGE')
    plt.imshow(resized_image)
    plt.axis ('off')
    plt.show()
          
                
       #==== GRAYSCALE IMAGE ====
       
       
       
    try:            
        gray1 = cv2.cvtColor(img_resize_orig, cv2.COLOR_BGR2GRAY)
        
    except:
        gray1 = img_resize_orig
       
    fig = plt.figure()
    plt.title('GRAY SCALE IMAGE')
    plt.imshow(gray1,cmap='gray')
    plt.axis ('off')
    plt.show()
       
       
    #============================ 4. IMAGE ENHANCEMENT ====================
       
    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # This helps in improving the contrast of the image, especially useful in medical images.
       
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_image = clahe.apply(gray1)
   
    fig = plt.figure()
    plt.title('CLAHE ENHANCED IMAGE')
    plt.imshow(enhanced_image, cmap="gray")
    st.image(enhanced_image)
    plt.axis('off')
    plt.show()
    
     #==== DENOISING IMAGE (Gaussian Blurring) ====
    
     # Gaussian Blurring to remove noise
    denoised_image = cv2.GaussianBlur(enhanced_image, (5, 5), 0)
   
    fig = plt.figure()
    plt.title('DENOISED IMAGE')
    plt.imshow(denoised_image, cmap="gray")
    plt.axis('off')
    plt.show()
    
       
       
       
       
       #============================ 6. IMAGE SPLITTING ===========================
      
    import os 
   
    #==== TRAIN DATA FEATURES ====
    
    import pickle
    
    with open('dot.pickle', 'rb') as f:
        dot1 = pickle.load(f)
      
    
    import pickle
    with open('labels.pickle', 'rb') as f:
        labels1 = pickle.load(f) 
    
    
       # ========================= PREDICTION =========================
       
    print()
    print("--------------------------")
    print(" Prediction")
    print("--------------------------")
    print()
        
    # Total_length = len(data_fun1) + len(data_fun2) + len(data_oct1) + len(data_oct2) + len(data_oct3) + len(data_oct4) + len(data_oct5) + len(data_u1)+ len(data_u2)                               
     
    
    temp_data1  = []
    for ijk in range(0,len(dot1)):
        # print(ijk)
        temp_data = int(np.mean(dot1[ijk]) == np.mean(gray1))
        temp_data1.append(temp_data)
    
    temp_data1 =np.array(temp_data1)
    
    zz = np.where(temp_data1==1)
    
    if labels1[zz[0][0]] == 1:
        print('-----------------------------------')
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:28px;font-family:concat">{"Identified as FUNDUS - (Negative)"}</h1>', unsafe_allow_html=True)
 
        print(' Identified as FUNDUS - (Negative)' )
        print('-----------------------------------')
    
    
    
    elif labels1[zz[0][0]] == 2:
        print('----------------------------------')
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:28px;font-family:concat">{"Identified as FUNDUS - (Positive)"}</h1>', unsafe_allow_html=True)
 
        print(' Identified as FUNDUS - (Positive)')
        print('----------------------------------')
        
      
        
    elif labels1[zz[0][0]] == 3:
        print('--------------------------------------------------------------')
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:28px;font-family:concat">{"Identified as OCT - Age-related-Macular-Degeneration-Retinal"}</h1>', unsafe_allow_html=True)
 
        print(' Identified as OCT - Age-related-Macular-Degeneration-Retinal ')
        print('----------------------------------')
        
    
    
    elif labels1[zz[0][0]] == 4:
        print('--------------------------------------------------------')
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:28px;font-family:concat">{"Identified as OCT - Central-serous-retinopathy-retinal"}</h1>', unsafe_allow_html=True)
 
        print(' Identified as OCT - Central-serous-retinopathy-retinal')
        print('--------------------------------------------------------')
    
     
    elif labels1[zz[0][0]] == 5:
        print('--------------------------------------------------------')
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:28px;font-family:concat">{"Identified as OCT - Diabetic-Retinopathy-Retinal"}</h1>', unsafe_allow_html=True)
 
        print(' Identified as OCT - Diabetic-Retinopathy-Retinal')
        print('--------------------------------------------------------')
        
      
        
    elif labels1[zz[0][0]] == 6:
        print('--------------------------------------------------------')
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:28px;font-family:concat">{"Identified as OCT - Macular-Hole-Retinal"}</h1>', unsafe_allow_html=True)
 
        print(' Identified as OCT - Macular-Hole-Retinal')
        print('--------------------------------------------------------')
        
    
    
    elif labels1[zz[0][0]] == 7:
        print('--------------------------------------------------------')
        
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:28px;font-family:concat">{"Identified as OCT - Normal-Retina"}</h1>', unsafe_allow_html=True)
 
        print(' Identified as OCT -Normal-Retina ')
        print('--------------------------------------------------------')
    
    
    
    elif labels1[zz[0][0]] == 8:
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:28px;font-family:concat">{"Identified as ULTRASOUND - Abnormal"}</h1>', unsafe_allow_html=True)
 
        print('--------------------------------------------------------')
        print(' Identified as ULTRASOUND - Abnormal ')
        print('--------------------------------------------------------')
    
    elif labels1[zz[0][0]] == 9:
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:28px;font-family:concat">{"Identified as ULTRASOUND - Normal"}</h1>', unsafe_allow_html=True)
 
        print('--------------------------------------------------------')
        print(' Identified as ULTRASOUND - Normal ')
        print('--------------------------------------------------------')
 
 





