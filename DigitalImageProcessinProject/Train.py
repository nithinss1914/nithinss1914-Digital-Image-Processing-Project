# ====================== IMPORT PACKAGES ======================
    
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import matplotlib.image as mpimg

from sklearn.model_selection import train_test_split

import os 
   
from sklearn.model_selection import train_test_split
   
   
data_fun1 = os.listdir('Dataset/Fundus/Glaucoma_Negative/')
data_fun2 = os.listdir('Dataset/Fundus/Glaucoma_Positive/')
   
   
   
data_oct1 = os.listdir('Dataset/OCT/Age-related-Macular-Degeneration-Retinal-OCT-images/')
data_oct2 = os.listdir('Dataset/OCT/Central-serous-retinopathy-retinal-OCT-images/')
data_oct3 = os.listdir('Dataset/OCT/Diabetic-Retinopathy-Retinal-OCT-Images/')
data_oct4 = os.listdir('Dataset/OCT/Macular-Hole-Retinal-OCT-images/')
data_oct5 = os.listdir('Dataset/OCT/Normal-Retinal-OCT-images/')
   
   
data_u1 = os.listdir('Dataset/Ultrasound/Abnormal/')
data_u2= os.listdir('Dataset/Ultrasound/Normal/')



# ------
   
dot1= []
labels1 = [] 
for img11 in data_fun1:
        # print(img)
     try:
   
        img_1 = mpimg.imread('Dataset/Fundus/Glaucoma_Negative//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
   
   
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
   
        
        dot1.append(np.array(gray))
        labels1.append(1)
    
     except:
        None
   
for img11 in data_fun2:
        # print(img)
    try:
        img_1 = mpimg.imread('Dataset/Fundus/Glaucoma_Positive//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
   
   
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
   
        
        dot1.append(np.array(gray))
        labels1.append(2)
   
    except:
        None
   
#### OCT
   
for img11 in data_oct1:
        # print(img)
    try:
        img_1 = mpimg.imread('Dataset/OCT/Central-serous-retinopathy-retinal-OCT-images//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
   
   
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
   
        
        dot1.append(np.array(gray))
        labels1.append(3)
        
    except:
        None
   
   
for img11 in data_oct2:
        # print(img)
    try:
        img_1 = mpimg.imread('Dataset/OCT/Central-serous-retinopathy-retinal-OCT-images//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
   
   
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
   
        
        dot1.append(np.array(gray))
        labels1.append(4)
        
    except:
        None        
        
        
        
for img11 in data_oct3:
        # print(img)
    try:
        img_1 = mpimg.imread('Dataset/OCT/Diabetic-Retinopathy-Retinal-OCT-Images//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
   
   
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
   
        
        dot1.append(np.array(gray))
        labels1.append(5)
        
    except:
        None             
        
        
for img11 in data_oct4:
        # print(img)
    try:
        img_1 = mpimg.imread('Dataset/OCT/Macular-Hole-Retinal-OCT-images//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
   
   
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
   
        
        dot1.append(np.array(gray))
        labels1.append(6)
        
    except:
        None            
        
        
for img11 in data_oct5:
         # print(img)
     try:
         img_1 = mpimg.imread('Dataset/OCT/Normal-Retinal-OCT-images//' + "/" + img11)
         img_1 = cv2.resize(img_1,((50, 50)))
   
   
         try:            
             gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
             
         except:
             gray = img_1
   
         
         dot1.append(np.array(gray))
         labels1.append(7)
         
     except:
         None           
        
        
###### ULTASOUND        
        
for img11 in data_u1:
         # print(img)
     try:
         img_1 = mpimg.imread('Dataset/Ultrasound/Abnormal//' + "/" + img11)
         img_1 = cv2.resize(img_1,((50, 50)))
   
   
         try:            
             gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
             
         except:
             gray = img_1
   
         
         dot1.append(np.array(gray))
         labels1.append(7)
         
     except:
         None            
        
   
   
for img11 in data_u2:
         # print(img)
     try:
         img_1 = mpimg.imread('Dataset/Ultrasound/Normal//' + "/" + img11)
         img_1 = cv2.resize(img_1,((50, 50)))
   
   
         try:            
             gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
             
         except:
             gray = img_1
   
         
         dot1.append(np.array(gray))
         labels1.append(7)
         
     except:
         None            
      


      
import pickle
with open('dot.pickle', 'wb') as f:
    pickle.dump(dot1, f)
    
with open('labels.pickle', 'wb') as f:
    pickle.dump(labels1, f)   
    
    
    
    
    
# with open('dot.pickle', 'rb') as f:
#     x = pickle.load(f) 
    
    
    
    
    
    
    
    
    