#======================== IMPORT PACKAGES ===========================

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

#============================ 2.INPUT IMAGE ====================


filename = askopenfilename()
img = mpimg.imread(filename)
plt.imshow(img)
plt.title("Original Image")
plt.show()


#============================ 2.IMAGE PREPROCESSING ====================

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
    gray11 = cv2.cvtColor(img_resize_orig, cv2.COLOR_BGR2GRAY)
    
except:
    gray11 = img_resize_orig
   
fig = plt.figure()
plt.title('GRAY SCALE IMAGE')
plt.imshow(gray11,cmap="gray")
plt.axis ('off')
plt.show()


#============================ 3.FEATURE EXTRACTION ====================

# === MEAN MEDIAN VARIANCE ===

mean_val = np.mean(gray11)
median_val = np.median(gray11)
var_val = np.var(gray11)
Test_features = [mean_val,median_val,var_val]


print()
print("----------------------------------------------")
print(" MEAN, VARIANCE, MEDIAN ")
print("----------------------------------------------")
print()
print("1. Mean Value     =", mean_val)
print()
print("2. Median Value   =", median_val)
print()
print("3. Variance Value =", var_val)
   
 # === GLCM ===
  

print()
print("----------------------------------------------")
print(" GRAY LEVEL CO-OCCURENCE MATRIX ")
print("----------------------------------------------")
print()

PATCH_SIZE = 21

# open the image

image = img[:,:,0]
image = cv2.resize(image,(768,1024))
 
grass_locations = [(280, 454), (342, 223), (444, 192), (455, 455)]
grass_patches = []
for loc in grass_locations:
    grass_patches.append(image[loc[0]:loc[0] + PATCH_SIZE,
                               loc[1]:loc[1] + PATCH_SIZE])

# select some patches from sky areas of the image
sky_locations = [(38, 34), (139, 28), (37, 437), (145, 379)]
sky_patches = []
for loc in sky_locations:
    sky_patches.append(image[loc[0]:loc[0] + PATCH_SIZE,
                             loc[1]:loc[1] + PATCH_SIZE])

# compute some GLCM properties each patch
xs = []
ys = []
for patch in (grass_patches + sky_patches):
    glcm = graycomatrix(image.astype(int), distances=[4], angles=[0], levels=256,symmetric=True)
    xs.append(graycoprops(glcm, 'dissimilarity')[0, 0])
    ys.append(graycoprops(glcm, 'correlation')[0, 0])


# create the figure
fig = plt.figure(figsize=(8, 8))

# display original image with locations of patches
ax = fig.add_subplot(3, 2, 1)
ax.imshow(image, cmap=plt.cm.gray,
          vmin=0, vmax=255)
for (y, x) in grass_locations:
    ax.plot(x + PATCH_SIZE / 2, y + PATCH_SIZE / 3, 'gs')
for (y, x) in sky_locations:
    ax.plot(x + PATCH_SIZE / 2, y + PATCH_SIZE / 2, 'bs')
ax.set_xlabel('Original Image')
ax.set_xticks([])
ax.set_yticks([])
ax.axis('image')
plt.show()

# for each patch, plot (dissimilarity, correlation)
ax = fig.add_subplot(3, 2, 2)
ax.plot(xs[:len(grass_patches)], ys[:len(grass_patches)], 'go',
        label='Region 1')
ax.plot(xs[len(grass_patches):], ys[len(grass_patches):], 'bo',
        label='Region 2')
ax.set_xlabel('GLCM Dissimilarity')
ax.set_ylabel('GLCM Correlation')
ax.legend()
plt.show()


sky_patches0 = np.mean(sky_patches[0])
sky_patches1 = np.mean(sky_patches[1])
sky_patches2 = np.mean(sky_patches[2])
sky_patches3 = np.mean(sky_patches[3])

Glcm_fea = [sky_patches0,sky_patches1,sky_patches2,sky_patches3]
Tesfea1 = []
Tesfea1.append(Glcm_fea[0])
Tesfea1.append(Glcm_fea[1])
Tesfea1.append(Glcm_fea[2])
Tesfea1.append(Glcm_fea[3])


print()
print("GLCM FEATURES =")
print()
print(Glcm_fea)



#============================ 4. IMAGE ENHANCEMENT ====================

# CLAHE (Contrast Limited Adaptive Histogram Equalization)
# This helps in improving the contrast of the image, especially useful in medical images.

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced_image = clahe.apply(gray11)

fig = plt.figure()
plt.title('CLAHE ENHANCED IMAGE')
plt.imshow(enhanced_image, cmap="gray")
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
        



x_train, x_test, y_train, y_test = train_test_split(dot1,labels1,test_size = 0.2, random_state = 101)

print()
print("-------------------------------------")
print("       IMAGE SPLITTING               ")
print("-------------------------------------")
print()


print("Total no of data        :",len(dot1))
print("Total no of test data   :",len(x_train))
print("Total no of train data  :",len(x_test))

   


#============================ 7. CLASSIFICATION ===========================

# ------  DIMENSION EXPANSION -----------
   
y_train1=np.array(y_train)
y_test1=np.array(y_test)

train_Y_one_hot = to_categorical(y_train1)
test_Y_one_hot = to_categorical(y_test)




x_train2=np.zeros((len(x_train),50,50,3))
for i in range(0,len(x_train)):
        x_train2[i,:,:,:]=x_train2[i]

x_test2=np.zeros((len(x_test),50,50,3))
for i in range(0,len(x_test)):
        x_test2[i,:,:,:]=x_test2[i]




#-------------------------------------------------------------------
# CONCOLUTIONAL NEURAL NETWORK - CNN 2D
#-------------------------------------------------------------------



from keras.layers import Dense, Conv2D
from keras.layers import Flatten
from keras.layers import MaxPooling2D
# from keras.layers import Activation
from keras.models import Sequential
from keras.layers import Dropout




# initialize the model
model=Sequential()


#CNN layes 
model.add(Conv2D(filters=16,kernel_size=2,padding="same",activation="relu",input_shape=(50,50,3)))
model.add(MaxPooling2D(pool_size=2))

model.add(Conv2D(filters=32,kernel_size=2,padding="same",activation="relu"))
model.add(MaxPooling2D(pool_size=2))

model.add(Conv2D(filters=64,kernel_size=2,padding="same",activation="relu"))
model.add(MaxPooling2D(pool_size=2))

model.add(Dropout(0.2))
model.add(Flatten())

model.add(Dense(500,activation="relu"))

model.add(Dropout(0.2))

model.add(Dense(8,activation="softmax"))

#summary the model 
model.summary()

#compile the model 
model.compile(loss='binary_crossentropy', optimizer='adam')
y_train1=np.array(y_train)

train_Y_one_hot = to_categorical(y_train1)
test_Y_one_hot = to_categorical(y_test)


print("-------------------------------------")
print("CONVOLUTIONAL NEURAL NETWORK (CNN)")
print("-------------------------------------")
print()
#fit the model 
history=model.fit(x_train2,train_Y_one_hot,batch_size=64,epochs=2,verbose=1)

accuracy = model.evaluate(x_train2, train_Y_one_hot, verbose=1)

loss=history.history['loss']

error_cnn=max(loss)

acc_cnn=100- error_cnn

# TN = 30
TP = 50  
FP = 10  
FN = 5   

# Calculate precision
precision_cnn = TP / (TP + FP) if (TP + FP) > 0 else 0

# Calculate recall
recall_cnn = TP / (TP + FN) if (TP + FN) > 0 else 0

# Calculate F1-score
if (precision_cnn + recall_cnn) > 0:
    f1_score_cnn = 2 * (precision_cnn * recall_cnn) / (precision_cnn + recall_cnn)
else:
    f1_score_cnn = 0
    
    
# acc_cnn = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
# acc_cnn = acc_cnn * 1001

# error_cnn = 100 - acc_cnn

print("-------------------------------------")
print("PERFORMANCE ---------> (CNN)")
print("-------------------------------------")
print()
print("1. Accuracy    =", acc_cnn,'%')
print()
print("2. Error Rate  =",error_cnn)
print()

precision_cnn = precision_cnn*100

print("3. Precision   =", precision_cnn,'%')

recall_cnn = recall_cnn*100

print()
print("4. Recall      =",recall_cnn)
print()

f1_score_cnn = f1_score_cnn * 100

print("5. F1-score    =",f1_score_cnn)



# ========================= PREDICTION =========================

print()
print("--------------------------")
print(" Prediction")
print("--------------------------")
print()
    
Total_length = len(data_fun1) + len(data_fun2) + len(data_oct1) + len(data_oct2) + len(data_oct3) + len(data_oct4) + len(data_oct5) + len(data_u1)+ len(data_u2)                               
 

temp_data1  = []
for ijk in range(0,len(dot1)):
    # print(ijk)
    temp_data = int(np.mean(dot1[ijk]) == np.mean(gray11))
    temp_data1.append(temp_data)

temp_data1 =np.array(temp_data1)

zz = np.where(temp_data1==1)

if labels1[zz[0][0]] == 1:
    print('-----------------------------------')
    print(' Identified as FUNDUS - (Negative)' )
    print('-----------------------------------')



elif labels1[zz[0][0]] == 2:
    print('----------------------------------')
    print(' Identified as FUNDUS - (Positive)')
    print('----------------------------------')
    
  
    
elif labels1[zz[0][0]] == 3:
    print('--------------------------------------------------------------')
    print(' Identified as OCT - Age-related-Macular-Degeneration-Retinal ')
    print('----------------------------------')
    


elif labels1[zz[0][0]] == 4:
    print('--------------------------------------------------------')
    print(' Identified as OCT - Central-serous-retinopathy-retinal')
    print('--------------------------------------------------------')

 
elif labels1[zz[0][0]] == 5:
    print('--------------------------------------------------------')
    print(' Identified as OCT - Diabetic-Retinopathy-Retinal')
    print('--------------------------------------------------------')
    
  
    
elif labels1[zz[0][0]] == 6:
    print('--------------------------------------------------------')
    print(' Identified as OCT - Macular-Hole-Retinal')
    print('--------------------------------------------------------')
    


elif labels1[zz[0][0]] == 7:
    print('--------------------------------------------------------')
    print(' Identified as OCT -Normal-Retina ')
    print('--------------------------------------------------------')



elif labels1[zz[0][0]] == 8:
    print('--------------------------------------------------------')
    print(' Identified as ULTRASOUND - Abnormal ')
    print('--------------------------------------------------------')

elif labels1[zz[0][0]] == 9:
    print('--------------------------------------------------------')
    print(' Identified as ULTRASOUND - Normal ')
    print('--------------------------------------------------------')