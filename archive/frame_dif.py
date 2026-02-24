# import the necessary packages
from skimage.measure import compare_ssim
# import argparse
import imutils
import cv2
import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# # construct the argument parse and parse the arguments
# ap = argparse.ArgumentParser()
# ap.add_argument("-f", "--first", required=True,
# 	help="first input image")
# ap.add_argument("-s", "--second", required=True,
# 	help="second")
# args = vars(ap.parse_args())
# load the two input images
img_pre = cv2.imread("H:/Old Data/usb_backup/sps_pkg - Copy/prefire.jpg")
img_pre_2 = img_pre[70:750,900:1300]
img_post = cv2.imread("H:/Old Data/usb_backup/sps_pkg - Copy/postfire.jpg")
img_post_2 = img_post[70:750,900:1300]

# convert the images to grayscale
grayA = cv2.cvtColor(img_pre_2, cv2.COLOR_BGR2GRAY)
grayB = cv2.cvtColor(img_post_2, cv2.COLOR_BGR2GRAY)
# compute the Structural Similarity Index (SSIM) between the two
# images, ensuring that the difference image is returned
(score, diff) = compare_ssim(grayA, grayB, full=True)
diff = (diff * 255).astype("uint8")
diff = cv2.subtract(grayA, grayB)
#print("SSIM: {}".format(score))
# threshold the difference image, followed by finding contours to
# obtain the regions of the two input images that differ
result = cv2.threshold(diff, 40, 255, cv2.THRESH_BINARY)
thresh = cv2.threshold(diff, 0, 255,cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
kernel = np.ones((2,2),np.uint8)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

#############################################################################################
cnts, hier = cv2.findContours(opening.copy(), cv2.RETR_EXTERNAL,	cv2.CHAIN_APPROX_SIMPLE)
contours, hierarchy = cv2.findContours(opening.copy(), cv2.RETR_LIST , cv2.CHAIN_APPROX_SIMPLE )
# loop over the contours
print (len(cnts))
print (len(contours))
Bullet_Hits = 0
i = 1
j=1
size = 10
sps_nn_model = tf.keras.models.load_model('C:/Users/wrath/covered_range/bhc_res50.model')
suspects = []
suspect_loc = []
for contour in contours:
    if 15 <= cv2.arcLength(contour, True) <= 30 :
        (x,y),rad = cv2.minEnclosingCircle(contour)
        center = (int(x),int(y))
        suspect= img_post_2[center[1] - size :center[1]+size,center[0]-size:center[0]+size]
        #cv2.imwrite('suspect_{}.jpg'.format(j), suspect)
        # j = j+1
        suspect = cv2.resize(suspect, (32,32))
        
        suspect = img_to_array(suspect)
        suspect= preprocess_input(suspect)
        suspects.append(suspect)
        suspect_loc.append((x,y,int(rad)))
        
        #cv2.imwrite("suspect"+ str(j) + '.png',)
        radius = int(rad)
        area = cv2.contourArea(contour)
        print('Contour No.' ,i, ' = ' ,contour)
        if area > 20 and area < 50 :
            Bullet_Hits = Bullet_Hits + 1
            cv2.circle(img_post_2 ,center,radius,(0,0,255),2)
            # labelling the circles around the centers, in no particular order.
            position = (center[0] - 10, center[1] + 10)
            text_color = (0, 0, 255)
            cv2.putText(img_post_2 , str(i), position, cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 1)
            i = i + 1
        elif area >= 50 and area < 100:
            Bullet_Hits = Bullet_Hits + 2
            cv2.circle(img_post_2,center,radius,(0,0,255),2)
            # labelling the circles around the centers, in no particular order.
            position = (center[0] - 20, center[1] + 10)
            text_color = (0, 0, 255)
            cv2.putText(img_post_2, str(i), position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
            i = i + 1
            cv2.circle(img_post_2,center,radius,(0,0,255),2)
            # labelling the circles around the centers, in no particular order.
            position = (center[0] - 0, center[1] + 10)
            text_color = (0, 0, 255)
            cv2.putText(img_post_2, str(i), position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
            i = i + 1
suspects = np.array(suspects, dtype="float32")
print(suspect_loc[0][0])
result = sps_nn_model.predict(suspects)
print(result)

##################################################################################            
print ('Bullet Hits = ',Bullet_Hits)
# show the output images
#cv2.imshow("Original", img_pre_2)
cv2.imshow("Modified", img_post_2)
cv2.imshow("Opening", opening)
#cv2.imshow("CNts", img_1)
#cv2.imshow("Contours", img_2)
cv2.waitKey(0)