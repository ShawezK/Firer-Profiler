"""
Created on Mon Jul 27 18:55:57 2020

@author: Shz
"""
# USAGE
# python _main.py --invid tes_2.mp4 --roi True --persp True --bg True
# python _main.py --stream True --instream  rtsp://admin:admin123@192.168.1.104:554/cam/realmonitor?channel=1&subtype=1 --roi True --persp True --bg False
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import bhcutils
import argparse
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# construct the argument parse and parse the arguments
ap = argparse.ArgumentParser()
ap.add_argument("-v", "--stream", type = bool ,default=False,
	help="path to input video file")
ap.add_argument("-i", "--invid", required=False,
	help="path to input video file")
ap.add_argument("-s", "--instream", default=0,
	help="input camera feed")
ap.add_argument("-r", "--roi", type = bool, default=False,
	help="Manually select ROI")
ap.add_argument("-p", "--persp", type = bool, default=False,
	help="Manually correct perspective")
ap.add_argument("-bg", "--bg", type = bool, default=False,
	help="Want to remove back ground")
ap.add_argument("-o", "--out", type = str , required=True,
	help="Output Stream Numpy")
args = vars(ap.parse_args())


if args["stream"]== True:
    cap = cv2.VideoCapture(args["instream"])
else:
    cap = cv2.VideoCapture(args["invid"])


#cap = cv2.VideoCapture('H:/Old Data/usb_backup/sps_pkg - Copy/tes_2.mp4')
print(cap.get(5))
cap.set(5,5)
print(cap.get(5))
ret,frame=cap.read()

h,w,_ = frame.shape



if args["roi"] == True:
    fromCenter = False
    cv2.namedWindow('Select ROI',cv2.WINDOW_NORMAL)
    r = cv2.selectROI(frame, fromCenter)
    print(r) ## To be active for manual ROI selection
    cv2.destroyAllWindows()
else:
    r = (243, 63, 166, 427)

cropped = frame[int(r[1]):int(r[1]+r[3]), int(r[0]):int(r[0]+r[2])]
Ht, Wd, Ch = cropped.shape
if args["persp"] == True:
    t = bhcutils.Get_Tfm(cropped)
    print(t)
else:
    t = np.array([[ 1.53120954e+00 , 1.33314263e-01, -6.66418958e+01],[ -8.00778334e-02,  1.74569677e+00, -7.03083377e+00],
     [ 2.39691647e-06 , 8.25811659e-04 , 1.00000000e+00]],dtype=float)

#fourcc = cv2.VideoWriter_fourcc(*'X264')
#out = cv2.VideoWriter('outputs/vid_'+ args["out"] + '.avi',fourcc, 5.0, (Ht+100,Wd))

stream = []
while True:
# if frame is read correctly ret is True
    ret,frame=cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    cropped_img = frame[int(r[1]):int(r[1]+r[3]), int(r[0]):int(r[0]+r[2])]
    H, W, Ch = cropped_img.shape
    persp_img = cv2.warpPerspective(cropped_img,t,(W,H + 100))
    if args["bg"] == True:
        bk_gr_rem = bhcutils.remove_bkgr(persp_img,21,10,150,10,10)
        disp = bk_gr_rem
    else:
        disp = persp_img
    stream.append(persp_img)
    cv2.namedWindow('Final Stream',cv2.WINDOW_NORMAL)
    cv2.imshow("Final Stream",disp)
    #out.write(disp)
    key = cv2.waitKey(10) & 0xFF
    if key == 27:
        break

frame_count = len(stream)
frame_i = stream[0]
frame_f = stream[frame_count-2]
grayA = cv2.cvtColor(frame_i, cv2.COLOR_BGR2GRAY)
grayB = cv2.cvtColor(frame_f, cv2.COLOR_BGR2GRAY)
diff = cv2.subtract(grayA, grayB)
    
thresh = cv2.threshold(diff, 0, 255,cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
kernel = np.ones((2,2),np.uint8)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
cv2.imshow("Opening",opening)
cv2.waitKey(0)
cnts, hier = cv2.findContours(opening.copy(), cv2.RETR_EXTERNAL,	cv2.CHAIN_APPROX_SIMPLE)
contours, hierarchy = cv2.findContours(opening.copy(), cv2.RETR_LIST , cv2.CHAIN_APPROX_SIMPLE )
print (len(cnts))
print (len(contours))
size = 10
sps_nn_model = tf.keras.models.load_model('C:/Users/wrath/covered_range/bhc_res50.model')
suspects = []
suspect_loc = []

for contour in contours:
    if 15 <= cv2.arcLength(contour, True) <= 30 :
        (x,y),rad = cv2.minEnclosingCircle(contour)
        center = (int(x),int(y))
        suspect= frame_f[center[1] - size :center[1]+size,center[0]-size:center[0]+size]
        suspect = cv2.resize(suspect, (32,32))       
        suspect = img_to_array(suspect)
        suspect= preprocess_input(suspect)
        suspects.append(suspect)
        suspect_loc.append((x,y,int(rad)))

suspects = np.array(suspects, dtype="float32")
result = sps_nn_model.predict(suspects)
q = 0
Bullet_Count = 0
thresh = float(0.8)
for r in result:
    if r[0] > thresh:
        Bullet_Count +=1
        center = (int(suspect_loc[q][0]),int(suspect_loc[q][1]))
        radius = suspect_loc[q][2]
        cv2.circle(frame_f ,center,radius,(0,0,255),2)
        position = (center[0] - 20, center[1] + 10)
        text_color = (0, 0, 255)
        cv2.putText(frame_f, str(Bullet_Count), position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
        q+=1
cv2.imshow(frame_f)
cv2.waitKey(0)
#np.save('outputs/stream_'+ args["out"]+'.npy',stream)
cv2.destroyAllWindows()
#out.release()
cap.release()