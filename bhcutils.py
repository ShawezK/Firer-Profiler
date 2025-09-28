import cv2

import numpy as np
import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array


global ROI_pts

def ROI_sel(img,sel):
    #ret,frame=cap.read()

    if sel == True :
        fromCenter = False
        r = cv2.selectROI(img, fromCenter)
        cv2.destroyAllWindows()
        ROI_pts = r
        img_crop = img[int(r[1]):int(r[1]+r[3]), int(r[0]):int(r[0]+r[2])]

    return img_crop,ROI_pts


def Get_Tfm (image):
    global img
    global pointIndex
    global pts
    rows, col, ch = image.shape
    ASPECT_RATIO = (rows+100,col)
    pts = [(0,0),(0,0),(0,0),(0,0)]
    pointIndex = 0
    img = image
    pts2 = np.float32([[0,0],[ASPECT_RATIO[1],0],[0,ASPECT_RATIO[0]],[ASPECT_RATIO[1],ASPECT_RATIO[0]]])
    # mouse callback function
    def draw_circle(event,x,y,flags,param):
        global pts
        global img
        global pointIndex

        if event == cv2.EVENT_LBUTTONDBLCLK:
            cv2.circle(img,(x,y),0,(0,0,255),5)
            pts[pointIndex] = (x,y)
            pointIndex = pointIndex + 1
    
    def selectFourPoints():
        global img
        global pointIndex
    
        print ("Please select 4 points, by double clicking on each of them in the order: \n\
        top left, top right, bottom left, bottom right.")
    
        while(pointIndex != 4):
            cv2.namedWindow('Select 4 Pts for Perspective Correction',cv2.WINDOW_NORMAL)
            cv2.imshow('Select 4 Pts for Perspective Correction',img)
            key = cv2.waitKey(20) & 0xFF
            if key == 27:
                return False
    
        return True
    # Create a black image, a window and bind the function to window
    # img = np.zeros((512,512,3), np.uint8)
    
    cv2.namedWindow('image',cv2.WINDOW_NORMAL)
    cv2.imshow('image',img)
    cv2.setMouseCallback('image',draw_circle)
    
    while(1):
        if(selectFourPoints()):
    
            # The four points of the A4 paper in the image
            pts1 = np.float32([\
                [pts[0][0],pts[0][1]],\
                [pts[1][0],pts[1][1]],\
                [pts[2][0],pts[2][1]],\
                [pts[3][0],pts[3][1]] ])
            print(pts1)
    
            M = cv2.getPerspectiveTransform(pts1,pts2)
            print(M)
    
        else:
            print ("Exit")

        break
        # cv2.imshow('image',img)
        # if cv2.waitKey(20) & 0xFF == 27:
        #     break
    cv2.destroyAllWindows()
    return M

def remove_bkgr(image,BLUR,CANNY_THRESH_1,CANNY_THRESH_2,MASK_DILATE_ITER,MASK_ERODE_ITER):
    #== Parameters           
    BLUR = BLUR
    CANNY_THRESH_1 = CANNY_THRESH_1
    CANNY_THRESH_2 = CANNY_THRESH_2
    MASK_DILATE_ITER = MASK_DILATE_ITER
    MASK_ERODE_ITER = MASK_ERODE_ITER
    MASK_COLOR = (0.0,0.0,0.0) # In BGR format
    
    
    #-- Read image
    img = image
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    #-- Edge detection 
    edges = cv2.Canny(gray, CANNY_THRESH_1, CANNY_THRESH_2)
    edges = cv2.dilate(edges, None)
    edges = cv2.erode(edges, None)
    
    #-- Find contours in edges, sort by area 
    contour_info = []

    contours,_ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    for c in contours:
        contour_info.append((
            c,
            cv2.isContourConvex(c),
            cv2.contourArea(c),
        ))
    contour_info = sorted(contour_info, key=lambda c: c[2], reverse=True)
    max_contour = contour_info[0]
    
    #-- Create empty mask, draw filled polygon on it corresponding to largest contour ----
    # Mask is black, polygon is white
    mask = np.zeros(edges.shape)
    for c in contour_info:
        cv2.fillConvexPoly(mask, c[0], (255))
    
    #-- Smooth mask, then blur it
    mask = cv2.dilate(mask, None, iterations=MASK_DILATE_ITER)
    mask = cv2.erode(mask, None, iterations=MASK_ERODE_ITER)
    mask = cv2.GaussianBlur(mask, (BLUR, BLUR), 0)
    mask_stack = np.dstack([mask]*3)    # Create 3-channel alpha mask
    
    #-- Blend masked img into MASK_COLOR background
    mask_stack  = mask_stack.astype('float32') / 255.0         
    img         = img.astype('float32') / 255.0    
    masked = (mask_stack * img) + ((1-mask_stack) * MASK_COLOR)  
    masked = (masked * 255).astype('uint8')

    return masked

def hit_detector(frames):
    stream = frames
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
    
    i = 1
    j=1
    size = 10
    sps_nn_model = tf.keras.models.load_model('i:/BHC_proj_final/bhc_final/model/bhc_res50.model')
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
    return(frame_f,Bullet_Count)