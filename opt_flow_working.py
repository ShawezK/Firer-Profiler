import math
import cv2
import numpy as np


video = cv2.VideoCapture('H:/Old Data/usb_backup/sps_pkg - Copy/tes_2.mp4')
previous = []
n_of_frames = 174

sum_of_frames = 0
sumsq_of_frames = 0
ret, frame = video.read()
M = np.float32([[ 1.85747738e+00, -1.09263376e-01, -1.70472719e+03],\
 [ 3.57131856e-02,  1.60709335e+00, -2.03350879e+02],\
 [-2.30752649e-05,  3.19008146e-04,  1.00000000e+00]])


while True:
   ret, frame = video.read()
   #frame = cv2.warpPerspective(frame,M,(400,816))
   if ret:
      #cropped_img = frame[92:725,920:1290]

      cropped_img = cv2.warpPerspective(frame,M,(500,893))
      gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
      gray = gray.astype('f4') # f4:Float32
      if len(previous) == n_of_frames:
         stdev_gray = np.sqrt(sumsq_of_frames / n_of_frames - np.square(sum_of_frames / n_of_frames))
         cv2.imshow('stdev_gray', stdev_gray )
         sum_of_frames -= previous[0]
         sumsq_of_frames -=np.square(previous[0])
         previous.pop(0)
      previous.append(gray)
      sum_of_frames = sum_of_frames + gray
      sumsq_of_frames = sumsq_of_frames + np.square(gray)

      cv2.imshow('Crop', cropped_img)
      cv2.imshow('frame', frame)


      key = cv2.waitKey(10) & 0xFF
      if key == 27:
         break

video.release()
cv2.destroyAllWindows()

cv2.bitwiseA