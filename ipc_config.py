import cv2
import matplotlib.pyplot as plt

cap_tgt_1 = cv2.VideoCapture("rtsp://admin:admin123@192.168.1.104:554/cam/realmonitor?channel=1&subtype=1")
cap_tgt_3 = cv2.VideoCapture("rtsp://admin:admin123@192.168.1.102:554/cam/realmonitor?channel=1&subtype=1")
cap_tgt_4 = cv2.VideoCapture("rtsp://admin:admin123@192.168.1.108:554/cam/realmonitor?channel=1&subtype=1")

while True:
    ret,Tgt_1 = cap_tgt_1.read()
    crop_tgt_1 = Tgt_1[50:450,250:400]
    cv2.imshow("Tgt_1",Tgt_1)
    ret,Tgt_3 = cap_tgt_3.read()
    crop_tgt_3 = Tgt_3[25:420,300:450]
    cv2.imshow("Tgt_3",Tgt_3)
    ret,Tgt_4 = cap_tgt_4.read()
    crop_tgt_4 = Tgt_4[110:510,300:450]
    cv2.imshow("Tgt_4",Tgt_4)
    # plt.subplot(121),plt.imshow(Tgt_4),plt.title('Input')
    # plt.subplot(122),plt.imshow(crop_tgt_4),plt.title('Output')
    # plt.show()
    

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap_tgt_1.release()
cap_tgt_3.release()
cap_tgt_4.release()
   
cv2.destroyAllWindows()