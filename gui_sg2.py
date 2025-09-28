import PySimpleGUI as sg                                        # Python GUI designing library    
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import matplotlib.pyplot as plt
import math
import queue
import threading
import time
import cv2


sg.theme('DarkTanBlue')

layout1 = [  #[sg.Image(data=banner_bytes)],
                     [sg.Text('WELCOME TO 25 M SA RANGE', size=(30, 1), justification='center', font=("Helvetica", 25), relief=sg.RELIEF_RIDGE)],
                	 [sg.Text("Please enter the Category & Name of 1st Firer:", size=(40, 1)),sg.InputCombo(('Sldr','NCO','JCO','Offr'), key = '-CAT1-',size=(5, 1)),
                     sg.Input('', key='-NAME1-', size=(30, 1))],
                     [sg.Text("Please enter the Category & Name of 2nd Firer:", size=(40, 1)),sg.InputCombo(('Sldr','NCO','JCO','Offr'), key = '-CAT2-',size=(5, 1)),
                     sg.Input('', key='-NAME2-', size=(30, 1))],
                     [sg.Text("Please enter the Category & Name of 3rd Firer:", size=(40, 1)),sg.InputCombo(('Sldr','NCO','JCO','Offr'), key = '-CAT3-',size=(5, 1)),
                     sg.Input('', key='-NAME3-', size=(30, 1))],
                     [sg.Text("Please enter the Category & Name of 4th Firer:", size=(40, 1)),sg.InputCombo(('Sldr','NCO','JCO','Offr'), key = '-CAT4-',size=(5, 1)),
                     sg.Input('', key='-NAME4-', size=(30, 1))],
                     [sg.Button('Continue'), sg.Button('Exit')]]              
window1 = sg.Window('Bullet Hit Counting System', layout1, finalize =True ,default_element_size=(20, 1),  grab_anywhere=True, resizable=False)

event,val = window1.read()
if event == 'Continue' :
    name = val['-NAME1-']
    window1.close()                   
if event is None or val == 'Exit':
    window1.Close()
    exit()

banner = cv2.imread('C:/Users/wrath/Desktop/BHC_proj_final/bhc_final/bhc_ui/BHC_Banner2.png')
banner = cv2.resize(banner,(1350,70), interpolation = cv2.INTER_AREA)
banner_bytes = cv2.imencode('.png', banner)[1].tobytes()

cam_port = 'C:/Users/wrath/Desktop/BHC_proj_final/bhc_final/inputs/Cvtd_Fire_vids/tgt1_cal.avi'
stream = []

r = (682, 206, 431, 748)
t = np.array([[ 1.48396,0.147587,-126.431],[ -0.0256958,1.4955,-0.806849],
                                    [ 2.17752e-06,0.00040304,1]],dtype=float)
cap = cv2.VideoCapture(cam_port)
    # if frame is read correctly ret is True
ret,frame=cap.read()

cropped_img = frame[int(r[1]):int(r[1]+r[3]), int(r[0]):int(r[0]+r[2])]
H, W, Ch = cropped_img.shape
persp_img = cv2.warpPerspective(cropped_img,t,(W,H + 100))
cam_1_bytes = cv2.imencode('.png', persp_img)[1].tobytes()
cam_2_bytes = cv2.imencode('.png', persp_img)[1].tobytes()

col1_layout = [ [sg.Text('Good Luck', size=(30, 1), justification='center', font=("Helvetica",30),relief=sg.RELIEF_RIDGE)],
                    [sg.Text('Sir!', size=(25, 1)), sg.Text('', key='_NAME1DISP_')],
                    [sg.Frame(layout=[
                        [sg.Image(data=cam_1_bytes, key='_IMAGE1_')],
                        [sg.Button('Start'), sg.Button('End')]]
                        ,title='TGT 1 DISPLAY',title_color='black', relief=sg.RELIEF_SUNKEN,tooltip='Camera Display')]]
col1 = sg.Column(col1_layout, element_justification='center')

col2_layout = [ [sg.Text('Good Luck', size=(30, 1), justification='center', font=("Helvetica",30),relief=sg.RELIEF_RIDGE)],
                    [sg.Text('Sir!', size=(25, 1)), sg.Text('', key='_NAME2DISP_')],
                    [sg.Frame(layout=[
                        [sg.Image(data=cam_2_bytes, key='_IMAGE2_')],
                        [sg.Button('Start'), sg.Button('End')]]
                        ,title='TGT 2 DISPLAY',title_color='black', relief=sg.RELIEF_SUNKEN
                        )]]
col2 = sg.Column(col1_layout, element_justification='center')

layout2 = [[sg.Image(data=banner_bytes)],
            [col1, col2],
            [sg.Button('Exit')]]

print(layout2)

window2 = sg.Window('Bullet Hit Counting System', layout2, finalize =True, no_titlebar=True,  grab_anywhere=True, resizable=False)
event2,val2 = window2.read()              
if event2 == 'Start':
    
    while cap.isOpened():
        event2,val2 = window2.read(timeout=20)
        if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break

        if event2 is None or event2 == 'End':
            #window2_active = False
            cap.release()
            window2.close()
            break
        
        ret,frame = cap.read()
        cropped_img = frame[int(r[1]):int(r[1]+r[3]), int(r[0]):int(r[0]+r[2])]
        H, W, Ch = cropped_img.shape
        persp_img = cv2.warpPerspective(cropped_img,t,(W,H + 100))
        disp = persp_img
        stream.append(disp)
        cam_1_bytes = cv2.imencode('.png', disp)[1].tobytes()
        window2.FindElement('_IMAGE_').update(data = cam_1_bytes) 