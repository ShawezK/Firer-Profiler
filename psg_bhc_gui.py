import PySimpleGUI as sg                                        # Python GUI designing library    
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import matplotlib.pyplot as plt
import math
import queue
import threading
import time
import cv2
import bhcutils


def main():
    cam_port1 = "rtsp://admin:admin123@192.168.1.104:554/cam/realmonitor?channel=1&subtype=1"
    cam_port3 = "rtsp://admin:admin123@192.168.1.102:554/cam/realmonitor?channel=1&subtype=1"
    stream1 = []
    stream3 = []
    window1,window2 = gui()
    Ev_Loop1(window1,window2)
    Ev_Loop2(window2,window1,cam_port1,cam_port3,stream1,stream3)


def gui():
    sg.theme('DarkTanBlue')

    layout1 = [  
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

    banner = cv2.imread('i:/BHC_proj_final/bhc_final/bhc_ui/BHC_Banner2.png')
    banner = cv2.resize(banner,(1300,50), interpolation = cv2.INTER_AREA)
    banner_bytes = cv2.imencode('.png', banner)[1].tobytes()

    img = cv2.imread('i:/BHC_proj_final/bhc_final/inputs/persp_1.jpg')
    img = cv2.resize(img,(300,610), interpolation = cv2.INTER_AREA)
    cam_1_bytes = cv2.imencode('.png', img)[1].tobytes()
    cam_2_bytes = cv2.imencode('.png', img)[1].tobytes()
    cam_3_bytes = cv2.imencode('.png', img)[1].tobytes()
    cam_4_bytes = cv2.imencode('.png', img)[1].tobytes()

    layout2 = [ [sg.Image(data=banner_bytes)],            
                    [sg.Frame(layout=[
                        [sg.Text('',key='_NAME1DISP_', size=(13, 1), justification='center', font=("Helvetica",25))],
                        [sg.Image(data=cam_1_bytes, key='_IMAGE1_')],
                        [sg.Button('Start'), sg.Button('End')]]
                        ,title='TGT 1',title_color='white', relief=sg.RELIEF_SUNKEN),
                        sg.Frame(layout=[
                        [sg.Text('',key='_NAME2DISP_', size=(13, 1), justification='center', font=("Helvetica",25))],
                        [sg.Image(data=cam_1_bytes, key='_IMAGE2_')],
                        [sg.Button('Start'), sg.Button('End')]]
                        ,title='TGT 2',title_color='white', relief=sg.RELIEF_SUNKEN),
                        sg.Frame(layout=[
                        [sg.Text('',key='_NAME3DISP_', size=(13, 1), justification='center', font=("Helvetica",25))],
                        [sg.Image(data=cam_1_bytes, key='_IMAGE3_')],
                        [sg.Button('Start'), sg.Button('End')]]
                        ,title='TGT 3',title_color='white', relief=sg.RELIEF_SUNKEN),
                        sg.Frame(layout=[
                        [sg.Text('',key='_NAME4DISP_', size=(13, 1), justification='center', font=("Helvetica",25))],
                        [sg.Image(data=cam_1_bytes, key='_IMAGE4_')],
                        [sg.Button('Start'), sg.Button('End')]]
                        ,title='TGT 4',title_color='white', relief=sg.RELIEF_SUNKEN)
                        ]]
    window2 = sg.Window('Bullet Hit Counting System', layout2, finalize =True, no_titlebar=True,  grab_anywhere=True, resizable=False)
    window2.Hide()
    return (window1,window2)

def Ev_Loop1(window1,window2):
    window2_active = False
    while True:
        event,val = window1.read()
        if event == 'Continue' :
            window2['_NAME1DISP_'].update(val['-NAME1-'])
            window2_active = True
            window1.close()
            window2.UnHide()                   
        if event is None or val == 'Exit':
            window1.Close()
            break

def Ev_Loop2(window2,window1,cam_port1,cam_port3,stream1,stream3):
    window2_active = True
    if window2_active :             
            
        while True:
            event2,val2 = window2.read()
                
            if event2 == 'Start':
                r1 = (243, 63, 166, 427)
                t1 = np.array([[ 1.53120954e+00 , 1.33314263e-01, -6.66418958e+01],[ -8.00778334e-02,  1.74569677e+00, -7.03083377e+00],
                [ 2.39691647e-06 , 8.25811659e-04 , 1.00000000e+00]],dtype=float)
                r3 = (301, 48, 176, 422)
                t3 = np.array([[ 1.62420835e+00 , 9.48141932e-02, -6.77303128e+01],[ -6.29047477e-02,  1.69842819e+00, -1.78020436e+01],
                [ -8.35696338e-05 , 7.05003189e-04 , 1.00000000e+00]],dtype=float)
                cap1 = cv2.VideoCapture(cam_port1)
                cap3 = cv2.VideoCapture(cam_port3)
                    # if frame is read correctly ret is True
                ret1,frame1=cap1.read()
                ret3,frame3=cap3.read()

                while cap1.isOpened() or cap3.isOpened:
                    event2,val2 = window2.read(timeout=20)
                    if not ret1 and ret3:
                        print("Can't receive frame (stream end?). Exiting ...")
                        break
                    
                    cropped_img1 = frame1[int(r1[1]):int(r1[1]+r1[3]), int(r1[0]):int(r1[0]+r1[2])]
                    cropped_img3 = frame3[int(r3[1]):int(r3[1]+r3[3]), int(r3[0]):int(r3[0]+r3[2])]
                    H, W, Ch = cropped_img1.shape
                    persp_img1 = cv2.warpPerspective(cropped_img1,t1,(W,H + 100))
                    
                    H, W, Ch = cropped_img1.shape
                    persp_img3 = cv2.warpPerspective(cropped_img3,t3,(W,H + 100))

                    stream1.append(persp_img1)
                    stream3.append(persp_img3)
                    disp1 = cv2.resize(persp_img1,(300,610), interpolation = cv2.INTER_AREA)
                    disp3 = cv2.resize(persp_img3,(300,610), interpolation = cv2.INTER_AREA)
                    ret1,frame1=cap1.read()
                    ret3,frame3=cap3.read()
                    
                    cam_1_bytes = cv2.imencode('.png', disp1)[1].tobytes()
                    cam_3_bytes = cv2.imencode('.png', disp3)[1].tobytes()
                    window2.FindElement('_IMAGE1_').update(data = cam_1_bytes)
                    window2.FindElement('_IMAGE2_').update(data = cam_1_bytes)
                    window2.FindElement('_IMAGE3_').update(data = cam_3_bytes)
                    window2.FindElement('_IMAGE4_').update(data = cam_1_bytes) 
                 
                    if event2 is None or event2 == 'End':
                        cap1.release()
                        result_img, hits = bhcutils.hit_detector(stream)
                        cam_1_bytes = cv2.imencode('.png', result_img)[1].tobytes()
                        window2.FindElement('_IMAGE1_').update(data = cam_1_bytes)
                        window2_active = True
                        
                        #window2.close()
                        break
            if event2 is None or event2 == 'End':
                        window2_active = False
                        cap1.release()
                        cap3.release()
                        window2.close()
                        break


main()