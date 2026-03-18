#capturing video
import cv2 as cv
import numpy as np
import time
import matplotlib.pyplot as plt
import streamlit as st
from deepface import DeepFace


cap = cv.VideoCapture(0)

st.title("Emotion Analysis")

frame_placeholder = st.empty()

stop_button_pressed = st.button('Stop')

#load cascade classifier
haar_face_cascade = cv.CascadeClassifier('G:/projects_to_learn_py/Emotion Detection/venv/Lib/site-packages/cv2/data/haarcascade_frontalface_alt.xml')

def findEmotion(img):
    result = DeepFace.analyze(img,actions=['emotion'], enforce_detection=False)
    emotions_dict = result[0]['emotion']
    most_probable_emotion = max(emotions_dict, key=emotions_dict.get)
    
    

    return most_probable_emotion

while cap.isOpened() and not stop_button_pressed:
    ret, frame = cap.read()

    if not ret:
        break
    frame = cv.flip(frame,1)

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)  #image processing

    #Detecting Faces
    faces = haar_face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    #print(f'Faces found: {len(faces)}')

    
    #drawing rectangle
    for (x,y,w,h) in faces:
        cv.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

        face_roi = frame[y:y+h, x:x+w]

        emotion = findEmotion(face_roi)
        cv.putText(frame, emotion, (x, y-10),cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)


    frame_placeholder.image(frame,channels='BGR')
    #cv.imshow('window', frame)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
