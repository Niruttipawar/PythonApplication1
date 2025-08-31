import face_recognition
import cv2
import numpy as np
import csv
from datemine import datetime

video_capture = cv2.VideoCapture(0)

nivrutti_image= face_recognition.load_image_file("faces/nivrutti.jpg")
nivrutti_encoding= face_recognition.face_encodings(nivrutti_image)[0]

krishna_image= face_recognition.load_image_file("faces/krishna.png")
krishna_encoding= face_recognition.face_encodings(krishna_image)[0]

known_face_encodings= [nivrutti_encoding, krishna_encoding]
known_face_names= ["Nivrutti", "Krishna"]
