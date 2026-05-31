import cv2
import dlib

detector=dlib.get_frontal_face_detector()
cap=cv2.VideoCapture(0)

while True:
    ret,frame=cap.read()

    if not ret:
       break
    #Covert the color
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    #detect the face
    faces=detector(gray)
     #rectangular box for face
    for face in faces:
        x1=face.left()

        y1=face.top()
        x2=face.right()
        y2=face.bottom()
        cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)
        cv2.imshow("HOG and SVM based Face Detection",frame)

        if cv2.waitKey(1) &0xFF==ord('q'):
            break
cap.release()
cv2.destroyAllWindows()
