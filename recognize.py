import cv2
import csv
import os
from datetime import datetime

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.read("trainer/face_trainer.yml")

faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

font = cv2.FONT_HERSHEY_SIMPLEX

# LOAD LABELS
labels = {}

with open("trainer/labels.txt", "r") as f:

    for line in f:

        id_, name = line.strip().split(",")

        labels[int(id_)] = name

cam = cv2.VideoCapture(0)

attendance_marked = set()

while True:

    ret, img = cam.read()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        id_, confidence = recognizer.predict(
            gray[y:y+h, x:x+w]
        )

        if confidence < 70:

            name = labels[id_]

            confidence_text = f"{round(100-confidence)}%"

            # MARK ATTENDANCE
            if name not in attendance_marked:

                now = datetime.now()

                date = now.strftime("%d-%m-%Y")
                time = now.strftime("%H:%M:%S")

                if not os.path.exists("attendance"):
                    os.makedirs("attendance")

                with open(
                    "attendance/attendance.csv",
                    "a",
                    newline=""
                ) as f:

                    writer = csv.writer(f)

                    writer.writerow([
                        name,
                        date,
                        time
                    ])

                attendance_marked.add(name)

                print(f"Attendance Marked: {name}")

        else:

            name = "Unknown"

            confidence_text = "0%"

        cv2.rectangle(
            img,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
        )

        cv2.putText(
            img,
            str(name),
            (x+5,y-5),
            font,
            1,
            (255,255,255),
            2
        )

        cv2.putText(
            img,
            confidence_text,
            (x+5,y+h-5),
            font,
            1,
            (255,255,0),
            1
        )

    cv2.imshow("Face Recognition Attendance", img)

    key = cv2.waitKey(10)

    if key == 27:
        break

cam.release()
cv2.destroyAllWindows()