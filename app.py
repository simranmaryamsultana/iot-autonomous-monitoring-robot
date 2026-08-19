from flask import Flask, render_template, request, redirect

import cv2
import os
import pandas as pd
import csv

from datetime import datetime

import numpy as np

from PIL import Image

import requests

# ==========================
# ESP32 IP
# ==========================

ESP32_IP = "10.224.194.19"

# ==========================
# FLASK
# ==========================

app = Flask(__name__)

# ==========================
# HOME
# ==========================

@app.route("/")
def home():

    attendance_file = "attendance/students_attendance.csv"

    if os.path.exists(attendance_file):

        data = pd.read_csv(
            attendance_file,
            names=["Name", "Date", "Time"]
        )

        records = data.to_html(
            classes='table',
            index=False
        )

    else:

        records = "No Attendance Records"

    return render_template(
        "index.html",
        records=records
    )

# ==========================
# ADD PERSON
# ==========================

@app.route("/add_person", methods=["GET", "POST"])
def add_person():

    if request.method == "POST":

        person_name = request.form["name"]

        role = request.form["role"]

        path = f"dataset/{role}/{person_name}"

        if not os.path.exists(path):

            os.makedirs(path)

        cam = cv2.VideoCapture(0)

        detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        count = 0

        while True:

            ret, img = cam.read()

            gray = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2GRAY
            )

            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=8,
                minSize=(150,150)
            )

            for (x, y, w, h) in faces:

                face = gray[y:y+h, x:x+w]

                face = cv2.equalizeHist(face)

                face = cv2.GaussianBlur(
                    face,
                    (3,3),
                    0
                )

                face = cv2.resize(
                    face,
                    (200,200)
                )

                cv2.rectangle(
                    img,
                    (x,y),
                    (x+w,y+h),
                    (0,255,0),
                    2
                )

                count += 1

                cv2.imwrite(
                    f"{path}/{count}.jpg",
                    face
                )

                cv2.putText(
                    img,
                    f"Images: {count}",
                    (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    2
                )

            cv2.imshow(
                "Capturing Faces",
                img
            )

            key = cv2.waitKey(1)

            if key == 27:
                break

            elif count >= 100:
                break

        cam.release()

        cv2.destroyAllWindows()

        return redirect("/")

    return render_template("add_person.html")

# ==========================
# TRAIN MODEL
# ==========================

@app.route("/train_model")
def train_model():

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    dataset_path = "dataset"

    faces = []

    ids = []

    label_map = {}

    current_id = 0

    for role in os.listdir(dataset_path):

        role_path = os.path.join(
            dataset_path,
            role
        )

        if not os.path.isdir(role_path):
            continue

        for person_name in os.listdir(role_path):

            label_map[current_id] = f"{role}:{person_name}"

            person_folder = os.path.join(
                role_path,
                person_name
            )

            for image_name in os.listdir(person_folder):

                image_path = os.path.join(
                    person_folder,
                    image_name
                )

                try:

                    PIL_img = Image.open(
                        image_path
                    ).convert('L')

                    img_numpy = np.array(
                        PIL_img,
                        'uint8'
                    )

                    faces.append(img_numpy)

                    ids.append(current_id)

                except:
                    pass

            current_id += 1

    recognizer.train(
        faces,
        np.array(ids)
    )

    recognizer.save(
        "trainer/face_trainer.yml"
    )

    with open(
        "trainer/labels.txt",
        "w"
    ) as f:

        for id_, name in label_map.items():

            f.write(f"{id_},{name}\n")

    return redirect("/")

# ==========================
# START ATTENDANCE
# ==========================

@app.route("/start_attendance")
def start_attendance():

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    recognizer.read(
        "trainer/face_trainer.yml"
    )

    faceCascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    labels = {}

    with open(
        "trainer/labels.txt",
        "r"
    ) as f:

        for line in f:

            id_, name = line.strip().split(",")

            labels[int(id_)] = name

    cam = cv2.VideoCapture(0)

    attendance_marked = set()

    while True:

        ret, img = cam.read()

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        faces = faceCascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=6,
            minSize=(100,100)
        )

        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]

            face = cv2.equalizeHist(face)

            face = cv2.GaussianBlur(
                face,
                (3,3),
                0
            )

            face = cv2.resize(
                face,
                (200,200)
            )

            id_, confidence = recognizer.predict(face)

            print(confidence)

            # ==========================
            # RECOGNIZED
            # ==========================

            if confidence < 50:

                full_data = labels[id_]

                role, name = full_data.split(":")

                if name not in attendance_marked:

                    now = datetime.now()

                    date = now.strftime("%d-%m-%Y")

                    time_now = now.strftime("%H:%M:%S")

                    attendance_file = f"attendance/{role}_attendance.csv"

                    with open(
                        attendance_file,
                        "a",
                        newline=""
                    ) as f:

                        writer = csv.writer(f)

                        writer.writerow([
                            name,
                            date,
                            time_now
                        ])

                    attendance_marked.add(name)

                # ==========================
                # SEND TO ESP32
                # ==========================

                if role == "students":

                    requests.get(
                        f"http://{ESP32_IP}/student",
                        params={"name": name}
                    )

                elif role == "teachers":

                    requests.get(
                        f"http://{ESP32_IP}/teacher",
                        params={"name": name}
                    )

                display_text = f"{role[:-1].capitalize()}: {name}"

                confidence_text = f"{round(100-confidence)}%"

                color = (0,255,0)

            # ==========================
            # UNKNOWN
            # ==========================

            else:

                requests.get(
                    f"http://{ESP32_IP}/unknown"
                )

                display_text = "Unknown"

                confidence_text = "No Match"

                color = (0,0,255)

            cv2.rectangle(
                img,
                (x,y),
                (x+w,y+h),
                color,
                2
            )

            cv2.putText(
                img,
                display_text,
                (x,y-15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                img,
                confidence_text,
                (x,y+h+25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        cv2.imshow(
            "AI Attendance System",
            img
        )

        key = cv2.waitKey(1)

        if key == 27:
            break

    cam.release()

    cv2.destroyAllWindows()

    return redirect("/")

# ==========================
# RECORDS
# ==========================

@app.route("/records")
def records():

    student_file = "attendance/students_attendance.csv"

    teacher_file = "attendance/teachers_attendance.csv"

    student_records = "No Student Records"

    teacher_records = "No Teacher Records"

    if os.path.exists(student_file):

        data = pd.read_csv(
            student_file,
            names=["Name", "Date", "Time"]
        )

        student_records = data.to_html(
            classes='table',
            index=False
        )

    if os.path.exists(teacher_file):

        data = pd.read_csv(
            teacher_file,
            names=["Name", "Date", "Time"]
        )

        teacher_records = data.to_html(
            classes='table',
            index=False
        )

    return render_template(
        "records.html",
        student_records=student_records,
        teacher_records=teacher_records
    )

# ==========================
# MAIN
# ==========================

if __name__ == "__main__":

    app.run(debug=True)