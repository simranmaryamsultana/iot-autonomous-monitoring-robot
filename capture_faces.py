import cv2
import os

cam = cv2.VideoCapture(0)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

role = input("Enter Role (students/teachers): ").strip()

name = input("Enter Name: ").strip()

path = f"dataset/{role}/{name}"

if not os.path.exists(path):
    os.makedirs(path)

count = 0

while True:

    ret, img = cam.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(100,100)
    )

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(
            face,
            (200,200)
        )

        count += 1

        cv2.imwrite(
            f"{path}/{count}.jpg",
            face
        )

        cv2.rectangle(
            img,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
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
        "Capture Faces",
        img
    )

    key = cv2.waitKey(100)

    if key == 27:
        break

    elif count >= 50:
        break

cam.release()

cv2.destroyAllWindows()

print("Face Capture Completed")