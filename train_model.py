import cv2
import os
import numpy as np
from PIL import Image

recognizer = cv2.face.LBPHFaceRecognizer_create()

dataset_path = "dataset"

faces = []
ids = []

label_map = {}

current_id = 0

# ==================================
# LOOP THROUGH STUDENTS & TEACHERS
# ==================================

for role in os.listdir(dataset_path):

    role_path = os.path.join(dataset_path, role)

    if not os.path.isdir(role_path):
        continue

    for person_name in os.listdir(role_path):

        person_folder = os.path.join(
            role_path,
            person_name
        )

        if not os.path.isdir(person_folder):
            continue

        # Save role + name
        label_map[current_id] = f"{role}:{person_name}"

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

            except Exception as e:

                print(
                    f"Skipping {image_path}: {e}"
                )

        current_id += 1

# ==================================
# TRAIN
# ==================================

if len(faces) == 0:

    print("No training images found!")

    exit()

recognizer.train(
    faces,
    np.array(ids)
)

# ==================================
# SAVE MODEL
# ==================================

if not os.path.exists("trainer"):

    os.makedirs("trainer")

recognizer.save(
    "trainer/face_trainer.yml"
)

# ==================================
# SAVE LABELS
# ==================================

with open(
    "trainer/labels.txt",
    "w"
) as f:

    for id_, name in label_map.items():

        f.write(
            f"{id_},{name}\n"
        )

print("Model Trained Successfully!")
print(f"Faces Trained: {len(faces)}")
print(f"People Trained: {len(label_map)}")