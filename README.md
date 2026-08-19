# IoT Autonomous Monitoring Robot

A low-cost IoT-based autonomous monitoring system designed for educational institutions. The project combines face recognition, attendance management, live monitoring, and automated alerts to support security and monitoring activities.

## Features

- Face recognition and identification
- Attendance management
- Face data capture and training
- Live monitoring
- Student and teacher recognition
- Web-based monitoring interface
- Attendance record management
- ESP32-based integration
- Automated monitoring and alert capabilities

## Technologies Used

- Python
- Flask
- OpenCV
- HTML
- CSS
- ESP32
- Face Recognition
- Computer Vision

## Project Structure

iot-autonomous-monitoring-robot/
├── static/
│   └── style.css
├── templates/
│   ├── add_person.html
│   ├── index.html
│   └── records.html
├── app.py
├── capture_faces.py
├── recognize.py
├── train_model.py
└── esp32.txt

## Description of Files

### app.py
Main Flask application responsible for the web-based monitoring interface.

### capture_faces.py
Used to capture face images for the recognition system.

### train_model.py
Used to train the face recognition model using captured face data.

### recognize.py
Handles face recognition and identification.

### esp32.txt
Contains the ESP32-related code used for the IoT component of the project.

### templates/
Contains the HTML pages used for the web interface.

### static/
Contains the CSS used to style the web interface.

## How It Works

1. Face data is captured using the face capture module.
2. The captured data is used to train the recognition model.
3. The recognition module identifies registered individuals.
4. Attendance information can be managed through the web interface.
5. The Flask application provides the monitoring interface.
6. ESP32 integration supports the IoT component of the system.

## Project Objective

The objective of this project is to develop a cost-effective monitoring solution for educational institutions by combining IoT, computer vision, and face recognition technologies.

## Future Enhancements

- Real-time SMS and email notifications
- Cloud-based attendance storage
- Mobile monitoring application
- Improved face recognition accuracy
- Autonomous robot navigation
- Real-time IoT dashboard
- Enhanced security monitoring

## Demo

## Demo

[Watch the Project Demonstration](https://drive.google.com/file/d/10jL6-K54xw8-EI5KF8d-MWXCnuFLfpN2/view?usp=drivesdk)

## Author

**Simran Maryam Sultana**

Computer Science | Software Development | AI & IoT
