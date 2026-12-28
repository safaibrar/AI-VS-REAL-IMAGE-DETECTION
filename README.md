# 🤖 AI vs Real Image Detection System
### Deep Learning-Based Desktop Application
**BS Artificial Intelligence — Semester Project**

---

## 📋 Overview

The **AI vs Real Image Detection System** is a Python-based desktop application developed to identify whether an uploaded image is a real photograph or an AI-generated image.

The application uses a deep learning model based on MobileNetV2, implemented with TensorFlow and Keras, to analyse complete images and classify them into two categories: Real and AI Generated.

It provides an interactive graphical user interface where users can upload images, view prediction results, check classification scores, and access their previous detection history.

The project demonstrates the practical application of Artificial Intelligence, Deep Learning, and Computer Vision in detecting AI-generated visual content.

## 🎯 Project Objectives

The main objective of this project is to develop an automated image classification system that distinguishes between real photographs and AI-generated images.

The system aims to:

- Detect AI-generated and real images using deep learning.
- Analyse complete images without face cropping.
- Display prediction results with percentage scores.
- Provide a simple and user-friendly desktop interface.
- Implement user registration and login functionality.
- Maintain individual prediction histories.
- Display image detection statistics through a dashboard.
- Provide dark and light interface themes.

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | Model loading and prediction |
| MobileNetV2 | Image classification architecture |
| OpenCV | Computer vision support |
| CustomTkinter | Graphical user interface |
| Tkinter | GUI components |
| Pillow (PIL) | Image processing |
| NumPy | Numerical operations |
| JSON | Local data storage |

## ✨ Features

- 🖼️ **Image Upload** — Upload images from your computer.
- 🤖 **AI vs Real Detection** — Classify images as Real or AI Generated.
- 📊 **Prediction Scores** — Display percentage scores for both categories.
- 👤 **User Authentication** — Registration and login functionality.
- 🏠 **Interactive Dashboard** — View detection statistics and recent activity.
- 🗂️ **Prediction History** — Access previous detection results.
- 📈 **Statistics** — View total, real, and AI-generated image counts.
- 🌙 **Dark & Light Themes** — Switch between appearance modes.
- 🖥️ **Desktop Interface** — Easy-to-use graphical application.
- 🔍 **Full Image Analysis** — Analyse the complete image instead of cropping faces.

## 🧠 Deep Learning Model

The project uses a deep learning image classification model based on **MobileNetV2**.

MobileNetV2 is a convolutional neural network architecture designed for efficient image processing and classification.

The model predicts two classes:

| Class | Description |
|---|---|
| Class 0 | Real Image |
| Class 1 | AI-Generated Image |

The model produces an AI-generated prediction score, while the Real score is calculated from the remaining probability.

### 📊 Model Performance

The available model evaluation results are:

| Metric | Result |
|---|---:|
| Test Accuracy | 82.35% |
| AUC Score | 0.9131 |
| Test Loss | 0.3698 |

**Note:** These are the recorded evaluation results. Final test-set independence should be verified against the training and testing scripts.

## 📂 Dataset Description

The original dataset contains approximately 200,000 images divided into two categories.

| Category | Number of Images |
|---|---:|
| Real Images | 100,000 |
| AI-Generated Images | 100,000 |
| Total | 200,000 |

The dataset was used for developing an image classification system capable of distinguishing real photographs from AI-generated images.

*The exact training, validation, and testing split sizes will be added after verification of the final training scripts and logs.*

## 🔄 How It Works

The application follows these steps:

1. The user opens the desktop application.
2. The user registers or logs in.
3. The user selects an image from the computer.
4. The application loads and displays the image preview.
5. The image is corrected for orientation and converted into RGB format.
6. The image is resized according to the model's input requirements.
7. The processed image is passed to the trained deep learning model.
8. The model predicts whether the image is Real or AI Generated.
9. The application displays the prediction result and percentage scores.
10. The result is saved in the user's prediction history.

## 🧱 System Architecture

The application follows a modular workflow:

```text
       User Interface
             |
             ▼
      User Authentication
             |
             ▼
       Image Upload
             |
             ▼
     Image Preprocessing
             |
             ▼
    Trained Deep Learning
          Model
        (MobileNetV2)
             |
             ▼
      Image Prediction
             |
       ┌─────┴─────┐
       ▼           ▼
   Real Image   AI Generated
       |           |
       └─────┬─────┘
             |
             ▼
     Prediction Results
             |
             ▼
      History & Statistics
```

## 📁 Repository Structure

```text
AI-VS-REAL-IMAGE-DETECTION/
│
├── app.py
│
├── models/
│   └── full_50000_model.keras
│
├── AI_vs_Real_Detector_data/
│
├── requirements.txt
│
├── README.md
│
├── .gitignore
│
└── screenshots/
    ├── login.png
    ├── dashboard.png
    ├── image_detection.png
    ├── prediction_result.png
    ├── history.png
    └── settings.png
```

*The structure above is a suggested layout. Update it to match the actual files uploaded to the repository. Do not upload private user data or temporary files.*

## 💻 System Requirements

- Operating System: Windows 10 / Windows 11
- Python: Compatible version for the installed project dependencies
- RAM: Depends on model and image-processing requirements
- Storage: Sufficient space for the application and trained model
- Internet: Required for installing dependencies, not necessarily for local predictions

## 📦 Installation & Usage

### Option 1 — Clone the Repository

Open a terminal and run:

```bash
git clone https://github.com/safaibrar/AI-VS-REAL-IMAGE-DETECTION.git
```

Navigate to the project directory:

```bash
cd AI-VS-REAL-IMAGE-DETECTION
```

### Option 2 — Install Required Libraries

Install the dependencies:

```bash
pip install -r requirements.txt
```

If you do not have a requirements file yet, the main dependencies include:

```bash
pip install tensorflow customtkinter pillow numpy opencv-python
```

### Option 3 — Run the Application

Run the main Python file:

```bash
python app.py
```

**Important:** Make sure the trained model file is available at the expected path inside the `models` directory before launching the application.

## 🖼️ Application Screenshots

Add actual screenshots of your application in this section.

| Application Section | Screenshot |
|---|---|
| Login Screen | Add login.png |
| Dashboard | Add dashboard.png |
| Image Detection | Add image_detection.png |
| Prediction Result | Add prediction_result.png |
| Prediction History | Add history.png |
| Settings | Add settings.png |

## 🔐 Data Storage & Security

The application uses local JSON files to store user account information and prediction history.

Password information is stored using PBKDF2-HMAC-SHA256 password hashing with randomly generated salts instead of plain-text passwords.

Each user has a separate prediction history containing image filenames, prediction results, scores, and timestamps.

## ⚠️ Limitations

- The model may sometimes produce incorrect predictions.
- Image quality and visual characteristics may affect results.
- Newly developed AI image-generation methods may be difficult to detect.
- The system currently focuses on image classification, not video detection.
- User data is stored locally.
- Prediction scores do not guarantee that a classification is correct.

## 🔮 Future Enhancements

- Improve model performance using larger and more diverse datasets.
- Evaluate additional deep learning architectures.
- Add AI-generated video detection.
- Develop a web-based version.
- Introduce cloud-based data storage.
- Improve image processing speed.
- Add detailed visual explanations for predictions.
- Support additional image formats.

## 🎓 Academic Information

| Field | Details |
|---|---|
| Project | AI vs Real Image Detection System |
| Degree Program | BS Artificial Intelligence |
| Session | 2024–2028 |
| Department | Faculty of Computing & Engineering |
| University | University of Kotli, Azad Jammu & Kashmir |
| Course | Artificial Intelligence / Deep Learning |
| Project Type | Desktop Application |

## 👩‍💻 Developed By

**Safa Ibrar**  
BS Artificial Intelligence  
University of Kotli, Azad Jammu & Kashmir

🔗 **GitHub Repository:**  
https://github.com/safaibrar/AI-VS-REAL-IMAGE-DETECTION

---

⭐ If you find this project useful, consider giving the repository a star!

**AI vs Real Image Detection System — University of Kotli, AJK.**
