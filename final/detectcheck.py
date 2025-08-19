import cv2
import numpy as np
import pyttsx3
import tkinter as tk
from keras.models import load_model
from PIL import Image, ImageTk
from tkinter import Label, Button, Frame

# Initialize text-to-speech engine
engine = pyttsx3.init()

# Load model and labels
model = load_model('keras_model.h5')
labels = [label.strip() for label in open('labels.txt', 'r').readlines()]

# Skin cancer treatment recommendations
treatment_recommendations = {
    "0 Basal Cell Carcinoma Level 1": "Topical medications: Imiquimod, Fluorouracil",
    "1 Basal Cell Carcinoma Level 2": "Cryotherapy or minor surgery",
    "2 Basal Cell Carcinoma Level 3": "Mohs Surgery or Radiation Therapy",
    "3 Actinic Keratosis Level 1": "Topical creams: Fluorouracil, Diclofenac",
    "4 Actinic Keratosis Level 2": "Cryotherapy or Photodynamic Therapy",
    "5 Actinic Keratosis Level 3": "Surgical removal for severe cases",
    "6 Melanoma Level 1": "Surgical excision with safety margin",
    "7 Melanoma Level 2": "Immunotherapy or Targeted therapy",
    "8 Melanoma Level 3": "Chemotherapy and Radiation Therapy",
    "9 Squamous Cell Carcinoma Level 1": "Topical treatments or minor excision",
    "10 Squamous Cell Carcinoma Level 2": "Radiation therapy or Electrosurgery",
    "11 Squamous Cell Carcinoma Level 3": "Advanced surgery, Radiation, or Chemotherapy"
}

# GUI setup
root = tk.Tk()
root.title("Skin Cancer Detection")
root.attributes('-fullscreen', True)
root.configure(bg="#1C1C1C")

upload_frame = Frame(root, bg="#333333", padx=20, pady=20)
upload_frame.pack(pady=20)

prediction_label = Label(root, text="Prediction: ", font=("Helvetica", 20, "bold"), bg="#1C1C1C", fg="white")
prediction_label.pack(pady=10)

treatment_label = Label(root, text="", font=("Helvetica", 16), bg="#1C1C1C", fg="lightgreen", wraplength=700)
treatment_label.pack(pady=10)

display_image_label = Label(root, bg="#1C1C1C")
display_image_label.pack(pady=10)

cap = cv2.VideoCapture(0)

def show_camera():
    """Display live camera feed."""
    ret, frame = cap.read()
    if ret:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        img = img.resize((400, 300), Image.ANTIALIAS)
        imgtk = ImageTk.PhotoImage(image=img)
        display_image_label.imgtk = imgtk
        display_image_label.config(image=imgtk)
    display_image_label.after(10, show_camera)

def capture_and_predict():
    """Capture image, make prediction, and update the UI."""
    ret, frame = cap.read()
    if not ret:
        return

    image = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
    image = np.asarray(image, dtype=np.float32).reshape(1, 224, 224, 3)
    image = (image / 127.5) - 1  # Normalize
    
    probabilities = model.predict(image)[0] * 100
    predicted_label = labels[np.argmax(probabilities)]
    
    prediction_label.config(text=f"Prediction: {predicted_label} ({probabilities[np.argmax(probabilities)]:.2f}%)")
    
    engine.say(predicted_label)
    engine.runAndWait()
    
    treatment = treatment_recommendations.get(predicted_label, "Consult a dermatologist for evaluation.")
    treatment_label.config(text=f"Recommended Treatment: {treatment}")
    
    # Speak the treatment recommendation
    speak_text(f"Recommended Treatment: {treatment}")

def speak_text(text):
    """Speak out the given text using the text-to-speech engine."""
    engine.say(text)
    engine.runAndWait()

def exit_program(event=None):
    """Release camera and exit application."""
    cap.release()
    root.quit()

root.bind("<Escape>", exit_program)

# Buttons
capture_button = Button(upload_frame, text="Capture & Predict", command=capture_and_predict, 
                        font=("Helvetica", 18, "bold"), fg="white", bg="#E74C3C", padx=10, pady=5)
capture_button.pack(pady=10)

show_camera()
root.mainloop()
