import cv2
import numpy as np
from keras.models import load_model
import time
import matplotlib.pyplot as plt
import pyttsx3

predicted_label = ''

# Initialize text-to-speech engine
engine = pyttsx3.init()

# Load the model
model = load_model('keras_model.h5')

# CAMERA can be 0 or 1 based on the default camera of your computer.
camera = cv2.VideoCapture(0)

# Grab the labels from the labels.txt file. This will be used later.
labels = open('labels.txt', 'r').readlines()

while True:
    # Grab the webcam image.
    ret, image = camera.read()
    if not ret:
        break

    # Resize the raw image into (224-height, 224-width) pixels.
    original_image = image.copy()
    image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
    
    # Make the image a numpy array and reshape it to the model's input shape.
    image = np.asarray(image, dtype=np.float32).reshape(1, 224, 224, 3)
    # Normalize the image array
    image = (image / 127.5) - 1

    # Have the model predict what the current image is.
    probabilities = model.predict(image)

    print(list(probabilities[0]))

    for idx, prediction in enumerate(probabilities[0]):
        if prediction >= 0.99:
            predicted_label = labels[idx].strip()
            print(f"Predicted Label: {predicted_label} with Accuracy: {prediction:.2f}")

            # Draw a rectangle around the predicted object in the original image.
            start_x, start_y = 50, 50  # Placeholder coordinates
            end_x, end_y = 300, 300    # Placeholder coordinates
            
            # Draw a rectangle
            cv2.rectangle(original_image, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
            
            # Display the image with the bounding box
            cv2.putText(original_image, f"{predicted_label} ({prediction:.2f})", (start_x, start_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # Play the predicted label as audio
            engine.say(predicted_label)
            engine.runAndWait()

            # Show the updated image with the rectangle and label
            cv2.imshow('Webcam Image', original_image)

            # Plot the probability graph
            plt.figure(figsize=(8, 6))
            plt.bar(labels, probabilities[0], color='blue')
            plt.xlabel('Labels')
            plt.ylabel('Prediction Probabilities')
            plt.title('Prediction Accuracy')
            plt.xticks(rotation=90)
            plt.ylim([0, 1])
            plt.show()

            # Wait for 4 seconds before continuing
            time.sleep(4)
            break

    # Show the image in a window
    cv2.imshow('Webcam Image', original_image)

    # Listen to the keyboard for presses.
    keyboard_input = cv2.waitKey(1)
    # 27 is the ASCII for the escape key on your keyboard.
    if keyboard_input == 27:
        break

camera.release()
cv2.destroyAllWindows()
