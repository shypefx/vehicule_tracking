import cv2
import sys

# The URL for the iVCam stream.
# This typically uses port 8080 and the path /video.
# If this doesn't work, please check the iVCam app for the correct URL.
url = "http://192.168.1.168:8080/video"

# Create a VideoCapture object to connect to the stream.
cap = cv2.VideoCapture(url)

# Check if the connection was successful.
if not cap.isOpened():
    print(f"Error: Could not open video stream at {url}")
    sys.exit()

# Loop to continuously get frames from the stream.
while True:
    # Read a frame from the video stream.
    ret, frame = cap.read()

    # If a frame was successfully read (ret is True).
    if ret:
        # Display the frame in a window named 'iVCam Stream'.
        cv2.imshow('iVCam Stream', frame)
    else:
        print("Error: Can't receive frame (stream end?). Exiting ...")
        break

    # Wait for 1 millisecond and check if the 'q' key is pressed to exit.
    if cv2.waitKey(1) == ord('q'):
        break

# Release the VideoCapture object and close all OpenCV windows.
cap.release()
cv2.destroyAllWindows()
