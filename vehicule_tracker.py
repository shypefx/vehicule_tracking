import cv2
from ultralytics import YOLO
import numpy as np

# Load YOLO model
model = YOLO('yolov8n.pt')

# Connect to iPhone camera (use what works for you)
cap = cv2.VideoCapture(1)  # Or iVCam URL: 'http://192.168.1.XXX:8080/video'

# Request highest quality
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)   # 4K width
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)  # 4K height
cap.set(cv2.CAP_PROP_FPS, 30)

# Get actual resolution
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"📹 Camera Resolution: {width}x{height}")

# Zoom settings (adjust these!)
ZOOM_FACTOR = 3.0  # 1.0 = no zoom, 4.0 = 4x zoom

def apply_digital_zoom(frame, zoom_factor):
    """Crop center of frame to simulate zoom"""
    h, w = frame.shape[:2]
    
    # Calculate crop dimensions
    new_w = int(w / zoom_factor)
    new_h = int(h / zoom_factor)
    
    # Calculate crop coordinates (center)
    x1 = (w - new_w) // 2
    y1 = (h - new_h) // 2
    x2 = x1 + new_w
    y2 = y1 + new_h
    
    # Crop and resize back to original size
    cropped = frame[y1:y2, x1:x2]
    zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    
    return zoomed

print("\n🎮 Controls:")
print("  [ - ] Zoom Out")
print("  [ + ] Zoom In")
print("  [ q ] Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break
    
    # Apply digital zoom
    zoomed_frame = apply_digital_zoom(frame, ZOOM_FACTOR)
    
    # Run YOLO detection
    results = model(zoomed_frame, verbose=False)
    annotated_frame = results[0].plot()
    
    # Show zoom level
    cv2.putText(annotated_frame, f"Zoom: {ZOOM_FACTOR:.1f}x", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Display
    cv2.imshow('Vehicle Detection (4x Zoom)', annotated_frame)
    
    # Keyboard controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('+') or key == ord('='):
        ZOOM_FACTOR = min(ZOOM_FACTOR + 0.5, 10.0)
        print(f"🔍 Zoom: {ZOOM_FACTOR}x")
    elif key == ord('-') or key == ord('_'):
        ZOOM_FACTOR = max(ZOOM_FACTOR - 0.5, 1.0)
        print(f"🔍 Zoom: {ZOOM_FACTOR}x")

cap.release()
cv2.destroyAllWindows()
