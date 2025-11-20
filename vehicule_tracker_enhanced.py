import cv2
from ultralytics import YOLO
import numpy as np
from collections import defaultdict
import time
import math

# Load YOLO model
model = YOLO('yolov8n.pt')

# Connect to iPhone camera
cap = cv2.VideoCapture(1)  # Or iVCam URL: 'http://192.168.1.XXX:8080/video'

# Request highest quality
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
cap.set(cv2.CAP_PROP_FPS, 30)

# Get actual resolution
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"📹 Camera Resolution: {width}x{height}")

# Zoom and Pan settings
ZOOM_FACTOR = 4.0
PAN_X = 0.5  # 0.0 = left, 0.5 = center, 1.0 = right
PAN_Y = 0.5  # 0.0 = top, 0.5 = center, 1.0 = bottom
PAN_STEP = 0.05  # Movement speed

# Vehicle tracking
vehicle_classes = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
track_history = defaultdict(lambda: [])
vehicle_data = defaultdict(lambda: {'speeds': [], 'color': None, 'counted': False})
vehicle_count = defaultdict(int)

# Speed calculation settings
PIXELS_PER_METER = 20  # Calibration: adjust based on your setup
FPS = 30

# Line position
LINE_POSITION = 0.6

# Performance tracking
frame_count = 0
start_time = time.time()
fps = 0

def apply_digital_zoom_with_pan(frame, zoom_factor, pan_x, pan_y):
    """Crop frame with zoom and pan control"""
    h, w = frame.shape[:2]
    
    # Calculate crop dimensions
    new_w = int(w / zoom_factor)
    new_h = int(h / zoom_factor)
    
    # Calculate crop coordinates with pan
    x1 = int((w - new_w) * pan_x)
    y1 = int((h - new_h) * pan_y)
    
    # Ensure within bounds
    x1 = max(0, min(x1, w - new_w))
    y1 = max(0, min(y1, h - new_h))
    
    x2 = x1 + new_w
    y2 = y1 + new_h
    
    # Crop and resize
    cropped = frame[y1:y2, x1:x2]
    zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    
    return zoomed

def get_dominant_color(frame, box):
    """Extract dominant color from vehicle region"""
    x1, y1, x2, y2 = map(int, box)
    
    # Ensure coordinates are within frame
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    if x2 <= x1 or y2 <= y1:
        return "Unknown"
    
    # Extract vehicle region
    vehicle_region = frame[y1:y2, x1:x2]
    
    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(vehicle_region, cv2.COLOR_BGR2HSV)
    
    # Get average hue
    avg_color = cv2.mean(hsv)[:3]
    h_val = avg_color[0]
    s_val = avg_color[1]
    v_val = avg_color[2]
    
    # Color classification based on HSV
    if v_val < 50:
        return "Black"
    elif v_val > 200 and s_val < 30:
        return "White"
    elif s_val < 30:
        return "Gray"
    elif h_val < 10 or h_val > 160:
        return "Red"
    elif 10 <= h_val < 25:
        return "Orange"
    elif 25 <= h_val < 35:
        return "Yellow"
    elif 35 <= h_val < 85:
        return "Green"
    elif 85 <= h_val < 135:
        return "Blue"
    elif 135 <= h_val < 160:
        return "Purple"
    else:
        return "Unknown"

def calculate_speed(track, fps, pixels_per_meter):
    """Calculate vehicle speed in km/h"""
    if len(track) < 5:
        return 0
    
    # Use last 5 positions for more stable speed
    recent_track = track[-5:]
    
    # Calculate total distance
    total_distance = 0
    for i in range(1, len(recent_track)):
        x1, y1 = recent_track[i-1]
        x2, y2 = recent_track[i]
        distance = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        total_distance += distance
    
    # Convert to meters
    distance_meters = total_distance / pixels_per_meter
    
    # Calculate time (frames / fps)
    time_seconds = (len(recent_track) - 1) / fps
    
    if time_seconds == 0:
        return 0
    
    # Speed in m/s, then convert to km/h
    speed_ms = distance_meters / time_seconds
    speed_kmh = speed_ms * 3.6
    
    return speed_kmh

def draw_counting_line(frame):
    """Draw the counting line"""
    h, w = frame.shape[:2]
    line_y = int(h * LINE_POSITION)
    cv2.line(frame, (0, line_y), (w, line_y), (0, 255, 255), 3)
    cv2.putText(frame, "COUNTING LINE", (10, line_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return line_y

def has_crossed_line(track, line_y):
    """Check if vehicle crossed the line"""
    if len(track) < 2:
        return False
    
    prev_y = track[-2][1]
    curr_y = track[-1][1]
    
    return prev_y < line_y and curr_y >= line_y

print("\n🎮 Controls:")
print("  [+/-]     Zoom In/Out")
print("  [↑↓←→]    Pan camera")
print("  [c]       Center view")
print("  [s]       Adjust speed calibration")
print("  [r]       Reset counts")
print("  [q]       Quit")
print("\n🚗 Starting vehicle detection...\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break
    
    # Apply digital zoom with pan
    zoomed_frame = apply_digital_zoom_with_pan(frame, ZOOM_FACTOR, PAN_X, PAN_Y)
    
    # Calculate FPS
    frame_count += 1
    if frame_count % 30 == 0:
        end_time = time.time()
        fps = 30 / (end_time - start_time)
        start_time = time.time()
    
    # Run YOLO tracking
    results = model.track(zoomed_frame, persist=True, verbose=False, classes=list(vehicle_classes.keys()))
    
    # Get frame dimensions
    h, w = zoomed_frame.shape[:2]
    line_y = int(h * LINE_POSITION)
    
    # Draw counting line
    annotated_frame = zoomed_frame.copy()
    draw_counting_line(annotated_frame)
    
    # Process detections
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        classes = results[0].boxes.cls.cpu().numpy().astype(int)
        confidences = results[0].boxes.conf.cpu().numpy()
        
        for box, track_id, cls, conf in zip(boxes, track_ids, classes, confidences):
            if cls in vehicle_classes:
                x1, y1, x2, y2 = map(int, box)
                
                # Calculate center point
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                # Update track history
                track_history[track_id].append((center_x, center_y))
                if len(track_history[track_id]) > 30:
                    track_history[track_id].pop(0)
                
                # Get or detect color (once per vehicle)
                if vehicle_data[track_id]['color'] is None:
                    vehicle_data[track_id]['color'] = get_dominant_color(zoomed_frame, box)
                
                # Calculate speed
                current_speed = calculate_speed(track_history[track_id], fps if fps > 0 else 30, PIXELS_PER_METER)
                if current_speed > 0:
                    vehicle_data[track_id]['speeds'].append(current_speed)
                
                # Get average speed
                if vehicle_data[track_id]['speeds']:
                    avg_speed = np.mean(vehicle_data[track_id]['speeds'][-10:])  # Last 10 measurements
                else:
                    avg_speed = 0
                
                # Check if vehicle crossed the line
                if not vehicle_data[track_id]['counted'] and has_crossed_line(track_history[track_id], line_y):
                    vehicle_type = vehicle_classes[cls]
                    vehicle_count[vehicle_type] += 1
                    vehicle_data[track_id]['counted'] = True
                    
                    color = vehicle_data[track_id]['color']
                    print(f"✅ {color} {vehicle_type.upper()} | Speed: {avg_speed:.1f} km/h | ID: {track_id}")
                
                # Draw bounding box
                color_box = (0, 255, 0) if vehicle_data[track_id]['counted'] else (255, 0, 0)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color_box, 2)
                
                # Draw detailed label
                vehicle_color = vehicle_data[track_id]['color'] or "?"
                label = f"{vehicle_color} {vehicle_classes[cls]} #{track_id}"
                speed_label = f"{avg_speed:.1f} km/h" if avg_speed > 0 else "-- km/h"
                
                # Background for labels
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(annotated_frame, (x1, y1 - label_h - 35), (x1 + max(label_w, 150), y1), color_box, -1)
                
                # Draw labels
                cv2.putText(annotated_frame, label, (x1 + 2, y1 - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv2.putText(annotated_frame, speed_label, (x1 + 2, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                
                # Draw tracking trail
                points = track_history[track_id]
                for i in range(1, len(points)):
                    cv2.line(annotated_frame, points[i-1], points[i], color_box, 2)
                
                # Draw center point
                cv2.circle(annotated_frame, (center_x, center_y), 5, color_box, -1)
    
    # Display statistics panel
    panel_height = 220
    panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
    panel[:] = (40, 40, 40)
    
    y_offset = 30
    cv2.putText(panel, f"ZOOM: {ZOOM_FACTOR:.1f}x | PAN: X={PAN_X:.2f} Y={PAN_Y:.2f}", 
                (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    y_offset += 25
    cv2.putText(panel, f"FPS: {fps:.1f} | Calibration: {PIXELS_PER_METER} px/m", 
                (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    y_offset += 35
    cv2.putText(panel, "VEHICLE COUNTS:", (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    y_offset += 30
    for vehicle_type, count in vehicle_count.items():
        cv2.putText(panel, f"{vehicle_type.capitalize()}: {count}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25
    
    cv2.putText(panel, f"TOTAL: {sum(vehicle_count.values())}", (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Pan indicator
    cv2.rectangle(panel, (w - 120, 10), (w - 10, 120), (100, 100, 100), 2)
    indicator_x = int((w - 120) + (110 * PAN_X))
    indicator_y = int(10 + (110 * PAN_Y))
    cv2.circle(panel, (indicator_x, indicator_y), 5, (0, 255, 255), -1)
    
    # Combine panel with frame
    final_frame = np.vstack([panel, annotated_frame])
    
    # Display
    cv2.imshow('Vehicle Detection with Speed & Color', final_frame)
    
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
    elif key == 82 or key == 0:  # Up arrow
        PAN_Y = max(0.0, PAN_Y - PAN_STEP)
        print(f"📐 Pan Y: {PAN_Y:.2f}")
    elif key == 84 or key == 1:  # Down arrow
        PAN_Y = min(1.0, PAN_Y + PAN_STEP)
        print(f"📐 Pan Y: {PAN_Y:.2f}")
    elif key == 81 or key == 2:  # Left arrow
        PAN_X = max(0.0, PAN_X - PAN_STEP)
        print(f"📐 Pan X: {PAN_X:.2f}")
    elif key == 83 or key == 3:  # Right arrow
        PAN_X = min(1.0, PAN_X + PAN_STEP)
        print(f"📐 Pan X: {PAN_X:.2f}")
    elif key == ord('c'):
        PAN_X, PAN_Y = 0.5, 0.5
        print("🎯 Centered view")
    elif key == ord('s'):
        print(f"Current calibration: {PIXELS_PER_METER} pixels/meter")
        try:
            PIXELS_PER_METER = float(input("Enter new value: "))
            print(f"✅ Calibration updated to {PIXELS_PER_METER} px/m")
        except:
            print("❌ Invalid input")
    elif key == ord('r'):
        vehicle_count.clear()
        vehicle_data.clear()
        track_history.clear()
        print("🔄 All data reset!")

# Cleanup
cap.release()
cv2.destroyAllWindows()

# Final summary
print("\n" + "="*50)
print("📊 FINAL STATISTICS")
print("="*50)
for vehicle_type, count in sorted(vehicle_count.items()):
    print(f"{vehicle_type.capitalize()}: {count}")
print(f"\nTotal Vehicles: {sum(vehicle_count.values())}")
print("="*50)
