import cv2
import mediapipe as mp
import time

# --- BEÁLLÍTÁSOK ---
VIDEO_PATH = "verekedes_teszt.mov"  # A videófájlod neve/elérési útja
SPEED_THRESHOLD = 0.12            # Ezt állítsd be a videó alapján (0.05 - 0.2 között)
# -------------------

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(VIDEO_PATH)

prev_right_wrist_y = 0
prev_time = time.time()

if not cap.isOpened():
    print(f"Hiba: A videó nem tölthető be: {VIDEO_PATH}")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Videó vége.")
        break

    # Kép előkészítése
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)

    current_time = time.time()
    dt = current_time - prev_time

    if results.pose_landmarks:
        # Jobb csukló követése (lehet mindkettőt is, de tesztnek ez elég)
        wrist = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST]
        
        # Függőleges sebesség kiszámítása
        velocity = abs(wrist.y - prev_right_wrist_y)
        
        # Vizualizáció a képernyőn
        color = (0, 255, 0) # Alapesetben zöld
        if velocity > SPEED_THRESHOLD:
            color = (0, 0, 255) # Ha gyors a mozgás, pirosra vált
            cv2.putText(frame, "AGRESSZIV MOZGAS!", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
            # Itt küldhetnél jelet az ESP32-nek, ha a videó elemzése közben is akarsz csipogást

        # Csontváz kirajzolása
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        
        # Sebesség érték kiírása a debugoláshoz
        cv2.putText(frame, f"Sebesseg: {velocity:.4f}", (10, frame.shape[0] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        prev_right_wrist_y = wrist.y

    cv2.imshow("Video AI Analizis", frame)
    prev_time = current_time

    # Kilépés 'q' vagy ha vége a videónak
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()