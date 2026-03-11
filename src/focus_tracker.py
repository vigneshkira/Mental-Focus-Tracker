
import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

class FocusTracker:
    def __init__(self, video_source=0, max_blinks_in_time=30, min_time_between_blinks=0.3,
                 min_frames_for_pred=15, session_data_path='data/session_data.csv'):
        self.video_source = video_source
        self.cap = cv2.VideoCapture(self.video_source)
        
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
        
        self.mp_drawing = mp.solutions.drawing_utils
        self.drawing_spec = self.mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

        self.blink_rate_queue = deque(maxlen=max_blinks_in_time)
        self.last_blink_time = time.time()
        self.min_time_between_blinks = min_time_between_blinks
        self.blinks_count = 0

        self.min_frames_for_pred = min_frames_for_pred
        self.feature_vector = []

        self.focus_status = "Initializing..."
        self.focus_score = 0
        
        # ML Model
        self.model = self.load_model()

        # Session Data
        self.session_data = []
        self.session_data_path = session_data_path


    def track(self):
        while True:
            success, image = self.cap.read()
            if not success:
                break
            
            image.flags.writeable = False
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(image)
            
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    
                    # Extract features
                    blink_rate = self.calculate_blink_rate(face_landmarks)
                    eye_direction = self.get_eye_direction(face_landmarks, image.shape[1], image.shape[0])
                    head_pose = self.get_head_pose(face_landmarks, image.shape[1], image.shape[0])
                    face_orientation = self.get_face_orientation(face_landmarks)

                    current_features = [blink_rate, eye_direction[0], eye_direction[1], head_pose[0], head_pose[1], face_orientation]
                    self.feature_vector.append(current_features)
                    
                    if len(self.feature_vector) >= self.min_frames_for_pred:
                        # Predict
                        prediction = self.model.predict(pd.DataFrame([current_features], columns=['blink_rate', 'eye_dir_x', 'eye_dir_y', 'head_pose_x', 'head_pose_y', 'face_orientation']))[0]
                        self.focus_status = "Focused" if prediction == 1 else "Distracted"
                        
                        # Update score (dummy logic for now)
                        if self.focus_status == "Focused":
                            self.focus_score = min(100, self.focus_score + 1)
                        else:
                            self.focus_score = max(0, self.focus_score -1)

                        # Store session data
                        self.session_data.append([time.time(), self.focus_status, self.focus_score] + current_features + [1 if self.focus_status == 'Focused' else 0])


            # Display info
            cv2.putText(image, f"Focus Status: {self.focus_status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(image, f"Focus Score: {self.focus_score}%", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            ret, buffer = cv2.imencode('.jpg', image)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    def calculate_blink_rate(self, landmarks):
        # Simplified blink detection
        left_eye_top = landmarks.landmark[159]
        left_eye_bottom = landmarks.landmark[145]
        
        if abs(left_eye_top.y - left_eye_bottom.y) < 0.01:
            current_time = time.time()
            if current_time - self.last_blink_time > self.min_time_between_blinks:
                self.blinks_count += 1
                self.last_blink_time = current_time
                self.blink_rate_queue.append(1)
        else:
             self.blink_rate_queue.append(0)

        return sum(self.blink_rate_queue)

    def get_eye_direction(self, landmarks, img_w, img_h):
        # Simplified - just using nose and eye landmarks
        nose_2d = (landmarks.landmark[1].x * img_w, landmarks.landmark[1].y * img_h)
        left_eye_2d = (landmarks.landmark[159].x * img_w, landmarks.landmark[159].y * img_h)
        
        # Simple heuristic
        if nose_2d[0] > left_eye_2d[0] + 10:
            return (-1, 0) # Looking left
        elif nose_2d[0] < left_eye_2d[0] -10:
            return (1, 0) # Looking right
        else:
            return (0, 0) # Centered


    def get_head_pose(self, landmarks, img_w, img_h):
        # Simplified head pose using a few points
        nose_tip = (landmarks.landmark[1].x * img_w, landmarks.landmark[1].y * img_h)
        chin = (landmarks.landmark[199].x * img_w, landmarks.landmark[199].y * img_h)

        # Very basic tilt detection
        angle = np.arctan2(chin[1] - nose_tip[1], chin[0] - nose_tip[0]) * 180 / np.pi
        return (angle, 0) # Returning angle and a placeholder


    def get_face_orientation(self, landmarks):
        # Placeholder for more complex orientation logic
        return 0

    def load_model(self):
        try:
            data = pd.read_csv(self.session_data_path)
            X = data[['blink_rate', 'eye_dir_x', 'eye_dir_y', 'head_pose_x', 'head_pose_y', 'face_orientation']]
            y = data['is_focused']
            
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X, y)
            print("Model trained successfully")
            return model
        except FileNotFoundError:
            print("No session data found. Using a dummy model.")
            from sklearn.tree import DecisionTreeClassifier
            X_train = np.random.rand(10, 6)
            y_train = np.random.randint(0, 2, 10)
            model = DecisionTreeClassifier()
            model.fit(X_train, y_train)
            return model

        
    def save_session_data(self):
        if self.session_data:
            df = pd.DataFrame(self.session_data, columns=['timestamp', 'focus_status', 'focus_score', 'blink_rate', 'eye_dir_x', 'eye_dir_y', 'head_pose_x', 'head_pose_y', 'face_orientation', 'is_focused'])
            df.to_csv(self.session_data_path, mode='a', header=not pd.io.common.file_exists(self.session_data_path), index=False)

    def __del__(self):
        self.cap.release()
        self.save_session_data()
