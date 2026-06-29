
# Yaw (Left/Right): 15° to 20° is usually safe. Anything above 20° indicates the student has completely turned their head to look at a second monitor, phone, or person.

# Pitch (Up/Down): 15° to 25°. Students naturally look down slightly at their keyboards or scratch paper, so the downward threshold usually needs to be slightly more forgiving than the left/right threshold.


import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime

class FaceProctoring:
    def __init__(self):
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1, 
            min_detection_confidence=0.5
        )
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=5,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.violations = []
    
def analyze_frame(self, frame):
        violations = {
            'multiple_faces': False,
            'no_face': False,
            'looking_away': False,
            'face_count': 0,
            'timestamp': datetime.now().isoformat()
        }
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_h, img_w, _ = frame.shape
        
        results = self.face_detection.process(rgb_frame)
        
        if results.detections:
            face_count = len(results.detections)
            violations['face_count'] = face_count
            
            if face_count > 1:
                violations['multiple_faces'] = True
                violations['severity'] = 'high'
                violations['description'] = f'{face_count} faces detected'
            
            mesh_results = self.face_mesh.process(rgb_frame)
            if mesh_results.multi_face_landmarks:
                for face_landmarks in mesh_results.multi_face_landmarks:
                    # 1. Extract 2D points (un-normalized to pixel coordinates)
                    face_2d = []
                    face_3d = []
                    
                    # Key landmarks: Nose tip, Chin, Left Eye, Right Eye, Left Mouth, Right Mouth
                    landmark_indices = [1, 152, 33, 263, 61, 291]
                    
                    for idx in landmark_indices:
                        lm = face_landmarks.landmark[idx]
                        x, y = int(lm.x * img_w), int(lm.y * img_h)
                        face_2d.append([x, y])
                        face_3d.append([x, y, lm.z])
                        
                    face_2d = np.array(face_2d, dtype=np.float64)
                    face_3d = np.array(face_3d, dtype=np.float64)

                    # 2. Set up the camera matrix
                    focal_length = 1 * img_w
                    cam_matrix = np.array([
                        [focal_length, 0, img_h / 2],
                        [0, focal_length, img_w / 2],
                        [0, 0, 1]
                    ])
                    dist_matrix = np.zeros((4, 1), dtype=np.float64)

                    # 3. Solve PnP to get rotation vectors
                    success, rot_vec, trans_vec = cv2.solvePnP(
                        face_3d, face_2d, cam_matrix, dist_matrix
                    )

                    # 4. Convert rotation vector to Euler Angles (Degrees)
                    rmat, _ = cv2.Rodrigues(rot_vec)
                    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
                    
                    # 'angles' returns (Pitch, Yaw, Roll)
                    # Pitch: Up/Down (Looking at ceiling/keyboard)
                    # Yaw: Left/Right (Looking away from screen)
                    pitch = angles[0] * 360
                    yaw = angles[1] * 360

                    # 5. Set actual degree thresholds (e.g., 15 degrees)
                    YAW_THRESHOLD = 15.0   # Looking left or right
                    PITCH_THRESHOLD = 15.0 # Looking severely down or up

                    if abs(yaw) > YAW_THRESHOLD or abs(pitch) > PITCH_THRESHOLD:
                        violations['looking_away'] = True
                        violations['severity'] = 'medium'
                        violations['description'] = f'Student looking away (Yaw: {int(yaw)}°, Pitch: {int(pitch)}°)'
                        
        else:
            violations['no_face'] = True
            violations['severity'] = 'high'
            violations['description'] = 'No face detected'
        
        return violations
    
    def get_violation_summary(self, violations):
        """Generate summary of violations"""
        if violations['multiple_faces']:
            return {
                'type': 'multiple_faces',
                'severity': 'high',
                'message': f"Multiple faces detected: {violations['face_count']}"
            }
        elif violations['no_face']:
            return {
                'type': 'no_face',
                'severity': 'high',
                'message': 'No face detected in frame'
            }
        elif violations['looking_away']:
            return {
                'type': 'looking_away',
                'severity': 'medium',
                'message': 'Student appears to be looking away'
            }
        return None
    
    def __del__(self):
        if hasattr(self, 'face_detection'):
            self.face_detection.close()
        if hasattr(self, 'face_mesh'):
            self.face_mesh.close()
