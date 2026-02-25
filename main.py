import cv2
import sys
import random
import math

# Editable list of labels
LABELS = [
    'Nice', 'Very Nice', 'Not so Nice', 'Who is this?', 'Not today', 'Yes'
]

# Small helper class to assign persistent random labels to detected faces
class FaceLabeler:
    def __init__(self, labels, max_missing_frames=30, dist_factor=0.6):
        self.labels = labels
        self.max_missing = max_missing_frames
        self.dist_factor = dist_factor
        self.objects = {}  # id -> {label, center, bbox, last_seen}
        self._next_id = 0

    def _center(self, bbox):
        x, y, w, h = bbox
        return (x + w / 2.0, y + h / 2.0)

    def update(self, detections, frame_count):
        # detections: list of (x, y, w, h)
        assigned = set()
        updated_ids = set()

        # Try to match detections to existing objects by nearest center
        for det in detections:
            cx, cy = self._center(det)
            x, y, w, h = det
            best_id = None
            best_dist = float('inf')
            # threshold in pixels based on face size
            threshold = max(w, h) * self.dist_factor + 30

            for oid, obj in self.objects.items():
                if oid in assigned:
                    continue
                ox, oy = obj['center']
                dist = math.hypot(cx - ox, cy - oy)
                if dist < best_dist:
                    best_dist = dist
                    best_id = oid

            if best_id is not None and best_dist <= threshold:
                # update existing
                self.objects[best_id]['center'] = (cx, cy)
                self.objects[best_id]['bbox'] = det
                self.objects[best_id]['last_seen'] = frame_count
                assigned.add(best_id)
                updated_ids.add(best_id)
            else:
                # create a new labeled object
                label = random.choice(self.labels) if self.labels else f"id{self._next_id}"
                oid = self._next_id
                self._next_id += 1
                self.objects[oid] = {
                    'label': label,
                    'center': (cx, cy),
                    'bbox': det,
                    'last_seen': frame_count,
                }
                assigned.add(oid)
                updated_ids.add(oid)

        # Age out objects not seen recently
        to_delete = []
        for oid, obj in list(self.objects.items()):
            if frame_count - obj['last_seen'] > self.max_missing:
                to_delete.append(oid)
        for oid in to_delete:
            del self.objects[oid]

        # Return current objects
        return self.objects


# Enable camera
cap = cv2.VideoCapture(0)
cap.set(3, 900)
cap.set(4, 600)
if not cap.isOpened():
    print('Error: cannot open camera')
    sys.exit(1)

# Import cascade file for facial recognition
faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eyesCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

# Validate cascades loaded
if faceCascade.empty():
    print('Error: failed to load face cascade')
    sys.exit(1)
if eyesCascade.empty():
    print('Error: failed to load eyes cascade')
    sys.exit(1)

labeler = FaceLabeler(LABELS)
frame_count = 0

try:
    while True:
        success, img = cap.read()
        if not success:
            print('Warning: failed to read frame from camera')
            break
        frame_count += 1

        imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Getting corners around the face
        faces = faceCascade.detectMultiScale(imgGray, 1.3, 5)  # 1.3 = scale factor, 5 = minimum neighbor
        faces = [tuple(map(int, f)) for f in faces]  # ensure ints

        # Update labeler with current detections
        objects = labeler.update(faces, frame_count)

        # Drawing bounding box around face and detecting eyes inside the face ROI
        for oid, obj in objects.items():
            (x, y, w, h) = obj['bbox']
            label = obj['label']
            # Draw face rectangle
            img = cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)

            # Put label above the box
            text = f"{label}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            thickness = 2
            text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
            text_w, text_h = text_size
            # draw filled rectangle for text background for readability
            cv2.rectangle(img, (x, y - text_h - 10), (x + text_w + 6, y), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, text, (x + 3, y - 6), font, font_scale, (0, 0, 0), thickness)

            # Define regions of interest for eyes detection (use grayscale for detection, color ROI for drawing)
            roi_gray = imgGray[y:y + h, x:x + w]
            roi_color = img[y:y + h, x:x + w]

            # Detect eyes inside this face's ROI (optional)
            eyes = eyesCascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3)
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)

        cv2.imshow('face_detect', img)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
except KeyboardInterrupt:
    print('\nInterrupted by user')
finally:
    cap.release()
    cv2.destroyAllWindows()
