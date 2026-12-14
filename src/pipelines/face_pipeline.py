

import numpy as np
import streamlit as st

from src.database.db import get_all_students

try:
    import dlib
    import face_recognition_models
    from sklearn.svm import SVC
    _DLIB_AVAILABLE = True
except ImportError:
    _DLIB_AVAILABLE = False


@st.cache_resource
def load_dlib_models():
    detector = dlib.get_frontal_face_detector()

    sp = dlib.shape_predictor(
        face_recognition_models.pose_predictor_model_location()
    )

    facerec = dlib.face_recognition_model_v1(
        face_recognition_models.face_recognition_model_location()
    )

    return detector, sp, facerec


@st.cache_resource
def _load_cv2_models():
    import cv2

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    return cascade, hog


def _get_cv2_face_embeddings(image_np):
    import cv2

    cascade, hog = _load_cv2_models()
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    encodings = []
    for (x, y, w, h) in faces:
        roi = cv2.resize(gray[y : y + h, x : x + w], (64, 64))
        vec = hog.compute(roi).flatten().astype(np.float64)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        encodings.append(vec)
    return encodings


def get_face_embeddings(image_np):
    if not _DLIB_AVAILABLE:
        return _get_cv2_face_embeddings(image_np)

    detector, sp, facerec = load_dlib_models()
    faces = detector(image_np, 1)

    encodings = []

    for face in faces:
        shape = sp(image_np, face)
        face_descriptor = facerec.compute_face_descriptor(image_np, shape, 1)  # 128 embedding
        encodings.append(np.array(face_descriptor))
    return encodings


@st.cache_resource
def get_trained_model():
    X = []
    y = []

    student_db = get_all_students()

    if not student_db:
        return None

    for student in student_db:
        embedding = student.get('face_embedding')
        if embedding:
            X.append(np.array(embedding))
            y.append(student.get('student_id'))

    if len(X) == 0:
        return 0

    clf = None
    if _DLIB_AVAILABLE:
        clf = SVC(kernel='linear', probability=True, class_weight='balanced')
        try:
            clf.fit(X, y)
        except ValueError:
            pass

    return {'clf': clf, 'X': X, 'y': y}


def train_classifier():
    st.cache_resource.clear()
    model_data = get_trained_model()
    return bool(model_data)


def predict_attendance(class_image_np):
    encodings = get_face_embeddings(class_image_np)

    detected_student = {}

    model_data = get_trained_model()

    if not model_data:
        return detected_student, [], len(encodings)

    clf = model_data['clf']
    X_train = model_data['X']
    y_train = model_data['y']

    all_students = sorted(list(set(y_train)))

    for encoding in encodings:
        matching = [
            (x, sid) for x, sid in zip(X_train, y_train) if len(x) == len(encoding)
        ]
        if not matching:
            continue

        if _DLIB_AVAILABLE and clf is not None:
            if len(all_students) >= 2:
                predicted_id = int(clf.predict([encoding])[0])
            else:
                predicted_id = int(all_students[0])
            student_embedding = X_train[y_train.index(predicted_id)]
            best_match_score = np.linalg.norm(student_embedding - encoding)
            resemblance_threshold = 0.6
        else:
            dists = [(np.linalg.norm(x - encoding), int(sid)) for x, sid in matching]
            best_match_score, predicted_id = min(dists, key=lambda pair: pair[0])
            resemblance_threshold = 0.85

        if best_match_score <= resemblance_threshold:
            detected_student[predicted_id] = True

    return detected_student, all_students, len(encodings)

