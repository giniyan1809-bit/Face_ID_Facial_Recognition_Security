import os
import re
import sqlite3
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "face_id.db"
MODEL_PATH = MODEL_DIR / "face_model.yml"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
CONFIDENCE_THRESHOLD = 75.0  # Lower LBPH distance is a closer match.

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="Face ID Security", page_icon="🔐", layout="centered")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn

def detect_faces(gray):
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(90, 90)
    )
    return sorted(faces, key=lambda item: item[2] * item[3], reverse=True)

def image_to_face(uploaded_image):
    if uploaded_image is None:
        return None, "Please capture an image first."
    pil_image = Image.open(uploaded_image).convert("RGB")
    frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)
    if len(faces) == 0:
        return None, "No face detected. Improve the lighting and try again."
    if len(faces) > 1:
        return None, "More than one face detected. Only one person should be in the frame."
    x, y, w, h = faces[0]
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (200, 200))
    return face, None

def train_model():
    conn = get_db()
    users = conn.execute("SELECT id FROM users").fetchall()
    conn.close()
    faces, labels = [], []
    for (user_id,) in users:
        folder = DATA_DIR / str(user_id)
        if not folder.exists():
            continue
        for path in folder.glob("*.png"):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(cv2.resize(img, (200, 200)))
                labels.append(int(user_id))
    if not faces:
        if MODEL_PATH.exists():
            MODEL_PATH.unlink()
        return False
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels, dtype=np.int32))
    recognizer.save(str(MODEL_PATH))
    return True

def get_recognizer():
    if not MODEL_PATH.exists():
        return None
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))
    return recognizer

def safe_folder_name(user_id):
    return DATA_DIR / str(int(user_id))

st.title("🔐 Face ID – Facial Recognition Security")
st.caption("A Python + OpenCV + Streamlit face-authentication project")

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Choose a page", ["Home", "Register Face", "Face Login", "Manage Users"])
    st.divider()
    st.caption("Academic demonstration prototype")

if page == "Home":
    st.subheader("Welcome")
    st.write(
        "This application demonstrates face registration and face-based login. "
        "A registered user's face is detected by OpenCV and compared with the saved "
        "LBPH face model."
    )
    c1, c2 = st.columns(2)
    c1.metric("Recognition method", "LBPH")
    c2.metric("Database", "SQLite")
    st.info("Start with **Register Face**, then open **Face Login** to test the system.")
    st.warning(
        "Security note: this is an educational prototype, not a production security system. "
        "It does not include liveness detection, anti-spoofing, encryption, or high-security "
        "access controls. Do not use it to protect sensitive facilities or data."
    )

elif page == "Register Face":
    st.subheader("New User Registration")
    name = st.text_input("Full name")
    email = st.text_input("Email address")
    st.write("Capture three face samples. Keep one face centered and use good, even lighting.")
    shots = []
    for i in range(1, 4):
        shots.append(st.camera_input(f"Face sample {i}", key=f"register_camera_{i}"))
    if st.button("Register and Train Face Model", type="primary"):
        if not name.strip() or not email.strip():
            st.error("Enter both name and email.")
        elif not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email.strip()):
            st.error("Enter a valid email address.")
        elif any(shot is None for shot in shots):
            st.error("Please capture all three face samples.")
        else:
            face_samples = []
            errors = []
            for shot in shots:
                face, error = image_to_face(shot)
                if error:
                    errors.append(error)
                else:
                    face_samples.append(face)
            if errors:
                st.error(" ".join(errors))
            else:
                conn = get_db()
                try:
                    cur = conn.execute(
                        "INSERT INTO users(name, email, created_at) VALUES (?, ?, ?)",
                        (name.strip(), email.strip().lower(), datetime.now().isoformat(timespec="seconds"))
                    )
                    user_id = cur.lastrowid
                    conn.commit()
                    folder = safe_folder_name(user_id)
                    folder.mkdir(parents=True, exist_ok=True)
                    for index, face in enumerate(face_samples, start=1):
                        cv2.imwrite(str(folder / f"sample_{index}.png"), face)
                    train_model()
                    st.success(f"Registration successful for {name.strip()}! You can now use Face Login.")
                except sqlite3.IntegrityError:
                    st.error("This email is already registered.")
                finally:
                    conn.close()

elif page == "Face Login":
    st.subheader("Face Authentication")
    st.write("Capture a clear image of the registered user.")
    login_image = st.camera_input("Capture face for login", key="login_camera")
    if st.button("Verify Face", type="primary"):
        if login_image is None:
            st.error("Capture an image first.")
        else:
            face, error = image_to_face(login_image)
            recognizer = get_recognizer()
            if error:
                st.error(error)
            elif recognizer is None:
                st.error("No registered face model found. Register a user first.")
            else:
                label, confidence = recognizer.predict(face)
                conn = get_db()
                user = conn.execute(
                    "SELECT name, email FROM users WHERE id = ?", (int(label),)
                ).fetchone()
                conn.close()
                if user and confidence <= CONFIDENCE_THRESHOLD:
                    st.success("ACCESS GRANTED")
                    st.write(f"Welcome, **{user[0]}**")
                    st.caption(f"Registered email: {user[1]}")
                    st.caption(f"LBPH distance: {confidence:.2f}")
                else:
                    st.error("ACCESS DENIED – Face not recognized.")
                    st.caption(f"LBPH distance: {confidence:.2f}")
                    st.caption("If this is a registered user, try better lighting and a front-facing image.")

elif page == "Manage Users":
    st.subheader("Registered Users")
    conn = get_db()
    users = conn.execute(
        "SELECT id, name, email, created_at FROM users ORDER BY id DESC"
    ).fetchall()
    conn.close()
    if not users:
        st.info("No users registered yet.")
    else:
        st.dataframe(
            [{"ID": row[0], "Name": row[1], "Email": row[2], "Registered": row[3]} for row in users],
            use_container_width=True,
            hide_index=True
        )
        selected_id = st.selectbox("Select user ID to delete", [row[0] for row in users])
        if st.button("Delete selected user", type="secondary"):
            conn = get_db()
            conn.execute("DELETE FROM users WHERE id = ?", (int(selected_id),))
            conn.commit()
            conn.close()
            folder = safe_folder_name(selected_id)
            if folder.exists():
                for file in folder.glob("*"):
                    file.unlink()
                folder.rmdir()
            train_model()
            st.success("User and saved face samples deleted.")
            st.rerun()

st.divider()
st.caption("Project: Face ID – Facial Recognition Security | Built with Python, OpenCV, Streamlit and SQLite")
