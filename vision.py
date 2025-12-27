import cv2
import mediapipe as mp
import tkinter as tk
from tkinter import messagebox, simpledialog
import os
import numpy as np

# =========================
# CẤU HÌNH
# =========================
FACE_DIR = "faces"
os.makedirs(FACE_DIR, exist_ok=True)

mp_face = mp.solutions.face_detection
mp_mesh = mp.solutions.face_mesh

# =========================
# LOAD KHUÔN MẶT ĐÃ LƯU
# =========================
def load_known_faces():
    encodings = []
    names = []

    with mp_mesh.FaceMesh(static_image_mode=True) as face_mesh:
        for file in os.listdir(FACE_DIR):
            path = os.path.join(FACE_DIR, file)
            img = cv2.imread(path)
            if img is None:
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            if result.multi_face_landmarks:
                lm = result.multi_face_landmarks[0]
                vec = []
                for p in lm.landmark:
                    vec.extend([p.x, p.y])
                encodings.append(np.array(vec))
                names.append(os.path.splitext(file)[0])

    return encodings, names


known_encodings, known_names = load_known_faces()

# =========================
# SO KHỚP KHUÔN MẶT
# =========================
def recognize_face(face_vec):
    if len(known_encodings) == 0:
        return None

    dists = [np.linalg.norm(face_vec - e) for e in known_encodings]
    idx = np.argmin(dists)

    if dists[idx] < 3.5:
        return known_names[idx]
    return None


# =========================
# CAMERA + NHẬN DIỆN
# =========================
def run_camera(save_mode=False):
    global known_encodings, known_names

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Lỗi", "Không mở được camera")
        return

    window_name = "Nhan dien & Dem nguoi"
    cv2.namedWindow(window_name)

    with mp_face.FaceDetection(0.6) as face_det, \
         mp_mesh.FaceMesh() as face_mesh:

        saved = False

        while True:
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            dets = face_det.process(rgb)

            if dets.detections:
                for det in dets.detections:
                    bbox = det.location_data.relative_bounding_box
                    h, w, _ = frame.shape

                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    ww = int(bbox.width * w)
                    hh = int(bbox.height * h)

                    face_img = frame[y:y+hh, x:x+ww]
                    if face_img.size == 0:
                        continue

                    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                    mesh_res = face_mesh.process(face_rgb)

                    name = "Unknown"

                    if mesh_res.multi_face_landmarks:
                        lm = mesh_res.multi_face_landmarks[0]
                        vec = []
                        for p in lm.landmark:
                            vec.extend([p.x, p.y])
                        vec = np.array(vec)

                        found = recognize_face(vec)
                        if found:
                            name = found
                            cv2.putText(
                                frame, "Nhan dien thanh cong",
                                (20, 80),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (0, 255, 0), 2
                            )

                        elif save_mode and not saved:
                            person_name = simpledialog.askstring(
                                "Lưu khuôn mặt", "Nhập tên người:"
                            )
                            if person_name:
                                cv2.imwrite(f"{FACE_DIR}/{person_name}.jpg", face_img)
                                known_encodings, known_names = load_known_faces()
                                messagebox.showinfo("OK", "Lưu khuôn mặt thành công")
                                saved = True

                    cv2.rectangle(frame, (x, y), (x+ww, y+hh), (0, 255, 0), 2)
                    cv2.putText(
                        frame, name, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
                    )

            cv2.imshow(window_name, frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


# =========================
# ĐẾM NGƯỜI
# =========================
def count_people():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Lỗi", "Không mở được camera")
        return

    window_name = "Dem so nguoi"
    cv2.namedWindow(window_name)

    max_people = 0

    with mp_face.FaceDetection(min_detection_confidence=0.6) as face_det:
        while True:
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_det.process(rgb)

            count = 0
            if results.detections:
                count = len(results.detections)
                max_people = max(max_people, count)

                for det in results.detections:
                    bbox = det.location_data.relative_bounding_box
                    h, w, _ = frame.shape
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    ww = int(bbox.width * w)
                    hh = int(bbox.height * h)
                    cv2.rectangle(frame, (x, y), (x+ww, y+hh), (0, 255, 0), 2)

            cv2.putText(
                frame,
                f"So nguoi hien tai: {count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2
            )

            cv2.imshow(window_name, frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

    messagebox.showinfo(
        "Kết quả đếm người",
        f"Số người tối đa phát hiện được: {max_people}"
    )


# =========================
# THOÁT CHƯƠNG TRÌNH
# =========================
def exit_app():
    if messagebox.askyesno("Thoát", "Bạn có chắc muốn thoát chương trình không?"):
        root.destroy()
        os._exit(0)


# =========================
# GIAO DIỆN
# =========================
root = tk.Tk()
root.title("Ứng dụng đếm & nhận diện người")
root.geometry("420x360")
root.resizable(False, False)
root.configure(bg="#f2f2f2")

tk.Label(
    root,
    text="ỨNG DỤNG ĐẾM & NHẬN DIỆN NGƯỜI",
    font=("Segoe UI", 14, "bold"),
    bg="#f2f2f2"
).pack(pady=20)

frame = tk.Frame(root, bg="#f2f2f2")
frame.pack()

tk.Button(
    frame, text="🔍 Đếm & nhận diện",
    width=25, height=2,
    bg="#4CAF50", fg="white",
    font=("Segoe UI", 11, "bold"),
    command=lambda: run_camera(False)
).pack(pady=6)

tk.Button(
    frame, text="💾 Lưu khuôn mặt mới",
    width=25, height=2,
    bg="#2196F3", fg="white",
    font=("Segoe UI", 11, "bold"),
    command=lambda: run_camera(True)
).pack(pady=6)

tk.Button(
    frame, text="👥 Đếm người",
    width=25, height=2,
    bg="#9C27B0", fg="white",
    font=("Segoe UI", 11, "bold"),
    command=count_people
).pack(pady=6)

tk.Button(
    frame, text="❌ Thoát chương trình",
    width=25, height=2,
    bg="#f44336", fg="white",
    font=("Segoe UI", 11, "bold"),
    command=exit_app
).pack(pady=6)

root.mainloop()
