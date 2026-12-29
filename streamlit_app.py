import os, tempfile
from collections import Counter

import cv2
import imageio
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

WEIGHTS = "best.pt" if os.path.exists("best.pt") else "yolo11n.pt"
WANTED = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
MAX_FRAMES = 100

st.set_page_config(page_title="SkyGuard AI", layout="wide")


@st.cache_resource
def load_image_model():
    return YOLO(WEIGHTS)


def wanted_ids(model):
    return [i for i, n in model.names.items() if n.lower() in WANTED]


st.title("SkyGuard AI")
st.warning("Detects and tracks vehicles and people. Accident detection is not implemented yet.")
conf = st.slider("Confidence", 0.1, 0.9, 0.25)
image_tab, video_tab = st.tabs(["Image", "Video"])

with image_tab:
    f = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if f:
        model = load_image_model()
        img = cv2.cvtColor(np.array(Image.open(f).convert("RGB")), cv2.COLOR_RGB2BGR)
        r = model.predict(img, conf=conf, classes=wanted_ids(model), imgsz=640, verbose=False)[0]
        st.image(cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB))
        st.json(dict(Counter(r.names[int(c)] for c in r.boxes.cls)))

with video_tab:
    v = st.file_uploader("Upload a short video", type=["mp4", "mov", "avi"])
    if v and st.button("Track objects"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(v.name)[1]) as t:
            t.write(v.getbuffer())
        cap = cv2.VideoCapture(t.name)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        model = YOLO(WEIGHTS)  # fresh tracker for each video
        out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        writer = imageio.get_writer(out, fps=fps, codec="libx264")
        seen, n, bar = {}, 0, st.progress(0.0)
        while n < MAX_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            r = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf,
                            classes=wanted_ids(model), imgsz=640, verbose=False)[0]
            if r.boxes.id is not None:
                for tid, c in zip(r.boxes.id.int().tolist(), r.boxes.cls.int().tolist()):
                    seen[tid] = r.names[c]
            writer.append_data(cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB))
            n += 1
            bar.progress(n / MAX_FRAMES)
        cap.release()
        writer.close()
        if n:
            st.video(out)
            st.json({"frames_processed": n, "tracked_objects": dict(Counter(seen.values()))})
        else:
            st.error("Could not read any frames from this video.")
