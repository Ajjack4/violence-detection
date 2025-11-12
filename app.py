# import streamlit as st
# import cv2
# import numpy as np
# import tensorflow as tf
# import tensorflow_hub as hub
# from ultralytics import YOLO
# import tempfile, subprocess, threading, queue, time
# import yt_dlp
# st.title("🎥 Real-time Human Motion Recognition (YOLOv8 + MoViNet)")
# st.markdown("""
# Detect and classify **human motion (walking / running / standing)** from a YouTube video using:
# - **YOLOv8-Pose** for human detection & keypoints  
# - **MoViNet (3D CNN)** for motion recognition  
# """)

# # -------------------------------
# # User input
# # -------------------------------
# yt_url = "https://www.youtube.com/watch?v=u4UZ4UvZXrg"
# run_button = st.button("Start Processing")

# if run_button and yt_url:
#     stframe = st.empty()
#     progress = st.empty()

#     # -------------------------------
#     # Load models
#     # -------------------------------
#     st.info("Loading YOLOv8-Pose and MoViNet models...")
#     yolo_model = YOLO("yolov8n-pose.pt")

#     movinet_model = hub.load("https://tfhub.dev/tensorflow/movinet/a0/stream/kinetics-600/classification/3")
#     # labels_path = tf.keras.utils.get_file(
#     #     "kinetics600_label_map.txt",
#     #     "https://storage.googleapis.com/tfhub-modules/tensorflow/movinet/a0/stream/3/assets/kinetics600_label_map.txt"
#     # )
#     labels_path = "kinetics_600_labels.txt"
#     with open(labels_path, "r") as f:
#         movinet_labels = [x.strip() for x in f.readlines()]


#     # -------------------------------
#     # Stream YouTube video frames
#     # -------------------------------
#     st.info("Connecting to YouTube stream...")

#     # Get a direct stream URL from YouTube
#     ydl_opts = {'quiet': True, 'format': 'best[ext=mp4]'}
#     with yt_dlp.YoutubeDL(ydl_opts) as ydl:
#         info = ydl.extract_info(yt_url, download=False)
#         video_url = info['url']

#     ffmpeg_cmd = [
#         'ffmpeg', '-re', '-i', video_url,
#         '-vf', 'scale=640:360',        # downscale to match reshape
#         '-f', 'image2pipe',
#         '-pix_fmt', 'bgr24',
#         '-vcodec', 'rawvideo',
#         '-'
#     ]
#     process = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, bufsize=10**8)

#     # Buffer to store last N frames per person
#     frame_buffer = {}
#     N_FRAMES = 16  # for MoViNet input
#     FRAME_H, FRAME_W = 172, 172

#     # Utility: preprocess frames for MoViNet
#     def preprocess_clip(frames):
#         arr = np.array(frames, dtype=np.float32) / 255.0
#         arr = tf.image.resize(arr, (FRAME_H, FRAME_W))
#         arr = tf.expand_dims(arr, 0)  # batch=1
#         return arr

#     try:
#         while True:
#             raw_frame = process.stdout.read(640 * 360 * 3)
#             if not raw_frame:
#                 break

#             frame = np.frombuffer(raw_frame, np.uint8).reshape((360, 640, 3))
#             results = yolo_model(frame, verbose=False)[0]

#             for i, box in enumerate(results.boxes.xyxy):
#                 x1, y1, x2, y2 = map(int, box)
#                 person_crop = frame[y1:y2, x1:x2]

#                 if person_crop.size == 0:
#                     continue

#                 pid = i
#                 if pid not in frame_buffer:
#                     frame_buffer[pid] = []

#                 frame_buffer[pid].append(person_crop)

#                 # Keep last N frames only
#                 if len(frame_buffer[pid]) > N_FRAMES:
#                     frame_buffer[pid].pop(0)

#                 # When enough frames collected -> classify
#                 if len(frame_buffer[pid]) == N_FRAMES:
#                     clip = preprocess_clip(frame_buffer[pid])
#                     pred = movinet_model(clip)['logits']
#                     idx = tf.argmax(pred, axis=-1).numpy()[0]
#                     label = movinet_labels[idx]

#                     # Simplify to walking/running/standing (basic mapping)
#                     if "run" in label.lower():
#                         label = "Running"
#                     elif "walk" in label.lower():
#                         label = "Walking"
#                     else:
#                         label = "Standing"

#                     cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
#                     cv2.putText(frame, f"{label}", (x1, y1-10),
#                                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

#             stframe.image(frame, channels="BGR", width='stretch')

#     except Exception as e:
#         st.error(f"Error: {e}")
#     finally:
#         try:
#             process.terminate()
#             process.wait(timeout=2)
#         except Exception:
#             pass
#         st.success("Stopped streaming cleanly.")
import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from ultralytics import YOLO
import yt_dlp
import time

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🎥 Real-time Human Motion Recognition (YOLOv8 + MoViNet, OpenCV)")
st.markdown("""
Detect and classify **human motion (walking / running / standing)** from a YouTube video using:
- **YOLOv8-Pose** for multi-person detection  
- **MoViNet (3D CNN)** for motion classification  
""")

yt_url = st.text_input("Enter YouTube video URL:")
run_button = st.button("Start Processing")

# -------------------------------
# Helper: get YouTube stream URL
# -------------------------------
def get_youtube_stream(url):
    ydl_opts = {'quiet': True, 'format': 'best[ext=mp4]'}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        return info['url']

# -------------------------------
# Main app
# -------------------------------
if run_button and yt_url:
    stframe = st.empty()
    st.info("Loading models...")

    # Load YOLOv8-Pose
    yolo_model = YOLO("yolov8n-pose.pt")

    # Load MoViNet
    # movinet_model = hub.load("https://tfhub.dev/tensorflow/movinet/a0/stream/kinetics-600/classification/3")
    movinet_model = hub.load("https://tfhub.dev/tensorflow/movinet/a0/base/kinetics-600/classification/3")


    # Load labels (local file recommended)
    
    labels_path = "kinetics_600_labels.txt"
    with open(labels_path, "r") as f:
        movinet_labels = [x.strip() for x in f.readlines()]

    # Get direct video URL via yt-dlp
    st.info("Connecting to YouTube...")
    video_url = get_youtube_stream(yt_url)
    cap = cv2.VideoCapture(video_url)

    if not cap.isOpened():
        st.error("❌ Failed to open video stream.")
    else:
        st.success("✅ Stream connected!")

        frame_buffer = {}
        N_FRAMES = 16
        FRAME_H, FRAME_W = 172, 172

        def preprocess_clip(frames):
    # Resize all frames to the same shape
            resized = [cv2.resize(f, (FRAME_W, FRAME_H)) for f in frames]
            arr = np.stack(resized, axis=0).astype(np.float32) / 255.0
            arr = tf.convert_to_tensor(arr)
            arr = tf.expand_dims(arr, 0)  # (1, T, H, W, 3)
            return arr


        while True:
            ret, frame = cap.read()
            if not ret:
                st.warning("Video ended or stream lost.")
                break

            results = yolo_model(frame, verbose=False)[0]
            for i, box in enumerate(results.boxes.xyxy):
                x1, y1, x2, y2 = map(int, box)
                pid = i
                person_crop = frame[y1:y2, x1:x2]

                if person_crop.size == 0:
                    continue

                if pid not in frame_buffer:
                    frame_buffer[pid] = []

                frame_buffer[pid].append(person_crop)
                if len(frame_buffer[pid]) > N_FRAMES:
                    frame_buffer[pid].pop(0)

                if len(frame_buffer[pid]) == N_FRAMES:
                    clip = preprocess_clip(frame_buffer[pid])
                    outputs = movinet_model({'image': clip}, training=False)
                    pred = outputs
                    idx = tf.argmax(pred, axis=-1).numpy()[0]
                    label = movinet_labels[idx]


                    # Simplify label
                    if "run" in label.lower():
                        label = "Running"
                    elif "walk" in label.lower():
                        label = "Walking"
                    else:
                        label = "Standing"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                    cv2.putText(frame, label, (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            stframe.image(frame, channels="BGR",width='stretch')
            time.sleep(0.03)  # ~30 FPS cap

        cap.release()
        st.success("✅ Stream finished.")
