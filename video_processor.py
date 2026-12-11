
import cv2
import os

def extract_video_frames(video_path, output_folder, frame_interval=5):
    os.makedirs(output_folder, exist_ok=True)

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise ValueError("Unable to open the video file.")

    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        video.release()
        raise ValueError("Unable to read video frame rate.")

    duration = total_frames / fps
    frame_step = max(1, int(fps * frame_interval))

    extracted_frames = []
    frame_number = 0
    saved_count = 0

    while True:
        success, frame = video.read()

        if not success:
            break

        if frame_number % frame_step == 0:
            frame_path = os.path.join(
                output_folder,
                f"frame_{saved_count}.jpg"
            )

            cv2.imwrite(frame_path, frame)
            extracted_frames.append(frame_path)
            saved_count += 1

        frame_number += 1

    video.release()

    return {
        "frames": extracted_frames,
        "duration": round(duration, 2),
        "fps": fps,
        "total_frames": total_frames
    }
