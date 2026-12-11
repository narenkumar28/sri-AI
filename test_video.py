
from video_processor import extract_video_frames
import os

video_path = input("Enter your video file path: ")

output_folder = "uploads/videos/extracted_frames"

try:
    result = extract_video_frames(
        video_path,
        output_folder,
        frame_interval=5
    )

    print("\nVIDEO PROCESSING SUCCESSFUL!")
    print("Duration:", result["duration"], "seconds")
    print("Total frames:", result["total_frames"])
    print("Extracted frames:", len(result["frames"]))

    print("\nExtracted frame locations:")
    for frame in result["frames"]:
        print(frame)

except Exception as e:
    print("Video processing error:", e)
