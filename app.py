
import os
import json
import base64
import mimetypes
import uuid
import re
import cv2
import streamlit as st

from dotenv import load_dotenv
from groq import Groq
from video_processor import extract_video_frames


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

TEXT_MODEL = "openai/gpt-oss-20b"
TEXT_FALLBACK_MODEL = "llama-3.3-70b-versatile"
VISION_MODEL = "qwen/qwen3.8-27b"
AUDIO_MODEL = "whisper-large-v3"

HISTORY_FILE = "chat_history.json"

IMAGE_FOLDER = "uploads/images"
VIDEO_FOLDER = "uploads/videos"
AUDIO_FOLDER = "uploads/audio"

os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(VIDEO_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)

st.set_page_config(
    page_title="AI-Powered Multimodal Assistant",
    page_icon="🤖",
    layout="wide"
)


# -----------------------------------------
# API CONNECTION
# -----------------------------------------

if not GROQ_API_KEY:
    st.error("Groq API key not found. Check your .env file.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)


# -----------------------------------------
# LOCAL CHAT STORAGE
# -----------------------------------------

def load_chat_history():

    if os.path.exists(HISTORY_FILE):

        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as file:
                return json.load(file)

        except (json.JSONDecodeError, OSError):
            return []

    return []


def save_chat_history(messages):

    safe_messages = []

    for message in messages:

        safe_messages.append({
            "role": message["role"],
            "content": message["content"]
        })

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:

        json.dump(
            safe_messages,
            file,
            indent=4,
            ensure_ascii=False
        )


# -----------------------------------------
# IMAGE ENCODING
# -----------------------------------------

def encode_image(image_bytes, mime_type):

    base64_image = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    return f"data:{mime_type};base64,{base64_image}"


# -----------------------------------------
# VIDEO FRAME ENCODING
# -----------------------------------------

def encode_video_frame(frame_path):

    frame = cv2.imread(frame_path)

    if frame is None:
        raise ValueError("Unable to read an extracted video frame.")

    max_width = 512

    height, width = frame.shape[:2]

    if width > max_width:

        new_height = int(height * max_width / width)

        frame = cv2.resize(
            frame,
            (max_width, new_height)
        )

    success, encoded_frame = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 50]
    )

    if not success:
        raise ValueError("Unable to encode video frame.")

    return encode_image(
        encoded_frame.tobytes(),
        "image/jpeg"
    )


# -----------------------------------------
# AUDIO TRANSCRIPTION
# -----------------------------------------

def transcribe_audio(audio_bytes, filename):

    response = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model=AUDIO_MODEL,
        response_format="json",
        temperature=0.0
    )

    return response.text


# -----------------------------------------
# TEXT CHAT
# -----------------------------------------

def ask_text_model(messages, web_search_enabled):

    request = {
        "model": TEXT_MODEL,
        "messages": messages,
        "max_completion_tokens": 1200
    }

    if web_search_enabled:

        request["tools"] = [
            {
                "type": "browser_search"
            }
        ]
        request["tool_choice"] = "auto"

    try:

        response = client.chat.completions.create(
            **request
        )

        return response.choices[0].message.content

    except Exception as error:

        error_text = str(error)

        if (
            getattr(error, "status_code", None) == 429
            or "429" in error_text
            or "rate_limit" in error_text.lower()
        ):

            try:

                fallback_response = client.chat.completions.create(
                    model=TEXT_FALLBACK_MODEL,
                    messages=messages,
                    max_completion_tokens=1200
                )

                answer = fallback_response.choices[0].message.content

                return (
                    f"{answer}\n\n"
                    "_Note: The primary model reached its quota; "
                    f"this response uses `{TEXT_FALLBACK_MODEL}` "
                    "and web search is unavailable for this response._"
                )

            except Exception:

                raise RuntimeError(
                    "Groq daily token quota exhausted. "
                    "Wait for the displayed retry time or upgrade "
                    "the Groq account billing tier."
                ) from error

        raise


# -----------------------------------------
# IMAGE AND VIDEO ANALYSIS
# -----------------------------------------

def ask_vision_model(messages, image_data_urls):

    vision_messages = []

    vision_messages.append({
        "role": "system",
        "content": (
            "You are a helpful multimodal AI assistant. "
            "Analyze the provided visual content carefully. "
            "Answer questions accurately based on visible information. "
            "If the images are sampled frames from a video, "
            "understand them in chronological order and explain "
            "the visible events. Do not invent actions, speech, "
            "or audio that cannot be observed. "
            "If something is uncertain, clearly mention it. "
            "Respond in the language requested by the user."
        )
    })

    for message in messages[1:]:

        vision_messages.append({
            "role": message["role"],
            "content": message["content"]
        })

    if not vision_messages:
        raise ValueError("No user message found.")

    latest_message = vision_messages[-1]

    visual_content = [
        {
            "type": "text",
            "text": latest_message["content"]
        }
    ]

    for image_url in image_data_urls:

        visual_content.append({
            "type": "image_url",
            "image_url": {
                "url": image_url
            }
        })

    vision_messages[-1] = {
        "role": "user",
        "content": visual_content
    }

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=vision_messages,
        max_completion_tokens=1200
    )

    return response.choices[0].message.content


# -----------------------------------------
# SESSION STATE
# -----------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = load_chat_history()

if "active_image" not in st.session_state:
    st.session_state.active_image = None

if "active_image_name" not in st.session_state:
    st.session_state.active_image_name = None

if "active_video_frames" not in st.session_state:
    st.session_state.active_video_frames = []

if "active_video_name" not in st.session_state:
    st.session_state.active_video_name = None

if "active_video_path" not in st.session_state:
    st.session_state.active_video_path = None


# -----------------------------------------
# SIDEBAR
# -----------------------------------------

with st.sidebar:

    st.header("⚙️ Settings")

    st.success("Groq API Connected")

    st.write("Text Model:")
    st.code(TEXT_MODEL)

    st.write("Vision Model:")
    st.code(VISION_MODEL)

    st.write("Audio Model:")
    st.code(AUDIO_MODEL)

    st.write("Storage: Local JSON + Media Files")

    st.divider()

    web_search_enabled = st.toggle(
        "🌐 Web Search",
        value=True,
        help=(
            "Allow Groq browser search for recent and "
            "real-time information in text chats."
        )
    )

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []

        st.session_state.active_image = None
        st.session_state.active_image_name = None

        st.session_state.active_video_frames = []
        st.session_state.active_video_name = None
        st.session_state.active_video_path = None

        save_chat_history([])

        st.rerun()


# -----------------------------------------
# MAIN INTERFACE
# -----------------------------------------

st.title("🤖 AI-Powered Multimodal Assistant")

st.caption(
    "Chat with AI, search the latest web information, "
    "and upload images, videos or audio."
)

st.divider()


# -----------------------------------------
# ACTIVE IMAGE DISPLAY
# -----------------------------------------

if st.session_state.active_image:

    st.subheader("📷 Active Image")

    st.caption(st.session_state.active_image_name)

    image_bytes = base64.b64decode(
        st.session_state.active_image.split(",", 1)[1]
    )

    st.image(image_bytes, width=350)


# -----------------------------------------
# ACTIVE VIDEO DISPLAY
# -----------------------------------------

elif st.session_state.active_video_frames:

    st.subheader("🎬 Active Video")

    st.caption(st.session_state.active_video_name)

    st.video(st.session_state.active_video_path)

    st.success(
        f"Video ready for AI analysis. "
        f"{len(st.session_state.active_video_frames)} frames selected."
    )


# -----------------------------------------
# REMOVE ACTIVE MEDIA
# -----------------------------------------

if (
    st.session_state.active_image
    or st.session_state.active_video_frames
):

    if st.button("Remove Active Media"):

        st.session_state.active_image = None
        st.session_state.active_image_name = None

        st.session_state.active_video_frames = []
        st.session_state.active_video_name = None
        st.session_state.active_video_path = None

        st.rerun()


st.divider()


# -----------------------------------------
# DISPLAY CHAT HISTORY
# -----------------------------------------

st.subheader("💬 Chat")

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# -----------------------------------------
# CHAT INPUT WITH MEDIA ATTACHMENT
# -----------------------------------------

submission = st.chat_input(
    "Ask something or attach an image, video or audio...",
    accept_file=True,
    file_type=[
        "jpg",
        "jpeg",
        "png",
        "webp",
        "mp4",
        "mov",
        "avi",
        "mkv",
        "webm",
        "mp3",
        "wav",
        "m4a",
        "ogg",
        "flac",
        "mpga",
        "mpeg"
    ],
    max_upload_size=100
)


# -----------------------------------------
# PROCESS UPLOADED MEDIA
# -----------------------------------------

if submission:

    prompt = submission.text.strip()
    uploaded_files = submission.files

    try:

        if len(uploaded_files) > 1:

            st.error("Please upload only one file at a time.")
            st.stop()

        audio_transcript = None
        audio_filename = None

        # ---------------------------------
        # CHECK UPLOADED FILE
        # ---------------------------------

        if uploaded_files:

            uploaded_file = uploaded_files[0]

            file_extension = os.path.splitext(
                uploaded_file.name
            )[1].lower()

            file_id = uuid.uuid4().hex

            # ---------------------------------
            # IMAGE UPLOAD
            # ---------------------------------

            if file_extension in [
                ".jpg",
                ".jpeg",
                ".png",
                ".webp"
            ]:

                image_bytes = uploaded_file.getvalue()

                if len(image_bytes) > 20 * 1024 * 1024:

                    st.error("Image size must be below 20 MB.")
                    st.stop()

                mime_type = mimetypes.guess_type(
                    uploaded_file.name
                )[0]

                if mime_type not in [
                    "image/jpeg",
                    "image/png",
                    "image/webp"
                ]:

                    st.error("Unsupported image format.")
                    st.stop()

                image_path = os.path.join(
                    IMAGE_FOLDER,
                    f"{file_id}{file_extension}"
                )

                with open(image_path, "wb") as file:
                    file.write(image_bytes)

                st.session_state.active_image = encode_image(
                    image_bytes,
                    mime_type
                )

                st.session_state.active_image_name = uploaded_file.name

                st.session_state.active_video_frames = []
                st.session_state.active_video_name = None
                st.session_state.active_video_path = None

                if not prompt:

                    prompt = "Please describe this image in detail."

            # ---------------------------------
            # VIDEO UPLOAD
            # ---------------------------------

            elif file_extension in [
                ".mp4",
                ".mov",
                ".avi",
                ".mkv",
                ".webm"
            ]:

                video_bytes = uploaded_file.getvalue()

                if len(video_bytes) > 100 * 1024 * 1024:

                    st.error("Video size must be below 100 MB.")
                    st.stop()

                video_path = os.path.join(
                    VIDEO_FOLDER,
                    f"{file_id}{file_extension}"
                )

                with open(video_path, "wb") as file:
                    file.write(video_bytes)

                frame_folder = os.path.join(
                    VIDEO_FOLDER,
                    f"{file_id}_frames"
                )

                with st.spinner(
                    "Processing video and extracting frames..."
                ):

                    result = extract_video_frames(
                        video_path,
                        frame_folder,
                        frame_interval=2
                    )

                    frame_paths = result["frames"]

                    if not frame_paths:

                        raise ValueError(
                            "No frames could be extracted from this video."
                        )

                    if len(frame_paths) > 2:

                        indexes = [
                            0,
                            len(frame_paths) - 1
                        ]

                        selected_paths = [
                            frame_paths[index]
                            for index in indexes
                        ]

                    else:

                        selected_paths = frame_paths

                    encoded_frames = []

                    for frame_path in selected_paths:

                        encoded_frames.append(
                            encode_video_frame(frame_path)
                        )

                    st.session_state.active_video_frames = encoded_frames

                    st.session_state.active_video_name = uploaded_file.name

                    st.session_state.active_video_path = video_path

                st.session_state.active_image = None
                st.session_state.active_image_name = None

                if not prompt:

                    prompt = (
                        "Please analyze this video and provide "
                        "a detailed description of what is happening."
                    )

            # ---------------------------------
            # AUDIO UPLOAD
            # ---------------------------------

            elif file_extension in [
                ".mp3",
                ".wav",
                ".m4a",
                ".ogg",
                ".flac",
                ".mpga",
                ".mpeg"
            ]:

                audio_bytes = uploaded_file.getvalue()

                if len(audio_bytes) > 25 * 1024 * 1024:

                    st.error(
                        "Audio size must be below 25 MB."
                    )
                    st.stop()

                audio_path = os.path.join(
                    AUDIO_FOLDER,
                    f"{file_id}{file_extension}"
                )

                with open(audio_path, "wb") as file:
                    file.write(audio_bytes)

                audio_filename = uploaded_file.name

                with st.spinner(
                    "🎧 AI is listening to your audio and converting speech into text..."
                ):

                    audio_transcript = transcribe_audio(
                        audio_bytes,
                        uploaded_file.name
                    )

                # Audio is processed separately from active image/video.
                st.session_state.active_image = None
                st.session_state.active_image_name = None

                st.session_state.active_video_frames = []
                st.session_state.active_video_name = None
                st.session_state.active_video_path = None

            else:

                st.error("Unsupported file type.")
                st.stop()

        # ---------------------------------
        # DISPLAY AUDIO TRANSCRIPTION
        # ---------------------------------

        if audio_transcript is not None:

            if not audio_transcript.strip():

                st.warning(
                    "No clear speech was detected in this audio."
                )

            else:

                st.session_state.messages.append({
                    "role": "user",
                    "content": f"🎧 Uploaded audio: {audio_filename}"
                })

                transcript_message = (
                    f"### 🎧 Audio Transcription\n\n"
                    f"{audio_transcript}"
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": transcript_message
                })

                with st.chat_message("user"):

                    st.markdown(
                        f"🎧 Uploaded audio: **{audio_filename}**"
                    )

                with st.chat_message("assistant"):

                    st.markdown(transcript_message)

                save_chat_history(
                    st.session_state.messages
                )

        # ---------------------------------
        # PROCESS NORMAL CHAT / IMAGE / VIDEO
        # ---------------------------------

        elif prompt:

            st.session_state.messages.append({
                "role": "user",
                "content": prompt
            })

            with st.chat_message("user"):

                st.markdown(prompt)

            with st.chat_message("assistant"):

                try:

                    with st.spinner(
                        "AI is analyzing your request..."
                    ):

                        api_messages = [
                            {
                                "role": "system",
                                "content": (
                                    "You are a helpful AI assistant. "
                                    "Give clear, accurate and friendly answers. "
                                    "For web-search answers, prefer recent "
                                    "information, mention when information is "
                                    "time-sensitive, and keep the search "
                                    "citations supplied by the browser tool."
                                )
                            }
                        ] + st.session_state.messages

                        if st.session_state.active_image:

                            answer = ask_vision_model(
                                api_messages,
                                [st.session_state.active_image]
                            )

                        elif st.session_state.active_video_frames:

                            answer = ask_vision_model(
                                api_messages,
                                st.session_state.active_video_frames
                            )

                        else:

                            answer = ask_text_model(
                                api_messages,
                                web_search_enabled
                            )

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                    save_chat_history(
                        st.session_state.messages
                    )

                except Exception as error:

                    error_text = str(error)

                    if (
                        getattr(error, "status_code", None) == 429
                        or "429" in error_text
                        or "rate_limit" in error_text.lower()
                        or "daily token quota exhausted" in error_text.lower()
                    ):

                        retry_match = re.search(
                            r"try again in ([^.]+)",
                            error_text,
                            re.IGNORECASE
                        )

                        retry_text = ""

                        if retry_match:
                            retry_text = (
                                f" The reported wait time is "
                                f"{retry_match.group(1).strip()}."
                            )

                        st.warning(
                            "Groq daily token quota reached."
                            f"{retry_text} "
                            "Please wait before retrying or update the "
                            "Groq account billing tier."
                        )

                        st.link_button(
                            "Open Groq Billing",
                            "https://console.groq.com/settings/billing",
                            use_container_width=True
                        )

                    else:

                        st.error(f"AI API Error: {error}")

                    print(
                        "API ERROR:",
                        type(error).__name__,
                        str(error)
                    )

    except Exception as error:

        st.error(f"Media Processing Error: {error}")

        print(
            "MEDIA ERROR:",
            type(error).__name__,
            str(error)
        )


# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.caption(
    "AI-Powered Multimodal Assistant | "
    "Python + Streamlit + Groq API"
)
