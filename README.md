# AI-Powered Multimodal Assistant

## Project Overview

The **AI-Powered Multimodal Assistant** is a Python-based web
application that allows users to interact with an AI assistant using
different types of input: text, images, audio, and video. The
application uses the Groq API for AI-powered text responses, image
understanding, and audio transcription. OpenCV is used for video frame
processing, while Streamlit provides the interactive web interface.

The text assistant includes Groq built-in browser search for recent and
real-time information. Image and video analysis continue to use the
configured vision model.

## Main Features

### Text-Based Conversation

-   Users can type questions and prompts in the chat interface.
-   The application sends text prompts to the configured Groq model.
-   The sidebar Web Search toggle enables Groq browser search for current
    information.
-   Browser search is used automatically only when relevant.
-   If the primary model quota is exhausted, text chat falls back to
    `llama-3.3-70b-versatile`.
-   AI-generated responses are displayed in the chat.
-   Follow-up questions can be asked during a conversation.

### Image Understanding

-   Users can upload images through the application.
-   The configured Groq vision model analyses the image.
-   Users can ask questions about the uploaded image.
-   The assistant generates responses based on the image and the user's
    question.

### Video Understanding

-   Users can upload video files.
-   OpenCV is used to process videos and extract selected frames.
-   The selected frames are passed to the configured vision model for
    analysis.
-   Users can ask questions about the video content.

### Audio Transcription

-   Users can upload audio files.
-   The configured Groq Whisper transcription model converts spoken
    content into text.
-   The extracted transcription is displayed to the user.

### Local Data Storage

-   Chat history can be stored in JSON format when persistence is
    enabled in the application.
-   Uploaded media can be saved in local folders when local saving is
    enabled.
-   Streamlit session state can be used to maintain interaction state
    during a session.

## Technologies Used

  -----------------------------------------------------------------------
  Technology                          Purpose
  ----------------------------------- -----------------------------------
  Python                              Main programming language

  Streamlit                           Web application and chat interface

  Groq API                            AI text responses and supported
                                      media-related AI tasks

  Groq Vision Model                   Image and extracted video-frame
                                      analysis

  Groq Whisper Model                  Audio transcription

  OpenCV                              Video reading and frame extraction

  JSON                                Structured storage for chat
                                      history, if enabled

  Local File System                   Local media and application data
                                      storage

  Python-dotenv                       Loading configuration values from a
                                      `.env` file, if used

  Visual Studio Code                  Development environment
  -----------------------------------------------------------------------

## System Workflow

1.  The user opens the Streamlit application.
2.  The user enters a text prompt or uploads an image, audio file, or
    video.
3.  The application identifies the input type.
4.  The relevant Python processing function prepares the input.
5.  Text prompts are sent to the configured Groq text model.
6.  Images are sent to the configured Groq vision model.
7.  Audio files are sent to the configured Groq transcription model.
8.  Videos are processed using OpenCV to extract selected frames, which
    are then analysed using the vision model.
9.  The application receives the AI response or transcription.
10. The result is displayed in the chat interface.
11. Conversation history and media files are saved locally if the
    corresponding storage functionality is enabled.

## System Architecture

``` text
                   +----------------------+
                   |         USER         |
                   | Text / Image / Audio |
                   |       / Video        |
                   +----------+-----------+
                              |
                              v
                   +----------------------+
                   |  STREAMLIT INTERFACE |
                   +----------+-----------+
                              |
                              v
                   +----------------------+
                   | PYTHON APPLICATION   |
                   |   INPUT PROCESSING   |
                   +----------+-----------+
                              |
           +------------------+------------------+
           |                  |                  |
           v                  v                  v
     +-----------+      +-----------+      +-----------+
     |   TEXT    |      |   IMAGE   |      |   AUDIO   |
     | PROCESSING|      | PROCESSING|      |PROCESSING |
     +-----+-----+      +-----+-----+      +-----+-----+
           |                  |                  |
           v                  v                  v
     +-----------+      +-----------+      +-----------+
     | GROQ TEXT |      | GROQ      |      | GROQ      |
     |   MODEL   |      | VISION    |      | WHISPER   |
     +-----+-----+      +-----+-----+      +-----+-----+
           |                  |                  |
           +------------------+------------------+
                              |
                    VIDEO PATH |
                              v
                    +----------------+
                    | OPENCV FRAME    |
                    | EXTRACTION     |
                    +-------+--------+
                            |
                            v
                    +----------------+
                    | GROQ VISION    |
                    | ANALYSIS       |
                    +-------+--------+
                            |
                            v
                   +----------------------+
                   | DISPLAY AI RESPONSE |
                   | / AUDIO TRANSCRIPT  |
                   +----------+-----------+
                              |
                              v
                   +----------------------+
                   | LOCAL STORAGE        |
                   | (WHEN ENABLED)       |
                   +----------------------+
```

## Software Requirements

-   Operating System: Windows 10 or Windows 11
-   Programming Language: Python
-   IDE: Visual Studio Code
-   User Interface Framework: Streamlit
-   AI Service: Groq API
-   Video Processing: OpenCV
-   Storage: JSON and local file system, where implemented
-   Internet connection: Required for Groq API requests

## Suggested Hardware Requirements

-   Processor: Intel Core i3 or equivalent
-   RAM: 4 GB or higher
-   Free storage: Approximately 5 GB for development files and media
-   Device: Desktop or laptop
-   Internet: Stable internet connection

These are suggested development requirements, not measured performance
limits.

## Project Folder Structure

The folder names below are an example. Keep the actual names used in
your project.

``` text
Multimodal-AI-Assistant/
|
|-- app.py
|-- video_processor.py
|-- .env
|-- chat_history.json
|-- uploads/
|   |-- images/
|   |-- audio/
|   |-- videos/
|
|-- README.md
```

### File and Folder Description

-   `app.py` -- Main Streamlit application. Handles the interface, user
    inputs, Groq API calls, and response display.
-   `video_processor.py` -- Video processing functions, such as reading
    videos and extracting frames, if maintained in a separate module.
-   `.env` -- Stores private configuration values such as the Groq API
    key, if the project uses this file. Do not publish API keys.
-   `chat_history.json` -- Stores conversation history if JSON
    persistence is implemented.
-   `uploads/images/` -- Local image upload folder, if local saving is
    enabled.
-   `uploads/audio/` -- Local audio upload folder, if local saving is
    enabled.
-   `uploads/videos/` -- Local video upload folder, if local saving is
    enabled.
-   `README.md` -- Project description, features, technologies,
    workflow, and setup notes.

## Running the Project

1.  Install Python on the computer.
2.  Open the project folder in Visual Studio Code.
3.  Open the terminal in the project folder.
4.  Install the packages required by the application. Install the
    packages actually imported by the project, for example:

``` bash
python -m pip install streamlit groq python-dotenv opencv-python
```

5.  Configure the Groq API key using the method implemented in the
    project. If using a `.env` file, keep the key private.
6.  Run the Streamlit application:

``` bash
streamlit run app.py
```

The exact installation command may need additional packages depending on
the imports in the current source code.

## Current Project Scope

**Included in the current version:** - Text-based AI conversation -
Image understanding - Video frame extraction and analysis -
Audio-to-text transcription - Chat interface - Local storage
functionality where implemented

**Not included in the current version:** - Tavily API integration -
Real-time web search - Latest news retrieval - Live current-affairs
updates - Real-time trend tracking - Gemini API integration

## Advantages

-   Combines multiple input types in one application.
-   Allows users to ask questions about uploaded images.
-   Supports video analysis through selected frame extraction.
-   Converts supported audio input into text.
-   Provides an interactive web interface.
-   Can retain conversation data using local storage where implemented.
-   Uses API-based AI processing rather than requiring large AI models
    to run locally.

## Limitations

-   An internet connection is required for Groq API requests.
-   Available models, rate limits, and supported input formats depend on
    the Groq account and current API support.
-   Large media files may require file-size limits, compression, or
    frame selection.
-   Video analysis is based on selected frames and may not represent
    every moment in the video.
-   Audio transcription quality depends on recording clarity, language,
    and model support.
-   Local file and JSON storage may not be suitable for large-scale
    multi-user deployment.

## Future Enhancements

The following are possible future additions and are not part of the
current version:

-   Real-time web search and latest news retrieval.
-   More language options for audio transcription.
-   Advanced video summarization.
-   User authentication and separate user chat histories.
-   Database integration for scalable storage.
-   Exporting conversations and transcripts.

## Important Configuration Notes

-   Confirm the exact Groq model identifiers in the current application
    code and ensure they are supported by the Groq account.
-   Keep API keys private. Do not commit `.env` files containing secrets
    to a public repository.
-   Confirm the actual upload formats, file-size limits, video
    frame-selection method, and storage behaviour from the source code
    before presenting them as fixed specifications.
-   This README describes the intended existing project scope. Update it
    if the implementation changes.




python -m pip install -r requirements.t
How to run Streamlit application

or 

python -m streamlit run app.py


