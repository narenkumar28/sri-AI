
import os
import json
import urllib.request
import urllib.error
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

url = "https://generativelanguage.googleapis.com/v1beta/interactions"

payload = {
    "model": "gemini-3.8-flash",
    "input": "Reply in one short sentence: Hello Gemini!"
}

request = urllib.request.Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={
        "Content-Type": "application/json",
        "x-goog-api-key": api_key
    },
    method="POST"
)

print("Connecting to Gemini Interactions API...")

try:
    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.loads(response.read().decode())

        print("HTTP STATUS:", response.status)
        print("INTERACTION STATUS:", result.get("status"))

        for step in result.get("steps", []):
            if step.get("type") == "model_output":
                for item in step.get("content", []):
                    if item.get("type") == "text":
                        print("\nGEMINI RESPONSE:")
                        print(item.get("text"))

except urllib.error.HTTPError as e:
    print("HTTP ERROR:", e.code)
    print(e.read().decode()[:2000])

except Exception as e:
    print("ERROR:", type(e).__name__)
    print(str(e))
