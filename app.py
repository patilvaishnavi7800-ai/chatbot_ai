import json
import os
from flask import Flask, Response, render_template, request, stream_with_context
from groq import Groq

app = Flask(__name__, template_folder="templets")

MODEL_NAME = "openai/gpt-oss-20b"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    messages = data.get("messages", [])

    if not isinstance(messages, list) or not messages:
        return {"error": "Messages must be a non-empty list."}, 400

    api_key = os.environ.get("GROO_API_KEY","") or os.environ.get("GROQ_API_KEY")
    if not api_key:
        return {"error": "Missing API key. Set GROO_API_KEY in environment variables."}, 500

    client = Groq(api_key=api_key)

    chat_messages = [
        {
            "role": "system",
            "content": "You are a helpful, friendly, and concise AI assistant.",
        }
    ]
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            chat_messages.append({"role": role, "content": content})

    @stream_with_context
    def generate():
        try:
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=chat_messages,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    payload = json.dumps({"content": delta})
                    yield f"data: {payload}\n\n"
        except Exception as exc:
            error_payload = json.dumps({"error": str(exc)})
            yield f"data: {error_payload}\n\n"
        finally:
            yield "data: [done]\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)