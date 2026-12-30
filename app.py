import json
import os
from flask import Flask, Response, render_template, request, stream_with_context
from groq import Groq

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    raw_messages = data.get("messages", [])
    messages = [
        {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
        for m in raw_messages
        if isinstance(m, dict) and m.get("content")
    ]

    if not messages:
        return {"error": "No messages provided."}, 400

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        def missing_key_stream():
            err = json.dumps({"error": "GROQ_API_KEY environment variable is not set."})
            yield f"data: {err}\n\n"
            yield "data: [DONE]\n\n"

        return Response(
            stream_with_context(missing_key_stream()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    client = Groq(api_key=api_key)

    def generate():
        try:
            stream = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[
                    {"role": "system", "content": "You are a helpful, friendly AI assistant."},
                    *messages,
                ],
                stream=True,
            )

            for part in stream:
                delta = part.choices[0].delta.content if part.choices else None
                if delta:
                    chunk = json.dumps({"content": delta})
                    yield f"data: {chunk}\n\n"
        except Exception as exc:
            err = json.dumps({"error": str(exc)})
            yield f"data: {err}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)