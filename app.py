import os
import base64
import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="FUBLIA AI")

API_KEY = os.getenv("OPENROUTER_API_KEY")

HTML = """
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FUBLIA AI</title>
<style>
body {
    background:#10121a;
    color:white;
    font-family:Arial;
    margin:0;
    padding:20px;
}
h1 {color:#a78bfa;text-align:center;}
.box {
    max-width:650px;
    margin:auto;
}
textarea,input {
    box-sizing:border-box;
    width:100%;
    padding:15px;
    margin:10px 0;
    border-radius:10px;
    background:#222536;
    color:white;
    border:1px solid #555;
}
button {
    width:100%;
    padding:15px;
    background:#7138e8;
    color:white;
    border:0;
    border-radius:10px;
    font-size:17px;
}
#answer {
    white-space:pre-wrap;
    background:#222536;
    padding:15px;
    margin-top:20px;
    border-radius:10px;
}
</style>
</head>
<body>
<div class="box">
<h1>FUBLIA AI</h1>
<p>Твой искусственный интеллект</p>

<input id="model" value="openrouter/auto"
placeholder="Модель">

<textarea id="message" rows="4"
placeholder="Напиши свой вопрос..."></textarea>

<input type="file" id="photo" accept="image/*">

<button onclick="send()">Отправить</button>

<div id="answer">Здесь появится ответ нейросети.</div>
</div>

<script>
async function send() {
    const answer = document.getElementById("answer");
    answer.innerText = "FUBLIA AI думает...";

    let image = null;
    const file = document.getElementById("photo").files[0];

    if (file) {
        image = await new Promise(resolve => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.readAsDataURL(file);
        });
    }

    try {
        const response = await fetch("/api/chat", {
            method:"POST",
            headers:{"Content-Type":"application/json"},
            body:JSON.stringify({
                message:document.getElementById("message").value,
                model:document.getElementById("model").value,
                image:image
            })
        });

        const data = await response.json();
        answer.innerText = data.answer || data.error || "Ошибка";
    } catch(e) {
        answer.innerText = "Ошибка соединения: " + e;
    }
}
</script>
</body>
</html>
"""

class Request(BaseModel):
    message: str
    model: str = "openrouter/auto"
    image: str | None = None

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML

@app.post("/api/chat")
async def chat(req: Request):
    if not API_KEY:
        return {"error": "Не настроен API-ключ OpenRouter"}

    content = [{"type": "text", "text": req.message}]

    if req.image:
        content.append({
            "type": "image_url",
            "image_url": {"url": req.image}
        })

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": req.model,
                    "max_tokens": 1500,
                    "messages": [
                        {"role": "user", "content": content}
                    ]
                }
            )

        result = response.json()

        if response.status_code != 200:
            return {"error": result.get("error", {}).get("message", str(result))}

        return {"answer": result["choices"][0]["message"]["content"]}

    except Exception as e:
        return {"error": str(e)}
