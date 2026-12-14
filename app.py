import os
import sqlite3
import asyncio
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel, Field

APP_TITLE = "FUBLIA AI"
DB_PATH = os.getenv("FUBLIA_DB_PATH", "fublia.db")
API_KEY = os.getenv("OPENROUTER_API_KEY", "")
ADMIN_TOKEN = os.getenv("FUBLIA_ADMIN_TOKEN", "")
API_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_MODELS = 10

app = FastAPI(title=APP_TITLE)


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            model_id TEXT NOT NULL UNIQUE,
            enabled INTEGER NOT NULL DEFAULT 0,
            use_text INTEGER NOT NULL DEFAULT 1,
            use_vision INTEGER NOT NULL DEFAULT 0,
            use_coding INTEGER NOT NULL DEFAULT 1
        )
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            answer TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """)
        conn.execute("""
        INSERT OR IGNORE INTO settings(key,value)
        VALUES('coordinator','')
        """)
        count = conn.execute(
            "SELECT COUNT(*) FROM models"
        ).fetchone()[0]
        if count == 0:
            conn.executemany("""
            INSERT INTO models
            (name,model_id,enabled,use_text,use_vision,use_coding)
            VALUES(?,?,?,?,?,?)
            """, [
                ("DeepSeek", "deepseek/deepseek-chat", 0, 1, 0, 1),
                ("Qwen", "qwen/qwen-2.5-72b-instruct", 0, 1, 0, 1),
                ("Llama", "meta-llama/llama-3.3-70b-instruct", 0, 1, 0, 1),
                ("Gemini", "google/gemini-2.5-flash", 0, 1, 1, 1)
            ])


@app.on_event("startup")
async def startup():
    init_db()


def admin_auth(x_admin_token: Optional[str] = Header(default=None)):
    if not ADMIN_TOKEN:
        raise HTTPException(503, "Не настроен FUBLIA_ADMIN_TOKEN")
    if x_admin_token != ADMIN_TOKEN:
        raise HTTPException(401, "Неверный пароль администратора")
    return True


def get_models():
    with db() as conn:
        return [dict(x) for x in conn.execute(
            "SELECT * FROM models ORDER BY id"
        ).fetchall()]


def setting(key, default=""):
    with db() as conn:
        row = conn.execute(
            "SELECT value FROM settings WHERE key=?", (key,)
        ).fetchone()
        return row["value"] if row else default


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)


class ModelCreate(BaseModel):
    name: str
    model_id: str
    enabled: bool = False
    use_text: bool = True
    use_vision: bool = False
    use_coding: bool = True


class ModelUpdate(BaseModel):
    name: Optional[str] = None
    model_id: Optional[str] = None
    enabled: Optional[bool] = None
    use_text: Optional[bool] = None
    use_vision: Optional[bool] = None
    use_coding: Optional[bool] = None


class CoordinatorUpdate(BaseModel):
    model_id: str


def detect_task(message):
    words = ("код", "программ", "python", "javascript", "html")
    return "use_coding" if any(w in message.lower() for w in words) else "use_text"


def select_models(task):
    return [m for m in get_models() if m["enabled"] and m[task]][:MAX_MODELS]


async def ask_model(client, model_id, prompt, system=None):
    if not API_KEY:
        raise RuntimeError("На сервере не настроен OPENROUTER_API_KEY")

    response = await client.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
            "X-Title": APP_TITLE
        },
        json={
            "model": model_id,
            "messages": [
                {"role": "system", "content": system or
                 "Ты помощник FUBLIA AI. Отвечай точно и по-русски."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3,
            "max_tokens": 2500
        }
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"{model_id}: HTTP {response.status_code}: {response.text[:300]}"
        )
    return response.json()["choices"][0]["message"]["content"]


async def run_ai(question, task):
    selected = select_models(task)
    if not selected:
        raise HTTPException(400, "Нет включённых моделей для этой задачи")

    async with httpx.AsyncClient(timeout=120) as client:
        results = await asyncio.gather(
            *[ask_model(client, m["model_id"], question) for m in selected],
            return_exceptions=True
        )

        opinions = {}
        errors = []
        for model, result in zip(selected, results):
            if isinstance(result, Exception):
                errors.append(f"{model['name']}: {result}")
            else:
                opinions[model["name"]] = result

        if not opinions:
            raise HTTPException(502, "Все модели недоступны: " + "; ".join(errors))

        coordinator = setting("coordinator")
        available = [m["model_id"] for m in selected]
        if coordinator not in available:
            coordinator = next(
                (m["model_id"] for m in selected), ""
            )

        if len(opinions) == 1:
            answer = next(iter(opinions.values()))
        else:
            combined = "\n\n".join(
                f"{name}:\n{text}" for name, text in opinions.items()
            )
            prompt = (
                "Ты координатор FUBLIA AI. Сравни ответы, "
                "найди противоречия и сформируй один точный ответ.\n\n"
                f"Вопрос: {question}\n\nОтветы:\n{combined}"
            )
            try:
                answer = await ask_model(
                    client, coordinator, prompt,
                    "Ты главный координатор FUBLIA AI."
                )
            except Exception:
                answer = combined

    with db() as conn:
        conn.execute(
            "INSERT INTO history(question,answer) VALUES(?,?)",
            (question, answer)
        )

    return {
        "answer": answer,
        "models_used": len(opinions),
        "models_total": len(selected),
        "models": list(opinions.keys()),
        "errors": errors
    }


@app.get("/")
async def home():
    return {"app": APP_TITLE, "status": "online"}


@app.get("/api/models")
async def list_models():
    return {
        "models": get_models(),
        "coordinator": setting("coordinator")
    }


@app.post("/api/models", dependencies=[Depends(admin_auth)])
async def add_model(req: ModelCreate):
    if len(get_models()) >= MAX_MODELS:
        raise HTTPException(400, f"Максимум {MAX_MODELS} моделей")
    try:
        with db() as conn:
            cur = conn.execute("""
            INSERT INTO models
            (name,model_id,enabled,use_text,use_vision,use_coding)
            VALUES(?,?,?,?,?,?)
            """, (
                req.name, req.model_id, int(req.enabled),
                int(req.use_text), int(req.use_vision), int(req.use_coding)
            ))
        return {"ok": True, "id": cur.lastrowid}
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Такая модель уже добавлена")


@app.patch("/api/models/{model_id}", dependencies=[Depends(admin_auth)])
async def update_model(model_id: int, req: ModelUpdate):
    values = req.model_dump(exclude_unset=True)
    if not values:
        raise HTTPException(400, "Нет изменений")
    for key in ("enabled", "use_text", "use_vision", "use_coding"):
        if key in values:
            values[key] = int(values[key])
    with db() as conn:
        if not conn.execute(
            "SELECT id FROM models WHERE id=?", (model_id,)
        ).fetchone():
            raise HTTPException(404, "Модель не найдена")
        assignments = ", ".join(f"{key}=?" for key in values)
        conn.execute(
            f"UPDATE models SET {assignments} WHERE id=?",
            (*values.values(), model_id)
        )
    return {"ok": True}


@app.delete("/api/models/{model_id}", dependencies=[Depends(admin_auth)])
async def delete_model(model_id: int):
    with db() as conn:
        row = conn.execute(
            "SELECT model_id FROM models WHERE id=?", (model_id,)
        ).fetchone()
        if not row:
            raise HTTPException(404, "Модель не найдена")
        if setting("coordinator") == row["model_id"]:
            conn.execute(
                "UPDATE settings SET value='' WHERE key='coordinator'"
            )
        conn.execute("DELETE FROM models WHERE id=?", (model_id,))
    return {"ok": True}


@app.put("/api/settings/coordinator", dependencies=[Depends(admin_auth)])
async def set_coordinator(req: CoordinatorUpdate):
    if not any(m["model_id"] == req.model_id for m in get_models()):
        raise HTTPException(404, "Модель не найдена в каталоге")
    with db() as conn:
        conn.execute("""
        INSERT INTO settings(key,value) VALUES('coordinator',?)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value
        """, (req.model_id,))
    return {"ok": True}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    return await run_ai(req.message.strip(), detect_task(req.message))


@app.get("/api/history")
async def history():
    with db() as conn:
        rows = conn.execute(
            "SELECT id,question,answer,created_at FROM history "
            "ORDER BY id DESC LIMIT 100"
        ).fetchall()
    return {"history": [dict(x) for x in rows]}
