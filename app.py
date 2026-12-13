import os
import json
import sqlite3
import asyncio
import secrets
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Header, Depends, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse, Response
from pydantic import BaseModel, Field

APP_TITLE = "FUBLIA AI"
DB_PATH = os.getenv("FUBLIA_DB_PATH", "fublia.db")
API_KEY = os.getenv("OPENROUTER_API_KEY", "")
ADMIN_TOKEN = os.getenv("FUBLIA_ADMIN_TOKEN", "")
API_URL = "https://openrouter.ai/api/v1/chat/completions"

MAX_MODELS = 8
MAX_FILE_SIZE = 15 * 1024 * 1024
TIMEOUT = 120

app = FastAPI(title=APP_TITLE)


# =====================================
# DATABASE
# =====================================

def connect_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with connect_db() as conn:

        conn.execute("""
        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            model_id TEXT NOT NULL,
            enabled INTEGER DEFAULT 1,
            use_text INTEGER DEFAULT 1,
            use_vision INTEGER DEFAULT 0,
            use_documents INTEGER DEFAULT 1,
            use_coding INTEGER DEFAULT 1
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT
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
        INSERT OR IGNORE INTO settings
        VALUES ('coordinator', 'openai/gpt-4.1')
        """)

        # Начальные модели добавляются только при первой установке.
        count = conn.execute(
            "SELECT COUNT(*) FROM models"
        ).fetchone()[0]

        if count == 0:
            starter = [
                ("GPT", "openai/gpt-4.1", 1, 0, 1, 1),
                ("Claude", "anthropic/claude-sonnet-4", 1, 0, 1, 1),
                ("Gemini", "google/gemini-2.5-pro", 1, 1, 1, 1),
                ("DeepSeek", "deepseek/deepseek-chat", 1, 0, 1, 1),
            ]

            conn.executemany("""
            INSERT INTO models
            (name,model_id,use_text,use_vision,use_documents,use_coding)
            VALUES (?,?,?,?,?,?)
            """, starter)


@app.on_event("startup")
async def startup():
    init_db()


def get_models():
    with connect_db() as conn:
        return [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM models ORDER BY id"
            ).fetchall()
        ]


def get_setting(key, default=""):
    with connect_db() as conn:
        row = conn.execute(
            "SELECT value FROM settings WHERE key=?",
            (key,)
        ).fetchone()

        return row["value"] if row else default


# =====================================
# ADMIN SECURITY
# =====================================

def admin_auth(
    x_admin_token: Optional[str] = Header(default=None)
):
    if not ADMIN_TOKEN:
        raise HTTPException(
            503,
            "Настрой FUBLIA_ADMIN_TOKEN в Render."
        )

    if not x_admin_token or not secrets.compare_digest(
        x_admin_token, ADMIN_TOKEN
    ):
        raise HTTPException(401, "Неверный пароль администратора.")

    return True


# =====================================
# REQUEST MODELS
# =====================================

class ChatRequest(BaseModel):
    message: str = ""


class ModelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    model_id: str = Field(min_length=1, max_length=200)
    enabled: bool = True
    use_text: bool = True
    use_vision: bool = False
    use_documents: bool = True
    use_coding: bool = True


class ModelUpdate(BaseModel):
    name: Optional[str] = None
    model_id: Optional[str] = None
    enabled: Optional[bool] = None
    use_text: Optional[bool] = None
    use_vision: Optional[bool] = None
    use_documents: Optional[bool] = None
    use_coding: Optional[bool] = None


# =====================================
# TASK ROUTER
# =====================================

def detect_task(message, has_files=False):

    if has_files:
        return "use_documents"

    text = message.lower()

    coding_words = [
        "код", "программирование", "python",
        "javascript", "html", "css"
    ]

    if any(x in text for x in coding_words):
        return "use_coding"

    return "use_text"


def select_models(task):

    return [
        m for m in get_models()
        if m["enabled"] and m[task]
    ][:MAX_MODELS]


# =====================================
# AI ENGINE
# =====================================

async def ask_model(client, model_id, prompt, system=None):

    if not API_KEY:
        raise RuntimeError("Нет OPENROUTER_API_KEY.")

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
                {
                    "role": "system",
                    "content": system or (
                        "Ты независимый эксперт FUBLIA AI. "
                        "Анализируй информацию внимательно. "
                        "Не придумывай факты. Отвечай по-русски."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.3,
            "max_tokens": 2500
        }

    )

    if response.status_code != 200:
        raise RuntimeError(
            f"{model_id}: {response.text[:400]}"
        )

    data = response.json()

    return data["choices"][0]["message"]["content"]


# =====================================
# COORDINATOR
# =====================================

async def create_final_answer(client, question, opinions):

    coordinator = get_setting(
        "coordinator",
        "openai/gpt-4.1"
    )

    opinions_text = "\n\n".join(
        f"МОДЕЛЬ: {name}\nОТВЕТ:\n{answer}"
        for name, answer in opinions.items()
    )

    prompt = f"""
Ты — главный координатор FUBLIA AI.

Пользователь хочет получить только ОДИН ответ.

Твоя задача:

1. Изучи все заключения.
2. Найди совпадения.
3. Найди противоречия.
4. Проверь аргументы.
5. Не выбирай мнение большинства автоматически.
6. Не придумывай факты.
7. Если информации недостаточно, скажи об этом.

Сформируй один максимально обоснованный
и понятный ответ на русском языке.

ВОПРОС:
{question}

ЗАКЛЮЧЕНИЯ НЕЙРОСЕТЕЙ:
{opinions_text}
"""

    return await ask_model(
        client,
        coordinator,
        prompt,
        "Ты аналитический координатор FUBLIA AI."
    )


# =====================================
# CONSENSUS SYSTEM
# =====================================

async def run_ai(question, task, file_context=""):

    selected = select_models(task)

    if not selected:
        raise HTTPException(
            400,
            "Нет активных нейросетей для этой задачи."
        )

    prompt = question

    if file_context:
        prompt += "\n\nСОДЕРЖИМОЕ ФАЙЛОВ:\n" + file_context

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(TIMEOUT)
    ) as client:

        tasks = [
            ask_model(client, model["model_id"], prompt)
            for model in selected
        ]

        results = await asyncio.gather(
            *tasks,
            return_exceptions=True
        )

        opinions = {}
        errors = []

        for model, result in zip(selected, results):

            if isinstance(result, Exception):
                errors.append(str(result))
            else:
                opinions[model["name"]] = result

        if not opinions:
            raise HTTPException(
                502,
                "Все нейросети завершили запрос с ошибкой."
            )

        final = await create_final_answer(
            client,
            prompt,
            opinions
        )

    with connect_db() as conn:
        conn.execute("""
        INSERT INTO history(question,answer)
        VALUES (?,?)
        """, (
