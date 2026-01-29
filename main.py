import asyncio
import os
from dataclasses import dataclass
from typing import Dict, List

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import Message
from groq import AsyncGroq

def load_env(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

load_env(os.path.join(os.path.dirname(__file__), ".env"))

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
MAX_TURNS = int(os.getenv("MAX_TURNS", "8"))
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "Ты быстрый, дружелюбный и полезный помощник. Отвечай кратко, по делу и интерактивно.",
)

if not BOT_TOKEN:
    raise SystemExit("TELEGRAM_BOT_TOKEN is missing")
if not GROQ_API_KEY:
    raise SystemExit("GROQ_API_KEY is missing")

client = AsyncGroq(api_key=GROQ_API_KEY)

@dataclass
class ChatState:
    history: List[dict]
    lock: asyncio.Lock

states: Dict[int, ChatState] = {}

def get_state(user_id: int) -> ChatState:
    if user_id not in states:
        states[user_id] = ChatState(history=[], lock=asyncio.Lock())
    return states[user_id]

def trim_history(history: List[dict]) -> List[dict]:
    max_items = MAX_TURNS * 2
    if len(history) <= max_items:
        return history
    return history[-max_items:]

async def generate_reply(history: List[dict], user_text: str) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_text})
    try:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.6,
            top_p=0.9,
            max_tokens=1024,
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        msg = str(e)
        if "rate" in msg.lower() or "429" in msg:
            return "Лимит запросов исчерпан. Подожди немного и попробуй снова."
        return "Ошибка при обращении к модели. Попробуй позже."

async def main() -> None:
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()

    @dp.message(Command("start"))
    async def on_start(message: Message) -> None:
        await message.answer(
            "Привет! Я лёгкий помощник."
            "\nНапиши вопрос или задачу — отвечу быстро."
            "\nКоманды: /reset /help"
        )

    @dp.message(Command("help"))
    async def on_help(message: Message) -> None:
        await message.answer(
            "Что я умею: быстро отвечать, помогать с идеями и короткими планами."
            "\nМожно попросить: кратко, списком, примеры."
            "\nСброс диалога: /reset"
        )

    @dp.message(Command("reset"))
    async def on_reset(message: Message) -> None:
        state = get_state(message.from_user.id)
        state.history = []
        await message.answer("История очищена. Чем помочь?")

    @dp.message(F.text)
    async def on_text(message: Message) -> None:
        if not message.from_user:
            return
        state = get_state(message.from_user.id)
        async with state.lock:
            user_text = message.text.strip()
            if not user_text:
                return
            await bot.send_chat_action(message.chat.id, "typing")
            reply = await generate_reply(state.history, user_text)
            if not reply:
                reply = "Не удалось сгенерировать ответ. Попробуй переформулировать."
            state.history.append({"role": "user", "content": user_text})
            state.history.append({"role": "assistant", "content": reply})
            state.history = trim_history(state.history)
            await message.answer(reply)

    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
