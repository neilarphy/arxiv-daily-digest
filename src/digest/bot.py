from __future__ import annotations

import asyncio
import html
import logging
import re
from urllib.parse import urlparse

import httpx
from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from digest.config import Settings, get_settings

ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}")
ABSTRACT_LIMIT = 900
CONSENT = (
    "Привет! Я присылаю по будням до 09:00 МСК до 5 новых статей arXiv под ваши интересы.\n\n"
    "Для работы я храню ваш Telegram ID, интересы и реакции на карточки (152-ФЗ). "
    "Данные лежат на сервере в РФ, в сторонние сервисы не передаются, "
    "удалить их можно командой /delete. Согласны?"
)
HELP = (
    "/digest – дайджест по последнему анонсу\n"
    "/saved – сохраненные статьи\n"
    "/pause и /resume – пауза рассылки\n"
    "/start – заново задать интересы\n"
    "/delete – удалить мои данные"
)
EMPTY = "Сегодня в анонсе arXiv нет статей, достаточно близких к вашим интересам."
ACTION_LABELS = {"save": "Сохранить", "skip": "Мимо"}
ACTION_REPLIES = {"save": "Сохранено", "skip": "Учтено"}


class Onboarding(StatesGroup):
    consent = State()
    description = State()
    keywords = State()
    favorites = State()


class ApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


class Api:
    def __init__(self, base_url: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, timeout=60, transport=transport)

    async def _call(self, method: str, url: str, **kwargs) -> dict | list | None:
        response = await self._http.request(method, url, **kwargs)
        if response.status_code >= 400:
            detail = response.json().get("detail", response.text)
            raise ApiError(response.status_code, str(detail))
        return response.json() if response.content else None

    async def create_user(self, user_id: int, description, keywords, favorites) -> dict:
        body = {
            "id": user_id,
            "description": description,
            "keywords": keywords,
            "favorites": favorites,
        }
        return await self._call("POST", "/users", json=body)

    async def digest(self, user_id: int) -> dict:
        return await self._call("GET", f"/users/{user_id}/digest")

    async def react(self, impression_id: int, action: str) -> dict:
        body = {"impression_id": impression_id, "action": action}
        return await self._call("POST", "/reactions", json=body)

    async def saved(self, user_id: int) -> list:
        return await self._call("GET", f"/users/{user_id}/saved")

    async def set_status(self, user_id: int, status: str) -> dict:
        return await self._call("PATCH", f"/users/{user_id}", json={"status": status})

    async def delete(self, user_id: int) -> None:
        await self._call("DELETE", f"/users/{user_id}")


def is_local(url: str) -> bool:
    return urlparse(url).hostname in {"localhost", "127.0.0.1", "0.0.0.0", None}


def card_text(item: dict, total: int) -> str:
    authors = item["authors"][:3]
    byline = ", ".join(authors) + (" и др." if len(item["authors"]) > 3 else "")
    abstract = item["abstract"]
    if len(abstract) > ABSTRACT_LIMIT:
        abstract = abstract[:ABSTRACT_LIMIT].rsplit(" ", 1)[0] + "…"
    link = item["arxiv_url"] if is_local(item["url"]) else item["url"]
    mark = " · широкий отбор" if item["slot"] == "explore" else ""
    return (
        f"<b>{item['position']}/{total}. {html.escape(item['title'])}</b>\n"
        f"{html.escape(byline)}{mark}\n\n"
        f"<i>Аннотация (пересказ появится на следующем этапе):</i>\n{html.escape(abstract)}\n\n"
        f'<a href="{html.escape(link)}">Открыть на arXiv</a>'
    )


def card_keyboard(impression_id: int, chosen: str | None = None) -> InlineKeyboardMarkup:
    buttons = [
        InlineKeyboardButton(
            text=("✓ " if action == chosen else "") + label,
            callback_data=f"r:{impression_id}:{action}",
        )
        for action, label in ACTION_LABELS.items()
    ]
    return InlineKeyboardMarkup(inline_keyboard=[buttons])


async def send_digest(bot: Bot, chat_id: int, digest: dict, pause: float = 0.05) -> None:
    if digest["empty"]:
        await bot.send_message(chat_id, EMPTY)
        return
    items = digest["items"]
    await bot.send_message(chat_id, f"Дайджест arXiv, анонс {digest['batch']}: {len(items)} статей")
    for item in items:
        await bot.send_message(
            chat_id,
            card_text(item, len(items)),
            reply_markup=card_keyboard(item["impression_id"]),
            disable_web_page_preview=True,
        )
        await asyncio.sleep(pause)


def build_router(api: Api) -> Router:
    router = Router()

    @router.message(CommandStart())
    async def start(message: Message, state: FSMContext) -> None:
        await state.set_state(Onboarding.consent)
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="Согласен", callback_data="consent:yes"),
                    InlineKeyboardButton(text="Нет", callback_data="consent:no"),
                ]
            ]
        )
        await message.answer(CONSENT, reply_markup=keyboard)

    @router.callback_query(Onboarding.consent, F.data.startswith("consent:"))
    async def consent(callback: CallbackQuery, state: FSMContext) -> None:
        await callback.answer()
        await callback.message.edit_reply_markup(reply_markup=None)
        if callback.data == "consent:no":
            await state.clear()
            await callback.message.answer("Без согласия бот не может подбирать статьи. /start")
            return
        await state.set_state(Onboarding.description)
        await callback.message.answer(
            "Опишите свои интересы по-английски в 1–3 предложениях: темы, задачи, методы. "
            "Например: «Recommender systems, learning to rank and retrieval-augmented generation»."
        )

    @router.message(Onboarding.description, F.text)
    async def description(message: Message, state: FSMContext) -> None:
        await state.update_data(description=message.text.strip())
        await state.set_state(Onboarding.keywords)
        await message.answer("Теперь 3–10 ключевых слов на английском через запятую.")

    @router.message(Onboarding.keywords, F.text)
    async def keywords(message: Message, state: FSMContext) -> None:
        words = [w.strip() for w in message.text.split(",") if w.strip()]
        if not words:
            await message.answer("Нужно хотя бы одно ключевое слово.")
            return
        await state.update_data(keywords=words[:10])
        await state.set_state(Onboarding.favorites)
        await message.answer(
            "Если есть любимые статьи, пришлите до 5 id arXiv (например, 2610.02968). "
            "Если нет – отправьте «-»."
        )

    @router.message(Onboarding.favorites, F.text)
    async def favorites(message: Message, state: FSMContext) -> None:
        data = await state.get_data()
        ids = ARXIV_ID.findall(message.text)[:5]
        try:
            await api.create_user(message.from_user.id, data["description"], data["keywords"], ids)
        except ApiError as exc:
            await message.answer(f"Не получилось: {exc.detail}. Попробуйте еще раз.")
            return
        await state.clear()
        await message.answer(
            "Готово! Дайджест придет в ближайший будний день до 09:00 МСК.\n\n" + HELP
        )

    @router.callback_query(F.data.startswith("r:"))
    async def reaction(callback: CallbackQuery) -> None:
        _, impression_id, action = callback.data.split(":")
        try:
            await api.react(int(impression_id), action)
        except ApiError as exc:
            await callback.answer(f"Ошибка: {exc.detail}", show_alert=True)
            return
        await callback.answer(ACTION_REPLIES[action])
        await callback.message.edit_reply_markup(
            reply_markup=card_keyboard(int(impression_id), action)
        )

    @router.message(Command("digest"))
    async def digest(message: Message) -> None:
        try:
            payload = await api.digest(message.from_user.id)
        except ApiError as exc:
            await message.answer("Сначала /start" if exc.status == 404 else exc.detail)
            return
        await send_digest(message.bot, message.chat.id, payload)

    @router.message(Command("saved"))
    async def saved(message: Message) -> None:
        try:
            items = await api.saved(message.from_user.id)
        except ApiError:
            await message.answer("Сначала /start")
            return
        if not items:
            await message.answer("Сохраненных статей пока нет.")
            return
        lines = [
            f'{n}. <a href="{html.escape(i["arxiv_url"])}">{html.escape(i["title"])}</a>'
            for n, i in enumerate(items[:30], start=1)
        ]
        await message.answer("\n".join(lines), disable_web_page_preview=True)

    @router.message(Command("pause", "resume"))
    async def pause(message: Message) -> None:
        paused = message.text.startswith("/pause")
        try:
            await api.set_status(message.from_user.id, "paused" if paused else "active")
        except ApiError:
            await message.answer("Сначала /start")
            return
        await message.answer("Рассылка на паузе. /resume" if paused else "Рассылка возобновлена.")

    @router.message(Command("delete"))
    async def delete(message: Message) -> None:
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="Удалить", callback_data="delete:yes"),
                    InlineKeyboardButton(text="Отмена", callback_data="delete:no"),
                ]
            ]
        )
        await message.answer("Удалить профиль, дайджесты и реакции?", reply_markup=keyboard)

    @router.callback_query(F.data.startswith("delete:"))
    async def delete_confirm(callback: CallbackQuery) -> None:
        await callback.answer()
        await callback.message.edit_reply_markup(reply_markup=None)
        if callback.data == "delete:no":
            return
        try:
            await api.delete(callback.from_user.id)
        except ApiError:
            pass
        await callback.message.answer("Данные удалены. Вернуться можно через /start.")

    @router.message(Command("help"))
    async def help_(message: Message) -> None:
        await message.answer(HELP)

    return router


def make_bot(settings: Settings) -> Bot:
    if not settings.telegram_token:
        raise SystemExit("TELEGRAM_TOKEN не задан")
    return Bot(settings.telegram_token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))


async def run(settings: Settings) -> None:
    bot = make_bot(settings)
    dispatcher = Dispatcher()
    dispatcher.include_router(build_router(Api(settings.api_url)))
    await bot.set_my_commands(
        [
            BotCommand(command="digest", description="Дайджест по последнему анонсу"),
            BotCommand(command="saved", description="Сохраненные статьи"),
            BotCommand(command="pause", description="Пауза рассылки"),
            BotCommand(command="resume", description="Возобновить рассылку"),
            BotCommand(command="start", description="Задать интересы"),
            BotCommand(command="delete", description="Удалить мои данные"),
        ]
    )
    await dispatcher.start_polling(bot)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run(get_settings()))


if __name__ == "__main__":
    main()
