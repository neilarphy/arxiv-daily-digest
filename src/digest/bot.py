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
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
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
ACTION_LABELS = {"save": "★ Сохранить", "skip": "Мимо"}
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

    async def digest(self, user_id: int, batch: str | None = None) -> dict:
        params = {"batch": batch} if batch else None
        return await self._call("GET", f"/users/{user_id}/digest", params=params)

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


def short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def overview_text(digest: dict) -> str:
    items = digest["items"]
    lines = [
        f"<b>Дайджест arXiv, анонс {digest['batch']}</b>",
        f"Из {digest['papers']} новых статей под ваши интересы подошли {len(items)}:",
        "",
    ]
    for item in items:
        mark = " <i>(широкий отбор)</i>" if item["slot"] == "explore" else ""
        saved = " ✓" if item.get("reaction") == "save" else ""
        lines.append(f"{item['position']}. {html.escape(short(item['title'], 140))}{mark}{saved}")
    lines += ["", "Нажмите номер, чтобы открыть карточку. «Сохранить» добавляет статью в /saved."]
    return "\n".join(lines)


def overview_keyboard(digest: dict) -> InlineKeyboardMarkup:
    batch = digest["batch"]
    buttons = [
        InlineKeyboardButton(text=str(i["position"]), callback_data=f"v:{batch}:{i['position']}")
        for i in digest["items"]
    ]
    return InlineKeyboardMarkup(inline_keyboard=[buttons])


SECTION_LABELS = {
    "task": "🎯 Задача",
    "method": "🛠 Метод",
    "result": "📈 Результат",
    "limitation": "⚠️ Ограничения",
}
PERCENT = re.compile(r"\d+(?:[.,]\d+)?\s?%")


def emphasize(text: str) -> str:
    return PERCENT.sub(lambda m: f"<b>{m.group(0)}</b>", html.escape(text))


def body_text(item: dict) -> str:
    sections = item.get("summary_sections") or {}
    if item.get("summary_status") == "ok" and sections:
        lines = ["<i>Пересказ, проверен по тексту статьи</i>"]
        for key, label in SECTION_LABELS.items():
            if sections.get(key):
                lines.append(f"<b>{label}.</b> {emphasize(sections[key])}")
        if item.get("figure_caption"):
            caption = html.escape(short(item["figure_caption"], 140))
            lines.append(f"<i>Рисунок из статьи: {caption}</i>")
        return "\n\n".join(lines)
    if item.get("summary_status") == "ok" and item.get("summary"):
        return f"<i>Пересказ, проверен по тексту статьи:</i>\n{html.escape(item['summary'])}"
    label = "Аннотация"
    if item.get("summary_status") == "fallback":
        label = "Аннотация (пересказ не прошел проверку)"
    return f"<i>{label}:</i>\n{html.escape(short(item['abstract'], ABSTRACT_LIMIT))}"


def reason_text(reason: dict | None) -> str:
    if not reason:
        return ""
    parts = []
    if reason.get("keywords"):
        parts.append("ключевые слова – " + ", ".join(reason["keywords"][:4]))
    if reason.get("similar"):
        kind = "сохраненную" if reason["similar"].get("kind") == "saved" else "вашу"
        parts.append(f"похожа на {kind} статью «{short(reason['similar']['title'], 80)}»")
    text = "; ".join(parts) if parts else "близка к описанию интересов"
    return f"<i>Почему: {html.escape(text)}</i>\n"


def card_text(item: dict, total: int) -> str:
    authors = item["authors"][:3]
    byline = ", ".join(authors) + (" и др." if len(item["authors"]) > 3 else "")
    link = item["arxiv_url"] if is_local(item["url"]) else item["url"]
    mark = " · широкий отбор" if item["slot"] == "explore" else ""
    return (
        f"<b>{item['position']}/{total}. {html.escape(item['title'])}</b>\n"
        f"{html.escape(byline)}{mark}\n"
        f"{reason_text(item.get('reason'))}\n"
        f"{body_text(item)}\n\n"
        f'<a href="{html.escape(link)}">Открыть на arXiv</a>'
    )


def card_keyboard(item: dict, batch: str, total: int) -> InlineKeyboardMarkup:
    position = item["position"]
    navigation = []
    if position > 1:
        navigation.append(InlineKeyboardButton(text="◀", callback_data=f"v:{batch}:{position - 1}"))
    navigation.append(InlineKeyboardButton(text=f"{position}/{total}", callback_data="noop"))
    if position < total:
        navigation.append(InlineKeyboardButton(text="▶", callback_data=f"v:{batch}:{position + 1}"))
    reactions = [
        InlineKeyboardButton(
            text=("✓ " if item.get("reaction") == action else "") + label,
            callback_data=f"r:{item['impression_id']}:{action}:{batch}:{position}",
        )
        for action, label in ACTION_LABELS.items()
    ]
    back = [InlineKeyboardButton(text="К списку", callback_data=f"o:{batch}")]
    return InlineKeyboardMarkup(inline_keyboard=[navigation, reactions, back])


async def send_digest(bot: Bot, chat_id: int, digest: dict) -> None:
    if digest["empty"]:
        await bot.send_message(chat_id, EMPTY)
        return
    await bot.send_message(chat_id, overview_text(digest), reply_markup=overview_keyboard(digest))


def preview(figure_url: str | None) -> LinkPreviewOptions:
    if not figure_url:
        return LinkPreviewOptions(is_disabled=True)
    return LinkPreviewOptions(url=figure_url, prefer_large_media=True, show_above_text=True)


async def edit(
    callback: CallbackQuery,
    text: str,
    markup: InlineKeyboardMarkup,
    figure_url: str | None = None,
) -> None:
    try:
        await callback.message.edit_text(
            text, reply_markup=markup, link_preview_options=preview(figure_url)
        )
    except TelegramBadRequest as exc:
        if "message is not modified" not in str(exc):
            raise


async def show_card(callback: CallbackQuery, digest: dict, position: int) -> None:
    items = digest["items"]
    item = next(i for i in items if i["position"] == position)
    batch = str(digest["batch"])
    await edit(
        callback,
        card_text(item, len(items)),
        card_keyboard(item, batch, len(items)),
        item.get("figure_url"),
    )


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
        _, impression_id, action, batch, position = callback.data.split(":")
        try:
            await api.react(int(impression_id), action)
            digest = await api.digest(callback.from_user.id, batch)
        except ApiError as exc:
            await callback.answer(f"Ошибка: {exc.detail}", show_alert=True)
            return
        await callback.answer(ACTION_REPLIES[action])
        await show_card(callback, digest, int(position))

    @router.callback_query(F.data.startswith("v:"))
    async def view(callback: CallbackQuery) -> None:
        _, batch, position = callback.data.split(":")
        try:
            digest = await api.digest(callback.from_user.id, batch)
        except ApiError as exc:
            await callback.answer(f"Ошибка: {exc.detail}", show_alert=True)
            return
        await callback.answer()
        await show_card(callback, digest, int(position))

    @router.callback_query(F.data.startswith("o:"))
    async def overview(callback: CallbackQuery) -> None:
        try:
            digest = await api.digest(callback.from_user.id, callback.data.split(":", 1)[1])
        except ApiError as exc:
            await callback.answer(f"Ошибка: {exc.detail}", show_alert=True)
            return
        await callback.answer()
        await edit(callback, overview_text(digest), overview_keyboard(digest))

    @router.callback_query(F.data == "noop")
    async def noop(callback: CallbackQuery) -> None:
        await callback.answer()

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
