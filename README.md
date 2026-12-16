# arxiv-daily-digest

**Персональный дайджест arXiv: каждое утро 5 статей, отобранных под тебя, с пересказами в Telegram.**

> Статус: MVP работает локально – отбор (API, ежедневный прогон), пересказы с проверкой, Telegram-бот и мониторинг; пилот – следующий этап. Дизайн-документ – в [`docs/`](docs/).

## Проблема

Только в категории cs.* на arXiv выходят сотни статей в день. Исследователь или инженер не успевает даже пролистать заголовки, поэтому важные работы проходят мимо, а время уходит на ручной разбор лент.

Готовые решения закрывают задачу частично: ленты arXiv не персонализированы, а сервисы рекомендаций не дают проверенного пересказа и не приходят туда, где человек и так читает новости.

## Решение

Бот раз в день:

1. забирает новые статьи из выбранных категорий arXiv;
2. отбирает кандидатов по близости к интересам пользователя;
3. ранжирует их с учётом его прошлых реакций;
4. для топ-5 загружает полный текст и делает короткий пересказ;
5. проверяет, что каждое утверждение пересказа подтверждается текстом статьи;
6. присылает дайджест в Telegram с кнопками «сохранить» и «мимо».

Реакции пользователя становятся метками, на которых учится ранжирование.

```mermaid
flowchart LR
    A[arXiv API / RSS] --> B[Новые статьи за день]
    B --> C[Кандидаты: эмбеддинги vs профиль интересов]
    C --> D[Ранжирование по реакциям]
    D --> E[Топ-5]
    E --> F[Полный текст: HTML → LaTeX → PDF]
    F --> G[LLM-пересказ]
    G --> H[Проверка соответствия тексту]
    H --> I[Telegram-дайджест]
    I -->|сохранил / открыл / мимо| J[(Реакции)]
    J --> D
```

## Метрики

| Уровень | Метрика |
| --- | --- |
| Продукт | Доля дайджестов, где сохранена хотя бы одна статья; удержание пользователей по неделям |
| Рекомендации | Precision@5, NDCG@5 по реакциям |
| Пересказ | Доля утверждений, подтверждённых текстом статьи |
| Защитные | Галлюцинации в пересказе; доля статей с испорченным парсингом |
| Система | Стоимость одного дайджеста; время до доставки |

Пороги будут зафиксированы в дизайн-документе до запуска пилота.

## Данные

- **Метаданные статей:** [arXiv API](https://info.arxiv.org/help/api/index.html), RSS по категориям, OAI-PMH. Для офлайн-экспериментов — [датасет метаданных arXiv](https://www.kaggle.com/datasets/Cornell-University/arxiv).
- **Полный текст** (только для топ-5): HTML-версия arXiv, исходники LaTeX, PDF как запасной вариант.
- **Метки:** реакции пользователей в Telegram.
- **Холодный старт:** стартовый опрос интересов или список любимых статей.

## Этапы

- [x] Дизайн-документ: проблема, требования, риски, экономика, метрики
- [x] EDA arXiv и этапы решения задачи (раздел 2.3 дизайн-документа)
- [x] Бейзлайн и модель отбора, офлайн-оценка на gold-наборе и закрытых днях; план пилота (раздел 3)
- [x] Инференс: сервис отбора (API), ежедневный прогон, Telegram-бот, нагрузочное тестирование (раздел 4)
- [x] Пересказы с проверкой соответствия тексту: полный текст, утверждения, LLM-судья, русский пересказ, вторая проверка, откат на аннотацию
- [x] Мониторинг: дашборд, ежедневный отчет и алерт автору, анализ пилота
- [x] Ручная разметка автора (gold-набор, закрытые дни, утверждения для судьи) и перекалибровка порога
- [ ] Обучение ранжирования на реакциях, офлайн-оценка
- [ ] Пилот на нескольких пользователях
- [ ] Комиксы по статьям (следующий этап, если позволит экономика)

## Стек

Python 3.13, arXiv API, модель эмбеддингов для текста, PostgreSQL, aiogram для Telegram-бота, LLM через API [BotHub](https://bothub.chat/), Docker, собственный сервер.

Инструменты разработки: [uv](https://docs.astral.sh/uv/) для окружения и зависимостей, [ruff](https://docs.astral.sh/ruff/) как линтер и форматер, [pre-commit](https://pre-commit.com/) для проверок перед коммитом.

## Структура репозитория

```
docs/                     дизайн-документ
src/digest/               отбор статей: предобработка, бейзлайн, MVP, метрики, офлайн-оценка;
                          сервис: api.py, service.py, db.py, jobs.py, bot.py, arxiv.py, config.py;
                          пересказ: fulltext.py, llm.py, prompts.py, summarize.py;
                          мониторинг: monitoring.py, dashboard.html, simulation.py
tests/                    тесты pytest для src/digest
loadtest/                 нагрузочное тестирование: сценарии locust, прогон, замер пакетной части
deploy/                   cron и nginx для сервера
Dockerfile, docker-compose.yml  образ и сервисы: postgres, api, bot, jobs
scripts/                  сбор данных arXiv, стенд разметки, оценки этапов 3–5, анализ пилота
notebooks/                01 – EDA, 02 – подбор и проверка бейзлайна и MVP
reports/figures/          графики PNG и SVG, сохраняются при выполнении ноутбуков и скриптов отчетов
reports/selection/        итоговые цифры отбора (results.json)
reports/load/             результаты нагрузочного тестирования (CSV locust, summary.json, batch.json)
reports/summaries/        оценки этапов 3–5: полный текст, пересказы, судья; выборки для ручной проверки
data/processed/           производные таблицы EDA (сырые выгрузки в data/raw/ не коммитятся)
data/gold/                gold-набор дней подбора: выборка, пулинг, разметка, профиль интересов
data/gold/holdout/        закрытый набор 09–10.11: выборка и разметка
pyproject.toml            метаданные проекта, зависимости, настройки ruff
uv.lock                   зафиксированные версии зависимостей
.pre-commit-config.yaml   хуки pre-commit
```

## Разработка

Нужен установленный [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/neilarphy/arxiv-daily-digest.git
cd arxiv-daily-digest

uv sync
uv tool install pre-commit
pre-commit install
```

Проверки запускаются автоматически при `git commit`. Вручную:

```bash
pre-commit run --all-files
uv run ruff check . --fix
uv run ruff format .
```

### Данные и EDA

```bash
uv sync --group eda
uv run python scripts/collect_arxiv.py meta --last 2026-10-28  # окно EDA: 6 недель, ~15 мин
uv run python scripts/collect_arxiv.py monthly     # объемы по месяцам 2018–2026
uv run python scripts/collect_arxiv.py fulltext    # выборка полных текстов, ~15 мин
uv run python scripts/label_gold.py                # разметка gold-набора в терминале
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_arxiv.ipynb
```

Скрипты соблюдают паузу 3 секунды между запросами к arXiv и кэшируют скачанное в `data/raw/`.

### Бейзлайн и модель отбора

```bash
uv run pytest
uv run python scripts/collect_arxiv.py meta --days 2 --last 2026-11-10 --out data/raw/arxiv_meta_holdout.parquet
uv run python scripts/label_gold.py --sample data/gold/holdout/gold_sample.csv  # ручная разметка закрытых дней
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_selection.ipynb
```

Ноутбук 02 кэширует эмбеддинги в `data/raw/embeddings/`. Первый прогон на CPU занимает около часа, повторный – несколько минут. Разметка любого разметчика (`gold_<annotator>.csv`, `pool_<annotator>.csv` и `profile_<annotator>.json`) подхватывается автоматически; если в top-10 какого-то метода есть неразмеченные статьи, ноутбук перечислит их для разметки.


### Сервис: API, бот и ежедневный прогон

Настройки читаются из `.env` (пример – `.env.example`). Для бота создайте его в [@BotFather](https://t.me/BotFather) командой `/newbot` и впишите токен в `TELEGRAM_TOKEN`; если модель уже скачана, укажите ее кэш в `EMBEDDING_CACHE`. Локально без Docker:

```powershell
uv sync
.\scripts\local_postgres.ps1 start             # портативный PostgreSQL на порту 5433
uv run uvicorn --factory digest.api:create_app  # API, документация на http://localhost:8000/docs
uv run python -m digest.jobs daily --batch 2026-12-03  # сбор пакета анонса, эмбеддинги, дайджесты
uv run python -m digest.bot                     # бот: /start, /digest, /saved, /pause, /resume, /delete
uv run python -m digest.jobs send               # рассылка дайджестов пакета
uv run python -m digest.jobs summarize --batch 2026-12-10  # пересказы отдельно от daily (нужен BOTHUB_API_KEY)
uv run python -m digest.jobs report             # отчет автору в Telegram (ADMIN_CHAT_ID)
uv run python -m digest.jobs check              # алерт о недоставленных дайджестах
uv run python -m digest.jobs reembed            # пересчет векторов статей и профилей после смены модели
```

Дашборд – http://localhost:8000/dashboard, токен – `ADMIN_TOKEN` из `.env`. Сравнение вариантов скрыто, пока `PILOT_UNBLIND=false`.

### Мониторинг

Дашборд на синтетическом пилоте: 10 пользователей, 20 дней, заложенный эффект +8 п. п. (`scripts/simulate_pilot.py`). Плитки и защитные метрики с порогами из дизайн-дока (3.2), графики по пакетам, пересказы и расход Caps, длительности этапов прогона, вызовы LLM по этапам. Блок «Пилот» с разницей вариантов, 90% ДИ и перестановочным тестом виден только при `PILOT_UNBLIND=true`.

![Дашборд мониторинга на синтетическом пилоте](reports/figures/monitoring_01_dashboard.png)

Ежедневный отчет автору в Telegram (`jobs report`, 09:30 МСК), на том же синтетическом пилоте:

```text
📊 Пакет 14.12, отправка 15.12
Активных пользователей: 9
Дайджесты: 9 (MVP 6 / бейзлайн 3, SRM p=0.32)
Доставлено: 9, до 09:00: 9
Пустые: 1
Карточки с аннотацией вместо пересказа: 3 из 40
Прогон: загрузка 46 с, эмбеддинги 76 с, отбор 3 с, пересказы 442 с
Caps за 15.12: 72 520 (≈13 ₽), лимит 250 000
Защитные метрики за 30 дней: в норме
```

Если к 09:05 МСК в пакете есть недоставленные дайджесты, `jobs check` присылает алерт «🚨 Пакет dd.mm: к 09:05 МСК не доставлено дайджестов – N».

### Разметка, пересказы и мониторинг

```bash
uv run python scripts/label_assist.py           # русские пересказы аннотаций и рисунки для стенда разметки
uv run python scripts/label_web.py              # стенд разметки на http://localhost:8010: отбор, утверждения, аудит пересказов
uv run python scripts/eval_fulltext.py          # этап 3: полный текст на выборке EDA
uv run python scripts/eval_summaries.py         # этап 4: пересказы 40 статей, ~90 тыс. Caps
uv run python scripts/judge_eval.py             # этап 5: испорченные утверждения и пересказы
uv run python scripts/judge_eval.py --labels-only  # пересчет по ручной проверке утверждений
uv run python scripts/simulate_pilot.py --lift 0.08  # синтетический пилот в data/demo/pilot.db
uv run python scripts/pilot_report.py --db sqlite:///data/demo/pilot.db --start 2026-11-01 --end 2026-12-15 --unblind
```

На сервере: `POSTGRES_PASSWORD=... docker compose up -d --build`, расписание задач – `deploy/crontab`, внешний доступ только к редиректу – `deploy/nginx.conf`.

### Нагрузочное тестирование

```bash
uv sync --group load
uv run python -m digest.jobs seed --users 1000      # пакет 28.09 (1 679 статей) и 1 000 пользователей
uv run python -m digest.jobs build --batch 2026-09-28
uv run python loadtest/run.py mixed                 # 1, 2 и 4 ядра; 10–400 одновременных пользователей
uv run python loadtest/run.py onboarding --configs 2x2 --users 1 2 5 10 20 --duration 30s
uv run python loadtest/batch.py                     # эмбеддинги пакета и сборка дайджестов
uv run python scripts/load_report.py                # графики и reports/load/summary.json
```

## Альтернативы

[alphaXiv](https://www.alphaxiv.org/), [Scholar Inbox](https://www.scholar-inbox.com/), [arxiv-sanity-lite](https://github.com/karpathy/arxiv-sanity-lite). Сравнение и выбор бейзлайна — в дизайн-документе.

## Лицензия

Код — MIT. Метаданные arXiv распространяются по [CC0](https://info.arxiv.org/help/bulk_data.html); права на полные тексты статей принадлежат авторам, поэтому пересказы делаются для личного использования.
