# Meeting kit — legal appliance

Everything to present the product to the holding's legal team. All artifacts are real (produced by
the actual pipeline on a sample contract with planted risks), on-prem, no external calls.

> **The application moved on 2026-08-06** to `github.com/dannyhill19xx/legal-appliance` (private).
> Commands below run from a clone of that repository; the demo artifacts, deck and ТКП stay here
> with the rest of the commercial material. Paths named `legal_appliance/...` and `deploy/legal/...`
> are in the application repository, everything else in this one.

## Run of show (~15–20 min)
1. **Проблема и подход** — deck (holding/transactional framing): `docs/presentations/Презентация_legal-firm.pdf`
   (source: `docs/presentations/legal-firm-deck.html`).
2. **Живое демо** — launch locally, boots instantly with a pre-analyzed contract:
   ```bash
   python -m uvicorn legal_appliance.demo_entry:app --host 0.0.0.0 --port 8000
   # http://localhost:8000/  → открыть отчёт по contract.pdf; показать поиск; (опц.) составить документ
   ```
   - Главная (загрузка/поиск/список): `spike/legal_demo/app_home.png`
   - Отчёт по рискам (карточка, риски со ссылками на пункты, отсутствующие оговорки, битая ссылка) —
     кнопки **Скачать PDF / Скачать DOCX**
   - Поиск с цитатами по страницам: `spike/legal_demo/app_search.png`
   - Составление документа: `spike/legal_demo/app_draft.png`
3. **Слайд «как это выглядит в работе»** (реальный отчёт): `spike/legal_demo/demo_slide.png`
4. **Отчёт на вынос** — полный PDF: `spike/legal_demo/risk_report.pdf`; образец договора: `spike/legal_demo/contract.pdf`
5. **Коммерческое предложение** — `docs/presentations/ТКП_legal-firm.pdf`.
6. **Как внедряем** — on-prem, приём документов (загрузка/папка/коннектор), роли, интеграция к их DMS/БД:
   `deploy/legal/README.md`, `legal_appliance/CONNECTORS.md` — оба в репозитории приложения.

## Artifact index
| Что | Файл |
|---|---|
| Презентация (PDF) | docs/presentations/Презентация_legal-firm.pdf |
| ТКП (PDF) | docs/presentations/ТКП_legal-firm.pdf |
| Слайд «в работе» | spike/legal_demo/demo_slide.png |
| Скрин: главная | spike/legal_demo/app_home.png |
| Скрин: поиск | spike/legal_demo/app_search.png |
| Скрин: составление | spike/legal_demo/app_draft.png |
| Отчёт по рискам (PDF/PNG) | spike/legal_demo/risk_report.pdf / .png |
| Образец договора | spike/legal_demo/contract.pdf |
| Деплой + интеграция | legal-appliance: deploy/legal/README.md |
| Коннекторы (обследование) | legal-appliance: legal_appliance/CONNECTORS.md |

## Talking points (honest)
- **Суверенность**: всё на их сервере, данные не покидают контур (коммерческая тайна, 152-ФЗ).
- **Проверяемость**: каждый вывод — со ссылкой на источник (страница/пункт); решение за юристом.
- **Детерминированные проверки** (отсутствующие оговорки, битые ссылки) — точны и без модели.
- **Роли**: юрист (полный доступ) / просмотр (поиск и чтение). Логин опционален (в демо выключен).
- **Честно**: анализ большого документа на CPU — минуты (для мгновенной работы — GPU-конфиг);
  качество ответов растёт на 7B/ru-tuned модели; коннектор к их системе — по итогам обследования.

## Pre-flight checklist
- [ ] GGUF модели в `./models` (Apache-2.0 7B для платного показа).
- [ ] `uvicorn legal_appliance.demo_entry:app` поднимается, `/health` ok, отчёт открывается.
- [ ] PDF презентации и ТКП открываются; реквизиты/цены в ТКП заполнены (плейсхолдеры `[...]`).
- [ ] (Если показываем логин) задать `LEGAL_USERS` во входе `webapp_entry`, а не в demo.
