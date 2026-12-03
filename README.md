# X-Ray Expert System - прототип

Прототип экспертной системы поддержки врачебных решений по рентгенограммам грудной клетки с формированием русскоязычного диагностического заключения.

## Возможности

- Классификация рентгенограмм по 14 диагностическим категориям (ChestX-ray14) на основе предобученной DenseNet-121
- Визуализация патологических зон методом Grad-CAM
- Матрица предпочтений "исследование x патология" (CSR в памяти, COO в БД)
- Метрики расстояний: косинусное и евклидово
- Ранжирование гипотез с порогом уверенности
- Шаблонное русскоязычное диагностическое заключение
- Хранение исследований в SQLite
- Веб-интерфейс на FastAPI + Jinja2

## Стек

- Python 3.11
- PyTorch, torchvision (DenseNet-121)
- pytorch-grad-cam
- FastAPI, Uvicorn
- Jinja2, Bootstrap
- SQLite
- Docker, Docker Compose

## Структура проекта
xray-expert-system/
│
├── app/                              # Исходный код приложения
│   ├── __init__.py
│   ├── main.py                       # FastAPI-приложение, маршруты
│   ├── service.py                    # Оркестратор StudyService
│   │
│   ├── models/                       # Нейросетевые компоненты
│   │   ├── __init__.py
│   │   ├── classifier.py             # ChestXRayClassifier (DenseNet-121)
│   │   └── gradcam.py                # GradCAMVisualizer
│   │
│   ├── recommender/                  # Рекомендательный модуль
│   │   ├── __init__.py
│   │   ├── preference_matrix.py      # PreferenceMatrix (CSR/COO)
│   │   ├── distances.py              # DistanceCalculator (косинус + евклид)
│   │   └── engine.py                 # RecommendationEngine (top-k + порог)
│   │
│   ├── report/                       # Генерация заключений
│   │   ├── __init__.py
│   │   └── generator.py              # ReportGenerator (шаблоны)
│   │
│   └── storage/                      # Работа с базой данных
│       ├── __init__.py
│       └── repository.py             # StudyRepository (SQLite)
│
├── templates/                        # HTML-шаблоны (Jinja2)
│   ├── index.html                    # Главная страница (загрузка + результаты)
│   └── history.html                  # Страница истории исследований
│
├── static/                           # Статические файлы
│   └── style.css                     # Стили интерфейса
│
├── requirements.txt                  # Зависимости Python
├── Dockerfile                        # Образ для контейнера
├── docker-compose.yml                # Запуск через Docker Compose
├── .gitignore                        # Исключения для Git
└── README.md                         # Описание проекта


## Установка и запуск

### Локально

```bash
python -m venv venv
venv\Scripts\activate      # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Открыть в браузере: http://127.0.0.1:8000

Через Docker
bash
docker compose up --build

API
POST /predict - загрузить изображение, получить вероятности, гипотезы, заключение и тепловую карту

GET /studies - список сохранённых исследований

GET /studies/{id} - конкретное исследование

GET /history - страница истории исследований

GET /health - проверка работоспособности

GET /docs - автодокументация (Swagger UI)

Примечание
Модель предобучена на ImageNet и не дообучена на рентгеновских данных. Прототип демонстрирует полный пайплайн обработки: классификация, визуализация, рекомендации, заключение. Дообучение на медицинских датасетах - перспектива развития.

Связанные документы
Курсовая работа: "Прототип экспертной системы поддержки врачебных решений по рентгенограммам грудной клетки с формированием русскоязычного диагностического заключения", МИСИС, 2026.

text

---
