import base64
import io
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from app.service import StudyService

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="X-Ray Expert System Prototype",
    description="Прототип экспертной системы поддержки врачебных решений по рентгенограммам грудной клетки",
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

service = StudyService()


# ---------- HTML-страницы ----------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Главная страница: загрузка снимка и результаты анализа."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/history", response_class=HTMLResponse)
async def history(request: Request):
    """Страница истории сохранённых исследований."""
    return templates.TemplateResponse("history.html", {"request": request})


# ---------- API ----------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Принимает изображение, возвращает вероятности, гипотезы, заключение и Grad-CAM."""
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": f"Не удалось прочитать изображение: {e}"},
        )

    result = service.process(image)

    # Кодируем тепловую карту в base64, чтобы отдать в JSON
    cam = result["cam_image"]
    if isinstance(cam, np.ndarray):
        buf = io.BytesIO()
        Image.fromarray(cam).save(buf, format="PNG")
        cam_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    else:
        cam_b64 = ""

    return {
        "study_id": result["study_id"],
        "probabilities": result["probabilities"],
        "hypotheses": result["hypotheses"],
        "report": result["report"],
        "cam_image": f"data:image/png;base64,{cam_b64}",
    }


@app.get("/studies")
async def list_studies():
    """Список всех сохранённых исследований (краткая информация)."""
    return service.repository.list_all()


@app.get("/studies/{study_id}")
async def get_study(study_id: int):
    """Детальная информация по конкретному исследованию."""
    study = service.repository.load(study_id)
    if not study:
        return JSONResponse(
            status_code=404,
            content={"error": "Исследование не найдено"},
        )
    return study


@app.get("/health")
async def health():
    """Проверка работоспособности сервиса."""
    return {"status": "ok"}