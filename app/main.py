import hmac
import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.database import BASE_DIR, DATASET_TAG, METRICS_PATH, MODELS_DIR, get_connection, init_db, seed_starter_inventory
from app.forecaster import get_evaluation_series, get_metrics, get_tomorrow_forecast, has_trained_models
from app.inventory import calculate_shopping_list, update_all_stock, update_ingredient_stock
from app.llm_assistant import ask_kitchen_assistant
from app.uploader import MAX_FILE_BYTES, ingest_and_retrain

load_dotenv()

logger = logging.getLogger("demanddish")
ADMIN_SECRET_KEY = os.getenv("ADMIN_SECRET_KEY", "dev-secret")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="DemandDish — Restaurant Prep & Inventory Forecaster",
    lifespan=lifespan,
)
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))


class StockUpdate(BaseModel):
    current_stock: float = Field(..., ge=0, allow_inf_nan=False)


class BulkStockItem(BaseModel):
    ingredient_id: int
    current_stock: float = Field(..., ge=0, allow_inf_nan=False)


class BulkStockUpdate(BaseModel):
    items: list[BulkStockItem]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


def verify_admin(x_admin_key: str | None) -> None:
    if not x_admin_key or not hmac.compare_digest(x_admin_key, ADMIN_SECRET_KEY):
        raise HTTPException(status_code=403, detail="Invalid or missing Admin Secret Key.")


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    has_data = has_trained_models()
    if has_data:
        forecast_data = get_tomorrow_forecast()
        forecasts = forecast_data["forecasts"]
        has_data = len(forecasts) > 0
    else:
        forecast_data = {"last_data_date": None, "forecast_date": None, "forecasts": []}
        forecasts = []

    shopping_list = calculate_shopping_list(forecasts) if has_data else []
    metrics = get_metrics() if has_data else {}

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "has_data": has_data,
            "last_data_date": forecast_data["last_data_date"],
            "forecast_date": forecast_data["forecast_date"],
            "forecasts": forecasts,
            "shopping_list": shopping_list,
            "metrics": metrics,
        },
    )


@app.get("/api/evaluation/{dish_name}")
def api_evaluation(dish_name: str):
    series = get_evaluation_series(dish_name.upper(), limit=60)
    if not series:
        raise HTTPException(status_code=404, detail=f"No evaluation data for {dish_name}")
    return {"dish": dish_name.upper(), "series": series}


@app.post("/api/stock/bulk")
def api_bulk_update_stock(
    payload: BulkStockUpdate,
    x_admin_key: str | None = Header(default=None),
):
    verify_admin(x_admin_key)
    updated_count = update_all_stock([item.model_dump() for item in payload.items])
    return {"status": "ok", "updated": updated_count}


@app.post("/api/stock/{ingredient_id}")
def api_update_stock(
    ingredient_id: int,
    payload: StockUpdate,
    x_admin_key: str | None = Header(default=None),
):
    verify_admin(x_admin_key)
    updated = update_ingredient_stock(ingredient_id, payload.current_stock)
    if not updated:
        raise HTTPException(status_code=404, detail="Ingredient not found")
    return {"status": "ok", "ingredient_id": ingredient_id, "current_stock": payload.current_stock}


@app.post("/api/upload-csv")
async def api_upload_csv(
    file: UploadFile = File(...),
    x_admin_key: str | None = Header(default=None),
):
    verify_admin(x_admin_key)

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    contents = await file.read(MAX_FILE_BYTES + 1)
    if len(contents) > MAX_FILE_BYTES:
        raise HTTPException(status_code=400, detail="File is too large (max 10 MB).")

    try:
        summary = ingest_and_retrain(contents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error during CSV ingestion and training")
        raise HTTPException(status_code=500, detail="Training failed due to an internal error.")

    return {"status": "ok", **summary}


@app.post("/api/chat")
def api_chat(payload: AskRequest):
    result = ask_kitchen_assistant(payload.question)
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("reply", "Assistant error"))
    return result


@app.post("/api/ask")
def api_ask_assistant(payload: AskRequest):
    return api_chat(payload)


@app.post("/api/reset")
def api_reset_demo(x_admin_key: str | None = Header(default=None)):
    verify_admin(x_admin_key)

    conn = get_connection()
    try:
        conn.execute("DELETE FROM model_evaluations WHERE dataset_tag = ?", (DATASET_TAG,))
        conn.execute("DELETE FROM daily_sales WHERE dataset_tag = ?", (DATASET_TAG,))
        conn.execute("DELETE FROM dishes WHERE dataset_tag = ?", (DATASET_TAG,))
        seed_starter_inventory(conn, force_reset=True)
        conn.commit()
    finally:
        conn.close()

    if MODELS_DIR.exists():
        for model_file in MODELS_DIR.glob("*.joblib"):
            model_file.unlink(missing_ok=True)
    if METRICS_PATH.exists():
        METRICS_PATH.unlink(missing_ok=True)

    return {"status": "ok", "message": "Demo data cleared."}


@app.get("/api/sample-csv", response_class=PlainTextResponse)
def api_sample_csv():
    clean_csv = BASE_DIR / "data" / "stuttgart_clean_sales.csv"
    if clean_csv.exists():
        lines = clean_csv.read_text(encoding="utf-8").splitlines()
        sample = "\n".join([lines[0], *lines[-120:]]) + "\n"
        filename = "stuttgart_120d_sample.csv"
    else:
        sample = (
            "date,CALAMARI,FISCH,GARNELEN,HAEHNCHEN,KOEFTE,LAMM,STEAK\n"
            "2025-01-01,4,6,9,32,38,18,19\n"
            "2025-01-02,5,7,11,35,41,20,22\n"
        )
        filename = "demanddish_template.csv"
    return PlainTextResponse(
        content=sample,
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )
