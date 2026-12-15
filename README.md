# DemandDish — Kitchen Prep & Inventory Forecaster

DemandDish is an upload-first restaurant demand forecasting and kitchen inventory web application. Upload historical POS sales (wide or long CSV), train per-dish time-series models in under 5 seconds, generate tomorrow's prep list and ingredient shopping list, and query a tool-grounded Gemini AI assistant for what-if booking simulations and supplier orders.

## Key Features
- **Upload-First ML Pipeline:** Accepts wide (`date,Chicken,Kofta,...`) or long (`date,dish,servings`) CSV exports with automatic delimiter detection and validation.
- **Per-Dish Demand Forecasting:** Uses `HistGradientBoostingRegressor` with L1 loss (`absolute_error`), linear recency weighting, and calendar/lag/rolling features (`lag_1`, `lag_7`, `lag_14`, `lag_28`, `roll_7`, `roll_28`).
- **Honest Out-of-Sample Evaluation:** Evaluates every dish on a strict chronological 80/20 holdout split against a "same day last week" baseline before retraining on 100% of history for tomorrow's forecast.
- **Unified Shopping List & Pantry Stock:** Maps predicted servings to raw ingredients via normalized dish recipes (`dish_name`), subtracts current stock, and computes reorder quantities with safety buffers.
- **Tool-Grounded Kitchen AI (`gemini-3.5-flash-lite`):** Persistent floating assistant backed by read-only Python tools querying SQLite, forecasts, recipes, and evaluation metrics—handles what-if group bookings, historical peak lookups, and WhatsApp supplier order drafts without hallucinating numbers.

## Real-World Benchmark (Stuttgart POS Dataset)
Evaluated on 760 days of real restaurant POS data (Mendeley Data) across 7 dishes using a chronological 80/20 holdout split:
- Beats the naive "same day last week" heuristic on **7 out of 7 dishes**.
- Reduces overall Mean Absolute Error (MAE) by **~19.1%** (from `6.12` to `4.95` servings/day across the menu).

## Tech Stack
- **Backend:** FastAPI, Uvicorn, SQLite, Pydantic
- **ML & Data:** Scikit-Learn (`HistGradientBoostingRegressor`), Pandas, NumPy, Joblib
- **GenAI:** Google GenAI SDK (`gemini-3.5-flash-lite` with function calling)
- **Frontend:** Jinja2, Tailwind CSS, Chart.js, Marked.js + DOMPurify
- **Containerization:** Docker

## Local Setup
1. **Clone and create a virtual environment:**
   ```bash
   git clone [https://github.com/Tejas-Goyal-ai/demanddish.git](https://github.com/Tejas-Goyal-ai/demanddish.git)
   cd demanddish
   python -m venv venv
   venv\Scripts\activate   # Windows
   pip install -r requirements.txt