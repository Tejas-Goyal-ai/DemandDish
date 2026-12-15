import os
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DB_PATH = ARTIFACTS_DIR / "demanddish.db"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
DATASET_TAG = "active_restaurant"

STARTER_INGREDIENTS = [
    ("Chicken Breast", "kg", 12.0, 2.0, 1),
    ("Minced Lamb / Beef", "kg", 10.0, 2.0, 1),
    ("Ribeye Steak Cut", "kg", 8.0, 1.5, 1),
    ("Squid Rings (Calamari)", "kg", 5.0, 1.0, 1),
    ("Tiger Prawns", "kg", 6.0, 1.0, 1),
    ("Olive Oil & Spices Mix", "L", 4.0, 0.5, 1),
]

# Supports both English dish names (chicken/kofta/prawns) and Stuttgart CSV names (haehnchen/koefte/garnelen)
STARTER_RECIPES = [
    ("chicken", "Chicken Breast", 0.25),
    ("chicken", "Olive Oil & Spices Mix", 0.02),
    ("haehnchen", "Chicken Breast", 0.25),
    ("haehnchen", "Olive Oil & Spices Mix", 0.02),
    ("kofta", "Minced Lamb / Beef", 0.22),
    ("kofta", "Olive Oil & Spices Mix", 0.02),
    ("koefte", "Minced Lamb / Beef", 0.22),
    ("koefte", "Olive Oil & Spices Mix", 0.02),
    ("steak", "Ribeye Steak Cut", 0.30),
    ("steak", "Olive Oil & Spices Mix", 0.02),
    ("calamari", "Squid Rings (Calamari)", 0.20),
    ("calamari", "Olive Oil & Spices Mix", 0.02),
    ("prawns", "Tiger Prawns", 0.22),
    ("prawns", "Olive Oil & Spices Mix", 0.02),
    ("garnelen", "Tiger Prawns", 0.22),
    ("garnelen", "Olive Oil & Spices Mix", 0.02),
]


def get_connection() -> sqlite3.Connection:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def seed_starter_inventory(conn: sqlite3.Connection, force_reset: bool = False) -> None:
    count = conn.execute("SELECT COUNT(*) FROM ingredients").fetchone()[0]
    if count > 0 and not force_reset:
        return

    if force_reset:
        conn.execute("DELETE FROM recipes")
        conn.execute("DELETE FROM ingredients")

    conn.executemany(
        """
        INSERT INTO ingredients (name, unit, current_stock, reorder_buffer, is_sample)
        VALUES (?, ?, ?, ?, ?)
        """,
        STARTER_INGREDIENTS,
    )

    ing_map = {
        row["name"]: row["ingredient_id"]
        for row in conn.execute("SELECT ingredient_id, name FROM ingredients").fetchall()
    }
    recipe_rows = [
        (dish_name, ing_map[ing_name], qty)
        for dish_name, ing_name, qty in STARTER_RECIPES
        if ing_name in ing_map
    ]
    conn.executemany(
        """
        INSERT INTO recipes (dish_name, ingredient_id, qty_per_dish)
        VALUES (?, ?, ?)
        """,
        recipe_rows,
    )


def init_db() -> None:
    """Initializes SQLite tables and starter sample ingredients/recipes."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    conn = get_connection()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS dishes (
                dish_id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_tag TEXT NOT NULL,
                name TEXT NOT NULL,
                UNIQUE(dataset_tag, name)
            );

            CREATE TABLE IF NOT EXISTS daily_sales (
                sale_id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_tag TEXT NOT NULL,
                date TEXT NOT NULL,
                dish_id INTEGER NOT NULL,
                servings REAL NOT NULL,
                is_holiday INTEGER NOT NULL DEFAULT 0,
                UNIQUE(dataset_tag, date, dish_id),
                FOREIGN KEY(dish_id) REFERENCES dishes(dish_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS ingredients (
                ingredient_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                unit TEXT NOT NULL,
                current_stock REAL NOT NULL DEFAULT 0,
                reorder_buffer REAL NOT NULL DEFAULT 0,
                is_sample INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS recipes (
                recipe_id INTEGER PRIMARY KEY AUTOINCREMENT,
                dish_name TEXT NOT NULL,
                ingredient_id INTEGER NOT NULL,
                qty_per_dish REAL NOT NULL,
                UNIQUE(dish_name, ingredient_id),
                FOREIGN KEY(ingredient_id) REFERENCES ingredients(ingredient_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_evaluations (
                eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_tag TEXT NOT NULL,
                dish_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                actual_servings REAL NOT NULL,
                model_pred REAL NOT NULL,
                baseline_pred REAL
            );
            """
        )
        seed_starter_inventory(conn, force_reset=False)
        conn.commit()
    finally:
        conn.close()



def seed_starter_inventory(conn: sqlite3.Connection, force_reset: bool = False) -> None:
    count = conn.execute("SELECT COUNT(*) FROM ingredients").fetchone()[0]
    if count > 0 and not force_reset:
        return

    if force_reset:
        conn.execute("DELETE FROM recipes")
        conn.execute("DELETE FROM ingredients")

    conn.executemany(
        """
        INSERT INTO ingredients (name, unit, current_stock, reorder_buffer, is_sample)
        VALUES (?, ?, ?, ?, ?)
        """,
        STARTER_INGREDIENTS,
    )

    ing_map = {
        row["name"]: row["ingredient_id"]
        for row in conn.execute("SELECT ingredient_id, name FROM ingredients").fetchall()
    }
    recipe_rows = [
        (dish_name, ing_map[ing_name], qty)
        for dish_name, ing_name, qty in STARTER_RECIPES
        if ing_name in ing_map
    ]
    conn.executemany(
        """
        INSERT INTO recipes (dish_name, ingredient_id, qty_per_dish)
        VALUES (?, ?, ?)
        """,
        recipe_rows,
    )


def init_db() -> None:
    """Initializes SQLite tables and starter sample ingredients/recipes."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    conn = get_connection()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS dishes (
                dish_id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_tag TEXT NOT NULL,
                name TEXT NOT NULL,
                UNIQUE(dataset_tag, name)
            );

            CREATE TABLE IF NOT EXISTS daily_sales (
                sale_id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_tag TEXT NOT NULL,
                date TEXT NOT NULL,
                dish_id INTEGER NOT NULL,
                servings REAL NOT NULL,
                is_holiday INTEGER NOT NULL DEFAULT 0,
                UNIQUE(dataset_tag, date, dish_id),
                FOREIGN KEY(dish_id) REFERENCES dishes(dish_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS ingredients (
                ingredient_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                unit TEXT NOT NULL,
                current_stock REAL NOT NULL DEFAULT 0,
                reorder_buffer REAL NOT NULL DEFAULT 0,
                is_sample INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS recipes (
                recipe_id INTEGER PRIMARY KEY AUTOINCREMENT,
                dish_name TEXT NOT NULL,
                ingredient_id INTEGER NOT NULL,
                qty_per_dish REAL NOT NULL,
                UNIQUE(dish_name, ingredient_id),
                FOREIGN KEY(ingredient_id) REFERENCES ingredients(ingredient_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_evaluations (
                eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_tag TEXT NOT NULL,
                dish_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                actual_servings REAL NOT NULL,
                model_pred REAL NOT NULL,
                baseline_pred REAL
            );
            """
        )
        seed_starter_inventory(conn, force_reset=False)
        conn.commit()
    finally:
        conn.close()