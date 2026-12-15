from app.database import get_connection


def calculate_shopping_list(forecasts: list[dict]) -> list[dict]:
    """
    Converts tomorrow's dish forecasts into raw ingredient needs using recipes matched by dish_name.
    Formula: to_buy = max(0, needed + reorder_buffer - current_stock)
    """
    conn = get_connection()
    try:
        pred_map = {item["dish"].strip().lower(): item["predicted_servings"] for item in forecasts}

        recipes = conn.execute(
            "SELECT dish_name, ingredient_id, qty_per_dish FROM recipes"
        ).fetchall()

        needed_by_ing: dict[int, float] = {}
        for r in recipes:
            servings = pred_map.get(r["dish_name"].strip().lower(), 0)
            ing_id = r["ingredient_id"]
            needed_by_ing[ing_id] = needed_by_ing.get(ing_id, 0.0) + (servings * r["qty_per_dish"])

        ingredients = conn.execute(
            "SELECT ingredient_id, name, unit, current_stock, reorder_buffer, is_sample FROM ingredients ORDER BY ingredient_id"
        ).fetchall()

        shopping_list = []
        for ing in ingredients:
            ing_id = ing["ingredient_id"]
            needed = round(needed_by_ing.get(ing_id, 0.0), 2)
            stock = round(float(ing["current_stock"]), 2)
            buffer = round(float(ing["reorder_buffer"]), 2)
            to_buy = round(max(0.0, needed + buffer - stock), 2)

            shopping_list.append(
                {
                    "ingredient_id": ing_id,
                    "name": ing["name"],
                    "unit": ing["unit"],
                    "needed_tomorrow": needed,
                    "current_stock": stock,
                    "reorder_buffer": buffer,
                    "to_buy": to_buy,
                    "is_sample": bool(ing["is_sample"]),
                }
            )
        return shopping_list
    finally:
        conn.close()


def update_ingredient_stock(ingredient_id: int, new_stock: float) -> bool:
    conn = get_connection()
    try:
        cur = conn.execute(
            "UPDATE ingredients SET current_stock = ? WHERE ingredient_id = ?",
            (max(0.0, float(new_stock)), ingredient_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def update_all_stock(updates: list[dict]) -> int:
    conn = get_connection()
    try:
        rows = [(max(0.0, float(u["current_stock"])), int(u["ingredient_id"])) for u in updates]
        cur = conn.executemany(
            "UPDATE ingredients SET current_stock = ? WHERE ingredient_id = ?",
            rows,
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()
