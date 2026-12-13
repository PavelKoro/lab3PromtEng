# инструменты для агентов: поиск рецептов, холодильник, покупки, кбжу, скиллы
import json
import math
import re
from collections import Counter
from contextvars import ContextVar
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SKILLS = ROOT / "skills"
STATE_FILE = DATA / "state.json"

# сюда пишем какие инструменты вызывались, потом показываем справа в интерфейсе
TRACE: ContextVar[list | None] = ContextVar("TRACE", default=None)
AGENT_MODELS: dict[str, str] = {}  # агент -> модель, заполняется в agent.py


def log(agent: str, tool: str, args, result: str):
    trace = TRACE.get()
    if trace is not None:
        trace.append({"agent": agent, "model": AGENT_MODELS.get(agent, ""), "tool": tool, "args": args,
                      "result": result if len(result) < 600 else result[:600] + "…"})


# холодильник и покупки храним в json

def load_state() -> dict:
    if not STATE_FILE.exists():
        reset_state()
    return json.loads(STATE_FILE.read_text(encoding="utf-8"))


def save_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def reset_state():
    # холодильник и покупки сбрасываем, профиль с нормой калорий оставляем
    new = json.loads((DATA / "fridge_default.json").read_text(encoding="utf-8"))
    if STATE_FILE.exists():
        old = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if "profile" in old:
            new["profile"] = old["profile"]
    save_state(new)


# поиск по рецептам, обычный bm25

def _tokens(text: str) -> list[str]:
    # вместо стемминга просто берем первые 5 букв, для русского нормально работает
    return [w[:5] for w in re.findall(r"[а-яёa-z]+", text.lower()) if len(w) > 1]


class RecipeIndex:
    def __init__(self, path: Path):
        text = path.read_text(encoding="utf-8")
        self.docs = []
        for block in text.split("\n## ")[1:]:
            title, _, body = block.partition("\n")
            self.docs.append({"title": title.strip(), "text": body.strip()})
        self.tf = [Counter(_tokens(d["title"] + " " + d["text"])) for d in self.docs]
        self.avgdl = sum(sum(c.values()) for c in self.tf) / len(self.tf)
        df = Counter(t for c in self.tf for t in c)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 4, k1: float = 1.5, b: float = 0.75):
        q = _tokens(query)
        scored = []
        for doc, tf in zip(self.docs, self.tf):
            dl = sum(tf.values())
            s = sum(self.idf.get(t, 0) * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / self.avgdl))
                    for t in q if t in tf)
            if s > 0:
                scored.append((s, doc))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]


INDEX = RecipeIndex(DATA / "recipes.md")
NUTRITION = {k: v for k, v in json.loads((DATA / "nutrition.json").read_text(encoding="utf-8")).items()
             if not k.startswith("_")}


# function_tool навешиваем в agent.py, так эти функции можно проверять без модели

def search_recipes(query: str) -> str:
    """Ищет рецепты в базе по продуктам, названию или тегам (завтрак, быстро, бюджетно, остатки...).

    Args:
        query: поисковый запрос, например «курица картофель» или «быстрый завтрак».
    """
    hits = INDEX.search(query)
    if not hits:
        res = "Ничего не найдено. Попробуй другие слова."
    else:
        res = "\n\n".join(f"### {d['title']} (релевантность {s:.1f})\n{d['text']}" for s, d in hits)
    log("Шеф", "search_recipes", {"query": query}, res)
    return res


def fridge_list() -> str:
    """Возвращает содержимое холодильника: продукт, количество, сколько дней до конца срока годности."""
    items = sorted(load_state()["fridge"], key=lambda i: i["expires_in_days"])
    res = "\n".join(f"- {i['name']}: {i['amount']}, годен ещё {i['expires_in_days']} дн."
                    + (" 🔥" if i["expires_in_days"] <= 2 else "") for i in items) or "Холодильник пуст."
    log("Шеф", "fridge_list", {}, res)
    return res


class FridgeItem(BaseModel):
    name: str
    amount: str
    expires_in_days: int = 7


# количество храним строкой ("1 кг", "200 г", "6 шт"), для сложения переводим в г / мл / шт
UNITS = {"кг": ("г", 1000), "г": ("г", 1), "гр": ("г", 1), "л": ("мл", 1000), "мл": ("мл", 1),
         "шт": ("шт", 1), "уп": ("уп", 1)}


def parse_amount(text: str):
    m = re.match(r"\s*([\d.,]+)\s*([а-яa-z]*)", text.lower())
    if not m:
        return None
    unit = UNITS.get(m.group(2).rstrip("."))
    if unit is None:
        return None
    return float(m.group(1).replace(",", ".")) * unit[1], unit[0]


def same_unit(a, b) -> bool:
    # для молока, кефира и т.п. считаем 1 мл = 1 г
    return a[1] == b[1] or {a[1], b[1]} == {"г", "мл"}


def format_amount(value: float, unit: str) -> str:
    if unit in ("г", "мл") and value >= 1000:
        big = "кг" if unit == "г" else "л"
        return f"{value / 1000:g} {big}"
    return f"{round(value, 1):g} {unit}"


def _find_in_fridge(fridge: list, name: str):
    n = name.lower().strip()
    return next((f for f in fridge if f["name"].lower() == n), None) \
        or next((f for f in fridge if _tokens(f["name"])[:1] == _tokens(n)[:1]), None)


def fridge_add(items: list[FridgeItem]) -> str:
    """Кладёт продукты в холодильник. Если продукт уже есть, количество прибавляется.

    Args:
        items: список продуктов: название, количество (например «300 г», «1 кг», «6 шт»), дней до конца срока годности.
    """
    state = load_state()
    out = []
    for it in items:
        old = _find_in_fridge(state["fridge"], it.name)
        if old is None:
            state["fridge"].append(it.model_dump())
            out.append(f"{it.name}: {it.amount}")
            continue
        a, b = parse_amount(old["amount"]), parse_amount(it.amount)
        if a and b and same_unit(a, b):
            old["amount"] = format_amount(a[0] + b[0], a[1])
        else:  # единицы не совпали, просто пишем через плюс
            old["amount"] = f"{old['amount']} + {it.amount}"
        # срок оставляем по более старой части продукта
        old["expires_in_days"] = min(old["expires_in_days"], it.expires_in_days)
        out.append(f"{old['name']}: стало {old['amount']}")
    save_state(state)
    res = "Добавлено. " + "; ".join(out)
    log("Шеф", "fridge_add", [i.model_dump() for i in items], res)
    return res


def fridge_set(name: str, amount: str, expires_in_days: int | None = None) -> None:
    """Для ручного редактирования из интерфейса: задаёт точное количество (не прибавляет)."""
    state = load_state()
    item = next((f for f in state["fridge"] if f["name"].lower() == name.lower().strip()), None)
    if item is None:
        state["fridge"].append({"name": name.strip(), "amount": amount.strip(),
                                "expires_in_days": expires_in_days if expires_in_days is not None else 7})
    else:
        item["amount"] = amount.strip()
        if expires_in_days is not None:
            item["expires_in_days"] = expires_in_days
    save_state(state)


def fridge_delete(name: str) -> None:
    state = load_state()
    state["fridge"] = [f for f in state["fridge"] if f["name"].lower() != name.lower().strip()]
    save_state(state)


class UsedItem(BaseModel):
    name: str
    amount: str = ""


def fridge_use(items: list[UsedItem]) -> str:
    """Списывает продукты из холодильника, когда их съели или использовали в блюде.

    Args:
        items: продукт и сколько израсходовано («200 г», «2 шт»). Пустое количество значит убрать продукт целиком.
    """
    state = load_state()
    out = []
    for it in items:
        old = _find_in_fridge(state["fridge"], it.name)
        if old is None:
            out.append(f"{it.name}: нет в холодильнике")
            continue
        a, b = parse_amount(old["amount"]), parse_amount(it.amount) if it.amount else None
        if b is None or not a or not same_unit(a, b) or b[0] >= a[0]:
            state["fridge"].remove(old)
            out.append(f"{old['name']}: закончился")
        else:
            old["amount"] = format_amount(a[0] - b[0], a[1])
            out.append(f"{old['name']}: осталось {old['amount']}")
    save_state(state)
    res = "; ".join(out)
    log("Шеф", "fridge_use", [i.model_dump() for i in items], res)
    return res


def shopping_add(items: list[str]) -> str:
    """Добавляет продукты в список покупок.

    Args:
        items: продукты с количеством, например ["сливки 10% 200 г", "брокколи 300 г"].
    """
    state = load_state()
    for it in items:
        if it not in state["shopping"]:
            state["shopping"].append(it)
    save_state(state)
    res = "Список покупок: " + "; ".join(state["shopping"])
    log("Шеф", "shopping_add", {"items": items}, res)
    return res


def shopping_clear() -> str:
    """Очищает список покупок (например, после похода в магазин)."""
    state = load_state()
    state["shopping"] = []
    save_state(state)
    log("Шеф", "shopping_clear", {}, "ok")
    return "Список покупок очищен."


ALIASES = {"яйцо": "яйца", "яйцо куриное": "яйца", "масло растительное": "масло подсолнечное",
           "помидоры": "помидор", "томат": "помидор", "томаты": "помидор", "огурцы": "огурец",
           "филе куриное": "куриное филе", "курица": "куриное филе", "куриная грудка": "куриное филе",
           "мука": "мука пшеничная", "сливки 10%": "сливки", "сыр фета": "фета", "паста": "макароны",
           "спагетти": "макароны", "капуста": "капуста белокочанная", "горошек": "горошек зелёный",
           "перец": "перец болгарский", "овсянка": "овсяные хлопья", "геркулес": "овсяные хлопья",
           "орехи": "грецкие орехи", "тунец": "тунец консервированный", "фарш": "фарш говяжий",
           "йогурт": "йогурт греческий", "салат": "салат листовой", "рыба": "минтай", "лук репчатый": "лук", "лук красный": "лук", "сметана 20%": "сметана"}


def _find_product(name: str) -> str | None:
    n = re.sub(r"\s+", " ", name.lower().replace("ё", "е")).strip()
    table = {k.replace("ё", "е"): k for k in NUTRITION}
    aliases = {a.replace("ё", "е"): v for a, v in ALIASES.items()}
    if n in table:
        return table[n]
    if n in aliases:
        return aliases[n]
    # берем самое длинное совпадение, напр. "масло сливочное 82%" -> "масло сливочное"
    cands = [k for k in list(table) + list(aliases) if k in n]
    if cands:
        best = max(cands, key=len)
        return table.get(best) or aliases[best]
    return None


class Ingredient(BaseModel):
    name: str
    grams: float


def _sum_nutrition(ingredients: list[Ingredient]):
    total = [0.0] * 4
    lines, unknown = [], []
    for ing in ingredients:
        key = _find_product(ing.name)
        if key is None:
            unknown.append(ing.name)
            continue
        vals = [v * ing.grams / 100 for v in NUTRITION[key]]
        total = [x + y for x, y in zip(total, vals)]
        per100 = NUTRITION[key]
        lines.append(f"{ing.name} {ing.grams:g} г: {per100[0]:g} * {ing.grams:g} / 100 = {vals[0]:.0f} ккал, "
                     f"Б {vals[1]:.1f}, Ж {vals[2]:.1f}, У {vals[3]:.1f}")
    return total, lines, unknown


KBJU_FORMULA = ("Формула: КБЖУ продукта = значение на 100 г из таблицы * масса (г) / 100; "
                "КБЖУ блюда = сумма по продуктам; на порцию = КБЖУ блюда / число порций.")


def _kbju(v) -> str:
    return f"{v[0]:.0f} ккал, Б {v[1]:.1f}, Ж {v[2]:.1f}, У {v[3]:.1f}"


def calc_nutrition(ingredients: list[Ingredient], portions: int = 1) -> str:
    """Считает КБЖУ блюда по таблице продуктов (на всё блюдо и на одну порцию).

    Args:
        ingredients: ингредиенты с массой в граммах.
        portions: на сколько порций делится блюдо.
    """
    total, lines, unknown = _sum_nutrition(ingredients)
    p = max(portions, 1)
    res = (KBJU_FORMULA + "\n" + "\n".join(lines)
           + f"\nИТОГО (сумма по продуктам): {_kbju(total)}"
           + f"\nНА ПОРЦИЮ = итого / {p}: {_kbju([x / p for x in total])}"
           + (f"\nНет в таблице (не учтено): {', '.join(unknown)}" if unknown else ""))
    log("Нутрициолог", "calc_nutrition", {"ingredients": [i.model_dump() for i in ingredients],
                                          "portions": portions}, res)
    return res


# ---- норма калорий
# коэффициенты активности (PAL)
ACTIVITY = {
    "минимальная": (1.2, "сидячая работа, нет тренировок"),
    "низкая": (1.375, "тренировки 1-3 раза в неделю"),
    "средняя": (1.55, "тренировки 3-5 раз в неделю"),
    "высокая": (1.725, "тренировки 6-7 раз в неделю"),
    "очень высокая": (1.9, "физическая работа + тренировки"),
}
# поправка к калориям и сколько белка/жира на кг веса
GOALS = {
    "похудение": (-0.20, 2.0, 0.8),
    "поддержание": (0.0, 1.6, 1.0),
    "набор массы": (0.15, 1.8, 1.0),
}

Sex = Literal["м", "ж"]
Activity = Literal["минимальная", "низкая", "средняя", "высокая", "очень высокая"]
Goal = Literal["похудение", "поддержание", "набор массы"]


def calc_daily_target(sex: Sex, age: int, weight_kg: float, height_cm: float,
                      activity: Activity, goal: Goal, body_fat_percent: float | None = None) -> str:
    """Считает дневную норму калорий и БЖУ под цель и сохраняет её в профиль пользователя.

    Args:
        sex: пол, "м" или "ж".
        age: возраст, лет.
        weight_kg: вес, кг.
        height_cm: рост, см.
        activity: уровень активности.
        goal: цель: похудение, поддержание или набор массы.
        body_fat_percent: процент жира, если пользователь его знает (тогда добавится формула Кетча-МакАрдла).
    """
    w, h, a = weight_kg, height_cm, age
    # Миффлин - Сан Жеор (1990)
    mifflin = 10 * w + 6.25 * h - 5 * a + (5 if sex == "м" else -161)
    # Харрис - Бенедикт, пересмотр Roza и Shizgal (1984)
    if sex == "м":
        harris = 88.362 + 13.397 * w + 4.799 * h - 5.677 * a
    else:
        harris = 447.593 + 9.247 * w + 3.098 * h - 4.330 * a
    katch = 370 + 21.6 * w * (1 - body_fat_percent / 100) if body_fat_percent else None

    pal, pal_text = ACTIVITY[activity]
    delta, prot_kg, fat_kg = GOALS[goal]
    tdee = mifflin * pal  # основной расчёт по Миффлину
    kcal = tdee * (1 + delta)
    protein = prot_kg * w
    fat = fat_kg * w
    carbs = max(kcal - protein * 4 - fat * 9, 0) / 4
    bmi = w / (h / 100) ** 2

    target = {"kcal": round(kcal), "protein": round(protein), "fat": round(fat), "carbs": round(carbs)}
    state = load_state()
    state["profile"] = {"sex": sex, "age": age, "weight_kg": w, "height_cm": h, "activity": activity,
                        "goal": goal, "target": target}
    save_state(state)

    lines = [
        f"ИМТ = вес / рост^2 = {bmi:.1f}",
        f"Основной обмен (BMR):",
        f"  Миффлин-Сан Жеор: 10*{w:g} + 6.25*{h:g} - 5*{a} {'+ 5' if sex == 'м' else '- 161'} = {mifflin:.0f} ккал",
        f"  Харрис-Бенедикт (1984): {harris:.0f} ккал (для сравнения)",
    ]
    if katch:
        lines.append(f"  Кетч-МакАрдл: 370 + 21.6 * сухая масса {w * (1 - body_fat_percent / 100):.1f} кг = {katch:.0f} ккал")
    lines += [
        f"Расход за день (TDEE) = BMR * {pal} ({activity}: {pal_text}) = {tdee:.0f} ккал",
        f"Цель «{goal}»: {delta:+.0%} к TDEE = {kcal:.0f} ккал",
        f"Белки {prot_kg} г/кг = {protein:.0f} г, жиры {fat_kg} г/кг = {fat:.0f} г, "
        f"углеводы = остаток калорий / 4 = {carbs:.0f} г",
    ]
    if goal == "похудение" and kcal < mifflin:
        lines.append("Внимание: норма ниже основного обмена, лучше уменьшить дефицит или добавить активность.")
    state = load_state()
    state["profile"]["formula"] = lines
    save_state(state)
    res = "\n".join(lines) + "\nНорма сохранена в профиль."
    log("Нутрициолог", "calc_daily_target", {"sex": sex, "age": age, "weight_kg": w, "height_cm": h,
                                             "activity": activity, "goal": goal}, res)
    return res


# ---- дневник питания (КБЖУ за сутки)

def _today() -> str:
    return date.today().isoformat()


def diary_add(dish: str, ingredients: list[Ingredient], portions: int = 1, eaten_portions: float = 1) -> str:
    """Записывает съеденное блюдо в дневник питания за сегодня. КБЖУ считается по таблице.

    Args:
        dish: название блюда.
        ingredients: ингредиенты всего блюда с массой в граммах.
        portions: на сколько порций рассчитано блюдо.
        eaten_portions: сколько порций съел пользователь.
    """
    total, _, unknown = _sum_nutrition(ingredients)
    k = eaten_portions / max(portions, 1)
    eaten = [round(x * k, 1) for x in total]
    state = load_state()
    state.setdefault("diary", {}).setdefault(_today(), []).append({"dish": dish, "kbju": eaten})
    save_state(state)
    res = (f"Записано: {dish}. Съедено = КБЖУ блюда * {eaten_portions:g} / {max(portions, 1)} порц. = {_kbju(eaten)}"
           f"\nКБЖУ блюда целиком: {_kbju(total)}")
    if unknown:
        res += f". Не учтено (нет в таблице): {', '.join(unknown)}"
    res += "\n" + _day_summary(state)
    log("Нутрициолог", "diary_add", {"dish": dish, "portions": portions, "eaten_portions": eaten_portions}, res)
    return res


def _day_totals(state: dict) -> list[float]:
    entries = state.get("diary", {}).get(_today(), [])
    return [sum(e["kbju"][i] for e in entries) for i in range(4)]


def _day_summary(state: dict) -> str:
    entries = state.get("diary", {}).get(_today(), [])
    eaten = _day_totals(state)
    lines = [f"- {e['dish']}: {_kbju(e['kbju'])}" for e in entries] or ["- пока ничего"]
    out = "Сегодня съедено:\n" + "\n".join(lines) + f"\nВсего: {_kbju(eaten)}"
    t = state.get("profile", {}).get("target")
    if t:
        left = [t["kcal"] - eaten[0], t["protein"] - eaten[1], t["fat"] - eaten[2], t["carbs"] - eaten[3]]
        out += (f"\nНорма: {t['kcal']} ккал, Б {t['protein']}, Ж {t['fat']}, У {t['carbs']}"
                f"\nОсталось: {_kbju(left)}")
    else:
        out += "\nНорма не задана (нужны пол, возраст, вес, рост, активность и цель)."
    return out


def diary_today() -> str:
    """Показывает, что съедено сегодня, сумму КБЖУ и сколько осталось до дневной нормы."""
    res = _day_summary(load_state())
    log("Нутрициолог", "diary_today", {}, res)
    return res


def diary_remove_last() -> str:
    """Удаляет последнюю запись из дневника за сегодня (если записали по ошибке)."""
    state = load_state()
    entries = state.get("diary", {}).get(_today(), [])
    removed = entries.pop()["dish"] if entries else None
    save_state(state)
    res = f"Удалено: {removed}" if removed else "Записей за сегодня нет."
    log("Нутрициолог", "diary_remove_last", {}, res)
    return res


def day_view() -> dict:
    """Данные для панели «за день» в интерфейсе."""
    state = load_state()
    return {"eaten": [round(x) for x in _day_totals(state)],
            "target": state.get("profile", {}).get("target"),
            "goal": state.get("profile", {}).get("goal"),
            "formula": state.get("profile", {}).get("formula", []),
            "entries": state.get("diary", {}).get(_today(), [])}


# скиллы лежат в skills/*.md

def _skills() -> dict[str, dict]:
    out = {}
    for f in sorted(SKILLS.glob("*.md")):
        text = f.read_text(encoding="utf-8")
        meta = dict(re.findall(r"^(\w+):\s*(.+)$", text.split("---")[1], re.M))
        out[meta["name"]] = {"description": meta["description"], "body": text.split("---", 2)[2].strip()}
    return out


def skills_catalog() -> str:
    return "\n".join(f"- {n}: {s['description']}" for n, s in _skills().items())


def load_skill(name: str) -> str:
    """Загружает инструкцию (скилл) по имени. Вызывай, если запрос подходит под скилл.

    Args:
        name: имя скилла из каталога.
    """
    sk = _skills().get(name)
    res = sk["body"] if sk else f"Нет такого скилла. Доступны: {', '.join(_skills())}"
    log("Шеф", "load_skill", {"name": name}, res)
    return res
