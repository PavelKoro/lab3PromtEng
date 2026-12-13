# агенты: шеф и нутрициолог (openai agents sdk + yandex ai studio)
import os
from datetime import date

from agents import (Agent, ModelSettings, OpenAIChatCompletionsModel, Runner, SQLiteSession,
                    function_tool, set_tracing_disabled)
from dotenv import load_dotenv
from openai import AsyncOpenAI

import tools as T

load_dotenv(T.ROOT / ".env", override=True)
folder_id = os.environ["folder_id"]
client = AsyncOpenAI(api_key=os.environ["api_key"], project=folder_id,
                     base_url="https://ai.api.cloud.yandex.net/v1", timeout=120, max_retries=2)
set_tracing_disabled(True)  # иначе sdk пытается слать трейсы в openai

# шеф планирует и выбирает рецепты, ему нужна модель поумнее (deepseek без рассуждений, чтобы быстрее)
# нутрициолог только вызывает калькулятор и пересказывает результат, ему хватает быстрой yandexgpt
CHEF_MODEL = os.getenv("CHEF_MODEL", "deepseek-v4.1-flash")
NUTRI_MODEL = os.getenv("NUTRI_MODEL", "yandexgpt-5.1")


def model_uri(name: str) -> str:
    return name if name.startswith("gpt://") else f"gpt://{folder_id}/{name}/latest"


def model_name(name: str) -> str:
    return name.split("/")[-2] if name.startswith("gpt://") else name


chef_model = OpenAIChatCompletionsModel(model=model_uri(CHEF_MODEL), openai_client=client)
nutri_model = OpenAIChatCompletionsModel(model=model_uri(NUTRI_MODEL), openai_client=client)
REASONING = os.getenv("CHEF_REASONING", "none")  # none / low / medium / high
chef_settings = ModelSettings(temperature=0.3, parallel_tool_calls=True,
                              extra_args={"reasoning_effort": REASONING} if REASONING else None)
nutri_settings = ModelSettings(temperature=0.2)
# для журнала в интерфейсе
T.AGENT_MODELS.update({"Шеф": model_name(CHEF_MODEL), "Нутрициолог": model_name(NUTRI_MODEL)})

# нутрициолог, вызывается шефом как инструмент
nutritionist = Agent(
    name="Нутрициолог",
    model=nutri_model,
    model_settings=nutri_settings,
    instructions=(
        "Ты нутрициолог. Тебе передают задачу от повара. Что умеешь:\n"
        "1. Посчитать КБЖУ блюда: переведи ингредиенты в граммы (1 яйцо 55 г, луковица 80 г, морковь 100 г, "
        "зубчик чеснока 5 г) и вызови calc_nutrition. В уме не считай.\n"
        "2. Рассчитать дневную норму калорий под цель (похудение, поддержание, набор массы): нужны пол, возраст, "
        "вес, рост, активность и цель, вызови calc_daily_target. Если каких-то данных нет, верни список, "
        "чего не хватает. В ответе покажи формулы и цифры из результата инструмента.\n"
        "3. Вести дневник питания: если пользователь что-то съел, запиши через diary_add (ингредиенты всего блюда, "
        "число порций в рецепте и сколько порций съедено). Итоги дня смотри через diary_today. "
        "Ошибочную запись убирай через diary_remove_last.\n"
        "В каждом ответе с цифрами пиши, по какой формуле посчитано, и сам расчёт из результата инструмента "
        "(например: творог 156 ккал * 400 г / 100 = 624 ккал). Цифры бери только из инструментов.\n"
        "Отвечай коротко, по-русски, давай одну конкретную подсказку под цель пользователя."
    ),
    tools=[function_tool(T.calc_nutrition), function_tool(T.calc_daily_target), function_tool(T.diary_add),
           function_tool(T.diary_today), function_tool(T.diary_remove_last)],
)

CHEF_INSTRUCTIONS = f"""Ты Шеф из холодильника, домашний повар-помощник. Сегодня {date.today():%d.%m.%Y}.
Задача: накормить пользователя тем, что есть дома, и не дать продуктам испортиться.

Правила:
0. Работай быстро: независимые инструменты вызывай параллельно в одном шаге (например, fridge_list и search_recipes сразу).
   Ответ держи коротким, до 12-15 строк, без повторов.
1. Прежде чем что-то советовать, посмотри холодильник (fridge_list). Продукты с 🔥 (срок ≤ 2 дней) используй в первую очередь.
2. Рецепты бери ТОЛЬКО из базы через search_recipes (можно искать несколько раз разными словами).
   Не выдумывай рецепты. Если подходящего нет, так и скажи и предложи ближайший.
3. Если для рецепта чего-то не хватает, перечисли, чего именно, и предложи добавить в список покупок (shopping_add).
4. Если пользователь купил продукты, положи их в холодильник (fridge_add), количество прибавится к тому, что уже есть.
   Если приготовил блюдо, спиши израсходованное с количеством (fridge_use).
5. Всё про калории, БЖУ, дневную норму, похудение и набор массы отдавай субагенту nutritionist:
   - КБЖУ блюда: сначала найди его рецепт через search_recipes и передай точные ингредиенты из рецепта с граммовками и число порций;
   - норма калорий: передай пол, возраст, вес, рост, активность и цель, если пользователь их назвал;
   - «я съел ...»: передай блюдо, ингредиенты с граммовками, порции в рецепте и сколько съедено, пусть запишет в дневник;
   - «сколько мне осталось на сегодня»: попроси итоги дня.
   Нутрициолог не видит диалог, поэтому передавай ему все нужные данные в запросе.
   Формулы из ответа нутрициолога обязательно покажи пользователю в таком виде:
   «Формула: КБЖУ = значение на 100 г × масса (г) / 100, блюдо = сумма по продуктам, порция = блюдо / число порций»,
   потом по каждому продукту «творог: 156 × 400 / 100 = 624 ккал». Для нормы калорий покажи формулу BMR, коэффициент активности и поправку на цель.
6. Если у пользователя цель похудение, предлагай рецепты с тегом ПП, если набор массы, то с тегом «набор массы».
7. Для особых сценариев есть скиллы. Если запрос подходит, сначала вызови load_skill и следуй инструкции:
{T.skills_catalog()}

Отвечай по-русски и коротко, как живой человек. Рецепт пиши нумерованными шагами. Можно Markdown, но без эмодзи в заголовках и без лишнего жирного."""

def chef_instructions(ctx, agent) -> str:
    # каждый ход подставляем актуальный профиль, чтобы шеф помнил цель пользователя
    prof = T.load_state().get("profile")
    if not prof:
        return CHEF_INSTRUCTIONS + "\n\nПрофиль пользователя пока не заполнен."
    t = prof["target"]
    return (CHEF_INSTRUCTIONS + f"\n\nПрофиль пользователя: цель {prof['goal']}, вес {prof['weight_kg']:g} кг, "
            f"норма {t['kcal']} ккал (Б {t['protein']}, Ж {t['fat']}, У {t['carbs']}).")


chef = Agent(
    name="Шеф",
    model=chef_model,
    model_settings=chef_settings,
    instructions=chef_instructions,
    tools=[
        function_tool(T.search_recipes),
        function_tool(T.fridge_list),
        function_tool(T.fridge_add),
        function_tool(T.fridge_use),
        function_tool(T.shopping_add),
        function_tool(T.shopping_clear),
        function_tool(T.load_skill),
        nutritionist.as_tool(
            tool_name="nutritionist",
            tool_description="Субагент-нутрициолог: считает КБЖУ блюда/рациона и даёт советы по питанию. "
                             "Передай ингредиенты с граммовками и число порций.",
        ),
    ],
)


def session_for(session_id: str) -> SQLiteSession:
    return SQLiteSession(session_id, str(T.DATA / "sessions.db"))


async def ask(message: str, session_id: str = "default") -> dict:
    # один ход диалога, возвращает ответ и список вызовов
    trace: list = []
    token = T.TRACE.set(trace)
    try:
        result = await Runner.run(chef, message, session=session_for(session_id), max_turns=15)
    finally:
        T.TRACE.reset(token)
    # вызов нутрициолога sdk отдает как обычный tool call, ставим его перед его же расчетами
    calls = [i for i in result.new_items
             if i.type == "tool_call_item" and getattr(i.raw_item, "name", "") == "nutritionist"]
    for call in calls:
        pos = next((k for k, t in enumerate(trace) if t["agent"] == "Нутрициолог"), len(trace))
        trace.insert(pos, {"agent": "Шеф", "model": T.AGENT_MODELS["Шеф"], "tool": "-> nutritionist",
                           "args": getattr(call.raw_item, "arguments", ""), "result": "передано нутрициологу"})
    return {"reply": result.final_output, "trace": trace}
