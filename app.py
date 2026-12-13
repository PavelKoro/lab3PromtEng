# веб-сервер для чата с агентом
# python app.py        - открыть http://localhost:8000
# python app.py --cli  - чат в консоли
import asyncio
import sys

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

import tools as T
from agent import ask, session_for

app = FastAPI(title="Шеф из холодильника")


class ChatIn(BaseModel):
    message: str
    session_id: str = "default"


@app.get("/")
def index():
    return FileResponse(T.ROOT / "static" / "index.html")


def full_state():
    return {**T.load_state(), "day": T.day_view()}


@app.get("/api/state")
def state():
    return full_state()


@app.post("/api/chat")
async def chat(inp: ChatIn):
    try:
        out = await ask(inp.message, inp.session_id)
    except Exception as e:  # чтобы ошибка была видна в чате
        out = {"reply": f"⚠️ Ошибка: `{type(e).__name__}: {e}`", "trace": []}
    return {**out, "state": full_state()}


class FridgeIn(BaseModel):
    name: str
    amount: str = ""
    expires_in_days: int | None = None
    mode: str = "add"  # add - прибавить к тому что есть, set - заменить


@app.post("/api/fridge")
def fridge_edit(inp: FridgeIn):
    if inp.mode == "set":
        T.fridge_set(inp.name, inp.amount, inp.expires_in_days)
    else:
        days = inp.expires_in_days
        if days is None:  # срок не указали: берем старый, если продукт уже есть
            old = T._find_in_fridge(T.load_state()["fridge"], inp.name)
            days = old["expires_in_days"] if old else 7
        T.fridge_add([T.FridgeItem(name=inp.name, amount=inp.amount, expires_in_days=days)])
    return full_state()


@app.delete("/api/fridge/{name}")
def fridge_delete(name: str):
    T.fridge_delete(name)
    return full_state()


class ShopIn(BaseModel):
    item: str = ""  # пусто - очистить весь список


@app.post("/api/shopping/remove")
def shopping_remove(inp: ShopIn):
    state = T.load_state()
    state["shopping"] = [x for x in state["shopping"] if inp.item and x != inp.item]
    T.save_state(state)
    return full_state()


@app.post("/api/reset")
async def reset(inp: ChatIn):
    T.reset_state()
    await session_for(inp.session_id).clear_session()
    return full_state()


async def cli():
    print("Шеф из холодильника (пустая строка - выход)")
    while (msg := input("\nВы: ").strip()):
        out = await ask(msg, "cli")
        for t in out["trace"]:
            print(f"   [{t['agent']}] {t['tool']}({t['args']})")
        print(f"\nШеф: {out['reply']}")


if __name__ == "__main__":
    if "--cli" in sys.argv:
        asyncio.run(cli())
    else:
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000)
