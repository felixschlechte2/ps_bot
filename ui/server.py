"""Local web server for playing and testing the engine in the browser.

Run from the repository root:
    .venv/bin/python -m ui.server          # http://localhost:8000
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ui.session import Session, Settings

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class NewGameRequest(BaseModel):
    num_players: int = 2
    revolutions: int = 3
    shadow_restriction: bool = False
    seats: list[str] = ["human", "mcts"]
    mcts_iterations: int = 5000
    az_checkpoint: str = "latest"
    az_simulations: int = 200
    names: list[str] = []


class ActionRequest(BaseModel):
    action: int


class UndoRequest(BaseModel):
    to_human: bool = True


class LoadRequest(BaseModel):
    settings: dict
    actions: list[int]


def create_app(session: Session | None = None) -> FastAPI:
    app = FastAPI(title="Photosynthese")
    app.state.session = session or Session()

    def run(fn):
        try:
            fn()
        except (ValueError, TypeError, KeyError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return app.state.session.state()

    @app.get("/api/state")
    def get_state():
        return app.state.session.state()

    @app.post("/api/new")
    def new_game(req: NewGameRequest):
        return run(lambda: app.state.session.new_game(Settings(**req.model_dump())))

    @app.post("/api/action")
    def action(req: ActionRequest):
        return run(lambda: app.state.session.apply(req.action))

    @app.post("/api/bot_step")
    def bot_step():
        return run(app.state.session.bot_step)

    @app.post("/api/analyse")
    def analyse():
        return run(app.state.session.analyse)

    @app.post("/api/undo")
    def undo(req: UndoRequest):
        return run(lambda: app.state.session.undo(req.to_human))

    @app.get("/api/save")
    def save():
        return app.state.session.save()

    @app.post("/api/load")
    def load(req: LoadRequest):
        return run(lambda: app.state.session.load(req.model_dump()))

    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
