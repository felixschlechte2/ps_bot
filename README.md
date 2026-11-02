# ps_bot

A bot for the board game Photosynthesis (Photosynthese).

## Layout

- `docs/RULES.md` — rules specification (single source of truth for the engine)
- `engine/` — fast C++20 game engine
- `tests/cpp/` — C++ tests

## Build and test

```bash
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

## Python environment

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```
