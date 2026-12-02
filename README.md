# Smart Pantry

Smart Pantry scans a fridge or pantry photo, suggests an inventory you can edit, and uses the confirmed ingredients to recommend meals and build a grocery list. The scanner combines YOLO and YOLOE with CLIP-based recognition and RapidOCR. The app uses a built-in recipe catalog or a local Qwen model.

**Owen Klimek and Jason Jeffares · ECGR 6119 · UNC Charlotte · Fall 2026**

## Start the app

Install Python 3.11 and download or clone the source. On Windows, double-click `OPEN_LOCAL_APP.bat` and visit [http://127.0.0.1:7860](http://127.0.0.1:7860). On macOS and Linux, install `requirements.txt` in a virtual environment and run `python -m uvicorn backend.main:app --host 127.0.0.1 --port 7860` from the repository root.

You can add inventory manually and try Quick meal ideas with the built-in catalog. AI recipe generation downloads the Qwen model on first use. To use photo scanning, put the project checkpoints at the paths in [the model guide](docs/MODELS_AND_DATA.md). The scanner also downloads the pretrained CLIP model on first use.

## Project files

- `frontend/` contains the browser interface. `backend/` serves the app, runs the scanner and generates recipes.
- `notebooks/` contains the Colab source for dataset preparation, training and evaluation. For detector training, use a GPU runtime, mount Drive if prompted and update the dataset path in the notebook. Some historical workflows require the original dataset snapshots.
- `training/data_builders/` contains standalone dataset preparation scripts. The root Python modules include the recognition training and benchmark tools.
- `tests/` contains app and scanner tests. With the project dependencies, pytest and httpx installed, run `python -m pytest -q`. The frontend smoke test runs with Node.js using `node tests/frontend_smoke.cjs`.

## Scanner results

Both Standard scanner versions matched 99 of 207 reference objects on six development photos. Scene OCR increased the number of correct exact names from 37 to 38. The 80% precision and recall goal remained unmet.

## License

The project's original source code is offered under [GNU AGPL v3](LICENSE). Third-party components, models and datasets are governed by their respective terms. See [model and data notes](docs/MODELS_AND_DATA.md).
