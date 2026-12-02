# Reproduce Smart Pantry

There are three ways to reproduce the project. Run the completed app if you want to use it. Repeat the six-photo benchmark if you want to verify the report results. Retrain in Colab if you want to rebuild the model stages.

- [GitHub source and notebooks](https://github.com/oklimek26/Smart_Pantry)
- [Dataset, benchmark and training ZIPs](https://github.com/oklimek26/Smart_Pantry/releases/tag/datasets-v1)
- [Original training and experiment files on Drive](https://drive.google.com/drive/folders/1Bt6k4yoBbU_b4XjnMNq0XzkxZ0BWHwxF)

## A. Run the released app on Windows

1. Get **Smart_Pantry_Quick_Meals_Grocery_Release.zip** from the project author or the course materials. This app release contains `OPEN_LOCAL_APP.bat` and `app_bundle.zip`. The ZIP includes the browser code, Python backend, saved model checkpoints, prompt embeddings and ranker.
2. Install Python 3.11 with the Windows Python Launcher, then extract the release to its own folder. Double-click `OPEN_LOCAL_APP.bat`. On first launch it creates `local_app/`, installs the dependencies, and opens [the app on localhost](http://127.0.0.1:7860). Keep the terminal open while using the app. The first scan or AI recipe can need pretrained downloads.
3. Upload one fridge photo in Standard mode. Review the boxes, correct names or add missed food, then save the selected rows. In My Pantry, confirm the list. Try **Quick meal ideas** first to exercise the catalog. Then choose AI meal ideas if you want to load the local Qwen model. Open a recipe and add a missing ingredient to the grocery list.

Use the full Windows release for this route. The repository’s source view and the data release serve different parts of the project.

## B. Reproduce the reported six-photo results

1. Download **Smart_Pantry_Benchmarks_and_Images.zip** from the GitHub release. Open `Smart_Pantry_GitHub/datasets/evaluation/` inside it. This folder contains both **Smart_Pantry_Scene_OCR_Benchmark.zip** (the runner, photos and labels) and **20261130_122341_532169.zip** (the original outputs).
2. **To audit the saved numbers**, open `summary.csv` in the original outputs. The two rows are `previous_fast` and `scene_ocr_fast`. Check `loc_tp`, `predictions`, `reference_items`, `name_tp` and `mean_seconds`. The expected counts are 99 matches out of 135 predictions and 207 reference boxes in each row, and 37 vs. 38 correct names. Mean scan times in the saved run were 11.08 s and 14.93 s.
3. **To rerun model inference**, launch the Windows app once to install its dependencies, then close the server. Extract the nested benchmark ZIP so the `Scene_OCR_Benchmark/` folder sits next to `OPEN_LOCAL_APP.bat`. Open that folder and double-click `RUN_QUICK_BENCHMARK.bat`. Use this quick test for the report comparison. It runs the earlier and current Standard settings on the same six photos, with saved weights and the same reference annotations.
4. Open the new results folder and compare `summary.csv`, `predictions.json` and `protocol.json` with the original output. The six files are `fridge_01.jpg`, `fridge_08.jpg`, `fridge_14.jpg`, `fridge_25.jpg`, `fridge_31.jpg` and `fridge_41.jpg`. Confirm `dev` split, `fast` mode, one-to-one IoU threshold of 0.50, and warm-up excluded from timing. Runtime can vary across machines. These are development-set photos.

## C. Retrain the main model stages in Colab

1. Create or select `MyDrive/Smart_Pantry_Open_Fridges`. Copy the matching ZIP files into it, or change the notebook setup paths to your copy. Select a GPU runtime for YOLO, mount Drive, and run the cells in order. Preserve the provided train, validation and test splits so related photos stay together.
2. **Household detector.** Open [Smart_Pantry_Student_Model_Retrain_44.ipynb](https://github.com/oklimek26/Smart_Pantry/blob/main/Smart_Pantry_Student_Model_Retrain_44.ipynb). Copy `Smart_Pantry_Household_Training_Data.zip` from **Smart_Pantry_Training_Data.zip** to the root in Drive. Extract the nested `Smart_Pantry_Student_Model_Training_Kit.zip` from the training-kit packs into `Model_Training_2026-11-24/` under that root. This places the initial `yolo26s_fridge_original.pt` and `data_builder.py` where the notebook expects them. The notebook prepares the 44-label data, trains the detector and exports the run to Drive.
3. **One-class localizer and crop model.** Use [Smart_Pantry_Two_Stage.ipynb](https://github.com/oklimek26/Smart_Pantry/blob/main/Smart_Pantry_Two_Stage.ipynb) with its original kit and sources, including the household and Refrigerator Contents Inventory archives. The two-stage notebook prepares the food-only localization labels and crop manifest. Its original run artifacts are in `Two_Stage_2026-11-24/` on the project Drive.
4. **Final recognition and ranker.** Open [Smart_Pantry_Final_Recognition.ipynb](https://github.com/oklimek26/Smart_Pantry/blob/main/Smart_Pantry_Final_Recognition.ipynb). It expects the household and Refrigerator Contents Inventory ZIPs, the recognition training kit in `Recognition_Final_2026-11-26/`, the original trained detector, the two-stage localizer, and prior recognition artifacts in `Recognition_Rescue_2026-11-25/results/`. Use the saved Drive artifacts for an exact rerun of this stage. The notebook can reuse a trained recognition head or optionally rerun head training from cached CLIP features. Save outputs by run so checkpoint and evaluation results stay traceable.
5. **Earlier V10 comparison, if needed.** Open [Smart_Pantry_V10_Clean_YOLO_Training.ipynb](https://github.com/oklimek26/Smart_Pantry/blob/main/Smart_Pantry_V10_Clean_YOLO_Training.ipynb) with its build script and the [original V10 master dataset](https://drive.google.com/drive/folders/1LDHsjCAaJvQ7eFeBXrb-QXetaftlON8N), or rerun the acquisition and build notebooks. V10 is an earlier detector milestone. Use its recorded settings of 896-pixel images, batch size 6, AdamW, initial learning rate 0.0008, seed 42, and checkpoints every five epochs.

The final app was assembled from multiple experiments and selected checkpoints. The saved release and six-photo benchmark are the shortest path to reproducing the reported comparison. Retraining the full pipeline requires the original Drive snapshots and intermediate checkpoints. Some Drive links require project access.
