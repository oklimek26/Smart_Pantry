# Smart_Pantry
# Datasets, images, benchmarks, and checkpoints

The data-pack ZIPs extract into this folder. [MANIFEST.csv](MANIFEST.csv) gives each included payload's path, byte size, and SHA-256. Keep the original archives when running the Colabs because several notebooks open the ZIP directly. For inspection, open the ZIP or extract it into a separate folder so the original package layout stays intact.

| Folder | Contents |
| --- | --- |
| `training_data/` | Household training set, Refrigerator Contents Inventory export, corrected and original remapped Roboflow boxes, targeted training data, single-photo examples, and verified unknown crops |
| `training_kits/` | Student, two-stage, recognition, precision distillation, recovery, and other experiment bundles with their original code, annotations and model artifacts |
| `dense_scene/` | Dense scene training images, labels, cached features, code, audit and the scanner bundle used by the dense-scene notebook |
| `evaluation/` | Annotated, independent, easy, and scene OCR benchmarks, validation and pilot photos with annotations where available, V11 provisional ground truth and the Nov. 30 comparison output |
| `images/` | The submitted household fridge photo and the original development image folder snapshot |
| `historical_checkpoints/` | Exported historical YOLO checkpoints and the 44-class student detector |

## Additional original data on Google Drive

The folder exports below must be downloaded from the original Drive account. Their contents are separate from the included archives. For a local repository copy, put them under `datasets/drive_exports/` and keep the indicated path. In Colab, maintain the Notebook’s expected paths inside `MyDrive/Smart_Pantry_Open_Fridges`. On Drive, use **Download** on the corresponding folder. If the resulting archive has multiple parts, retain all parts and merge their folder contents.

| Original data | Suggested repository path | Drive source |
| --- | --- | --- |
| Original V1 and V2 detector sets | `datasets/drive_exports/datasets/v1/` and `datasets/drive_exports/datasets/v2/` | [V1](https://drive.google.com/drive/folders/1brSIGu2eUNGnURsHf-X4enBXnIplq1hZ) · [V2](https://drive.google.com/drive/folders/1t1mU5VmsYvHgf8j2Kfe3TfzZ5nCoIMbi) |
| Master dataset | `datasets/drive_exports/master_dataset/` | [Drive folder](https://drive.google.com/drive/folders/1jrDMuPN7SfJACS4d6AS6hOaookK0Na2X) |
| Master dataset V10 | `datasets/drive_exports/master_dataset_v10/` | [Drive folder](https://drive.google.com/drive/folders/1LDHsjCAaJvQ7eFeBXrb-QXetaftlON8N) |
| Open Images food expansion | `datasets/drive_exports/open_images_food_expansion/` | [Drive folder](https://drive.google.com/drive/folders/1YYgrDbGfVevVg0mMa1LiDlaCLFt5qIDY) |
| Hard-example Roboflow export, 389.7 MB | `datasets/drive_exports/hard_examples/fridge detection.v2i.yolov11.zip` | [ZIP download page](https://drive.google.com/file/d/1ZjGz9dK43EuZDFidhonq663ImoQfOCOu/view) |
| Classification-only data and verified source candidates | `datasets/drive_exports/food_datasets/` | [Classification-only](https://drive.google.com/drive/folders/1XJ9xfNbw1-erOj0nmAscD447DutF6UQY) · [Verified source candidates](https://drive.google.com/drive/folders/13UfUBm3DUJsr6JWNWuPp6NK8tTDpavdG) |
| Crop negatives | `datasets/drive_exports/crop_negatives/` | [Drive folder](https://drive.google.com/drive/folders/1g74LIESZDXgzS0_2LueKtfaa8dbthhN5) |
| Raw and selected refrigerator images | `datasets/drive_exports/source_images/` | [Drive folder](https://drive.google.com/drive/folders/1nZaXXhFFi13Qk9mWOHFf4M0i6iXIUzEV) |
| Synthetic fridge experiments | `datasets/drive_exports/synthetic_fridges/` | [Drive folder](https://drive.google.com/drive/folders/1fOr--PBqNNeLorN3nxBr29pswWvI_TuR) |
| Original training runs and outputs | `training/drive_runs/` | [Drive folder](https://drive.google.com/drive/folders/18Ht3ezDzFR_kPp6CJGi_iNqfYWL8PYm0) |

The [original project Drive folder](https://drive.google.com/drive/folders/1Bt6k4yoBbU_b4XjnMNq0XzkxZ0BWHwxF) also contains earlier runs and intermediate exports referenced by historical notebooks. Access follows the original Drive permissions.

## Source terms and evaluation notes

Keep the upstream dataset READMEs, attribution records, and per-image manifests with the images and labels. The project uses Open Images, Roboflow exports, public web images, and household photos. Some development images are from third-party websites. Check the terms of each source and obtain permission for personal photos before making the dataset public. The archive preserves the references available to the project and does not assign a new license to the images or third-party model weights.

Some evaluation sets contain provisional labels or are only partially annotated. Use each benchmark's existing development and holdout assignments. Preserve filenames and reference annotations when comparing scanners.
