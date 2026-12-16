# AgriVision Dashboard — Setup Guide

## Folder structure needed

```
AgriVision_MPW/
├── app.py
├── requirements.txt
└── models/
    ├── pest_best.pt          ← copy from resultssss/work/pest_outputs/best.pt
    ├── head.pt               ← download from Colab
    ├── classes.json          ← download from Colab
    └── lora_adapter/         ← download from Colab
        ├── adapter_config.json
        └── adapter_model.safetensors (or .bin)
```

## Step 1 — Get pest model weights

The file already exists in your project:
```
resultssss/work/pest_outputs/best.pt
```
Just copy it:
```bash
mkdir -p models
cp "AgriVision_MPW_2026-27/resultssss/work/pest_outputs/best.pt" models/pest_best.pt
```

## Step 2 — Get disease model weights from Colab

1. Open your Colab notebook
2. Add a new cell at the very end with the contents of `disease_model_export.py`
3. Run it — it creates `disease_model.zip`
4. Download the zip from Colab's file browser (folder icon on left)
5. Extract it into the `models/` folder

## Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

## Step 4 — Run the dashboard

```bash
cd AgriVision_MPW
streamlit run app.py
```

The app opens at http://localhost:8501

## Troubleshooting

- **"Module not found: ultralytics"** → `pip install ultralytics`
- **"Module not found: peft"** → `pip install peft transformers`
- **Disease model loads slowly** → first load downloads DINOv2 weights (~100MB), cached after that
- **GPU not used** → App runs on CPU by default; fast enough for a demo
