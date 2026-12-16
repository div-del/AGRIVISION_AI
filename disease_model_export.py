# Add this cell at the END of your Colab notebook to export the disease model
# Then download the ZIP file from Colab's file browser

import zipfile, os

# These should already be saved from your fit() call:
# - lora_adapter/  (folder)
# - head.pt
# - classes.json

# Package everything into one zip for easy download
with zipfile.ZipFile("disease_model.zip", "w") as z:
    for f in ["head.pt", "classes.json"]:
        if os.path.exists(f):
            z.write(f)
        else:
            print(f"WARNING: {f} not found — make sure fit() completed")
    
    # Add the LoRA adapter folder
    adapter_dir = "lora_adapter"
    if os.path.isdir(adapter_dir):
        for root, dirs, files in os.walk(adapter_dir):
            for file in files:
                filepath = os.path.join(root, file)
                z.write(filepath)
        print("lora_adapter/ added")
    else:
        print("WARNING: lora_adapter/ not found")

print("disease_model.zip created — download it from the Colab file browser (left panel)")
