from pathlib import Path
import yaml

config_path = Path("configs/dataset.yaml")

with open(config_path, "r") as file:
    config = yaml.safe_load(file)

print("Dataset:", config["dataset"]["name"])
print("Modalities:", config["modalities"])
print("Target shape:", config["preprocessing"]["target_shape"])
print("Labels:", config["segmentation"]["labels"])

print("\nConfiguration loaded successfully!")