import kagglehub
import shutil
import os

# Download dataset
path = kagglehub.dataset_download("hsankesara/medium-articles")

# Current directory
current_dir = os.getcwd()

# Copy dataset to current directory
destination = os.path.join(current_dir, "blog-authorship-corpus")

shutil.copytree(path, destination, dirs_exist_ok=True)

print("Dataset downloaded to:", destination)