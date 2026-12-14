# Run this in a new cell at the end of the Kaggle notebook (after training).
# It saves the model in half precision (about 475 MB instead of 950 MB) and uploads it to
# your Hugging Face account, so you can load it anywhere with one line.
# Before running: Add-ons -> Secrets -> add a secret named HF_TOKEN (a WRITE token from
# https://huggingface.co/settings/tokens) and tick it for this notebook.
import torch
import shutil
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO = "anjalik11/muril-scam-sms"          # change the user name if you use another account
SRC, DST = "/kaggle/working/muril-scam-sms", "/kaggle/working/muril-scam-sms-fp16"

model = AutoModelForSequenceClassification.from_pretrained(SRC, torch_dtype=torch.float16)
model.save_pretrained(DST)
AutoTokenizer.from_pretrained(SRC).save_pretrained(DST)
shutil.copy(f"{SRC}/results.json", f"{DST}/results.json")

api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
api.create_repo(REPO, repo_type="model", exist_ok=True)
api.upload_folder(folder_path=DST, repo_id=REPO, commit_message="MuRIL fine-tuned for scam SMS (11 classes)")
print("Uploaded: https://huggingface.co/" + REPO)
