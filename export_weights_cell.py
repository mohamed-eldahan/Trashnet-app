# Paste this as the LAST cell of the TrashNet Kaggle notebook and run it.
# It writes a plain state_dict that app.py loads without any conversion.

import os
import torch

model.eval()
OUT = "/kaggle/working/mobilenet_trashnet_best.pth"
torch.save(model.state_dict(), OUT)

print(f"saved {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
print(f"tensors: {len(model.state_dict())}")
print(f"head: {model.classifier[3]}")
