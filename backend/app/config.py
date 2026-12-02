import os
from pathlib import Path
DEMO_MODE=os.getenv("DEMO_MODE","true").lower()=="true"
CHECKPOINT_DIR=Path(os.getenv("CHECKPOINT_DIR","./artifacts"))
IMAGE_SIZE=int(os.getenv("IMAGE_SIZE","320"))
CORS_ORIGINS=os.getenv("CORS_ORIGINS","http://localhost:3000").split(",")
