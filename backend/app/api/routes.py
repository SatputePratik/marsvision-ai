import io
from PIL import Image,UnidentifiedImageError
from fastapi import APIRouter,UploadFile,File,Form,HTTPException
from app.config import DEMO_MODE,CHECKPOINT_DIR
from app.constants import CLASSES
from app.inference.processor import predict
router=APIRouter(prefix="/api")
@router.get("/health")
def health(): return {"status":"ok","demo_mode":DEMO_MODE}
@router.get("/models")
def models():
    return [{"id":n,"available":(CHECKPOINT_DIR/f"{n}_best.pt").exists()} for n in ["deeplabv3","segformer"]]
@router.get("/metrics")
def metrics(): return {"status":"not_evaluated","classes":CLASSES,"message":"Run training and expert-split evaluation to populate metrics."}
@router.post("/segment")
async def segment(file:UploadFile=File(...),model:str=Form("deeplabv3")):
    try:
        raw=await file.read()
        if len(raw)>15*1024*1024: raise HTTPException(413,"Maximum image size is 15 MB")
        im=Image.open(io.BytesIO(raw)).convert("RGB")
        demo=DEMO_MODE and not (CHECKPOINT_DIR/f"{model}_best.pt").exists()
        return predict(im,model,demo)
    except HTTPException: raise
    except FileNotFoundError as e: raise HTTPException(503,str(e))
    except (UnidentifiedImageError,ValueError) as e: raise HTTPException(400,str(e))
