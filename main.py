from fastapi import FastAPI, UploadFile, File
from paddleocr import PaddleOCR
import numpy as np
import cv2

app = FastAPI()

# Cargar OCR una sola vez
ocr = PaddleOCR(use_angle_cls=True, lang='es')  # español, puedes cambiar "es" por "en"

@app.get("/")
def root():
    return {"message": "Backend OCR funcionando en Railway 🚀"}

@app.post("/ocr")
async def extract_text(file: UploadFile = File(...)):
    # Leer imagen
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Ejecutar OCR
    result = ocr.ocr(img, cls=True)

    # Unir todo el texto detectado
    text = " ".join([line[1][0] for line in result[0]])

    return {"text": text}
