import os
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from mistralai.client import MistralClient
from mistralai.models.chat_completion import ChatMessage
import json

# =====================
# Configuración
# =====================
API_TOKEN = os.getenv("API_TOKEN")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

if not MISTRAL_API_KEY:
    raise RuntimeError("MISTRAL_API_KEY no definido")

client = MistralClient(api_key=MISTRAL_API_KEY)

MODEL_NAME = "mistral-small-latest"

app = FastAPI()


# =====================
# Modelos de entrada
# =====================
class InputData(BaseModel):
    user_id: str
    text: str


# =====================
# Prompt de extracción
# =====================
SYSTEM_PROMPT = """
Eres un sistema de análisis de texto educativo.
Tu tarea es extraer insights estructurados del texto de un estudiante.

Devuelve SOLO un JSON válido con EXACTAMENTE estos campos:

{
  "tema_principal": string,
  "nivel_de_claridad": number entre 0 y 1,
  "argumentacion": number entre 0 y 1,
  "pensamiento_critico": number entre 0 y 1,
  "coherencia": number entre 0 y 1,
  "resumen_breve": string
}

No agregues texto adicional.
No expliques nada.
"""


# =====================
# Endpoint principal
# =====================
@app.post("/process")
async def process_text(data: InputData, request: Request):

    # 🔐 Seguridad básica
    auth = request.headers.get("Authorization")
    if auth != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=403, detail="Unauthorized")

    # 🧠 Mensajes para Mistral
    messages = [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=data.text)
    ]

    try:
        response = client.chat(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.2
        )

        raw_output = response.choices[0].message.content

        # 🔎 Asegurar JSON válido
        insights = json.loads(raw_output)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error procesando texto: {str(e)}"
        )

    # 📦 Aquí podrías guardar en AirTable / DB
    # save_to_airtable(user_id=data.user_id, text=data.text, insights=insights)

    # 📤 Respuesta al LMS
    return {
        "feedback": insights["resumen_breve"],
        "insights": insights
    }
