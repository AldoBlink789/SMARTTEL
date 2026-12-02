
import os
from dotenv import load_dotenv
from google import genai

# Cargar las variables del archivo .env
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "No se encontró GEMINI_API_KEY en el archivo .env"
    )

# Conectar con Gemini
client = genai.Client(api_key=API_KEY)

print("Conectando con Gemini...")

try:
    respuesta = client.models.generate_content(
        model="gemini-3.5-flash",
        contents="Hola, eres el asistente virtual de SMARTTEL. Preséntate brevemente en español."
    )

    print("\nRESPUESTA DE GEMINI:")
    print(respuesta.text)

except Exception as error:
    print("\nNo se pudo conectar con Gemini:")
    print(error)

finally:
    client.close()
