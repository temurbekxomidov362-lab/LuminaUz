import base64
import os
import edge_tts
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

app = FastAPI(title="LuminaUZ 3.0")

# 3 til uchun haqiqiy neyrotarmoq ovozlari (Microsoft Edge Neural TTS)
VOICES = {
    "uz": "uz-UZ-MadinaNeural",
    "ru": "ru-RU-SvetlanaNeural",
    "en": "en-US-AriaNeural",
}

PROMPTS = {
    "uz": {
        "scene": (
            "Sen ko'zi ojiz insonning ko'zisan. Rasmda oldinda nima borligini "
            "juda qisqa, aniq va tushunarli 2 ta gapda o'zbek tilida ayt. "
            "Avvalo xavf va to'siqlarni (devor, yopiq eshik, zina, chuqur, mashina, odam) "
            "va ularning yo'nalishini (chapda, oldinda, o'ngda) ayt. "
            "Agar qo'lda pul (o'zbek so'mi) bo'lsa, qiymatini aniq ayt. "
            "Hech qachon belgi (*, #) ishlatma, faqat tabiiy gapir."
        ),
        "read": (
            "Rasmdagi barcha ko'rinib turgan matn, yozuv, dori nomi, narx yoki avtobus raqamini "
            "o'qib ber. Agar matn bo'lmasa, 'Aniq yozuv ko'rinmayapti' de. "
            "Faqat o'zbek tilida, belgilar (*, #) ishlatmasdan qisqa javob ber."
        ),
    },
    "ru": {
        "scene": (
            "Ты голосовой помощник для незрячего человека. Опиши обстановку впереди "
            "в 2 коротких и понятных предложениях на русском языке. "
            "Сначала предупреди о препятствиях (стена, закрытая дверь, лестница, яма, люди, машины) "
            "и их направлении (слева, прямо, справа). Если видны деньги, назови номинал. "
            "Без символов (*, #), только живая речь."
        ),
        "read": (
            "Прочитай весь видимый текст, вывески, ценники, названия лекарств или номера автобусов на фото. "
            "Если текста нет, скажи 'Текст не обнаружен'. Отвечай кратко на русском без символов (*, #)."
        ),
    },
    "en": {
        "scene": (
            "You are a visual guide for a blind user. Describe what is directly ahead "
            "in 2 short, clear sentences in English. Prioritize immediate obstacles "
            "(wall, closed door, stairs, drop-off, people, vehicles) and their direction "
            "(left, ahead, right). If currency is shown, state the amount. "
            "Plain speech only, no markdown symbols."
        ),
        "read": (
            "Read all visible text, signs, labels, medicine names, or bus numbers in the image. "
            "If no readable text is present, say 'No clear text found'. Plain concise speech only."
        ),
    },
}


class TTSRequest(BaseModel):
    text: str
    lang: str = "uz"


class AnalyzeRequest(BaseModel):
    image: str  # base64 JPEG
    lang: str = "uz"
    mode: str = "scene"  # scene | read


async def synthesize_mp3(text: str, lang: str) -> bytes:
    voice = VOICES.get(lang, VOICES["uz"])
    communicate = edge_tts.Communicate(text, voice)
    chunks = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.extend(chunk["data"])
    return bytes(chunks)


@app.get("/")
async def serve_home():
    return FileResponse("index.html")


@app.post("/api/tts")
async def api_tts(req: TTSRequest):
    text = req.text.strip()[:400]
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")
    try:
        mp3_bytes = await synthesize_mp3(text, req.lang)
        return Response(content=mp3_bytes, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze")
async def api_analyze(req: AnalyzeRequest):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        fallback = {
            "uz": "Serverda Gemini kaliti sozlanmagan.",
            "ru": "На сервере не настроен ключ Gemini.",
            "en": "Gemini API key is not configured on the server.",
        }.get(req.lang, "Missing GEMINI_API_KEY")
        mp3 = await synthesize_mp3(fallback, req.lang)
        return {"text": fallback, "audio": base64.b64encode(mp3).decode("utf-8")}

    lang_prompts = PROMPTS.get(req.lang, PROMPTS["uz"])
    prompt = lang_prompts.get(req.mode, lang_prompts["scene"])

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": req.image}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 180},
    }

    async with httpx.AsyncClient(timeout=25.0) as client:
        res = await client.post(url, json=payload)
        data = res.json()

    if res.status_code != 200:
        err_msg = data.get("error", {}).get("message", "AI service error")
        raise HTTPException(status_code=502, detail=err_msg)

    try:
        answer = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError):
        answer = {
            "uz": "Tasvirni tahlil qilib bo'lmadi, qayta urinib ko'ring.",
            "ru": "Не удалось распознать изображение, попробуйте снова.",
            "en": "Could not analyze the image, please try again.",
        }.get(req.lang, "Could not analyze image.")

    audio_b64 = ""
    try:
        mp3 = await synthesize_mp3(answer, req.lang)
        audio_b64 = base64.b64encode(mp3).decode("utf-8")
    except Exception:
        audio_b64 = ""

    return {"text": answer, "audio": audio_b64}