import base64
import io
import json
import os
import re

import streamlit as st
from PIL import Image

st.set_page_config(page_title="AI Detector in Art", page_icon="🎨")

# ЗАМЕНИТЕ на свои данные для блока сравнения
AI_TOOL = "Gemini"
HUMAN_AUTHOR = "Алиев Адиль, группа РПЗС-25-9"

# ---------------------------------------------------------------------------
# Настройки провайдеров. Ключи берутся из st.secrets (Streamlit Cloud ->
# Settings -> Secrets) или из переменных окружения. В код ключи НЕ вставляем.
# ---------------------------------------------------------------------------
PROVIDERS = {
    "Claude (Anthropic)": {
        "key": "ANTHROPIC_API_KEY",
        "model_key": "ANTHROPIC_MODEL",
        "default_model": "claude-sonnet-5-5",
    },
    "Gemini (Google)": {
        "key": "GEMINI_API_KEY",
        "model_key": "GEMINI_MODEL",
        "default_model": "gemini-3.5-flash-lite",
    },
    "ChatGPT (OpenAI)": {
        "key": "OPENAI_API_KEY",
        "model_key": "OPENAI_MODEL",
        "default_model": "gpt-4o",
    },
}

SYSTEM_PROMPT = """Ты — эксперт по цифровой криминалистике изображений и истории искусства.
Твоя задача: по присланной картинке определить, создана ли она генеративной нейросетью
(Midjourney, DALL·E, Stable Diffusion, Gemini/Imagen, Flux и т. п.) или нарисована/сфотографирована человеком.

Проверь по пунктам:
1. Анатомия: пальцы, кисти, зубы, глаза, уши, симметрия лица, украшения.
2. Текст и символы: читаемость букв, вывесок, логотипов, подписей.
3. Физика и логика: тени, отражения, перспектива, пересечение объектов, предметы «перетекающие» друг в друга.
4. Фон: повторяющиеся или бессмысленные детали, размытые «каши», нелогичные архитектура и предметы.
5. Текстура и штрих: слишком гладкая «пластиковая» фактура, одинаковая детализация везде,
   отсутствие следов кисти/карандаша/пера, либо наоборот — естественные неровности, ошибки, исправления.
6. Композиция и стиль: «глянцевая» кинематографичность, типичные для генераторов цвета и свет;
   у человека — индивидуальный почерк, осознанные упрощения, неидеальности.
7. Признаки ручной работы: видимые слои, подпись, незаконченные участки, скетч-линии, фото процесса.

Правила:
- Не гадай по содержанию (кот в космосе — не значит ИИ). Опирайся на визуальные признаки.
- Если улик мало (маленькое разрешение, сильное сжатие, простой минималистичный рисунок,
  векторная графика), честно снижай уверенность.
- Стилизованный цифровой арт человека легко принять за ИИ и наоборот — учитывай это.

Ответь СТРОГО одним JSON-объектом без пояснений вокруг и без markdown:
{
  "ai_probability": число от 0 до 100 (вероятность, что изображение создано ИИ),
  "verdict": "ai" | "human" | "uncertain",
  "confidence": "высокая" | "средняя" | "низкая",
  "signs_ai": ["конкретный признак ИИ, который ты видишь, с указанием места на картинке", ...],
  "signs_human": ["конкретный признак ручной работы", ...],
  "explanation": "2-4 предложения на русском: итог рассуждения простым языком",
  "limitations": "что мешает дать более точный ответ (или пустая строка)"
}"""

USER_PROMPT = "Проанализируй это изображение и определи, создано ли оно ИИ или человеком."


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------
def find_example(name):
    for ext in ("jpg", "jpeg", "png", "webp"):
        path = f"{name}.{ext}"
        if os.path.exists(path):
            return path
    return None


def get_secret(name, default=None):
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # noqa
        pass
    return os.environ.get(name, default)


def available_providers():
    return [p for p, cfg in PROVIDERS.items() if get_secret(cfg["key"])]


def prepare_image(image, max_side=1568):
    """Уменьшаем слишком большие картинки и кодируем в base64 (PNG без потерь,
    чтобы не добавлять артефактов сжатия, которые путают детектор)."""
    img = image.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    # если PNG слишком тяжёлый (>4.5 МБ) — переходим на JPEG высокого качества
    if len(data) > 4_500_000:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode(), "image/jpeg", img
    return base64.b64encode(data).decode(), "image/png", img


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Модель вернула не JSON: {text[:200]}")
    return json.loads(text[start : end + 1])


def ask_claude(b64, mime, model):
    import anthropic

    client = anthropic.Anthropic(api_key=get_secret("ANTHROPIC_API_KEY"))
    msg = client.messages.create(
        model=model,
        max_tokens=1200,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}},
                    {"type": "text", "text": USER_PROMPT},
                ],
            }
        ],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def ask_gemini(b64, mime, model):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=get_secret("GEMINI_API_KEY"))
    resp = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime),
            USER_PROMPT,
        ],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    return resp.text


def ask_openai(b64, mime, model):
    from openai import OpenAI

    client = OpenAI(api_key=get_secret("OPENAI_API_KEY"))
    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": USER_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            },
        ],
    )
    return resp.choices[0].message.content


ASK = {
    "Claude (Anthropic)": ask_claude,
    "Gemini (Google)": ask_gemini,
    "ChatGPT (OpenAI)": ask_openai,
}


def analyze(provider, image):
    cfg = PROVIDERS[provider]
    model = get_secret(cfg["model_key"], cfg["default_model"])
    b64, mime, _ = prepare_image(image)
    raw = ASK[provider](b64, mime, model)
    data = parse_json(raw)
    p_ai = max(0.0, min(100.0, float(data.get("ai_probability", 50)))) / 100
    return model, p_ai, data


# ---------------------------------------------------------------------------
# Интерфейс
# ---------------------------------------------------------------------------
st.title("🎨 AI Detector in Art")
st.write(
    "Загрузите картинку или арт, и мультимодальная ИИ-модель (Claude, Gemini или ChatGPT) "
    "внимательно рассмотрит её и скажет, создана она нейросетью или нарисована человеком, "
    "с объяснением, на какие признаки она опиралась."
)

providers = available_providers()
if not providers:
    st.error(
        "Не найден ни один API-ключ. Добавьте в Streamlit Cloud (Settings → Secrets) хотя бы один: "
        "ANTHROPIC_API_KEY, GEMINI_API_KEY или OPENAI_API_KEY."
    )
    st.stop()

provider = st.selectbox("ИИ-модель для анализа", providers)

st.subheader("Сравнение: ИИ и человек")
left, right = st.columns(2)
ai_path = find_example("example_ai")
human_path = find_example("example_human")
with left:
    st.markdown("**🤖 Создано ИИ**")
    if ai_path:
        st.image(ai_path, caption=f"Сгенерировано {AI_TOOL}", use_container_width=True)
with right:
    st.markdown("**🖌️ Нарисовано человеком**")
    if human_path:
        st.image(human_path, caption=f"Автор: {HUMAN_AUTHOR}", use_container_width=True)

st.divider()

file = st.file_uploader("Загрузите изображение", type=["jpg", "jpeg", "png", "webp"])

if file is not None:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Загруженное изображение", use_container_width=True)

    if st.button("Проверить"):
        try:
            with st.spinner(f"{provider} анализирует изображение..."):
                model, p_ai, data = analyze(provider, image)
        except Exception as e:  # noqa
            st.error(f"Не удалось получить ответ от модели: {e}")
            st.stop()

        p_human = 1 - p_ai
        confidence = data.get("confidence", "средняя")

        st.subheader("Результат")
        col1, col2 = st.columns(2)
        col1.metric("🤖 Создано ИИ", f"{p_ai * 100:.0f} %")
        col2.metric("🖌️ Нарисовано человеком", f"{p_human * 100:.0f} %")
        st.progress(float(p_ai))
        st.caption("Полоска показывает долю «создано ИИ».")
        st.write(f"**Уверенность модели: {confidence}**")

        if 0.4 < p_ai < 0.6 or data.get("verdict") == "uncertain" or confidence == "низкая":
            st.warning("Модель не уверена в ответе. Проверьте картинку другим способом.")
        elif p_ai >= 0.5:
            st.error("Скорее всего, изображение создано ИИ.")
        else:
            st.success("Скорее всего, изображение нарисовано человеком.")

        if data.get("explanation"):
            st.write(data["explanation"])

        st.subheader("На что опиралась модель")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Признаки ИИ**")
            signs = data.get("signs_ai") or []
            if signs:
                for s in signs:
                    st.markdown(f"- {s}")
            else:
                st.write("Не найдено.")
        with c2:
            st.markdown("**Признаки ручной работы**")
            signs = data.get("signs_human") or []
            if signs:
                for s in signs:
                    st.markdown(f"- {s}")
            else:
                st.write("Не найдено.")

        if data.get("limitations"):
            st.info(f"Ограничения анализа: {data['limitations']}")

        with st.expander("Подробно: технические данные"):
            st.write(f"Провайдер: {provider}")
            st.write(f"Модель: {model}")
            st.json(data)

        st.caption(
            f"Анализ выполнен моделью {model}. Это оценка вероятности, а не доказательство: "
            "ни один детектор не точен на 100 %. Для важных решений проверьте автора, "
            "исходные файлы или черновики работы."
        )
