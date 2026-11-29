import os
import streamlit as st
from PIL import Image
from transformers import pipeline

st.set_page_config(page_title="AI Detector in Art", page_icon="🎨")

# ЗАМЕНИТЕ на свои данные для блока сравнения
AI_TOOL = "Gemini"
HUMAN_AUTHOR = "Алиев Адиль, группа РПЗС-25-9"


def find_example(name):
    for ext in ("jpg", "jpeg", "png", "webp"):
        path = f"{name}.{ext}"
        if os.path.exists(path):
            return path
    return None


# Готовые обученные модели с Hugging Face (пробуем по очереди)
MODELS = ["umm-maybe/AI-image-detector", "Organika/sdxl-detector"]
if os.path.isdir("my_model"):  # собственная модель команды, если загружена
    MODELS = ["my_model"] + MODELS


@st.cache_resource(show_spinner="Загружаем ИИ-модель, это займёт около минуты...")
def load_model():
    last_error = None
    for name in MODELS:
        try:
            return name, pipeline("image-classification", model=name)
        except Exception as e:  # noqa
            last_error = e
    raise last_error


def ai_probability(results):
    """Возвращает вероятность того, что картинка создана ИИ (0..1)."""
    ai_words = ("artificial", "ai", "fake", "generated")
    for r in results:
        label = r["label"].lower()
        if any(w in label for w in ai_words):
            return r["score"]
    # если метка «ИИ» не найдена, считаем ИИ-вероятность как 1 - score «human/real»
    for r in results:
        label = r["label"].lower()
        if "human" in label or "real" in label:
            return 1 - r["score"]
    return results[0]["score"]


st.title("🎨 AI Detector in Art")
st.write(
    "Загрузите картинку или арт, и ИИ-модель оценит, "
    "создана она нейросетью или нарисована человеком."
)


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
        model_name, clf = load_model()
        with st.spinner("Анализируем изображение..."):
            results = clf(image)
        p_ai = ai_probability(results)
        p_human = 1 - p_ai

        with st.expander("Подробно: ответ модели"):
            st.write(f"Загруженная модель: {model_name}")
            for r in results:
                st.write(f"{r['label']}: {r['score'] * 100:.1f} %")

        st.subheader("Результат")
        st.write(f"**Создано ИИ: {p_ai * 100:.0f} %**")
        st.progress(float(p_ai))
        st.write(f"**Нарисовано человеком: {p_human * 100:.0f} %**")
        st.progress(float(p_human))

        if p_ai >= 0.5:
            st.error("Скорее всего, изображение создано ИИ.")
            st.write(
                "На что посмотреть самостоятельно: пальцы и руки, текст и буквы "
                "на картинке, глаза и зубы, повторяющиеся детали на фоне, "
                "слишком «гладкая» текстура."
            )
        else:
            st.success("Скорее всего, изображение нарисовано человеком.")
            st.write(
                "Но это только оценка: для важных решений проверьте автора, "
                "исходные файлы или черновики работы."
            )

        st.caption(
            f"Модель: {'собственная модель команды' if model_name == 'my_model' else model_name}. Это оценка вероятности, а не доказательство: "
            "ни один детектор не точен на 100 %."
        )
