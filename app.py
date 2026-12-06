import os
import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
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


# Собственная модель команды: ищем в папке my_model или прямо в корне репозитория
CUSTOM_DIR = next(
    (d for d in ("my_model", ".") if os.path.exists(os.path.join(d, "model.safetensors"))),
    None,
)

# Готовые обученные модели с Hugging Face (запасные)
MODELS = ["umm-maybe/AI-image-detector", "Organika/sdxl-detector"]
if CUSTOM_DIR:
    MODELS = [CUSTOM_DIR] + MODELS


@st.cache_resource(show_spinner="Загружаем ИИ-модель. Первый запуск занимает до минуты: сайт работает, пожалуйста, подождите...")
def load_model():
    errors = []
    if not CUSTOM_DIR:
        errors.append("Файлы собственной модели (model.safetensors) не найдены.")
    for name in MODELS:
        try:
            return name, pipeline("image-classification", model=name), errors
        except Exception as e:  # noqa
            errors.append(f"{name}: {e}")
    raise RuntimeError("; ".join(errors))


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


def confidence_level(p_ai):
    top = max(p_ai, 1 - p_ai)
    if top >= 0.85:
        return "высокая"
    if top >= 0.65:
        return "средняя"
    return "низкая"


def influence_overlay(clf, image, p_ai, grid=4):
    """Показывает, какие участки картинки сильнее всего повлияли на ответ модели:
    по очереди закрываем каждый участок серым и смотрим, как меняется вероятность."""
    small = image.copy()
    small.thumbnail((512, 512))
    w, h = small.size
    pred_ai = p_ai >= 0.5
    base_ai = ai_probability(clf(small))
    base = base_ai if pred_ai else 1 - base_ai
    gray = tuple(int(v) for v in np.asarray(small).reshape(-1, 3).mean(axis=0))
    scores = np.zeros((grid, grid))
    boxes = {}
    for i in range(grid):
        for j in range(grid):
            box = (j * w // grid, i * h // grid, (j + 1) * w // grid, (i + 1) * h // grid)
            boxes[(i, j)] = box
            test = small.copy()
            test.paste(gray, box)
            p2 = ai_probability(clf(test))
            scores[i, j] = base - (p2 if pred_ai else 1 - p2)
    scores = np.clip(scores, 0, None)
    if scores.max() <= 0:
        return None
    scores = scores / scores.max()
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for (i, j), box in boxes.items():
        draw.rectangle(box, fill=(255, 60, 60, int(170 * scores[i, j])))
    return Image.alpha_composite(small.convert("RGBA"), overlay).convert("RGB")


st.title("🎨 AI Detector in Art")
st.write(
    "Загрузите картинку или арт, и ИИ-модель оценит, "
    "создана она нейросетью или нарисована человеком."
)


model_name, clf, load_errors = load_model()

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
        with st.spinner("Анализируем изображение..."):
            results = clf(image)
        p_ai = ai_probability(results)
        p_human = 1 - p_ai

        with st.expander("Подробно: ответ модели"):
            st.write(f"Загруженная модель: {model_name}")
            for err in load_errors:
                st.warning(err)
            for r in results:
                st.write(f"{r['label']}: {r['score'] * 100:.1f} %")

        st.subheader("Результат")
        col1, col2 = st.columns(2)
        col1.metric("🤖 Создано ИИ", f"{p_ai * 100:.0f} %")
        col2.metric("🖌️ Нарисовано человеком", f"{p_human * 100:.0f} %")
        st.progress(float(p_ai))
        st.caption("Полоска показывает долю «создано ИИ».")
        confidence = confidence_level(p_ai)
        st.write(f"**Уверенность модели: {confidence}**")
        if confidence == "низкая":
            st.warning("Модель не уверена: результат близок к 50 на 50. Проверьте картинку другим способом.")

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


        st.subheader("Что повлияло на результат")
        with st.spinner("Считаем, какие участки картинки повлияли на ответ..."):
            overlay = influence_overlay(clf, image, p_ai)
        if overlay is not None:
            st.image(
                overlay,
                caption="Красным выделены участки, которые сильнее всего повлияли на ответ модели "
                "(чем ярче, тем сильнее). Метод: по очереди закрываем участки картинки и смотрим, "
                "как меняется результат.",
                use_container_width=True,
            )
        else:
            st.write("Ни один участок не влияет заметно: ответ модели опирается на картинку целиком.")

        st.caption(
            f"Модель: {'собственная модель команды' if model_name == CUSTOM_DIR else model_name}. Это оценка вероятности, а не доказательство: "
            "ни один детектор не точен на 100 %."
        )
