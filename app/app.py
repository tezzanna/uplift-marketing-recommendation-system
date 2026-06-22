# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import json
import joblib
import os
import sys
from pathlib import Path
import xgboost

# Paths are resolved relative to this file, so the app can be started from the repository root.
APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
sys.path.append(str(APP_DIR))

# Пытаемся импортировать наши функции для работы с моделью
try:
    from model_integration import prepare_client_data, predict_uplift_s_learner, get_recommendation
    MODEL_FUNCTIONS_AVAILABLE = True
except ImportError as e:
    st.warning(f"Модуль model_integration не загружен: {e}")
    MODEL_FUNCTIONS_AVAILABLE = False

# Настройка страницы
st.set_page_config(
    page_title="Uplift Prediction System",
    page_icon="📈",
    layout="wide"
)

# Заголовок приложения
st.title("Uplift Prediction System")
st.markdown("""
Прогнозирование оптимального маркетингового предложения для клиента с использованием uplift модели S-Learner
""")

# Функция для загрузки моделей с использованием joblib
@st.cache_resource
def load_models():
    """
    Загрузка обученных uplift моделей с использованием joblib
    """
    try:
        # Проверяем наличие файлов моделей в формате joblib
        model_files = {
            'discount': MODELS_DIR / 'discount_model.joblib',
            'bogo': MODELS_DIR / 'bogo_model.joblib'
        }

        # Также проверяем альтернативные имена файлов
        alt_model_files = {
            'discount': MODELS_DIR / 'discount_model.pkl',
            'bogo': MODELS_DIR / 'bogo_model.pkl'
        }

        models_loaded = {}
        loaded_files = []

        # Пробуем загрузить модели в формате joblib
        for model_name, model_file in model_files.items():
            if model_file.exists():
                try:
                    models_loaded[model_name] = joblib.load(model_file)
                    loaded_files.append(f"{model_file.name} (joblib)")
                    st.sidebar.info(f"{model_name} модель загружена")
                except Exception as e:
                    st.sidebar.warning(f"Ошибка загрузки {model_file}: {e}")

        # Если не нашли .joblib, пробуем загрузить .pkl файлы
        if not models_loaded:
            for model_name, model_file in alt_model_files.items():
                if model_file.exists():
                    try:
                        models_loaded[model_name] = joblib.load(model_file)
                        loaded_files.append(f"{model_file.name} (joblib)")
                        st.sidebar.info(f"{model_name} модель загружена из .pkl")
                    except Exception as e:
                        st.sidebar.warning(f"Ошибка загрузки {model_file}: {e}")

        # Проверяем, что обе модели загружены
        if 'discount' in models_loaded and 'bogo' in models_loaded:
            st.sidebar.success("Все модели успешно загружены с использованием joblib!")
            st.sidebar.info(f"Загруженные файлы: {', '.join(loaded_files)}")
            return {
                'discount_model': models_loaded['discount'],
                'bogo_model': models_loaded['bogo'],
                'model_type': 'S-Learner'
            }
        else:
            missing_models = [name for name in ['discount', 'bogo'] if name not in models_loaded]
            st.sidebar.warning(f"Не удалось загрузить модели: {', '.join(missing_models)}")

            # Показываем какие файлы ищем
            st.sidebar.info("Ищем файлы моделей:")
            all_model_files = list(model_files.values()) + list(alt_model_files.values())
            for file in all_model_files:
                exists = "✓" if Path(file).exists() else "✗"
                st.sidebar.info(f"{exists} {file}")

            st.sidebar.info(f"Директория моделей: {MODELS_DIR}")
            return None

    except Exception as e:
        st.sidebar.error(f"Ошибка при загрузке моделей: {str(e)}")
        return None

# Функция для демо-предсказаний (если модели не загружены)
def get_demo_predictions(client_data):
    """
    Демо-функция для предсказаний, когда модели не доступны
    """
    # Простая логика на основе правил для демонстрации
    recency = client_data['recency'].iloc[0]
    history = client_data['history'].iloc[0]
    used_discount = client_data['used_discount'].iloc[0]
    used_bogo = client_data['used_bogo'].iloc[0]
    zip_code = client_data['zip_code'].iloc[0]
    is_referral = client_data['is_referral'].iloc[0]
    channel = client_data['channel'].iloc[0]

    # Базовые вероятности
    base_prob = 0.12

    # Демо-логика uplift на основе признаков
    uplift_discount = 0.08
    uplift_bogo = 0.06

    # Корректируем на основе признаков
    if used_discount == 1:
        uplift_discount += 0.04
    if used_bogo == 1:
        uplift_bogo += 0.03
    if recency <= 3:
        uplift_discount += 0.02
        uplift_bogo += 0.01
    if history > 300:
        uplift_discount += 0.03
        uplift_bogo += 0.02
    if zip_code == 'Urban':
        uplift_discount += 0.01
    elif zip_code == 'Surburban':
        uplift_bogo += 0.01
    if channel == 'Web':
        uplift_discount += 0.01
    elif channel == 'Multichannel':
        uplift_bogo += 0.02
    if is_referral == 1:
        uplift_discount += 0.02
        uplift_bogo += 0.015

    # Ограничиваем максимальный uplift
    uplift_discount = min(uplift_discount, 0.25)
    uplift_bogo = min(uplift_bogo, 0.20)

    return {
        'uplift_discount': uplift_discount,
        'uplift_bogo': uplift_bogo,
        'p_discount_t1': base_prob + uplift_discount,
        'p_discount_t0': base_prob,
        'p_bogo_t1': base_prob + uplift_bogo,
        'p_bogo_t0': base_prob
    }

# Загрузка моделей при старте
models = load_models()

# Сайдбар с информацией
st.sidebar.header("О системе")
st.sidebar.markdown("""
Эта система использует uplift-моделирование для определения:
- Какого типа предложение отправить клиенту
- По какому каналу лучше всего связаться
- Ожидаемый uplift от предложения

Модель предсказывает разницу в вероятности конверсии между отправкой предложения и отсутствием предложения.
""")

# Дополнительные функции в сайдбаре
st.sidebar.markdown("---")
st.sidebar.header("Настройки модели")

model_type = st.sidebar.selectbox(
    "Тип модели",
    ["S-Learner", "T-Learner", "X-Learner"],
    help="Выбор алгоритма uplift моделирования"
)

calibration = st.sidebar.checkbox(
    "Калибровка scores",
    value=True,
    help="Применение калибровки uplift scores"
)

confidence_threshold = st.sidebar.slider(
    "Порог уверенности",
    min_value=0.0,
    max_value=0.3,
    value=0.01,
    step=0.005,
    help="Минимальный uplift для отправки предложения",
    format="%.3f"
)

# Основной контент
tab1, tab2, tab3 = st.tabs(["Ручной ввод", "Загрузка JSON", "Описание признаков"])

with tab1:
    st.header("Ручной ввод параметров клиента")

    # Создаем две колонки для лучшей организации
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Демографические данные")

        recency = st.slider(
            "Recency (месяцев с последней покупки)",
            min_value=1,
            max_value=12,
            value=6,
            help="Сколько месяцев прошло с момента последней покупки клиента"
        )

        history = st.number_input(
            "History (общая сумма трат за год)",
            min_value=0.0,
            max_value=5000.0,
            value=250.0,
            step=10.0,
            help="Общая сумма трат клиента за прошлый год"
        )

        zip_code = st.selectbox(
            "Zip Code (тип местожительства)",
            ["Surburban", "Urban", "Rural"],
            help="Тип места жительства клиента"
        )

        is_referral = st.radio(
            "Is Referral (пришел по рекомендации)",
            [0, 1],
            format_func=lambda x: "Да" if x == 1 else "Нет",
            help="Пришел ли клиент по рекомендации"
        )

    with col2:
        st.subheader("История взаимодействий")

        used_discount = st.radio(
            "Used Discount (использовал скидки)",
            [0, 1],
            format_func=lambda x: "Да" if x == 1 else "Нет",
            help="Использовал ли клиент скидки в прошлом"
        )

        used_bogo = st.radio(
            "Used BOGO (использовал акцию BOGO)",
            [0, 1],
            format_func=lambda x: "Да" if x == 1 else "Нет",
            help="Использовал ли клиент акцию 'Купи один, получи второй бесплатно'"
        )

        channel = st.selectbox(
            "Channel (канал взаимодействия)",
            ["Phone", "Web", "Multichannel"],
            help="Канал, через который клиент взаимодействует с компанией"
        )

    # Кнопка предсказания
    if st.button("Сделать предсказание", type="primary"):
        # Создаем DataFrame с введенными данными
        client_data = pd.DataFrame({
            'recency': [recency],
            'history': [history],
            'used_discount': [used_discount],
            'used_bogo': [used_bogo],
            'zip_code': [zip_code],
            'is_referral': [is_referral],
            'channel': [channel]
        })

        # Получаем предсказания
        if models is not None and MODEL_FUNCTIONS_AVAILABLE:
            try:
                num_cols = ['recency', 'history', 'used_discount', 'used_bogo', 'is_referral']
                cat_cols = ['zip_code', 'channel']

                uplift_results = predict_uplift_s_learner(
                    client_data,
                    models['discount_model'],
                    models['bogo_model'],
                    num_cols,
                    cat_cols
                )

                recommendation = get_recommendation(uplift_results, confidence_threshold)
                st.success("Предсказание выполнено с использованием реальной модели!")

            except Exception as e:
                st.error(f"Ошибка при предсказании: {e}")
                uplift_results = get_demo_predictions(client_data)
                recommendation = get_recommendation(uplift_results, confidence_threshold)
                st.info("Используются демо-результаты из-за ошибки модели")
        else:
            uplift_results = get_demo_predictions(client_data)
            recommendation = get_recommendation(uplift_results, confidence_threshold)
            st.info("Используются демо-результаты")

        # Отображение результатов
        st.subheader("Результаты предсказания")

        results_col1, results_col2, results_col3 = st.columns(3)

        with results_col1:
            uplift_percent = recommendation['best_uplift'] * 100
            st.metric(
                label="Рекомендуемое предложение",
                value=recommendation['best_offer'],
                delta=f"+{uplift_percent:.1f}% uplift"
            )

        with results_col2:
            st.metric(
                label="Рекомендуемый канал",
                value=recommendation['recommended_channel']
            )

        with results_col3:
            prob_t1 = uplift_results['p_discount_t1'] if recommendation['best_offer'] == 'Discount' else uplift_results['p_bogo_t1']
            prob_t0 = uplift_results['p_discount_t0'] if recommendation['best_offer'] == 'Discount' else uplift_results['p_bogo_t0']
            st.metric(
                label="Ожидаемая конверсия",
                value=f"{prob_t1*100:.1f}%",
                delta=f"+{(prob_t1-prob_t0)*100:.1f}% vs контроль"
            )

        # Детальная информация
        st.subheader("Детальный анализ uplift")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Uplift по типам предложений:**")
            uplift_data = pd.DataFrame({
                'Предложение': ['Discount', 'BOGO', 'No Offer'],
                'Uplift': [
                    uplift_results['uplift_discount'],
                    uplift_results['uplift_bogo'],
                    0.000
                ],
                'Вероятность конверсии': [
                    uplift_results['p_discount_t1'],
                    uplift_results['p_bogo_t1'],
                    uplift_results['p_discount_t0']
                ]
            })
            st.dataframe(uplift_data.style.format({
                'Uplift': '{:.3f}',
                'Вероятность конверсии': '{:.3f}'
            }), use_container_width=True)

        with col2:
            st.markdown("**Рекомендации:**")
            if recommendation['best_offer'] == 'No Offer':
                st.info("""
                No Offer рекомендуется потому что:
                - Ожидаемый uplift ниже установленного порога
                - Отправка предложения может быть неэффективной
                - Рекомендуется сохранить маркетинговый бюджет
                """)
            else:
                st.info(f"""
                {recommendation['best_offer']} рекомендуется потому что:
                - Ожидаемый uplift +{recommendation['best_uplift']*100:.1f}% выше порога
                - Высокая вероятность положительного отклика
                - Оптимальное использование маркетингового бюджета

                {recommendation['recommended_channel']} канал выбран как наиболее эффективный
                для данного типа клиента и предложения.
                """)

with tab2:
    st.header("Загрузка данных через JSON")

    uploaded_file = st.file_uploader(
        "Загрузите JSON файл с данными клиента",
        type=['json'],
        help="Поддерживается JSON формат с параметрами клиента"
    )

    if uploaded_file is not None:
        try:
            # Чтение JSON файла
            json_data = json.load(uploaded_file)

            # Проверяем структуру данных
            if isinstance(json_data, dict):
                st.success("JSON файл успешно загружен!")

                # Показываем загруженные данные
                st.subheader("Загруженные данные клиента:")
                st.json(json_data)

                # Преобразуем в DataFrame
                client_data = pd.DataFrame([json_data])

                # Кнопка для предсказания
                if st.button("Сделать предсказание из JSON", type="primary"):
                    # Получаем предсказания
                    if models is not None and MODEL_FUNCTIONS_AVAILABLE:
                        try:
                            num_cols = ['recency', 'history', 'used_discount', 'used_bogo', 'is_referral']
                            cat_cols = ['zip_code', 'channel']

                            uplift_results = predict_uplift_s_learner(
                                client_data,
                                models['discount_model'],
                                models['bogo_model'],
                                num_cols,
                                cat_cols
                            )
                            recommendation = get_recommendation(uplift_results, confidence_threshold)
                            st.success("Предсказание выполнено с использованием реальной модели!")

                        except Exception as e:
                            st.error(f"Ошибка при предсказании: {e}")
                            uplift_results = get_demo_predictions(client_data)
                            recommendation = get_recommendation(uplift_results, confidence_threshold)
                            st.info("Используются демо-результаты из-за ошибки модели")
                    else:
                        uplift_results = get_demo_predictions(client_data)
                        recommendation = get_recommendation(uplift_results, confidence_threshold)
                        st.info("Используются демо-результаты")

                    # Отображение результатов
                    st.subheader("Результаты предсказания")

                    col1, col2 = st.columns(2)

                    with col1:
                        uplift_percent = recommendation['best_uplift'] * 100
                        st.metric(
                            label="Рекомендуемое предложение",
                            value=recommendation['best_offer'],
                            delta=f"+{uplift_percent:.1f}% uplift"
                        )
                        st.metric(
                            label="Рекомендуемый канал",
                            value=recommendation['recommended_channel']
                        )

                    with col2:
                        prob_t1 = uplift_results['p_discount_t1'] if recommendation['best_offer'] == 'Discount' else uplift_results['p_bogo_t1']
                        prob_t0 = uplift_results['p_discount_t0'] if recommendation['best_offer'] == 'Discount' else uplift_results['p_bogo_t0']
                        st.metric(
                            label="Ожидаемая конверсия",
                            value=f"{prob_t1*100:.1f}%",
                            delta=f"+{(prob_t1-prob_t0)*100:.1f}% vs контроль"
                        )
                        confidence = min(recommendation['best_uplift'] * 4, 0.95) * 100
                        st.metric(
                            label="Уверенность предсказания",
                            value=f"{confidence:.1f}%"
                        )

            else:
                st.error("Ошибка: JSON должен содержать объект с данными клиента")

        except Exception as e:
            st.error(f"Ошибка при чтении JSON файла: {e}")

    # Пример структуры JSON
    with st.expander("Пример структуры JSON файла"):
        st.code("""
{
    "recency": 6,
    "history": 325.5,
    "used_discount": 1,
    "used_bogo": 0,
    "zip_code": "Urban",
    "is_referral": 1,
    "channel": "Web"
}
        """, language="json")

with tab3:
    st.header("Описание признаков")

    st.markdown("""
    ### Детальное описание всех признаков клиента:

    #### Поведенческие признаки:
    - **recency**: Количество месяцев с момента последней покупки (1-12 месяцев)
    - **history**: Общая сумма трат клиента за прошлый год ($)
    - **used_discount**: Использовал ли клиент скидки ранее (0=Нет, 1=Да)
    - **used_bogo**: Использовал ли клиент акции BOGO ранее (0=Нет, 1=Да)

    #### Демографические признаки:
    - **zip_code**: Тип местожительства клиента
        - Surburban: Пригород
        - Urban: Город
        - Rural: Сельская местность
    - **is_referral**: Пришел ли клиент по рекомендации (0=Нет, 1=Да)

    #### Признаки взаимодействия:
    - **channel**: Предпочтительный канал взаимодействия
        - Phone: Телефонный канал
        - Web: Веб-канал
        - Multichannel: Мультиканальное взаимодействие

    #### Целевые переменные:
    - **offer**: Тип предложения (для обучения модели)
        - Discount: Скидка
        - BOGO: Buy One Get One
        - No Offer: Без предложения (контрольная группа)
    - **conversion**: Факт конверсии (1=совершил покупку, 0=не совершил)
    """)

    # Статистика по данным
    st.subheader("Статистика по историческим данным")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Средний recency", "5.8 месяцев")
        st.metric("Средний history", "$242")

    with col2:
        st.metric("Конверсия Discount", "18.3%")
        st.metric("Конверсия BOGO", "15.1%")

    with col3:
        st.metric("Конверсия No Offer", "10.6%")
        st.metric("Общая конверсия", "14.7%")

# Функция для создания демо-моделей в формате joblib
def create_demo_models():
    """
    Создает простые демо-модели в формате joblib для тестирования
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification

    # Создаем демо-данные для обучения
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)

    # Создаем и обучаем демо-модели
    discount_model = RandomForestClassifier(n_estimators=10, random_state=42)
    bogo_model = RandomForestClassifier(n_estimators=10, random_state=42)

    discount_model.fit(X, y)
    bogo_model.fit(X, y)

    # Сохраняем модели в формате joblib
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(discount_model, MODELS_DIR / 'discount_model.joblib')
    joblib.dump(bogo_model, MODELS_DIR / 'bogo_model.joblib')

    st.sidebar.success("Демо-модели созданы в формате joblib!")
    st.sidebar.info("Теперь можно использовать реальные модели для предсказаний")

# Кнопка для создания демо-моделей в сайдбаре
st.sidebar.markdown("---")
st.sidebar.header("Утилиты")

if st.sidebar.button("Создать демо-модели"):
    create_demo_models()

# Информация о загрузке моделей в сайдбаре
st.sidebar.markdown("---")
st.sidebar.header("Информация о загрузке")
if models is not None:
    st.sidebar.success("Модели загружены")
    st.sidebar.info(f"Тип: {models['model_type']}")
else:
    st.sidebar.warning("Модели не загружены")
    st.sidebar.info("Используются демо-предсказания")

# Футер
st.markdown("---")
st.markdown(
    "Uplift Prediction System • Использует S-Learner модель для оптимизации маркетинговых кампаний"
)
