"""Aplicación Streamlit: riesgo de enfermedad coronaria a 10 años (Framingham, numeral 4).

Frontend y backend en un solo archivo. El pipeline (tratamiento + modelo) se carga una vez desde pipeline_arbol.joblib.

Ejecutar en local:
    streamlit run app.py
"""

# ---- Tratamiento de datos (misma clase que se usó al entrenar el pipeline) ----
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Reglas de calidad (numeral 2.3): valores fuera de rango pasan a nulo
RANGOS = {
    'age': (18, 100), 'cigsPerDay': (0, 100), 'totChol': (100, 600),
    'sysBP': (70, 250), 'diaBP': (40, 150), 'BMI': (12, 70),
    'heartRate': (30, 200), 'glucose': (40, 400),
}

# Variables de texto que se codifican a 0/1 (el orden de la lista define el código)
cols_texto = ['Sex', 'currentSmoker', 'diabetes']
categorias_texto = [['female', 'male'], ['No', 'Yes'], ['No', 'Yes']]

# Variables del modelo (13 predictoras; currentSmoker y heartRate no entran al modelo, sección 3.6)
num_cols = ['age', 'cigsPerDay', 'totChol', 'sysBP', 'diaBP', 'BMI', 'glucose']
ord_cols = ['education']
bin_cols = ['Sex', 'diabetes', 'BPMeds', 'prevalentStroke', 'prevalentHyp']

# Orden final de las columnas que recibe el modelo
COLUMNAS_MODELO = num_cols + ord_cols + bin_cols

# Posiciones de las binarias en la matriz final (num: 0-6, education: 7, binarias: 8-12)
CAT_IDX = [8, 9, 10, 11, 12]

# Columnas de entrada de la app. heartRate se valida aunque no entra al modelo.
COLUMNAS_ENTRADA = ['Sex', 'age', 'education', 'currentSmoker', 'cigsPerDay', 'BPMeds',
                    'prevalentStroke', 'prevalentHyp', 'diabetes', 'totChol', 'sysBP', 'diaBP', 'BMI',
                    'heartRate', 'glucose']


def aplicar_reglas_calidad(X):
    """Convierte en nulos los valores que incumplen las reglas de calidad."""
    X = X.copy()
    for col, (lo, hi) in RANGOS.items():
        X.loc[(X[col] < lo) | (X[col] > hi), col] = np.nan
    return X


class Tratamiento(BaseEstimator, TransformerMixin):
    """Tratamiento de datos como un paso de sklearn.

    fit aprende de X: categorías, mediana de cigarrillos de los fumadores, medianas de las numéricas,
    modas de las categóricas y rangos del escalado. transform aplica los mismos pasos en el mismo orden.
    """

    def fit(self, X, y=None):
        X = X.copy()
        X[cols_texto] = self._codificar(X)
        X = aplicar_reglas_calidad(X)

        self.mediana_fumadores_ = float(X.loc[X['currentSmoker'] == 1, 'cigsPerDay'].median())
        X = self._imputar_cigarrillos(X)

        self.medianas_numericas_ = {c: float(v) for c, v in X[num_cols].median().items()}
        self.modas_categoricas_ = {c: float(X[c].mode().iloc[0]) for c in ord_cols + bin_cols}

        self.lo_ = [RANGOS[c][0] for c in num_cols] + [1]
        self.hi_ = [RANGOS[c][1] for c in num_cols] + [4]
        return self

    def transform(self, X):
        X = X.copy()
        X[cols_texto] = self._codificar(X)
        X = aplicar_reglas_calidad(X)
        X = self._imputar_cigarrillos(X)
        X[num_cols] = X[num_cols].fillna(self.medianas_numericas_)
        X[ord_cols + bin_cols] = X[ord_cols + bin_cols].fillna(self.modas_categoricas_)
        X[num_cols + ord_cols] = (X[num_cols + ord_cols] - np.array(self.lo_)) / (
            np.array(self.hi_) - np.array(self.lo_))
        return X[COLUMNAS_MODELO].to_numpy(dtype=float)

    def _codificar(self, X):
        """Sex: female=0, male=1; currentSmoker y diabetes: No=0, Yes=1. Un valor desconocido queda nulo."""
        return pd.DataFrame({
            col: X[col].map({cat: i for i, cat in enumerate(cats)}).astype(float)
            for col, cats in zip(cols_texto, categorias_texto)
        }, index=X.index)

    def _imputar_cigarrillos(self, X):
        """Nulos de cigsPerDay: mediana de los fumadores; no fumadores, 0."""
        X = X.copy()
        nulos = X['cigsPerDay'].isna()
        X.loc[nulos & (X['currentSmoker'] == 1), 'cigsPerDay'] = self.mediana_fumadores_
        X.loc[nulos & (X['currentSmoker'] == 0), 'cigsPerDay'] = 0
        return X

# ---- Interfaz Streamlit ----
from pathlib import Path
import random

import joblib
import pandas as pd
import streamlit as st

CARPETA = Path(__file__).parent
RUTA_NUEVOS = CARPETA / 'nuevos_pacientes.csv'


@st.cache_resource
def cargar_pipeline():
    """Carga el pipeline completo (tratamiento + modelo) una sola vez por proceso del servidor."""
    return joblib.load(CARPETA / 'pipeline_arbol.joblib')


@st.cache_data
def cargar_nuevos():
    """Pacientes nuevos para predicción (nuevos_pacientes.csv). Devuelve None si el archivo no está."""
    if not RUTA_NUEVOS.exists():
        return None
    return pd.read_csv(RUTA_NUEVOS)


def predecir(datos):
    """Probabilidad y clase para uno o varios pacientes. El pipeline trata los nulos y las reglas de calidad."""
    entrada = datos[COLUMNAS_ENTRADA]
    return pipeline.predict_proba(entrada)[:, 1], pipeline.predict(entrada)


def mostrar_resultado(probabilidad, clase):
    if clase == 1:
        st.error(f'Clasificación: riesgo alto (probabilidad estimada {probabilidad:.1%}).')
    else:
        st.success(f'Clasificación: riesgo bajo (probabilidad estimada {probabilidad:.1%}).')


# Valores por defecto del formulario (se usan la primera vez)
VALORES_INICIALES = {
    'sexo': 'female', 'edad': 50, 'educacion': 2, 'fuma': 'No', 'cigarrillos': 0, 'diabetes': 'No',
    'colesterol': 220, 'sistolica': 130, 'diastolica': 80, 'imc': 25.0, 'frecuencia': 75, 'glucosa': 90,
    'medicamento_presion': 0, 'acv_previo': 0, 'hipertension': 0,
}
for clave, valor in VALORES_INICIALES.items():
    st.session_state.setdefault(clave, valor)


def rellenar_aleatorio():
    """Asigna valores plausibles al azar. Si no fuma, los cigarrillos quedan en 0."""
    fuma = random.choice(['No', 'Yes'])
    st.session_state.update({
        'sexo': random.choice(['female', 'male']),
        'edad': random.randint(30, 75),
        'educacion': random.choice([1, 2, 3, 4]),
        'fuma': fuma,
        'cigarrillos': random.randint(1, 40) if fuma == 'Yes' else 0,
        'diabetes': random.choice(['No', 'Yes']),
        'colesterol': random.randint(150, 350),
        'sistolica': random.randint(100, 200),
        'diastolica': random.randint(60, 120),
        'imc': round(random.uniform(18.0, 40.0), 1),
        'frecuencia': random.randint(55, 100),
        'glucosa': random.randint(70, 200),
        'medicamento_presion': random.choice([0, 1]),
        'acv_previo': random.choice([0, 1]),
        'hipertension': random.choice([0, 1]),
    })


st.set_page_config(page_title='Riesgo de enfermedad coronaria a 10 años', page_icon='❤️', layout='centered')
st.title('Riesgo de enfermedad coronaria a 10 años')
st.caption('Modelo: árbol de decisión (profundidad 2) entrenado con el dataset Framingham. Numeral 4.')

st.warning(
    'Esta herramienta es académica. No reemplaza una valoración médica y no debe usarse para '
    'decisiones clínicas.'
)

try:
    pipeline = cargar_pipeline()
except Exception as e:
    st.error(f'No se pudo cargar pipeline_arbol.joblib. Detalle: {e}')
    st.stop()

tab_formulario, tab_nuevos = st.tabs(['Formulario', 'Pacientes nuevos'])

with tab_formulario:
    st.button('🎲 Rellenar aleatoriamente', on_click=rellenar_aleatorio,
              help='Asigna valores plausibles a todas las variables.')

    with st.form('formulario_paciente'):
        st.subheader('Datos del paciente')
        col1, col2 = st.columns(2)
        with col1:
            sexo = st.selectbox('Sexo', ['female', 'male'], key='sexo',
                                format_func=lambda s: 'Mujer' if s == 'female' else 'Hombre')
            edad = st.number_input('Edad (años)', min_value=18, max_value=100, key='edad')
            educacion = st.selectbox('Nivel educativo (1 a 4)', [1, 2, 3, 4], key='educacion',
                                     help='1: primaria incompleta, 2: primaria completa, 3: secundaria, 4: universidad')
            fuma = st.selectbox('¿Fuma actualmente?', ['No', 'Yes'], key='fuma',
                                format_func=lambda s: 'Sí' if s == 'Yes' else 'No')
            cigarrillos = st.number_input('Cigarrillos por día', min_value=0, max_value=100, key='cigarrillos',
                                          help='Si no fuma, deje 0.')
            diabetes = st.selectbox('¿Diabetes?', ['No', 'Yes'], key='diabetes',
                                    format_func=lambda s: 'Sí' if s == 'Yes' else 'No')
        with col2:
            colesterol = st.number_input('Colesterol total (mg/dl)', min_value=100, max_value=600, key='colesterol')
            sistolica = st.number_input('Presión sistólica (mmHg)', min_value=70, max_value=250, key='sistolica')
            diastolica = st.number_input('Presión diastólica (mmHg)', min_value=40, max_value=150, key='diastolica')
            imc = st.number_input('Índice de masa corporal (IMC)', min_value=12.0, max_value=70.0, step=0.1, key='imc')
            frecuencia = st.number_input('Frecuencia cardiaca (lpm)', min_value=30, max_value=200, key='frecuencia',
                                         help='Se valida con las reglas de calidad, pero no entra al modelo.')
            glucosa = st.number_input('Glucosa (mg/dl)', min_value=40, max_value=400, key='glucosa')
        col3, col4, col5 = st.columns(3)
        with col3:
            medicamento_presion = st.selectbox('¿Toma medicamentos para la presión?', [0, 1],
                                               key='medicamento_presion',
                                               format_func=lambda v: 'Sí' if v == 1 else 'No')
        with col4:
            acv_previo = st.selectbox('¿Antecedente de ACV?', [0, 1], key='acv_previo',
                                      format_func=lambda v: 'Sí' if v == 1 else 'No')
        with col5:
            hipertension = st.selectbox('¿Hipertensión diagnosticada?', [0, 1], key='hipertension',
                                        format_func=lambda v: 'Sí' if v == 1 else 'No')

        enviar = st.form_submit_button('Calcular riesgo', type='primary')

    if enviar:
        entrada = pd.DataFrame([{
            'Sex': sexo, 'age': edad, 'education': educacion, 'currentSmoker': fuma,
            'cigsPerDay': cigarrillos, 'BPMeds': medicamento_presion, 'prevalentStroke': acv_previo,
            'prevalentHyp': hipertension, 'diabetes': diabetes, 'totChol': colesterol, 'sysBP': sistolica,
            'diaBP': diastolica, 'BMI': imc, 'heartRate': frecuencia, 'glucose': glucosa,
        }])
        try:
            probabilidades, clases = predecir(entrada)
        except Exception as e:
            st.error(f'Ocurrió un error al procesar los datos: {e}')
        else:
            st.subheader('Resultado')
            mostrar_resultado(float(probabilidades[0]), int(clases[0]))
            st.caption(
                'La probabilidad proviene de un modelo entrenado con datos balanceados (SMOTE-NC), '
                'así que no equivale a la probabilidad real de la población.'
            )

with tab_nuevos:
    nuevos = cargar_nuevos()
    if nuevos is None:
        st.info('Falta el archivo nuevos_pacientes.csv en la carpeta de la app.')
    else:
        probabilidades, clases = predecir(nuevos)
        resumen = nuevos.copy()
        resumen.insert(0, 'paciente', [f'Paciente {i + 1}' for i in range(len(nuevos))])
        resumen['probabilidad'] = probabilidades.round(3)
        resumen['clase_predicha'] = clases

        st.subheader('Resumen de pacientes nuevos')
        st.dataframe(resumen, hide_index=True)

        st.subheader('Detalle de un paciente')
        eleccion = st.selectbox('Paciente', resumen['paciente'].tolist(), key='paciente_elegido')
        indice = resumen.index[resumen['paciente'] == eleccion][0]
        detalle = nuevos.loc[[indice], COLUMNAS_ENTRADA].T.rename(columns={indice: 'valor'}).astype(str)
        st.dataframe(detalle)
        mostrar_resultado(float(probabilidades[indice]), int(clases[indice]))

with st.expander('Cómo funciona el modelo'):
    st.markdown(
        '- **Pipeline:** tratamiento (codificación, reglas de calidad, imputación y escalado Min-Max con los rangos clínicos) seguido del árbol de decisión. Todo está en un solo archivo, `pipeline_arbol.joblib`.\n'
        '- **Modelo:** árbol de decisión de profundidad 2. Su primer corte es la edad, alrededor de 46 años; a la derecha, la presión sistólica, alrededor de 144 mmHg.\n'
        '- **Métrica:** se eligió por recall (sensibilidad). En prueba: recall 0,756, precisión 0,202, AUC-ROC 0,643.\n'
        '- **Limitación:** el AUC es bajo y, en la práctica, el árbol clasifica sobre todo por edad.'
    )
