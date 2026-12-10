"""Aplicación Streamlit: riesgo de enfermedad coronaria a 10 años (Framingham, numeral 4).

Frontend y backend en un solo archivo. El pipeline (tratamiento + modelo) se carga una vez desde pipeline_arbol.joblib.

Ejecutar en local:
    streamlit run app.py
"""

# ---- Tratamiento de datos (misma clase que se usó al entrenar el pipeline) ----
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

# Reglas de calidad (numeral 2.3): valores fuera de rango pasan a nulo
RANGOS = {
    'age': (18, 100), 'cigsPerDay': (0, 100), 'totChol': (100, 600),
    'sysBP': (70, 250), 'diaBP': (40, 150), 'BMI': (12, 70),
    'heartRate': (30, 200), 'glucose': (40, 400),
}

# Variables de texto que se codifican a 0/1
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


def imputar_cigarrillos(X, imputador):
    """Imputa cigsPerDay con la mediana de los fumadores. Los no fumadores quedan en 0."""
    X = X.copy()
    nulos = X['cigsPerDay'].isna()
    fumadores = X['currentSmoker'] == 1
    no_fumadores = X['currentSmoker'] == 0
    X.loc[nulos & fumadores, 'cigsPerDay'] = imputador.statistics_[0]
    X.loc[nulos & no_fumadores, 'cigsPerDay'] = 0
    return X


def transformar(X, arte):
    """Aplica el tratamiento completo con los objetos ya entrenados.

    arte: diccionario con los objetos ajustados por la clase Tratamiento.
    Devuelve un array de 13 columnas en el orden de COLUMNAS_MODELO.
    """
    X = X.copy()
    X[cols_texto] = arte['codificador'].transform(X[cols_texto])
    X = aplicar_reglas_calidad(X)
    X = imputar_cigarrillos(X, arte['imputador_cigarrillos'])
    X[num_cols] = arte['imputador_numericas'].transform(X[num_cols])
    X[ord_cols + bin_cols] = arte['imputador_categoricas'].transform(X[ord_cols + bin_cols])
    X[num_cols + ord_cols] = arte['escalador'].transform(X[num_cols + ord_cols])
    return X[COLUMNAS_MODELO].to_numpy(dtype=float)


class Tratamiento(BaseEstimator, TransformerMixin):
    """Tratamiento de datos como un paso de sklearn.

    fit aprende de X (codificador, imputadores y escalador). transform aplica los mismos pasos
    en el mismo orden, así que puede ir dentro de un Pipeline junto con el balanceo y el modelo.
    """

    def fit(self, X, y=None):
        X = X.copy()
        self.codificador_ = OrdinalEncoder(categories=categorias_texto).fit(X[cols_texto])
        X[cols_texto] = self.codificador_.transform(X[cols_texto])
        X = aplicar_reglas_calidad(X)

        self.imputador_cigarrillos_ = SimpleImputer(strategy='median').fit(
            X.loc[X['currentSmoker'] == 1, ['cigsPerDay']])
        X = imputar_cigarrillos(X, self.imputador_cigarrillos_)

        self.imputador_numericas_ = SimpleImputer(strategy='median').fit(X[num_cols])
        self.imputador_categoricas_ = SimpleImputer(strategy='most_frequent').fit(X[ord_cols + bin_cols])

        lo = [RANGOS[c][0] for c in num_cols] + [1]
        hi = [RANGOS[c][1] for c in num_cols] + [4]
        self.escalador_ = MinMaxScaler().fit(pd.DataFrame([lo, hi], columns=num_cols + ord_cols))
        return self

    def transform(self, X):
        arte = {
            'codificador': self.codificador_,
            'imputador_cigarrillos': self.imputador_cigarrillos_,
            'imputador_numericas': self.imputador_numericas_,
            'imputador_categoricas': self.imputador_categoricas_,
            'escalador': self.escalador_,
        }
        return transformar(X, arte)

# ---- Interfaz Streamlit ----
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


CARPETA = Path(__file__).parent


@st.cache_resource
def cargar_pipeline():
    """Carga el pipeline completo (tratamiento + modelo) una sola vez por proceso del servidor."""
    return joblib.load(CARPETA / 'pipeline_arbol.joblib')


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

with st.form('formulario_paciente'):
    st.subheader('Datos del paciente')
    col1, col2 = st.columns(2)
    with col1:
        sexo = st.selectbox('Sexo', ['female', 'male'], format_func=lambda s: 'Mujer' if s == 'female' else 'Hombre')
        edad = st.number_input('Edad (años)', min_value=18, max_value=100, value=50)
        educacion = st.selectbox('Nivel educativo (1 a 4)', [1, 2, 3, 4], index=1,
                                 help='1: primaria incompleta, 2: primaria completa, 3: secundaria, 4: universidad')
        fuma = st.selectbox('¿Fuma actualmente?', ['No', 'Yes'], format_func=lambda s: 'Sí' if s == 'Yes' else 'No')
        cigarrillos = st.number_input('Cigarrillos por día', min_value=0, max_value=100, value=0,
                                      help='Si no fuma, deje 0.')
        diabetes = st.selectbox('¿Diabetes?', ['No', 'Yes'], format_func=lambda s: 'Sí' if s == 'Yes' else 'No')
    with col2:
        colesterol = st.number_input('Colesterol total (mg/dl)', min_value=100, max_value=600, value=220)
        sistolica = st.number_input('Presión sistólica (mmHg)', min_value=70, max_value=250, value=130)
        diastolica = st.number_input('Presión diastólica (mmHg)', min_value=40, max_value=150, value=80)
        imc = st.number_input('Índice de masa corporal (IMC)', min_value=12.0, max_value=70.0, value=25.0, step=0.1)
        frecuencia = st.number_input('Frecuencia cardiaca (lpm)', min_value=30, max_value=200, value=75,
                                     help='Se valida con las reglas de calidad, pero no entra al modelo.')
        glucosa = st.number_input('Glucosa (mg/dl)', min_value=40, max_value=400, value=90)
    col3, col4, col5 = st.columns(3)
    with col3:
        medicamento_presion = st.selectbox('¿Toma medicamentos para la presión?', [0, 1],
                                           format_func=lambda v: 'Sí' if v == 1 else 'No')
    with col4:
        acv_previo = st.selectbox('¿Antecedente de ACV?', [0, 1],
                                  format_func=lambda v: 'Sí' if v == 1 else 'No')
    with col5:
        hipertension = st.selectbox('¿Hipertensión diagnosticada?', [0, 1],
                                    format_func=lambda v: 'Sí' if v == 1 else 'No')

    enviar = st.form_submit_button('Calcular riesgo', type='primary')

if enviar:
    entrada = pd.DataFrame([{
        'Sex': sexo,
        'age': edad,
        'education': educacion,
        'currentSmoker': fuma,
        'cigsPerDay': cigarrillos,
        'BPMeds': medicamento_presion,
        'prevalentStroke': acv_previo,
        'prevalentHyp': hipertension,
        'diabetes': diabetes,
        'totChol': colesterol,
        'sysBP': sistolica,
        'diaBP': diastolica,
        'BMI': imc,
        'heartRate': frecuencia,
        'glucose': glucosa,
    }], columns=COLUMNAS_ENTRADA)

    try:
        probabilidad = float(pipeline.predict_proba(entrada)[0, 1])
        clase = int(pipeline.predict(entrada)[0])
    except Exception as e:
        st.error(f'Ocurrió un error al procesar los datos: {e}')
    else:
        st.subheader('Resultado')
        if clase == 1:
            st.error(f'Clasificación: riesgo alto (probabilidad estimada {probabilidad:.1%}).')
        else:
            st.success(f'Clasificación: riesgo bajo (probabilidad estimada {probabilidad:.1%}).')
        st.caption(
            'La probabilidad proviene de un modelo entrenado con datos balanceados (SMOTE-NC), '
            'así que no equivale a la probabilidad real de la población.'
        )

with st.expander('Cómo funciona el modelo'):
    st.markdown(
        '- **Pipeline:** tratamiento (codificación, reglas de calidad, imputación y escalado Min-Max con los rangos clínicos) seguido del árbol de decisión. Todo está en un solo archivo, `pipeline_arbol.joblib`.\n'
        '- **Modelo:** árbol de decisión de profundidad 2. Su primer corte es la edad, alrededor de 46 años; a la derecha, la presión sistólica, alrededor de 144 mmHg.\n'
        '- **Métrica:** se eligió por recall (sensibilidad). En prueba: recall 0,756, precisión 0,202, AUC-ROC 0,643.\n'
        '- **Limitación:** el AUC es bajo y, en la práctica, el árbol clasifica sobre todo por edad.'
    )
