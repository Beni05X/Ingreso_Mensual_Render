from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

MODELO_PATH = os.path.join(os.path.dirname(__file__), "modelo_gradient_IBM.joblib")

# Cargar paquete del modelo
paquete = joblib.load(MODELO_PATH)
pipeline = paquete["pipeline"]
columnas_entrada = paquete["columnas_entrada"]
columnas_numericas = paquete["columnas_numericas"]
columnas_categoricas = paquete["columnas_categoricas"]
opciones_categoricas = paquete["opciones_categoricas"]
modelo_nombre = paquete.get("modelo", "Características seleccionadas - Gradient Boosting")
variable_dependiente = paquete.get("variable_dependiente", "MonthlyIncome")

# Información para mostrar en el formulario
campos = {
    "JobLevel": {
        "label": "Nivel del puesto",
        "ayuda": "Nivel jerárquico del empleado. Ejemplo: 1 a 5.",
        "tipo": "number",
        "min": 1,
        "max": 5,
        "step": 1
    },
    "TotalWorkingYears": {
        "label": "Años totales de experiencia laboral",
        "ayuda": "Total de años trabajados por el empleado.",
        "tipo": "number",
        "min": 0,
        "max": 50,
        "step": 1
    },
    "NumCompaniesWorked": {
        "label": "Número de empresas donde ha trabajado",
        "ayuda": "Cantidad de empresas previas o actuales en las que ha trabajado.",
        "tipo": "number",
        "min": 0,
        "max": 20,
        "step": 1
    },
    "JobRole": {
        "label": "Puesto del empleado",
        "ayuda": "Rol o puesto laboral del empleado.",
        "tipo": "select"
    },
    "MonthlyRate": {
        "label": "Tarifa mensual",
        "ayuda": "Valor mensual asociado al empleado según el dataset.",
        "tipo": "number",
        "min": 0,
        "max": 30000,
        "step": 1
    },
    "DistanceFromHome": {
        "label": "Distancia del hogar al trabajo",
        "ayuda": "Distancia entre el hogar y el lugar de trabajo.",
        "tipo": "number",
        "min": 0,
        "max": 100,
        "step": 1
    }
}


def validar_y_convertir(formulario):
    """Valida los datos del formulario y los convierte a un DataFrame."""
    errores = []
    datos = {}

    for columna in columnas_entrada:
        valor = formulario.get(columna, "").strip()

        if valor == "":
            errores.append(f"El campo {campos[columna]['label']} es obligatorio.")
            continue

        if columna in columnas_numericas:
            try:
                numero = float(valor)
            except ValueError:
                errores.append(f"El campo {campos[columna]['label']} debe ser numérico.")
                continue

            minimo = campos[columna].get("min")
            maximo = campos[columna].get("max")

            if minimo is not None and numero < minimo:
                errores.append(f"El campo {campos[columna]['label']} no puede ser menor que {minimo}.")

            if maximo is not None and numero > maximo:
                errores.append(f"El campo {campos[columna]['label']} no puede ser mayor que {maximo}.")

            datos[columna] = numero

        elif columna in columnas_categoricas:
            opciones = opciones_categoricas.get(columna, [])

            if valor not in opciones:
                errores.append(f"El campo {campos[columna]['label']} contiene una opción no válida.")
            else:
                datos[columna] = valor

    if errores:
        return None, errores

    entrada = pd.DataFrame([datos], columns=columnas_entrada)
    return entrada, errores


@app.route("/", methods=["GET", "POST"])
def index():
    prediccion = None
    errores = []
    datos_formulario = {}

    if request.method == "POST":
        datos_formulario = request.form.to_dict()
        entrada, errores = validar_y_convertir(request.form)

        if entrada is not None and not errores:
            try:
                resultado = pipeline.predict(entrada)[0]
                prediccion = round(float(resultado), 2)
            except Exception as e:
                errores.append(f"No se pudo generar la predicción: {e}")

    return render_template(
        "index.html",
        campos=campos,
        columnas_entrada=columnas_entrada,
        columnas_categoricas=columnas_categoricas,
        opciones_categoricas=opciones_categoricas,
        prediccion=prediccion,
        errores=errores,
        datos_formulario=datos_formulario,
        modelo_nombre=modelo_nombre,
        variable_dependiente=variable_dependiente
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1",port=8000,debug=True)