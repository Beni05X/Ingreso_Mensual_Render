# Despliegue del modelo IBM HR MonthlyIncome

Aplicación Flask para desplegar el modelo seleccionado:

- Modelo: Características seleccionadas - Gradient Boosting
- Variable objetivo: MonthlyIncome
- Archivo del modelo: modelo_gradient_IBM.joblib

## Archivos principales

- app.py: aplicación Flask.
- templates/index.html: formulario web.
- static/styles.css: estilos de la página.
- modelo_gradient_IBM.joblib: pipeline entrenado.
- requirements.txt: dependencias.
- Procfile: comando de arranque para Render.
- URL_Render.txt: URL pública del servicio.

## Ejecución local

```bash
pip install -r requirements.txt
python app.py
```

Abrir:

```text
http://127.0.0.1:5000/
```

## Comando de Render

```text
gunicorn app:app
```