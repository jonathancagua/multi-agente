# TP3 – Sistema de Agentes RAG por Persona

Este proyecto corresponde al **Trabajo Práctico Nro 3** de la materia NLP2.  
El objetivo es implementar un **sistema de agentes** que responda en base a los CVs de distintos integrantes, utilizando **RAG (Retrieval-Augmented Generation)** con Pinecone y Groq.

---

## Objetivos del TP3

- Implementar un agente por persona.
- Si no se nombra a nadie en la consulta → usar el Agente del Alumno.
- Si se consultan varios CVs → traer el contexto de cada uno y responder de manera acorde.
- Presentar repo público + video demo mostrando las 3 funcionalidades.
- Documentar el flujo de decisión (conditional edge con `re.match`).

---

## Estructura del proyecto

```

.
├── cvs/                     # CVs en PDF (Jonathan, Juan, Pablo)
│   ├── cv-jonathan.pdf
│   ├── cv-juan.pdf
│   └── cv-pablo.pdf
├── tp3.py                   # App Streamlit con agentes
├── prompt.py                # Prompt para control de salida del LLM
├── pyproject.toml           # Configuración de Poetry y dependencias
├── poetry.lock
├── menu.png                 # Captura del menú de configuración de la app
├── visulizacion\_solucion.png# Diagrama de flujo del sistema
├── videos/                  # Videos de demostración
│   ├── video\_1.webm
│   ├── video\_2.webm
│   └── video\_3.webm

````

---

## Diagrama de Flujo

El sistema sigue el siguiente flujo de decisión:  

![Visualización de la solución](visulizacion_solucion.png)

---

## Menú de Configuración

La app incluye un menú lateral en Streamlit para configurar:  
- Personas y alias.  
- Modo de indexación (multi-índice o namespace).  
- Parámetros de chunking y top-k.  

![Menú de la app](menu.png)

---

## CVs utilizados

Se usaron tres CVs de prueba, compilados a PDF y ubicados en `cvs/`:

- `cv-jonathan.pdf` → Ingeniero Electrónico.  
- `cv-juan.pdf` → Doctor en Medicina.  
- `cv-pablo.pdf` → Ingeniero Electrónico.  

---

## Videos de Demostración

Los videos muestran los tres casos exigidos por el TP3:

1. Consulta a una persona  
   [Video 1](videos/video_1.webm)

2. Consulta a varias personas  
   [Video 2](videos/video_2.webm)

3. Consulta sin nombres (default = Alumno)  
   [Video 3](videos/video_3.webm)

---

## Instalación y Ejecución

1. Clonar el repo y entrar al proyecto:
```bash
   git clone https://github.com/jonathancagua/multi-agente.git
   cd multi-agente
````

2. Instalar dependencias con Poetry:

```bash
   poetry install
```

3. Configurar variables de entorno en `.env`:

```env
   PINECONE_API_KEY=tu_api_key
   PINECONE_CLOUD=aws
   PINECONE_REGION=us-east-1
   GROQ_API_KEY=tu_api_key
   GROQ_MODEL=llama3-8b-8192
```

4. Ejecutar la aplicación:

```bash
   poetry run streamlit run tp3.py
```

---

## Checklist TP3

* [x] Un agente por persona (Jonathan, Juan, Pablo).
* [x] Router de nombres con regex (`re.match`).
* [x] Default → Agente Alumno si no se menciona a nadie.
* [x] Múltiples personas → fusión de respuestas con atribución.
* [x] Repo con documentación (este README).
* [x] Video demo con los tres casos.

---

## Autor

* Alumno: **Jonathan Cagua**
