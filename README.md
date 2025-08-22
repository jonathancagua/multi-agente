# TP3 – Sistema de Agentes sobre RAG (Multi-índice en Pinecone)

Este proyecto corresponde al **Trabajo Práctico 3** de la materia *LLMs e IA Generativa*.  
Se basa en el **TP2 (Clase 6)**, donde implementamos un chatbot RAG con embeddings y Pinecone,  
y lo extendemos con un **sistema de agentes**, uno por cada CV.

---

## 🚀 Objetivo

Construir un chatbot con **agentes especializados** en cada integrante del equipo.  
Cada agente usa un **índice distinto en Pinecone** con la información de su CV.  
El sistema enruta la consulta hacia el/los agentes correctos según la pregunta del usuario.

---

## 📌 Funcionalidades

- **Agente por persona**: cada persona tiene su propio índice en Pinecone con su CV.
- **Router inteligente**: detecta nombres en la pregunta y activa el/los agentes correspondientes.
- **Agente por defecto (Alumno)**: si no se menciona ningún nombre, responde el agente del alumno.
- **Múltiples agentes**: si se preguntan 2 o más personas, se recupera contexto de cada uno y el LLM fusiona las respuestas con atribución.
- **Indexación**: interfaz en Streamlit para subir y asignar CVs a cada persona (cada uno en su índice).
- **Chat**: interfaz en Streamlit para realizar preguntas y ver contexto recuperado.

---

## 🛠️ Arquitectura

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector store**: Pinecone Serverless (un índice por CV)
- **LLM**: Groq (Llama3-8B)
- **Framework UI**: Streamlit

poetry run streamlit run app_tp3.py

