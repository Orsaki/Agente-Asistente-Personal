# Agente Asistente Personal — Finanzas, Presupuesto y Calendario

Asistente inteligente de finanzas y agenda construido en **Python + FastAPI**, con arquitectura de agente autónomo basada en **Function Calling (Google Gemini)**, sincronización en tiempo real con **Google Sheets** y **Google Calendar**, soporte para **cuentas compartidas multiusuario con control de acceso por roles/PIN**, y una **Progressive Web App (PWA)** móvil instalable.

![Vista previa de la aplicación móvil](docs/app-preview.jpg)

---

## Características principales

- **Agente de IA con Function Calling (`agent.py` + `llm_gemini.py`):** interpreta lenguaje natural en español para registrar gastos, ingresos, presupuestos y eventos de calendario, y solicita confirmación al usuario ante mensajes ambiguos. Incluye un motor local basado en reglas (`llm_mock.py`) para operar o probar sin API key.
- **Finanzas personales y cuentas compartidas (`tools.py` + `sheets_repo.py`):**
  - Permite manejar una **cuenta personal** y **cuentas compartidas con otras personas** para llevar gastos e ingresos en común en tiempo real sobre **Google Sheets** (o CSV local).
  - Control de presupuesto mensual con cálculo de saldo disponible y meta diaria sugerida.
- **Control de acceso por roles y doble PIN (`server.py`):**
  - El propietario accede a su cuenta personal, cuentas compartidas y calendario.
  - Los colaboradores autenticados con su propio PIN acceden **exclusivamente** a la cuenta compartida (con bloqueo estricto `403` a nivel API sobre datos personales y calendario).
- **Insights interactivos:** navegación por mes, gráfico de barras de gasto semanal clickable (filtra el detalle de cada semana), gráfico de dona por categorías y gestión de historial.
- **Calendario mensual y semanal (`calendar_tools.py`):** sincronizado con **Google Calendar API** con recordatorios automáticos (1 día antes y 1 hora antes), combinando vista mensual completa y vista semanal con horarios.
- **PWA móvil + Telegram opcional:** instalable como ícono independiente en Android, iOS, tablet y escritorio, además de incluir un webhook opcional para **Telegram** con lista blanca de usuarios.

---

## Arquitectura

```mermaid
flowchart LR
    U[PWA Móvil / Consola / Telegram] -->|HTTPS + PIN / Auth| API[FastAPI server.py]
    API --> AG[ExpenseAgent<br/>Pensar → Actuar → Observar]
    AG <--> LLM[GeminiLLMClient<br/>Function Calling / Mock]
    AG --> FIN[Herramientas Financieras<br/>Gastos · Ingresos · Presupuesto]
    AG --> CAL[Herramientas de Agenda<br/>Eventos · Horarios]
    FIN --> GS[(Google Sheets / CSV)]
    CAL --> GC[(Google Calendar / CSV)]
```

---

## Estructura del proyecto

- `agent.py`: Bucle del agente (`Pensar -> Llamar herramienta -> Observar -> Responder`) y memoria acotada.
- `llm_gemini.py`: Cliente REST para Google Gemini con soporte de Function Calling y cabecera `x-goog-api-key`.
- `llm_mock.py`: Cerebro simulado local (`RuleBasedMockLLM` e `InteractiveHumanMockLLM`) para desarrollo sin API.
- `tools.py`: Protocolo `ExpenseStorage`, lógica de presupuestos, ingresos, insights semanales/mensuales y `ExpenseRepository` (CSV).
- `sheets_repo.py`: `GoogleSheetsRepository` con migración automática de cabeceras y presupuestos por cuenta.
- `calendar_tools.py`: `LocalCalendarRepository` y `GoogleCalendarRepository` (Google Calendar API v3).
- `server.py` + `static/`: API REST en FastAPI, autenticación por roles/PIN, PWA móvil y webhook opcional de Telegram.
- `config.py` / `verify_setup.py`: Carga ligera de `.env` y script de diagnóstico de conexiones.
- `test_agent.py`: Suite de pruebas unitarias (`unittest`) cubriendo agente, Gemini, Google Sheets, Google Calendar, doble PIN e insights.
- `Dockerfile` / `render.yaml`: Despliegue listo para la nube (Render, Cloud Run, Koyeb).

---

## Ejecución local

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Copiar plantilla de variables de entorno
cp .env.example .env

# 3. Correr pruebas unitarias
python -m unittest test_agent.py -v

# 4. Iniciar la aplicación web local
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

Abre `http://localhost:8000` en tu navegador. También puedes probar el modo consola con `python main.py` o `python main.py --demo`.

---

## Conectar Google Sheets, Google Calendar y Gemini

1. En [Google Cloud Console](https://console.cloud.google.com/), crea un proyecto gratuito y habilita **Google Sheets API**, **Google Drive API** y **Google Calendar API**.
2. Crea una **Cuenta de Servicio**, descarga la clave JSON como `credentials.json` (ignorada por `.gitignore`) y comparte tu hoja de Google Sheets y tu Google Calendar con el `client_email` de esa cuenta.
3. Obtén una API key gratuita en [Google AI Studio](https://aistudio.google.com/apikey) y completa tu `.env` siguiendo `.env.example`.
4. Verifica las conexiones con:
   ```bash
   python verify_setup.py
   ```

---

## Despliegue en la nube (24/7)

El repositorio incluye `Dockerfile` y `render.yaml` listos para despliegue en **Render**, **Google Cloud Run** o **Koyeb**:

1. Conecta el repositorio en tu proveedor de hosting.
2. Configura tus variables privadas directamente en el panel del hosting (`GOOGLE_SHEET_ID`, `GOOGLE_CALENDAR_ID`, `GOOGLE_SERVICE_ACCOUNT_JSON`, `GEMINI_API_KEY`, `APP_ACCESS_TOKEN` y opcionalmente `PARTNER_ACCESS_TOKEN`).
3. Abre la URL desplegada en tu celular y selecciona **"Añadir a la pantalla de inicio"** para instalarla como PWA.
