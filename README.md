# Mi Asistente Personal: Gastos, Presupuesto y Agenda (Google Sheets + Calendar)

Asistente personal en Python capaz de:
1. **Controlar tus gastos y tu presupuesto mensual** (le das un monto inicial y te muestra cuánto saldo te va quedando con barra de progreso, respaldado por `gastos.csv` o **Google Sheets**).
2. **Agendar exámenes, entregas y eventos** (respaldado por `agenda.csv` o **Google Calendar** real con notificaciones automáticas en tu celular).
3. Funcionar desde un **ícono privado (PWA)** en tu celular vía **FastAPI** y/o por **Telegram**.

## Estructura del proyecto

- `agent.py`: El **bucle del agente** (`Pensar -> Llamar herramienta -> Observar resultado -> Responder`) y su memoria acotada de mensajes.
- `tools.py`: Herramientas financieras (`registrar_gasto`, `consultar_gastos`, `resumen_gastos`, `eliminar_ultimo_gasto`, `definir_presupuesto`, `consultar_presupuesto`) y `ExpenseRepository`.
- `sheets_repo.py`: `GoogleSheetsRepository`, que guarda gastos y presupuesto en tu hoja de **Google Sheets**.
- `calendar_tools.py`: Herramientas de agenda (`agendar_evento`, `consultar_agenda`, `eliminar_evento`), `LocalCalendarRepository` (`agenda.csv`) y `GoogleCalendarRepository` (**Google Calendar API**).
- `llm_mock.py`: El **cerebro simulado** sin API (`RuleBasedMockLLM` soporta gastos, presupuesto y exámenes).
- `llm_gemini.py`: `GeminiLLMClient`, cerebro real con **Google Gemini** y Function Calling.
- `server.py` + `static/`: Servidor **FastAPI** con tu **mini App Web privada (PWA)** (barra de presupuesto + agenda + chat) y webhook opcional de **Telegram**.
- `config.py`: Carga variables desde `.env` si existe.
- `main.py`: Simulador de chat en consola (`--storage csv|sheets`, `--calendar local|gcal`, `--mode auto|mock|gemini|interactive`).
- `test_agent.py`: Pruebas unitarias.

## Cómo ejecutarlo localmente

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar el chat en consola
python main.py

# 3. Ejecutar la demo automática
python main.py --demo

# 4. Probar el modo educativo "Sé tú el LLM"
python main.py --mode interactive

# 5. Correr las pruebas unitarias
python -m unittest test_agent.py -v
```

## Conectar Google Sheets y Google Calendar

1. **Crear credenciales en Google Cloud (sirven para Sheets y Calendar):**
   - Entra a [Google Cloud Console](https://console.cloud.google.com/) y crea un proyecto.
   - Habilita **Google Sheets API**, **Google Drive API** y **Google Calendar API**.
   - Ve a **IAM y administración → Cuentas de servicio**, crea una cuenta de servicio, entra a **Claves → Agregar clave → JSON** y guarda el archivo descargado como `credentials.json` en esta carpeta (está protegido por `.gitignore`).
2. **Compartir tu Google Sheet y tu Google Calendar:**
   - **Sheet:** Crea una hoja en Drive, copia su `GOOGLE_SHEET_ID` y compártela como **Editor** al correo `client_email` de tu `credentials.json`.
   - **Calendar:** En [Google Calendar](https://calendar.google.com/) → Configuración de tu calendario → *Compartir con determinadas personas* → agrega ese mismo `client_email` con permiso de editar eventos, y pon tu correo en `GOOGLE_CALENDAR_ID`.
3. **Verificar conexión:**
   ```bash
   python verify_setup.py
   ```

## Servidor FastAPI + App Móvil (PWA) + Despliegue en la Nube

1. **Configura tus variables en `.env`:**
   Copia `.env.example` a `.env` y completa tus credenciales (`APP_ACCESS_TOKEN`, `GEMINI_API_KEY`, `STORAGE_BACKEND=sheets`, `CALENDAR_BACKEND=gcal`, `GOOGLE_SHEET_ID`, `GOOGLE_CALENDAR_ID`). Nunca subas `.env` ni `credentials.json` a Git.

2. **Arranca el servidor web localmente:**
   ```bash
   uvicorn server:app --host 0.0.0.0 --port 8000 --reload
   ```
   Abre `http://localhost:8000` en tu navegador.

3. **Despliegue 24/7 (Render / Koyeb / Google Cloud Run):**
   - El proyecto incluye `Dockerfile` y `render.yaml` listos para producción.
   - Configura tus variables de entorno en el panel del hosting (usando `GOOGLE_SERVICE_ACCOUNT_JSON` para no subir el archivo `credentials.json`).
   - Abre la URL pública desde Chrome/Safari en tu celular y toca **"Añadir a la pantalla de inicio"** para tener el ícono **Asistente** con acceso protegido por PIN.
