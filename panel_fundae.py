"""
Panel FUNDAE: filtra el listado de empresas con controles/botones, exporta a CSV,
y permite pedirle a Claude (vía API de Anthropic) que consulte o modifique la
base de datos en lenguaje natural.

Uso:
    streamlit run panel_fundae.py

La base de datos usada es fundae.db, en la misma carpeta que este script
(la que genera cargar_fundae.py). El esquema (tablas/vistas) se reutiliza
directamente desde cargar_fundae.py para no duplicarlo.

Seguridad del chat: Claude solo dispone de una herramienta (`run_sql`) para
ejecutar SQL contra la base de datos.
  - Las consultas de lectura (SELECT / PRAGMA / WITH ... SELECT) se ejecutan
    de inmediato y el resultado se le devuelve a Claude y se muestra en pantalla.
  - Cualquier otra sentencia (INSERT/UPDATE/DELETE/CREATE/DROP/ALTER/...) se
    considera una acción de escritura: NO se ejecuta directamente. Se muestra
    al usuario con botones "Ejecutar" / "Cancelar" y solo se aplica si el
    usuario la confirma explícitamente.
"""
import os
import re
import sqlite3

import anthropic
import pandas as pd
import streamlit as st

from cargar_fundae import SCHEMA  # reutiliza el esquema ya definido al cargar los datos

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "fundae.db")
KEY_FILE = os.path.join(BASE_DIR, ".anthropic_key")
MODEL = "claude-opus-5"
MAX_TOOL_STEPS = 8          # máximo de llamadas a la herramienta por turno de chat
MAX_ROWS_TO_CLAUDE = 200    # filas máximas que se le pegan a Claude en el resultado de una consulta

WRITE_SQL_RE = re.compile(
    r"^\s*(INSERT|UPDATE|DELETE|REPLACE|CREATE|DROP|ALTER|ATTACH|DETACH|VACUUM|REINDEX|TRUNCATE)\b",
    re.I,
)

RUN_SQL_TOOL = {
    "name": "run_sql",
    "description": (
        "Ejecuta una única sentencia SQL contra la base de datos SQLite de FUNDAE. "
        "Las consultas de lectura (SELECT, PRAGMA, WITH ... SELECT) se ejecutan de inmediato "
        "y se te devuelve el resultado. Las consultas de escritura (INSERT, UPDATE, DELETE, "
        "CREATE, DROP, ALTER...) no se ejecutan directamente: la aplicación se las muestra al "
        "usuario, que debe confirmarlas o cancelarlas antes de que se apliquen. No incluyas "
        "más de una sentencia (sin punto y coma final seguido de más SQL)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Una única sentencia SQL válida para SQLite."},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "strict": True,
}


SYSTEM_PROMPT = f"""Eres un asistente que ayuda a consultar y mantener una base de datos \
SQLite de empresas FUNDAE y contactos comerciales, a través de la herramienta `run_sql`.

Esquema de la base de datos FUNDAE:
{SCHEMA}

Tabla adicional de contactos captados por el scraper:

Tabla: contacto
Columnas:
- id: identificador del contacto.
- nif: NIF asociado, si se conoce.
- nombre: nombre del establecimiento o empresa.
- nombre_norm: nombre normalizado para facilitar coincidencias.
- direccion: dirección estructurada, si está disponible.
- poblacion: población, si está disponible.
- provincia: provincia, si está disponible.
- direccion_original: dirección completa extraída por Google Maps.
- telefono: teléfono.
- movil: teléfono móvil.
- persona_contacto: persona de contacto.
- email: correo electrónico.
- sector: sector de actividad.
- observaciones: notas.
- origen: procedencia del contacto.
- metodo_cruce: método de coincidencia.
- puntuacion: puntuación de coincidencia.
- confianza: nivel de confianza.
- cargado: fecha de incorporación.
- google_maps_url: enlace al perfil de Google Maps.
- web: dirección de la página web oficial del establecimiento.

Reglas:
- Usa exactamente los nombres de tabla/columna/vista del esquema anterior.
- Para consultar los contactos del scraper, utiliza la tabla `contacto`.
- Las vistas v_listado, v_resumen_agrupacion, v_empresas_multiagrupacion y v_incidencias ya \
existen: úsalas en vez de repetir los JOIN a mano cuando encajen con la pregunta.
- Una única sentencia SQL por llamada a la herramienta.
- Las consultas de escritura requieren confirmación del usuario; si la cancela o falla, se te \
indicará en el resultado de la herramienta - ajusta tu respuesta en consecuencia, no lo reintentes \
sin más contexto.
- Responde siempre en español, de forma breve y concreta. Resume los resultados relevantes en \
vez de pegar tablas enteras (la aplicación ya muestra la tabla completa al usuario aparte).
"""


# ---------------------------------------------------------------------------
# Conexión y utilidades de base de datos
# ---------------------------------------------------------------------------

@st.cache_resource
def get_connection():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def run_query_df(sql, params=()):
    return pd.read_sql_query(sql, get_connection(), params=params)


def get_options(sql):
    return run_query_df(sql).iloc[:, 0].dropna().tolist()

def get_contact_columns():
    """Devuelve las columnas existentes en la tabla contacto."""
    con = get_connection()
    try:
        return {
            row[1]
            for row in con.execute("PRAGMA table_info(contacto)").fetchall()
        }
    except sqlite3.Error:
        return set()


def get_contactos_df(busqueda="", provincia="", origen=""):
    """Consulta los contactos aplicando filtros."""
    columnas = get_contact_columns()

    if not columnas:
        return pd.DataFrame()

    campos = [
        ("nombre", "Nombre"),
        ("email", "Correo"),
        ("web", "Página web"),
        ("telefono", "Teléfono"),
        ("movil", "Móvil"),
        ("persona_contacto", "Persona de contacto"),
        ("direccion_original", "Dirección"),
        ("poblacion", "Población"),
        ("provincia", "Provincia"),
        ("sector", "Sector"),
        ("origen", "Origen"),
        ("cargado", "Fecha de incorporación"),
        ("google_maps_url", "Google Maps"),
    ]

    disponibles = [(campo, etiqueta) for campo, etiqueta in campos if campo in columnas]

    if not disponibles:
        return pd.DataFrame()

    condiciones = []
    parametros = []

    if busqueda.strip():
        termino = f"%{busqueda.strip()}%"
        campos_busqueda = [
            campo for campo in
                        ["nombre", "email", "telefono", "movil", "direccion_original", "poblacion", "web"]
                        if campo in columnas
        ]
        if campos_busqueda:
            condiciones.append(
                "(" + " OR ".join(f"{campo} LIKE ?" for campo in campos_busqueda) + ")"
            )
            parametros.extend([termino] * len(campos_busqueda))

    if provincia and "provincia" in columnas:
        condiciones.append("provincia = ?")
        parametros.append(provincia)

    if origen and "origen" in columnas:
        condiciones.append("origen = ?")
        parametros.append(origen)

    consulta = "SELECT " + ", ".join(
        f'"{campo}" AS "{etiqueta}"' for campo, etiqueta in disponibles
    ) + " FROM contacto"

    if condiciones:
        consulta += " WHERE " + " AND ".join(condiciones)

    orden = "cargado" if "cargado" in columnas else "id"
    if orden in columnas:
        consulta += f' ORDER BY "{orden}" DESC'

    return run_query_df(consulta, parametros)


def strip_sql_comments(sql):
    sql = re.sub(r"--.*?$", "", sql, flags=re.M)
    sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.S)
    return sql.strip()


def is_write_sql(sql):
    return bool(WRITE_SQL_RE.match(strip_sql_comments(sql)))


def execute_sql(sql):
    """Ejecuta sql (ya autorizado) contra fundae.db.
    Devuelve (ok, texto_para_claude, dataframe_o_None_para_mostrar)."""
    con = get_connection()
    cur = con.cursor()
    try:
        cur.execute(sql)
        if cur.description is not None:
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
            df = pd.DataFrame(rows, columns=cols)
            con.commit()
            text = df.head(MAX_ROWS_TO_CLAUDE).to_csv(index=False)
            if len(df) > MAX_ROWS_TO_CLAUDE:
                text += f"\n... ({len(df)} filas en total; se muestran las primeras {MAX_ROWS_TO_CLAUDE})"
            return True, text, df
        con.commit()
        affected = cur.rowcount
        msg = f"OK. Filas afectadas: {affected}" if affected and affected >= 0 else "OK."
        return True, msg, None
    except Exception as e:
        con.rollback()
        return False, f"Error SQL: {e}", None


# ---------------------------------------------------------------------------
# Chat con Claude: bucle agéntico manual con pausa de confirmación para escrituras
# ---------------------------------------------------------------------------

def get_secret(name, env_var=None):
    """Lee un secreto de st.secrets (Streamlit Cloud) o de una variable de entorno."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    if env_var:
        return os.environ.get(env_var, "")
    return ""


def load_api_key():
    key = get_secret("anthropic_api_key", "ANTHROPIC_API_KEY")
    if key:
        return key
    if os.path.exists(KEY_FILE):
        try:
            return open(KEY_FILE, encoding="utf-8").read().strip()
        except OSError:
            pass
    return ""


def init_chat_state():
    st.session_state.setdefault("messages_api", [])   # historial en formato API (Anthropic)
    st.session_state.setdefault("display_log", [])    # historial simplificado para pintar en pantalla
    st.session_state.setdefault("pending_action", None)  # {"tool_use_id":..., "sql":...}
    if "api_key" not in st.session_state:
        st.session_state.api_key = load_api_key()


def check_password():
    """Si hay una contraseña configurada (app_password en Secrets o FUNDAE_APP_PASSWORD),
    exige login antes de mostrar nada. Sin contraseña configurada, no bloquea (uso local)."""
    if st.session_state.get("autenticado"):
        return True
    app_password = get_secret("app_password", "FUNDAE_APP_PASSWORD")
    if not app_password:
        return True
    st.title("🔒 Panel FUNDAE")
    pwd = st.text_input("Contraseña de acceso", type="password", key="login_pwd")
    if st.button("Entrar"):
        if pwd == app_password:
            st.session_state.autenticado = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    return False


def run_agentic_loop():
    client = anthropic.Anthropic(api_key=st.session_state.api_key)

    for _ in range(MAX_TOOL_STEPS):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=[RUN_SQL_TOOL],
                tool_choice={"type": "auto", "disable_parallel_tool_use": True},
                messages=st.session_state.messages_api,
            )
        except anthropic.AuthenticationError:
            st.session_state.display_log.append({"role": "error", "content": "Clave de API de Anthropic inválida."})
            return
        except anthropic.RateLimitError:
            st.session_state.display_log.append({"role": "error", "content": "Límite de peticiones alcanzado. Inténtalo de nuevo en unos segundos."})
            return
        except anthropic.APIConnectionError:
            st.session_state.display_log.append({"role": "error", "content": "Error de conexión con la API de Anthropic."})
            return
        except anthropic.APIStatusError as e:
            st.session_state.display_log.append({"role": "error", "content": f"Error de la API ({e.status_code}): {e.message}"})
            return

        st.session_state.messages_api.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            st.session_state.display_log.append({"role": "error", "content": "Claude no puede completar esta solicitud (rechazada por motivos de seguridad)."})
            return

        text_parts = [b.text for b in response.content if b.type == "text" and b.text.strip()]
        if text_parts:
            st.session_state.display_log.append({"role": "assistant", "content": "\n".join(text_parts)})

        tool_block = next((b for b in response.content if b.type == "tool_use"), None)
        if tool_block is None:
            return  # end_turn sin más herramientas: fin del turno

        sql = tool_block.input.get("query", "")

        if is_write_sql(sql):
            st.session_state.pending_action = {"tool_use_id": tool_block.id, "sql": sql}
            return  # se detiene aquí hasta que el usuario confirme o cancele

        ok, result_text, df = execute_sql(sql)
        st.session_state.display_log.append({"role": "tool_call", "content": sql})
        st.session_state.display_log.append({"role": "tool_result", "content": result_text, "df": df})
        st.session_state.messages_api.append({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": tool_block.id, "content": result_text, "is_error": not ok}],
        })
        # sigue el bucle para que Claude vea el resultado y continúe

    st.session_state.display_log.append({"role": "error", "content": "Se alcanzó el límite de pasos de herramienta para este turno."})

def asegurar_columna_web():
    """Crea la columna web si todavía no existe."""
    con = get_connection()

    tabla_existe = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='contacto'"
    ).fetchone()

    if not tabla_existe:
        return set()

    columnas = {
        row[1]
        for row in con.execute("PRAGMA table_info(contacto)").fetchall()
    }

    if "web" not in columnas:
        con.execute("ALTER TABLE contacto ADD COLUMN web TEXT")
        con.commit()
        columnas.add("web")

    return columnas

def continue_conversation(user_text):
    st.session_state.messages_api.append({"role": "user", "content": user_text})
    st.session_state.display_log.append({"role": "user", "content": user_text})
    run_agentic_loop()


def resolve_pending_action(confirmed):
    pa = st.session_state.pending_action
    st.session_state.pending_action = None
    if confirmed:
        ok, result_text, df = execute_sql(pa["sql"])
    else:
        ok, result_text, df = False, "El usuario canceló esta acción. No se ejecutó ningún cambio.", None
    st.session_state.display_log.append({"role": "tool_call", "content": pa["sql"]})
    st.session_state.display_log.append({"role": "tool_result", "content": result_text, "df": df})
    st.session_state.messages_api.append({
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": pa["tool_use_id"], "content": result_text, "is_error": not ok}],
    })
    run_agentic_loop()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="FUNDAE · Panel de empresas", page_icon="📋", layout="wide")

if not os.path.exists(DB_PATH):
    st.error(f"No encuentro la base de datos en: {DB_PATH}")
    st.stop()

init_chat_state()

if not check_password():
    st.stop()

st.title("📋 Panel de empresas FUNDAE")

tab_datos, tab_contactos, tab_chat = st.tabs([
    "📊 Datos y filtros",
    "📇 Contactos del scraper",
    "💬 Chat con Claude"
])

# --- Pestaña de datos: filtros a botones + exportación CSV -----------------
with tab_datos:
    fechas = get_options("SELECT DISTINCT fecha_corte FROM v_listado ORDER BY fecha_corte DESC")

    if not fechas:
        st.info("La base de datos no tiene datos todavía. Carga algún Excel con cargar_fundae.py.")
    else:
        agrupaciones = get_options("SELECT nombre FROM agrupacion ORDER BY nombre")
        cnaes = get_options("SELECT descripcion FROM cnae ORDER BY descripcion")
        convenios = get_options("SELECT descripcion FROM convenio ORDER BY descripcion")

        col1, col2 = st.columns([1, 3])
        with col1:
            fecha_sel = st.selectbox("Fecha de corte", fechas, index=0, key="f_fecha")
        with col2:
            busqueda = st.text_input("Buscar por NIF o razón social", key="f_busqueda")

        ag_sel = st.multiselect("Agrupación", agrupaciones, key="f_agrupacion")
        c1, c2 = st.columns(2)
        with c1:
            cnae_sel = st.multiselect("CNAE", cnaes, key="f_cnae")
        with c2:
            conv_sel = st.multiselect("Convenio", convenios, key="f_convenio")

        def filtro_booleano(label, key):
            opciones = ["Todos", "Sí", "No"]
            if hasattr(st, "segmented_control"):
                val = st.segmented_control(label, opciones, default="Todos", key=key)
            else:
                val = st.radio(label, opciones, index=0, horizontal=True, key=key)
            return val or "Todos"

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            pyme_sel = filtro_booleano("Pyme", "f_pyme")
        with b2:
            nueva_sel = filtro_booleano("Nueva creación", "f_nueva")
        with b3:
            bloq_sel = filtro_booleano("Bloqueada", "f_bloqueada")
        with b4:
            anul_sel = filtro_booleano("Anulada", "f_anulada")

        if st.button("🔄 Limpiar filtros"):
            for k in ["f_busqueda", "f_agrupacion", "f_cnae", "f_convenio", "f_pyme", "f_nueva", "f_bloqueada", "f_anulada"]:
                st.session_state.pop(k, None)
            st.rerun()

        where = ["fecha_corte = ?"]
        params = [fecha_sel]
        if busqueda:
            like = f"%{busqueda.strip().upper()}%"
            where.append("(nif LIKE ? OR UPPER(razon_social) LIKE ?)")
            params += [like, like]
        if ag_sel:
            where.append(f"agrupacion IN ({','.join('?' * len(ag_sel))})")
            params += ag_sel
        if cnae_sel:
            where.append(f"cnae IN ({','.join('?' * len(cnae_sel))})")
            params += cnae_sel
        if conv_sel:
            where.append(f"convenio IN ({','.join('?' * len(conv_sel))})")
            params += conv_sel

        def add_bool(col, val):
            if val == "Sí":
                where.append(f"{col} = 1")
            elif val == "No":
                where.append(f"{col} = 0")

        add_bool("pyme", pyme_sel)
        add_bool("nueva_creacion", nueva_sel)
        add_bool("bloqueada", bloq_sel)
        add_bool("anulada", anul_sel)

        sql = "SELECT * FROM v_listado WHERE " + " AND ".join(where) + " ORDER BY razon_social"
        df = run_query_df(sql, params)

        st.caption(f"{len(df)} empresas encontradas")

        m1, m2, m3, m4 = st.columns(4)
        asignado = df["credito_asignado"].sum()
        dispuesto = df["credito_dispuesto"].sum()
        disponible = df["credito_disponible"].sum()
        pct = 100 * dispuesto / asignado if asignado else 0
        m1.metric("Crédito asignado", f"{asignado:,.2f} €")
        m2.metric("Crédito dispuesto", f"{dispuesto:,.2f} €")
        m3.metric("Crédito disponible", f"{disponible:,.2f} €")
        m4.metric("% consumido", f"{pct:,.1f} %")

        st.dataframe(df, use_container_width=True, hide_index=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 Exportar CSV",
            data=csv_bytes,
            file_name=f"fundae_{fecha_sel}.csv",
            mime="text/csv",
        )


# --- Pestaña de contactos captados por el scraper -------------------------
with tab_contactos:
    st.subheader("📇 Contactos del scraper")
    st.caption(
        "Establecimientos y empresas incorporados desde Google Maps."
    )

    columnas_contacto = asegurar_columna_web()

    if not columnas_contacto:
        st.warning(
            "No se encuentra la tabla contacto en esta base de datos. "
            "Comprueba que estás utilizando la última fundae.db."
        )
    else:
        con = get_connection()

        total_contactos = con.execute(
            "SELECT COUNT(*) FROM contacto"
        ).fetchone()[0]

        con_email = (
            con.execute(
                "SELECT COUNT(*) FROM contacto "
                "WHERE email IS NOT NULL AND TRIM(email) != ''"
            ).fetchone()[0]
            if "email" in columnas_contacto else 0
        )

        con_telefono = (
            con.execute(
                "SELECT COUNT(*) FROM contacto "
                "WHERE (telefono IS NOT NULL AND TRIM(telefono) != '') "
                "OR (movil IS NOT NULL AND TRIM(movil) != '')"
            ).fetchone()[0]
            if "telefono" in columnas_contacto else 0
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Contactos registrados", f"{total_contactos:,}")
        m2.metric("Con correo electrónico", f"{con_email:,}")
        m3.metric("Con teléfono", f"{con_telefono:,}")

        st.divider()

        # Opciones de filtros
        provincias = (
            get_options(
                "SELECT DISTINCT provincia FROM contacto "
                "WHERE provincia IS NOT NULL AND TRIM(provincia) != '' "
                "ORDER BY provincia"
            )
            if "provincia" in columnas_contacto else []
        )

        origenes = (
            get_options(
                "SELECT DISTINCT origen FROM contacto "
                "WHERE origen IS NOT NULL AND TRIM(origen) != '' "
                "ORDER BY origen"
            )
            if "origen" in columnas_contacto else []
        )

        c1, c2, c3 = st.columns([2, 1, 1])

        with c1:
            busqueda_contacto = st.text_input(
                "Buscar contacto",
                placeholder="Nombre, correo, teléfono o dirección...",
                key="contacto_busqueda"
            )

        with c2:
            provincia_contacto = st.selectbox(
                "Provincia",
                ["Todas"] + provincias,
                key="contacto_provincia"
            )

        with c3:
            origen_contacto = st.selectbox(
                "Origen",
                ["Todos"] + origenes,
                key="contacto_origen"
            )

        df_contactos = get_contactos_df(
            busqueda=busqueda_contacto,
            provincia="" if provincia_contacto == "Todas" else provincia_contacto,
            origen="" if origen_contacto == "Todos" else origen_contacto,
        )

        st.caption(f"{len(df_contactos):,} contactos encontrados")

        
        if df_contactos.empty:
            st.info("No hay contactos que coincidan con los filtros.")
        else:
            configuracion_columnas = {}

            if "Página web" in df_contactos.columns:
                configuracion_columnas["Página web"] = (
                     st.column_config.LinkColumn(
                        "Página web"
                    )
                )

            if "Google Maps" in df_contactos.columns:
                configuracion_columnas["Google Maps"] = (
                    st.column_config.LinkColumn(
                        "Google Maps",
                        display_text="Abrir en Google Maps"
                    )
                )

            st.dataframe(
                df_contactos,
                use_container_width=True,
                hide_index=True,
                column_config=configuracion_columnas,
            )

            csv_contactos = df_contactos.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                "📥 Descargar contactos CSV",
                data=csv_contactos,
                file_name="contactos_scraper.csv",
                mime="text/csv",
                key="descargar_contactos",
            )

# --- Pestaña de chat: clave de API + conversación con acciones sobre la BD -
with tab_chat:
    if st.session_state.api_key:
        c_key1, c_key2 = st.columns([4, 1])
        c_key1.caption("🔑 Clave de API de Anthropic configurada.")
        if c_key2.button("Cambiar clave"):
            st.session_state.api_key = ""
            if os.path.exists(KEY_FILE):
                os.remove(KEY_FILE)
            st.rerun()
    else:
        with st.expander("🔑 Clave de API de Anthropic", expanded=True):
            key_input = st.text_input("Clave (sk-ant-...)", type="password", key="api_key_widget")
            remember = st.checkbox("Recordar esta clave en este equipo (se guarda sin cifrar en .anthropic_key)")
            if key_input:
                st.session_state.api_key = key_input
                if remember:
                    try:
                        with open(KEY_FILE, "w", encoding="utf-8") as f:
                            f.write(key_input)
                        os.chmod(KEY_FILE, 0o600)
                    except OSError:
                        st.warning("No se ha podido guardar la clave en disco.")
                st.rerun()

    col_new, _ = st.columns([1, 4])
    if col_new.button("🆕 Nueva conversación"):
        st.session_state.messages_api = []
        st.session_state.display_log = []
        st.session_state.pending_action = None
        st.rerun()

    for entry in st.session_state.display_log:
        role = entry["role"]
        if role == "user":
            st.chat_message("user").markdown(entry["content"])
        elif role == "assistant":
            st.chat_message("assistant").markdown(entry["content"])
        elif role == "tool_call":
            with st.chat_message("assistant"):
                st.caption("🔧 SQL ejecutado:")
                st.code(entry["content"], language="sql")
        elif role == "tool_result":
            with st.chat_message("assistant"):
                st.caption("📄 Resultado:")
                if entry.get("df") is not None:
                    st.dataframe(entry["df"], use_container_width=True, hide_index=True)
                else:
                    st.text(entry["content"])
        elif role == "error":
            st.chat_message("assistant").error(entry["content"])

    if st.session_state.pending_action:
        pa = st.session_state.pending_action
        st.warning("Claude quiere ejecutar esta acción de escritura sobre la base de datos. Revísala antes de confirmar:")
        st.code(pa["sql"], language="sql")
        bc1, bc2 = st.columns(2)
        if bc1.button("✅ Ejecutar", type="primary", key="confirmar_accion"):
            with st.spinner("Ejecutando y continuando la conversación..."):
                resolve_pending_action(True)
            st.rerun()
        if bc2.button("❌ Cancelar", key="cancelar_accion"):
            with st.spinner("Cancelando..."):
                resolve_pending_action(False)
            st.rerun()

    prompt = st.chat_input("Pregunta algo o pide una acción sobre la base de datos...")
    if prompt:
        if not st.session_state.api_key:
            st.error("Introduce tu clave de API de Anthropic arriba antes de chatear.")
        elif st.session_state.pending_action:
            st.error("Resuelve primero la acción pendiente (Ejecutar/Cancelar) antes de seguir.")
        else:
            with st.spinner("Claude está pensando..."):
                continue_conversation(prompt)
            st.rerun()
