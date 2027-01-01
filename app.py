

import os
import hashlib
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from dotenv import load_dotenv

from tools import validate_database, get_schema


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide"
)

load_dotenv()

# Load Gemini credentials from local environment
# or Streamlit Cloud secrets.

if "GEMINI_API_KEY" not in os.environ:

    try:

        os.environ["GEMINI_API_KEY"] = (
            st.secrets["GEMINI_API_KEY"]
        )

    except Exception:

        pass


# Import after loading the API key.
from agent import ask_agent


# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "db_path": None,
    "db_hash": None,
    "db_filename": None,
    "chat_history": [],
    "agent_contents": []
}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ==========================================
# CHART RENDERING
# ==========================================

def render_chart(df, chart):

    chart_type = chart.get("chart_type")

    title = chart.get(
        "title",
        "Data Visualization"
    )

    x_column = chart.get("x_column")

    y_column = chart.get("y_column")

    color_column = chart.get("color_column")

    # Validate the required columns.
    required_columns = [
        x_column,
        y_column
    ]

    if color_column:

        required_columns.append(color_column)

    if not all(
        column in df.columns
        for column in required_columns
    ):

        st.warning(
            "Some chart columns are missing from "
            "the query results."
        )

        return

    try:

        fig = None

        # ----------------------------------
        # BAR CHART
        # ----------------------------------

        if chart_type == "bar":

            fig = px.bar(
                df,
                x=x_column,
                y=y_column,
                color=color_column,
                title=title,
                text_auto=True
            )

        # ----------------------------------
        # HORIZONTAL BAR CHART
        # ----------------------------------

        elif chart_type == "horizontal_bar":

            fig = px.bar(
                df,
                x=y_column,
                y=x_column,
                color=color_column,
                orientation="h",
                title=title,
                text_auto=True
            )

        # ----------------------------------
        # LINE CHART
        # ----------------------------------

        elif chart_type == "line":

            fig = px.line(
                df,
                x=x_column,
                y=y_column,
                color=color_column,
                markers=True,
                title=title
            )

        # ----------------------------------
        # AREA CHART
        # ----------------------------------

        elif chart_type == "area":

            fig = px.area(
                df,
                x=x_column,
                y=y_column,
                color=color_column,
                title=title
            )

        # ----------------------------------
        # SCATTER CHART
        # ----------------------------------

        elif chart_type == "scatter":

            fig = px.scatter(
                df,
                x=x_column,
                y=y_column,
                color=color_column,
                title=title
            )

        # ----------------------------------
        # PIE CHART
        # ----------------------------------

        elif chart_type == "pie":

            fig = px.pie(
                df,
                names=x_column,
                values=y_column,
                title=title
            )

        # ----------------------------------
        # DONUT CHART
        # ----------------------------------

        elif chart_type == "donut":

            fig = px.pie(
                df,
                names=x_column,
                values=y_column,
                title=title,
                hole=0.45
            )

        if fig is not None:

            fig.update_layout(
                template="plotly_white",
                title_x=0.02,
                margin=dict(
                    l=30,
                    r=30,
                    t=60,
                    b=30
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.warning(
                "Unsupported chart type."
            )

    except Exception as e:

        st.warning(
            f"Unable to display chart: {e}"
        )


# ==========================================
# ASSISTANT MESSAGE RENDERING
# ==========================================

def render_assistant_message(message):

    # --------------------------------------
    # SUPPORT TEXT-ONLY MESSAGES
    # --------------------------------------

    if isinstance(message, str):

        st.markdown(message)

        return

    # --------------------------------------
    # DISPLAY TEXT ANSWER
    # --------------------------------------

    answer = message.get("answer", "")

    st.markdown(answer)

    # --------------------------------------
    # GET DATA AND CHART
    # --------------------------------------

    data = message.get("data")

    chart = message.get("chart")

    if not data:

        return

    rows = data.get("rows", [])

    if not rows:

        st.info(
            "The query returned no records."
        )

        return

    df = pd.DataFrame(rows)

    # --------------------------------------
    # DISPLAY CHART ONLY WHEN AVAILABLE
    # --------------------------------------

    if chart:

        render_chart(
            df=df,
            chart=chart
        )

    # --------------------------------------
    # UNDERLYING QUERY RESULTS
    # --------------------------------------

    with st.expander(
        "View underlying query results"
    ):

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        if data.get("truncated"):

            st.caption(
                "Showing the first 100 rows. "
                "Additional query results were omitted."
            )

    # --------------------------------------
    # GENERATED SQL
    # --------------------------------------

    sql = message.get("sql")

    if sql:

        with st.expander(
            "View generated SQL query"
        ):

            st.code(
                sql,
                language="sql"
            )


# ==========================================
# HEADER
# ==========================================

st.title("📊 AI Data Analyst")

st.markdown(
    "Upload your SQLite database and ask questions "
    "in natural language. Let AI do the analysis."
)

st.divider()


# ==========================================
# SIDEBAR - DATABASE UPLOAD
# ==========================================

with st.sidebar:

    st.header("Database")

    uploaded_file = st.file_uploader(
        "Upload your SQLite database",
        type=["db"],
        help="Upload a valid SQLite .db file."
    )

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        # Process only new or changed uploads.
        if file_hash != st.session_state.db_hash:

            new_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    suffix=".db",
                    delete=False
                ) as temp_file:

                    temp_file.write(file_bytes)

                    new_path = temp_file.name

                validate_database(new_path)

                old_path = st.session_state.db_path

                st.session_state.db_path = new_path

                st.session_state.db_hash = file_hash

                st.session_state.db_filename = (
                    uploaded_file.name
                )

                # Reset previous database conversation.
                st.session_state.agent_contents = []

                st.session_state.chat_history = []

                # Delete previously uploaded database.
                if old_path and os.path.exists(old_path):

                    os.remove(old_path)

                st.success(
                    "Database uploaded successfully!"
                )

            except Exception as e:

                if new_path and os.path.exists(new_path):

                    os.remove(new_path)

                st.error(
                    f"Database error: {e}"
                )

    # ======================================
    # DATABASE INFORMATION
    # ======================================

    if st.session_state.db_path:

        st.divider()

        st.subheader("Database Information")

        st.write(
            f"**File:** {st.session_state.db_filename}"
        )

        try:

            schema = get_schema(
                st.session_state.db_path
            )

            table_names = []

            for line in schema.splitlines():

                if line.startswith("Table: "):

                    table_names.append(
                        line.replace("Table: ", "")
                    )

            st.write(
                f"**Tables:** {len(table_names)}"
            )

            with st.expander(
                "View database tables"
            ):

                for table in table_names:

                    st.write(
                        f"📋 {table}"
                    )

        except Exception as e:

            st.error(
                f"Could not read schema: {e}"
            )

        # ----------------------------------
        # DISCONNECT DATABASE
        # ----------------------------------

        if st.button(
            "Disconnect database",
            use_container_width=True
        ):

            old_path = st.session_state.db_path

            if old_path and os.path.exists(old_path):

                os.remove(old_path)

            st.session_state.db_path = None

            st.session_state.db_hash = None

            st.session_state.db_filename = None

            st.session_state.agent_contents = []

            st.session_state.chat_history = []

            st.rerun()

    else:

        st.info(
            "Upload a database to begin analysis."
        )

    st.divider()

    st.caption(
        "Powered by Gemini API, SQLite and Plotly"
    )


# ==========================================
# MAIN CHAT INTERFACE
# ==========================================

if not st.session_state.db_path:

    st.info(
        "Please upload a SQLite database from the "
        "sidebar to start analysing your data."
    )

    st.markdown(
        """
        ### What can you do?

        - Explore database tables.
        - Calculate totals and averages.
        - Identify trends and patterns.
        - Compare different categories.
        - Find top-performing records.
        - Generate charts when requested.
        - Ask questions about your data.
        """
    )

else:

    st.subheader("Ask your database")

    # --------------------------------------
    # DISPLAY EXISTING CONVERSATION
    # --------------------------------------

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            if message["role"] == "assistant":

                render_assistant_message(
                    message["content"]
                )

            else:

                st.markdown(
                    message["content"]
                )

    # --------------------------------------
    # CHAT INPUT
    # --------------------------------------

    question = st.chat_input(
        "Ask something about your database..."
    )

    if question:

        # ----------------------------------
        # DISPLAY USER QUESTION
        # ----------------------------------

        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):

            st.markdown(question)

        # ----------------------------------
        # GENERATE AI RESPONSE
        # ----------------------------------

        with st.chat_message("assistant"):

            with st.spinner(
                "Analysing your database..."
            ):

                try:

                    result = ask_agent(
                        question=question,
                        db_path=st.session_state.db_path,
                        contents=st.session_state.agent_contents
                    )

                    render_assistant_message(result)

                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": result
                        }
                    )

                except Exception as e:

                    st.error(
                        f"Something went wrong: {str(e)}"
                    )
