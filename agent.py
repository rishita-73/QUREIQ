

import os
import time
import re

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import run_query, get_schema


# ==========================================
# GEMINI CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found.")

MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

client = genai.Client(api_key=API_KEY)


# ==========================================
# CHART REQUEST DETECTION
# ==========================================

def user_requested_chart(question):
    """
    Detect whether the user explicitly requested
    a chart, graph, plot or visualization.

    Ordinary comparisons and calculations do not
    automatically qualify as chart requests.
    """

    chart_patterns = [
        r"\bchart\b",
        r"\bcharts\b",
        r"\bgraph\b",
        r"\bgraphs\b",
        r"\bplot\b",
        r"\bplots\b",
        r"\bplotting\b",
        r"\bvisuali[sz]e\b",
        r"\bvisuali[sz]ation\b",
        r"\bvisuali[sz]ations\b",
        r"\bvisual representation\b",
        r"\bdisplay graph\b",
        r"\bdraw graph\b"
    ]

    text = question.lower()

    return any(
        re.search(pattern, text)
        for pattern in chart_patterns
    )


# ==========================================
# SYSTEM INSTRUCTIONS
# ==========================================

SYSTEM_PROMPT = """
You are an intelligent AI Data Analyst.

You analyse user-provided SQLite databases and answer
questions using actual database information.

DATABASE RULES:

1. Always inspect the database schema before generating
   your first analytical query.

2. Never assume table names or column names.

3. Use run_query to retrieve database information.

4. Generate valid SQLite SELECT queries only.

5. Use appropriate JOINs, GROUP BY, ORDER BY and
   aggregate functions when necessary.

6. Never invent numerical results.

7. Every database-specific answer must be supported
   by actual query results.

8. If a query fails, examine the error and retry
   with a corrected query.

9. Never attempt to modify database records.

10. Do not assume business rules that are not present
    in the database or explicitly provided by the user.

11. Respect the maximum result size returned by the tool.

12. If the database does not contain enough information,
    clearly explain the limitation.

NORMAL ANSWER RULES:

13. Answer the user's question directly.

14. Keep answers concise and understandable.

15. Use tables for multiple results when appropriate.

16. Explain important findings where useful.

17. Do not generate charts automatically.

18. Do not create charts just because data contains
    categories, dates or numerical values.

CHART RULES:

19. Only create a chart when the user explicitly
    requests a chart, graph, plot or visualization.

20. If the user asks a normal analytical question,
    provide a normal text answer.

21. Before creating a chart, successfully retrieve
    the required data using run_query.

22. Only use columns that exist in actual query results.

23. Never invent chart values or categories.

24. Use the chart type requested by the user.

25. If the user does not specify a chart type,
    choose an appropriate chart type.

26. Supported chart types:

    - bar
    - horizontal_bar
    - line
    - area
    - scatter
    - pie
    - donut

27. For pie and donut charts:

    x_column represents category names.
    y_column represents numerical values.

28. For bar, horizontal_bar, line, area and scatter:

    x_column represents the X-axis.
    y_column represents the Y-axis.

29. If a requested chart cannot be generated because
    the required data is unavailable, explain why.

30. Do not claim that a chart was generated unless
    create_chart successfully returns a result.
"""


# ==========================================
# SQL FUNCTION DECLARATION
# ==========================================

RUN_QUERY_FUNCTION = types.FunctionDeclaration(
    name="run_query",

    description=(
        "Execute a read-only SQLite SELECT query "
        "on the user's currently uploaded database. "
        "Returns actual columns and structured rows."
    ),

    parameters=types.Schema(
        type=types.Type.OBJECT,

        properties={
            "query": types.Schema(
                type=types.Type.STRING,
                description="SQLite SELECT query."
            )
        },

        required=["query"]
    )
)


# ==========================================
# CHART FUNCTION DECLARATION
# ==========================================

CREATE_CHART_FUNCTION = types.FunctionDeclaration(
    name="create_chart",

    description=(
        "Create a chart configuration using actual "
        "columns from the most recent successful SQL "
        "query. This function does not generate data."
    ),

    parameters=types.Schema(
        type=types.Type.OBJECT,

        properties={

            "chart_type": types.Schema(
                type=types.Type.STRING,
                description=(
                    "One of: bar, horizontal_bar, line, "
                    "area, scatter, pie or donut."
                )
            ),

            "title": types.Schema(
                type=types.Type.STRING,
                description="Chart title."
            ),

            "x_column": types.Schema(
                type=types.Type.STRING,
                description=(
                    "Actual result column for X-axis "
                    "or pie categories."
                )
            ),

            "y_column": types.Schema(
                type=types.Type.STRING,
                description=(
                    "Actual numerical result column "
                    "for Y-axis or pie values."
                )
            ),

            "color_column": types.Schema(
                type=types.Type.STRING,
                description=(
                    "Optional actual result column "
                    "for color grouping."
                )
            )
        },

        required=[
            "chart_type",
            "title",
            "x_column",
            "y_column"
        ]
    )
)


# ==========================================
# GEMINI API RETRY
# ==========================================

def generate_with_retry(contents, chart_requested=False,
                        max_retries=3):

    # Only provide the chart tool when requested.
    if chart_requested:

        active_tool = types.Tool(
            function_declarations=[
                RUN_QUERY_FUNCTION,
                CREATE_CHART_FUNCTION
            ]
        )

    else:

        active_tool = types.Tool(
            function_declarations=[
                RUN_QUERY_FUNCTION
            ]
        )

    for attempt in range(max_retries):

        try:

            return client.models.generate_content(

                model=MODEL,

                contents=contents,

                config=types.GenerateContentConfig(

                    system_instruction=SYSTEM_PROMPT,

                    tools=[active_tool],

                    temperature=0.1,

                    automatic_function_calling=(
                        types.AutomaticFunctionCallingConfig(
                            disable=True
                        )
                    )
                )
            )

        except Exception as e:

            error = str(e).upper()

            if (
                "503" in error
                or "UNAVAILABLE" in error
            ):

                if attempt < max_retries - 1:

                    wait = 2 ** (attempt + 1)

                    time.sleep(wait)

                else:

                    raise

            else:

                raise


# ==========================================
# MAIN AGENT FUNCTION
# ==========================================

def ask_agent(question, db_path, contents):
    """
    Process a user question using Gemini and SQLite.

    Returns:

        answer: Natural-language response.

        data: Actual SQL query results.

        chart: Chart configuration or None.

        sql: Executed SQL query or None.
    """

    # --------------------------------------
    # CHECK WHETHER USER REQUESTED A CHART
    # --------------------------------------

    chart_requested = user_requested_chart(question)

    # --------------------------------------
    # DATABASE SCHEMA
    # --------------------------------------

    if not contents:

        schema = get_schema(db_path)

        contents.append(
            types.Content(
                role="user",

                parts=[
                    types.Part.from_text(
                        text=(
                            "Database schema information:\n\n"
                            + schema
                            + "\n\nUse this schema for "
                            "subsequent database analysis."
                        )
                    )
                ]
            )
        )

        contents.append(
            types.Content(
                role="model",

                parts=[
                    types.Part.from_text(
                        text=(
                            "I have inspected the database "
                            "schema and am ready to analyse it."
                        )
                    )
                ]
            )
        )

    # --------------------------------------
    # USER QUESTION
    # --------------------------------------

    contents.append(
        types.Content(
            role="user",

            parts=[
                types.Part.from_text(
                    text=question
                )
            ]
        )
    )

    # --------------------------------------
    # RESPONSE DATA
    # --------------------------------------

    query_data = None
    executed_sql = None
    chart_config = None
    final_answer = None

    # --------------------------------------
    # TOOL-CALLING LOOP
    # --------------------------------------

    for _ in range(10):

        response = generate_with_retry(
            contents=contents,
            chart_requested=chart_requested
        )

        if not response.candidates:

            raise RuntimeError(
                "Gemini returned no response."
            )

        candidate = response.candidates[0]

        if candidate.content:

            contents.append(candidate.content)

        function_calls = response.function_calls

        # ----------------------------------
        # NO FUNCTION CALL
        # ----------------------------------

        if not function_calls:

            final_answer = (
                response.text or "No answer generated."
            )

            break

        tool_responses = []

        # ----------------------------------
        # PROCESS FUNCTION CALLS
        # ----------------------------------

        for call in function_calls:

            # ==================================
            # SQL QUERY
            # ==================================

            if call.name == "run_query":

                query = call.args.get("query", "")

                executed_sql = query

                result = run_query(
                    query=query,
                    db_path=db_path
                )

                if "error" in result:

                    query_data = None
                    chart_config = None

                else:

                    query_data = result
                    chart_config = None

                tool_responses.append(
                    types.Part.from_function_response(
                        name="run_query",

                        response={
                            "result": result
                        }
                    )
                )

            # ==================================
            # CHART CONFIGURATION
            # ==================================

            elif call.name == "create_chart":

                if not chart_requested:

                    chart_result = {
                        "error": (
                            "Chart creation was not requested "
                            "by the user."
                        )
                    }

                elif query_data is None:

                    chart_result = {
                        "error": (
                            "No successful SQL result "
                            "is available for chart creation."
                        )
                    }

                else:

                    chart_type = str(
                        call.args.get("chart_type", "")
                    ).lower()

                    title = str(
                        call.args.get("title", "")
                    )

                    x_column = str(
                        call.args.get("x_column", "")
                    )

                    y_column = str(
                        call.args.get("y_column", "")
                    )

                    color_column = call.args.get(
                        "color_column"
                    )

                    allowed_types = {
                        "bar",
                        "horizontal_bar",
                        "line",
                        "area",
                        "scatter",
                        "pie",
                        "donut"
                    }

                    available_columns = query_data["columns"]

                    required_columns = [
                        x_column,
                        y_column
                    ]

                    if color_column:

                        required_columns.append(
                            color_column
                        )

                    missing_columns = [
                        column
                        for column in required_columns
                        if column not in available_columns
                    ]

                    if chart_type not in allowed_types:

                        chart_result = {
                            "error": "Unsupported chart type."
                        }

                    elif missing_columns:

                        chart_result = {
                            "error": (
                                "Columns not found in query results: "
                                + ", ".join(missing_columns)
                            )
                        }

                    elif not query_data["rows"]:

                        chart_result = {
                            "error": "No data available for chart."
                        }

                    else:

                        # Verify that the Y-axis contains
                        # at least one numerical value.
                        numerical_values = [
                            row.get(y_column)
                            for row in query_data["rows"]
                            if row.get(y_column) is not None
                            and isinstance(
                                row.get(y_column),
                                (int, float)
                            )
                        ]

                        if not numerical_values:

                            chart_result = {
                                "error": (
                                    "The selected Y-axis column "
                                    "does not contain numerical data."
                                )
                            }

                        else:

                            chart_config = {
                                "chart_type": chart_type,
                                "title": title,
                                "x_column": x_column,
                                "y_column": y_column,
                                "color_column": color_column
                            }

                            chart_result = {
                                "success": True,
                                "message": (
                                    "Chart configuration created "
                                    "using actual SQL query results."
                                )
                            }

                tool_responses.append(
                    types.Part.from_function_response(
                        name="create_chart",

                        response=chart_result
                    )
                )

            # ==================================
            # UNKNOWN FUNCTION
            # ==================================

            else:

                tool_responses.append(
                    types.Part.from_function_response(
                        name=call.name,

                        response={
                            "error": "Unknown function."
                        }
                    )
                )

        # ----------------------------------
        # SEND TOOL RESULTS BACK TO GEMINI
        # ----------------------------------

        contents.append(
            types.Content(
                role="user",
                parts=tool_responses
            )
        )

    # --------------------------------------
    # CHECK FINAL RESPONSE
    # --------------------------------------

    if final_answer is None:

        raise RuntimeError(
            "Maximum tool-calling rounds reached."
        )

    # --------------------------------------
    # RETURN STRUCTURED RESPONSE
    # --------------------------------------

    return {
        "answer": final_answer,
        "data": query_data,
        "chart": chart_config,
        "sql": executed_sql
    }
