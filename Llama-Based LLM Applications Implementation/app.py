import json 
import math 
import os 
import re 
import sqlite3 
import urllib.request 
from pathlib import Path 
from typing import Any 

import pandas as pd 
import streamlit as st 
from langchain .agents import create_agent 
from langchain_core .tools import tool 
from langchain_ollama import ChatOllama 

ROOT =Path (__file__ ).parent 
DB_PATH =ROOT /"sample_business.db"
DOCS_PATH =ROOT /"knowledge.txt"

def initialize_database ()->None :
    conn =sqlite3 .connect (DB_PATH )
    cur =conn .cursor ()
    cur .execute (
    """
        CREATE TABLE IF NOT EXISTS customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            segment TEXT NOT NULL
        )
        """
    )
    cur .execute (
    """
        CREATE TABLE IF NOT EXISTS products (
            product_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL
        )
        """
    )
    cur .execute (
    """
        CREATE TABLE IF NOT EXISTS orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        )
        """
    )
    count =cur .execute ("SELECT COUNT(*) FROM customers").fetchone ()[0 ]
    if count ==0 :
        cur .executemany (
        "INSERT INTO customers (customer_id, name, city, segment) VALUES (?, ?, ?, ?)",
        [
        (1 ,"Mona Ali","Cairo","Enterprise"),
        (2 ,"Omar Nabil","Alexandria","SMB"),
        (3 ,"Laila Hassan","Giza","Enterprise"),
        (4 ,"Youssef Adel","Mansoura","Retail"),
        ],
        )
        cur .executemany (
        "INSERT INTO products (product_id, name, category, price) VALUES (?, ?, ?, ?)",
        [
        (1 ,"Smart Sensor","IoT",120.0 ),
        (2 ,"Edge Camera","Security",340.0 ),
        (3 ,"Smart Plug","IoT",45.0 ),
        (4 ,"Hub Controller","Automation",210.0 ),
        ],
        )
        cur .executemany (
        "INSERT INTO orders (order_id, customer_id, product_id, quantity, order_date) VALUES (?, ?, ?, ?, ?)",
        [
        (1 ,1 ,1 ,10 ,"2026-01-10"),
        (2 ,1 ,4 ,3 ,"2026-01-12"),
        (3 ,2 ,3 ,12 ,"2026-01-15"),
        (4 ,3 ,2 ,2 ,"2026-02-01"),
        (5 ,4 ,3 ,5 ,"2026-02-11"),
        (6 ,3 ,1 ,4 ,"2026-03-05"),
        ],
        )
    conn .commit ()
    conn .close ()

def initialize_docs ()->None :
    if not DOCS_PATH .exists ():
        DOCS_PATH .write_text (
        "SmartHome Knowledge Base\n"
        "1) Device onboarding requires secure token exchange.\n"
        "2) Firmware updates should be staged by device segment.\n"
        "3) Energy optimization runs every 15 minutes.\n"
        "4) Critical alerts must escalate to on-call within 5 minutes.\n",
        encoding ="utf-8",
        )

def get_schema_description ()->str :
    conn =sqlite3 .connect (DB_PATH )
    cur =conn .cursor ()
    tables =cur .execute ("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall ()
    lines :list [str ]=[]
    for (table_name ,)in tables :
        cols =cur .execute (f"PRAGMA table_info({table_name })").fetchall ()
        lines .append (f"Table: {table_name }")
        for col in cols :
            lines .append (f"- {col [1 ]} ({col [2 ]})")
    conn .close ()
    return "\n".join (lines )

def validate_sql (sql_query :str )->tuple [bool ,str ]:
    lowered =sql_query .strip ().lower ()

    is_select =lowered .startswith ("select")
    is_cte =lowered .startswith ("with")and "select"in lowered 
    if not (is_select or is_cte ):
        return False ,"Only SELECT queries are allowed."
    blocked =["insert","update","delete","drop","alter","create","attach","pragma"]
    if any (token in lowered for token in blocked ):
        return False ,"The query contains blocked operations."
    if ";"in sql_query .strip ().rstrip (";"):
        return False ,"Only one query is allowed."
    try :
        conn =sqlite3 .connect (DB_PATH )
        cur =conn .cursor ()
        cur .execute (f"EXPLAIN QUERY PLAN {sql_query }")
        conn .close ()
    except Exception as exc :
        return False ,f"SQL validation failed: {exc }"
    return True ,"Valid SQL."

def run_sql (sql_query :str )->pd .DataFrame :
    conn =sqlite3 .connect (DB_PATH )
    df =pd .read_sql_query (sql_query ,conn )
    conn .close ()
    return df 

def format_llm_error (exc :Exception )->str :
    name =exc .__class__ .__name__ 
    text =str (exc )
    lowered =text .lower ()
    if "not found" in lowered and "model" in lowered and "404" in lowered :
        return (
        "LLM request failed: Ollama model not found. "
        "Run `ollama list` to see installed models, or install one with `ollama pull llama3.1` / `ollama run llama3.1`, "
        "then set the exact model name in the sidebar."
        )
    if "ConnectionError"in name or "Timeout"in name or "Connection"in text :
        return f"Cannot connect to the local Ollama server. Make sure Ollama is running. Details: {name }: {text }"
    return f"LLM request failed: {text }"

def list_ollama_models (base_url :str )->tuple [bool ,str ]:
    """Return locally installed Ollama models via /api/tags."""
    try :
        url =base_url .rstrip ("/")+"/api/tags"
        req =urllib .request .Request (url ,headers ={"Accept":"application/json"})
        with urllib .request .urlopen (req ,timeout =5 )as resp :
            data =json .loads (resp .read ().decode ("utf-8"))
        models =data .get ("models",[])
        if not models :
            return True ,"No models found. Install one with: `ollama pull llama3.1`"
        names =[m .get ("name","") for m in models if m .get ("name")]
        return True ,"Installed models:\n- "+"\n- ".join (names )
    except Exception as exc :
        return False ,f"Failed to fetch models from Ollama: {exc }"

def test_ollama_connection (model_name :str ,base_url :str )->tuple [bool ,str ]:
    try :
        llm =create_llm (model_name ,base_url )
        resp =llm .invoke ("Reply with exactly: OK")
        text =getattr (resp ,"content",str (resp ))
        return True ,f"Connection successful. Model response: {text }"
    except Exception as exc :
        return False ,format_llm_error (exc )

SQL_PROMPT ="""
You are a senior Data Analyst and SQL expert for a SQLite business database.
Your job is to write precise, business-aware SQL queries that reflect the true meaning of the user's question.

Output strict JSON only with these keys:
- needs_clarification (boolean)
- clarification_question (string)
- sql_query (string)
- rationale (string)

CRITICAL OUTPUT RULES:
- Output JSON ONLY. Do not add any text before or after the JSON.
- The value of sql_query MUST be a single line string (no literal newlines). If needed, use spaces.

== BUSINESS TERMINOLOGY RULES (follow strictly) ==
- "sales", "revenue", "income", "earnings" → ALWAYS means money = SUM(p.price * o.quantity). NEVER use SUM(quantity) alone.
- "orders", "transactions", "purchases" → COUNT(o.order_id)
- "units", "items", "quantity sold" → SUM(o.quantity)
- "average order value" or "AOV" → ROUND(SUM(p.price * o.quantity) / COUNT(o.order_id), 2)
- "revenue per customer" → ROUND(SUM(p.price * o.quantity) / COUNT(DISTINCT o.customer_id), 2)

== JOIN RULES ==
- Any question involving money/price/revenue MUST JOIN orders o with products p ON o.product_id = p.product_id.
- Any question involving customer names/cities/segments MUST JOIN with customers c ON o.customer_id = c.customer_id.
- Always use these exact aliases: o=orders, p=products, c=customers. Never deviate.
- Always write full dot-notation: o.order_id, p.price, c.city — never drop the table prefix.
- Always include the full ON clause for every JOIN.

== RANKING RULES ==
- Whenever results are grouped, you MUST add ORDER BY <main_metric> DESC. This is mandatory, not optional.
- If the question asks "top N" or "best N", add LIMIT N.

== TIME INTELLIGENCE RULES (SQLite) ==
- If the user asks "this month vs last month" (or MoM growth) for revenue/sales:
  - DO NOT use date('now') unless the user explicitly wants real current time.
  - Instead, treat "this month" as the latest month present in the data:
    strftime('%Y-%m', (SELECT MAX(o2.order_date) FROM orders o2))
  - Compute this_month_revenue and last_month_revenue using separate scalar subqueries (no UNION).
  - Never join orders to orders for this comparison.
  - Use revenue = SUM(p.price * o.quantity) (not AOV).
  - For growth %, use NULLIF(last_month_revenue, 0) to avoid division by zero.

== INSIGHT RULES ==
- When grouping by city, segment, or category with revenue/sales, always add a revenue share % column.
- Use a simple correlated subquery (NOT a CTE) to calculate the percentage. Follow this exact pattern:

  ROUND(
    SUM(p.price * o.quantity) * 100.0 /
    (SELECT SUM(p2.price * o2.quantity)
     FROM orders o2
     JOIN products p2 ON o2.product_id = p2.product_id),
    2
  ) AS revenue_share_pct

- NEVER use WITH...AS (CTE) — use the subquery pattern above instead.
- NEVER include grand_total or any CTE alias in GROUP BY.

== GENERAL RULES ==
- If request is ambiguous, set needs_clarification=true and ask one short question.
- If not ambiguous, set needs_clarification=false and produce one safe SELECT query.
- Use valid SQLite SQL only. No INSERT, UPDATE, DELETE, DROP.
- Always use ROUND(..., 2) for monetary values.
- Use clear, readable column aliases (e.g. AS total_revenue, AS revenue_share_pct).

Schema:
{schema}

User question:
{question}
"""

def invoke_sql_chain (model_name :str ,base_url :str ,schema :str ,question :str )->str :
    prompt =SQL_PROMPT .format (schema =schema ,question =question )
    llm =create_llm (model_name ,base_url )
    resp =llm .invoke (prompt )
    return getattr (resp ,"content",str (resp ))

def _fix_llm_json (text :str )->str :
    """Fix JSON broken by Python-style string concatenation that LLMs sometimes produce.

    Handles patterns like:
        "sql_query": "line1\n"
                     "line2\n"
    and converts them into a valid single JSON string.
    """

    fixed =re .sub (r'\\n"\s*\n\s*"',r'\\n',text )

    fixed =re .sub (r'"\s*\n\s*"','',fixed )
    return fixed 

def _escape_control_chars_inside_json_strings (text :str )->str :
    """Escape raw control characters inside JSON string literals.

    Some LLM outputs contain literal newlines/tabs inside quoted JSON strings,
    which is invalid JSON and triggers errors like:
      Invalid control character at line X column Y
    This converts those control characters to escaped sequences so json.loads works.
    """
    out :list [str ]=[]
    in_string =False 
    escape =False 
    for ch in text :
        if not in_string :
            out .append (ch )
            if ch =='"':
                in_string =True 
            continue 
        if escape :
            out .append (ch )
            escape =False 
            continue 
        if ch =="\\": 
            out .append (ch )
            escape =True 
            continue 
        if ch =='"':
            out .append (ch )
            in_string =False 
            continue 
        if ch =="\n":
            out .append ("\\n")
            continue 
        if ch =="\r":
            out .append ("\\r")
            continue 
        if ch =="\t":
            out .append ("\\t")
            continue 
        out .append (ch )
    return "".join (out )

def _extract_json_blocks (text :str )->list [str ]:
    """Extract all top-level JSON objects from a string."""
    blocks =[]
    depth =0 
    start =None 
    in_string =False 
    escape =False 
    for i ,ch in enumerate (text ):
        if escape :
            escape =False 
            continue 
        if ch =="\\"and in_string :
            escape =True 
            continue 
        if ch =='"':
            in_string =not in_string 
            continue 
        if in_string :
            continue 
        if ch =="{":
            if depth ==0 :
                start =i 
            depth +=1 
        elif ch =="}":
            depth -=1 
            if depth ==0 and start is not None :
                blocks .append (text [start :i +1 ])
                start =None 
    return blocks 

def parse_sql_response (raw_text :str )->dict [str ,Any ]:
    text =raw_text .strip ()
    required_keys ={"needs_clarification","clarification_question","sql_query","rationale"}

    blocks =_extract_json_blocks (text )
    if not blocks :
        raise ValueError ("Model output is not valid JSON.")

    last_error :Exception =ValueError ("No valid JSON block found.")
    for block in reversed (blocks ):
        clean =_fix_llm_json (block )
        clean =_escape_control_chars_inside_json_strings (clean )
        try :
            data =json .loads (clean )
            if required_keys .issubset (data .keys ()):
                return data 
        except json .JSONDecodeError as exc :
            last_error =exc 
            continue 

    raise ValueError (f"No valid JSON block with required keys found. Last error: {last_error }")

def create_llm (model_name :str ,base_url :str ):
    return ChatOllama (
    model =model_name ,
    temperature =0 ,
    base_url =base_url .strip (),
    )

def calculator_eval (expression :str )->str :
    allowed :dict [str ,Any ]={
    "abs":abs ,
    "round":round ,
    "min":min ,
    "max":max ,
    "pow":pow ,
    "sqrt":math .sqrt ,
    "sin":math .sin ,
    "cos":math .cos ,
    "tan":math .tan ,
    "pi":math .pi ,
    "e":math .e ,
    }
    result =eval (expression ,{"__builtins__":{}},allowed )
    return str (result )

@tool ("calculator_tool",description ="Evaluate a mathematical expression and return the numeric result as text.")
def calculator_tool (expression :str )->str :
    return calculator_eval (expression )

@tool ("file_reader_tool",description ="Read a UTF-8 text file from the project directory and return its content.")
def file_reader_tool (file_path :str )->str :
    target =(ROOT /file_path ).resolve ()if not os .path .isabs (file_path )else Path (file_path ).resolve ()
    if ROOT .resolve ()not in target .parents and target !=ROOT .resolve ():
        return "Access denied."
    if not target .exists ():
        return "File not found."
    return target .read_text (encoding ="utf-8")[:5000 ]

@tool ("project_files_tool",description ="List files available in the project directory (to help locate datasets like CSV files).")
def project_files_tool (_ :str ="")->str :
    try :
        items =[]
        for p in sorted (ROOT .iterdir ()):
            if p .name .startswith (".")or p .name =="__pycache__":
                continue 
            if p .is_file ():
                items .append (f"- {p .name}")
        return "Project files:\n"+"\n".join (items ) if items else "No visible project files found."
    except Exception as exc :
        return f"Failed to list project files: {exc }"

@tool ("csv_profile_tool",description ="Read a CSV dataset from the project directory and summarize sales performance insights (requires a file path).")
def csv_profile_tool (file_path :str )->str :
    target =(ROOT /file_path ).resolve ()if not os .path .isabs (file_path )else Path (file_path ).resolve ()
    if ROOT .resolve ()not in target .parents and target !=ROOT .resolve ():
        return "Access denied."
    if not target .exists ():
        return "File not found."
    if target .suffix .lower ()!=".csv":
        return "Only .csv files are supported by this tool."
    try :
        df =pd .read_csv (target )
    except Exception as exc :
        return f"Failed to read CSV: {exc }"
    if df .empty :
        return "CSV is empty."

    cols =[c for c in df .columns ]
    lower_map ={c :str (c ).strip ().lower () for c in cols }

    def pick_col (candidates :list [str ])->str |None :
        for cand in candidates :
            for c in cols :
                if lower_map [c ]==cand :
                    return c 
        for cand in candidates :
            for c in cols :
                if cand in lower_map [c ]:
                    return c 
        return None 

    amount_col =pick_col (["sales","sale","amount","sales_amount","revenue","total","price","value"])
    region_col =pick_col (["region","city","area","state","country"])
    product_col =pick_col (["product","item","sku","product_name","category"])
    date_col =pick_col (["date","order_date","sale_date","timestamp","datetime"])

    summary_lines =[]
    summary_lines .append (f"Rows: {len (df )}")
    summary_lines .append ("Columns: "+", ".join (map (str ,cols )))

    if amount_col is None :
        # Fallback: report numeric columns
        num_cols =[c for c in cols if pd .api .types .is_numeric_dtype (df [c ])]
        summary_lines .append ("No obvious sales/amount column found.")
        summary_lines .append ("Numeric columns detected: "+(", ".join (num_cols ) if num_cols else "(none)"))
        return "\n".join (summary_lines )

    # Coerce amount column
    amounts =pd .to_numeric (df [amount_col ],errors ="coerce")
    total_sales =float (amounts .sum (skipna =True ))
    avg_sales =float (amounts .mean (skipna =True ))
    std_sales =float (amounts .std (skipna =True ))
    summary_lines .append (f"Total sales ({amount_col }): {round (total_sales ,2 )}")
    summary_lines .append (f"Average sales per row: {round (avg_sales ,2 )}")
    summary_lines .append (f"Sales std dev: {round (std_sales ,2 )}")

    if region_col is not None :
        by_region =df .assign (**{amount_col :amounts }).groupby (region_col ,dropna =False )[amount_col ].sum ().sort_values (ascending =False )
        top_region =by_region .index [0 ]
        summary_lines .append (f"Top region ({region_col }): {top_region } with {round (float (by_region .iloc [0 ]),2 )}")

    if product_col is not None :
        by_product =df .assign (**{amount_col :amounts }).groupby (product_col ,dropna =False )[amount_col ].sum ().sort_values (ascending =False )
        top_product =by_product .index [0 ]
        summary_lines .append (f"Top product ({product_col }): {top_product } with {round (float (by_product .iloc [0 ]),2 )}")

    if date_col is not None :
        dates =pd .to_datetime (df [date_col ],errors ="coerce")
        if dates .notna ().any ():
            df2 =df .assign (**{date_col :dates ,amount_col :amounts })
            df2 =df2 [df2 [date_col ].notna ()]
            df2 ["month"]=df2 [date_col ].dt .to_period ("M").astype (str )
            by_month =df2 .groupby ("month")[amount_col ].sum ().sort_index ()
            if len (by_month )>=2 :
                last =float (by_month .iloc [-1 ])
                prev =float (by_month .iloc [-2 ])
                growth =None 
                if prev !=0 :
                    growth =round ((last -prev )*100.0 /prev ,2 )
                summary_lines .append (f"Latest month: {by_month .index [-1 ]} sales={round (last,2 )}")
                if growth is not None :
                    summary_lines .append (f"MoM growth vs previous month: {growth }%")
    return "\n".join (summary_lines )

@tool ("schema_lookup_tool",description ="Return the current SQLite database schema with table and column details.")
def schema_lookup_tool (_ :str ="")->str :
    return get_schema_description ()

@tool ("sql_execution_tool",description ="Execute a SQLite SELECT query against the database and return the results as a string.")
def sql_execution_tool (sql_query :str )->str :
    valid ,message =validate_sql (sql_query )
    if not valid :
        return f"SQL Validation Error: {message }"
    try :
        df =run_sql (sql_query )
        return df .to_string ()
    except Exception as exc :
        return f"SQL Execution Error: {exc }"

def build_agent (model_name :str ,base_url :str ):
    llm =create_llm (model_name ,base_url )
    tools =[calculator_tool ,file_reader_tool ,project_files_tool ,csv_profile_tool ,schema_lookup_tool ,sql_execution_tool ]
    return create_agent (
    model =llm ,
    tools =tools ,
    system_prompt =(
    "You are an autonomous assistant. Use tools when needed. "
    "Give structured answers with sections: Goal, Steps, Final Answer.\n"
    "If the user says 'read the dataset' but does not provide a filename, first call project_files_tool and ask for the dataset filename.\n"
    "If a CSV filename is provided, use csv_profile_tool to compute REAL metrics instead of guessing."
    ),
    )

def render_text_to_sql (model_name :str ,base_url :str )->None :
    if "pending_clarification"not in st .session_state :
        st .session_state .pending_clarification =None 

    question =st .text_input ("Enter your data question",placeholder ="Example: Show total sales by city")
    if st .button ("Generate and Execute SQL",key ="run_sql",type ="primary"):
        if not question .strip ():
            st .warning ("Please enter a question.")
            return 
        st .session_state .pending_clarification =None 
        schema =get_schema_description ()
        try :
            with st .spinner ("Generating SQL with Llama..."):
                raw =invoke_sql_chain (model_name ,base_url ,schema ,question )
        except Exception as exc :
            st .error (format_llm_error (exc ))
            return 
        try :
            parsed =parse_sql_response (raw )
        except Exception as exc :
            st .error (f"Failed to parse model response: {exc }")
            st .code (raw ,language ="text")
            return 
        st .write ("### Model Rationale")
        st .write (parsed ["rationale"])
        if parsed ["needs_clarification"]:
            st .session_state .pending_clarification ={
            "original_question":question ,
            "clarification_question":parsed ["clarification_question"],
            }
        else :
            st .session_state .pending_clarification =None 
            sql_query =parsed ["sql_query"].strip ()
            st .write ("### Generated SQL")
            st .code (sql_query ,language ="sql")
            valid ,message =validate_sql (sql_query )
            if not valid :
                st .error (message )
                return 
            try :
                df =run_sql (sql_query )
                st .write ("### Query Result")
                st .dataframe (df ,use_container_width =True )
            except Exception as exc :
                st .error (f"Execution failed: {exc }")

    if st .session_state .pending_clarification :
        st .markdown ("---")
        st .subheader ("Clarification needed")
        st .info (st .session_state .pending_clarification ["clarification_question"])
        user_clarification =st .text_input (
        "Your clarification",
        key ="clarification_answer",
        placeholder ="Type a short answer (e.g., 'Use revenue = price * quantity' or 'Group by month').",
        )
        if st .button ("Generate SQL using clarification",type ="secondary",key ="run_sql_with_clarification"):
            if not user_clarification .strip ():
                st .warning ("Please provide a clarification answer first.")
                return 
            schema =get_schema_description ()
            combined =(
            f"Original question: {st .session_state .pending_clarification ['original_question']}\n"
            f"Clarification: {user_clarification .strip ()}"
            )
            try :
                with st .spinner ("Generating SQL with Llama (with clarification)..."):
                    raw =invoke_sql_chain (model_name ,base_url ,schema ,combined )
            except Exception as exc :
                st .error (format_llm_error (exc ))
                return 
            try :
                parsed =parse_sql_response (raw )
            except Exception as exc :
                st .error (f"Failed to parse model response: {exc }")
                st .code (raw ,language ="text")
                return 
            st .write ("### Model Rationale")
            st .write (parsed ["rationale"])
            if parsed ["needs_clarification"]:
                st .info (parsed ["clarification_question"])
                return 
            st .session_state .pending_clarification =None 
            sql_query =parsed ["sql_query"].strip ()
            st .write ("### Generated SQL")
            st .code (sql_query ,language ="sql")
            valid ,message =validate_sql (sql_query )
            if not valid :
                st .error (message )
                return 
            try :
                df =run_sql (sql_query )
                st .write ("### Query Result")
                st .dataframe (df ,use_container_width =True )
            except Exception as exc :
                st .error (f"Execution failed: {exc }")

def render_agent (model_name :str ,base_url :str )->None :
    if "agent_history"not in st .session_state :
        st .session_state .agent_history =[]
    user_input =st .text_area (
    "Enter a task for the autonomous agent",
    placeholder ="Example: Read knowledge.txt then calculate yearly energy saving if monthly saving is 135.5",
    height =120 ,
    )
    if st .button ("Run Agent",key ="run_agent",type ="primary"):
        if not user_input .strip ():
            st .warning ("Please enter an agent task.")
            return 
        agent =build_agent (model_name ,base_url )
        with st .spinner ("Agent is reasoning..."):
            try :
                result =agent .invoke (
                {"messages":[{"role":"user","content":user_input }]}
                )
                messages =result .get ("messages",[])
                if messages :
                    output_text =messages [-1 ].content 
                else :
                    output_text ="No output returned by agent."
            except Exception as exc :
                output_text =format_llm_error (exc )
        st .session_state .agent_history .append ({"task":user_input ,"response":output_text })
    if st.session_state.agent_history:
        st.markdown("---")
        st.markdown("### Agent Sessions")
        for idx, item in enumerate(reversed(st.session_state.agent_history), 1):
            response = item["response"]

            if response.startswith("LLM request failed") or response.startswith("Cannot connect"):
                response_html = f'<p style="color:#c0392b;font-weight:600;">❌ {response}</p>'
            else:
                clean = re.sub(r"<function=[^>]+>\{.*?\}", "", response, flags=re.DOTALL)
                clean = re.sub(r"<function=[^>]+>.*?</function[^>]*>", "", clean, flags=re.DOTALL)
                clean = re.sub(r"\n(\d+\.\s*\n)", "\n", clean)
                clean = re.sub(r"\n{3,}", "\n\n", clean).strip()

                def section_replace(m):
                    label = m.group(0).lstrip("#").strip().rstrip(":")
                    color = "#c0392b" if "Final Answer" in label else "#1a1a1a"
                    return (
                        f'<p style="font-weight:700;font-size:1rem;color:{color};'
                        f'margin:18px 0 6px 0;border-bottom:1px solid #eeeeee;'
                        f'padding-bottom:4px">{label}</p>'
                    )

                html_body = re.sub(
                    r"(?m)^(#{1,3}\s+.+|(?:Goal|Steps|Final Answer)\s*:?)",
                    section_replace,
                    clean,
                )
                html_body = html_body.replace("\n\n", "<br><br>").replace("\n", "<br>")
                response_html = html_body

            task_short = item["task"][:120] + ("..." if len(item["task"]) > 120 else "")
            st.markdown(
                f"""
                <div style="
                    background: #ffffff;
                    border: 1px solid #e5e5e5;
                    border-left: 4px solid #c0392b;
                    border-radius: 12px;
                    padding: 20px 24px;
                    margin-bottom: 20px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.08);
                ">
                    <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
                        <span style="
                            background:#c0392b;color:white;font-size:0.75rem;
                            font-weight:700;padding:3px 10px;border-radius:20px;
                            letter-spacing:1px;">TASK {idx}</span>
                        <span style="color:#555;font-size:0.9rem;font-style:italic;">{task_short}</span>
                    </div>
                    <hr style="border:none;border-top:1px solid #eeeeee;margin:0 0 16px 0;">
                    <div style="font-size:0.95rem;line-height:1.7;color:#222;">
                        {response_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

def main ()->None :
    st .set_page_config (page_title ="Llama-Based LLM Applications",layout ="wide")
    st .markdown ("""
        <link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&display=swap" rel="stylesheet">
        <h1 style='text-align: center; font-size: 3.5rem; margin-bottom: 50px; font-family: "Playfair Display", serif; letter-spacing: 2px;'>LlamaFlow Intelligence Suite</h1>
    """,unsafe_allow_html =True )
    initialize_database ()
    initialize_docs ()
    st .sidebar .markdown ("### Local Llama (Ollama)")
    base_url_default =os .getenv ("OLLAMA_BASE_URL","http://localhost:11434")
    base_url =st .sidebar .text_input ("Ollama Base URL",value =base_url_default ).strip ()
    model_name_default =os .getenv ("OLLAMA_MODEL","llama3.1")
    model_name =st .sidebar .text_input ("Ollama Model",value =model_name_default ).strip ()
    st .sidebar .info (f"Backend: Ollama • Model: {model_name }")
    if st .sidebar .button ("List Local Models",type ="secondary"):
        ok ,message =list_ollama_models (base_url )
        if ok :
            st .sidebar .code (message )
        else :
            st .sidebar .error (message )
    if st .sidebar .button ("Test Ollama Connection",type ="secondary"):
        with st .sidebar :
            with st .spinner ("Testing Ollama connection..."):
                ok ,message =test_ollama_connection (model_name ,base_url )
        if ok :
            st .sidebar .success (message )
        else :
            st .sidebar .error (message )
    tab1 ,tab2 =st .tabs (["SQL Query System","Autonomous Agent System"])
    with tab1 :
        render_text_to_sql (model_name ,base_url )
    with tab2 :
        render_agent (model_name ,base_url )

if __name__ =="__main__":
    main ()
