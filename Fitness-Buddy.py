import streamlit as st
import os
import inspect
import uuid
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dotenv import load_dotenv
from ibm_watsonx_ai import APIClient, Credentials
from ibm_watsonx_ai.foundation_models.utils import Toolkit

try:
    from langchain_ibm import ChatWatsonx
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.tools import StructuredTool
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.prebuilt import create_react_agent
    AGENTIC_DEPS_AVAILABLE = True
    AGENTIC_IMPORT_ERROR = ""
except Exception as import_err:
    AGENTIC_DEPS_AVAILABLE = False
    AGENTIC_IMPORT_ERROR = str(import_err)

load_dotenv(override=True)

st.set_page_config(
    page_title="Fitness Buddy",
    page_icon="🏋️‍♀️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

*, html, body { margin: 0; padding: 0; box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background: #020408;
    color: #e2e8f0;
}

[data-testid="stAppViewContainer"] {
    background: #020408;
    background-image: 
        radial-gradient(circle at 10% 20%, rgba(0, 230, 118, 0.08) 0%, transparent 50%),
        radial-gradient(circle at 90% 80%, rgba(0, 176, 255, 0.1) 0%, transparent 50%);
    min-height: 100vh;
}

[data-testid="stSidebar"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }
[data-testid="stDecoration"] { display: none !important; }
footer { display: none !important; }
#MainMenu { display: none !important; }

.tech-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 40px;
    background: rgba(4, 8, 16, 0.95);
    border-bottom: 2px solid #00E676;
    box-shadow: 0 4px 30px rgba(0, 230, 118, 0.15);
    position: sticky;
    top: 0;
    z-index: 100;
}
.tech-brand {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: #ffffff;
    text-shadow: 0 0 10px rgba(0, 230, 118, 0.4);
    letter-spacing: 0.5px;
}
.tech-brand span {
    color: #00E676;
}
.status-pill {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.85rem;
    color: #00E676;
    background: rgba(0, 230, 118, 0.08);
    padding: 6px 14px;
    border-radius: 4px;
    border: 1px solid #00E676;
    box-shadow: 0 0 12px rgba(0, 230, 118, 0.2);
}
.page-wrapper { padding: 30px 40px; }

.cyber-panel {
    background: rgba(6, 10, 20, 0.85);
    border: 1px solid rgba(0, 176, 255, 0.2);
    border-left: 4px solid #00B0FF;
    border-radius: 4px;
    padding: 24px;
    margin-bottom: 24px;
    box-shadow: 0 0 20px rgba(0, 176, 255, 0.05);
    position: relative;
}
.cyber-panel::after {
    content: "SYS_OK";
    position: absolute;
    top: 6px;
    right: 12px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: rgba(0, 176, 255, 0.5);
    letter-spacing: 1px;
}
.cp-green {
    border-color: rgba(0, 230, 118, 0.2);
    border-left-color: #00E676;
}
.cp-green::after {
    content: "ACTIVE_CORE";
    color: rgba(0, 230, 118, 0.5);
}

.panel-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 6px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.panel-title-dot {
    width: 6px;
    height: 6px;
    background: #00B0FF;
    border-radius: 50%;
    box-shadow: 0 0 8px #00B0FF;
}
.panel-title-dot-green {
    background: #00E676;
    box-shadow: 0 0 8px #00E676;
}
.panel-sub {
    font-size: 0.85rem;
    color: #64748b;
    margin-bottom: 20px;
    text-transform: uppercase;
}

.tech-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 20px;
    margin-bottom: 30px;
}
.tech-card {
    background: rgba(4, 8, 16, 0.9);
    border: 1px solid rgba(255, 255, 255, 0.08);
    padding: 20px;
    position: relative;
    transition: all 0.3s ease;
    border-radius: 4px;
}
.tech-card:hover {
    border-color: #00B0FF;
    box-shadow: 0 0 15px rgba(0, 176, 255, 0.25);
    transform: translateY(-2px);
}
.tc-corner {
    position: absolute;
    width: 8px;
    height: 8px;
    border: 2px solid #00B0FF;
}
.tc-tl { top: -1px; left: -1px; border-right: none; border-bottom: none; }
.tc-tr { top: -1px; right: -1px; border-left: none; border-bottom: none; }
.tc-bl { bottom: -1px; left: -1px; border-right: none; border-top: none; }
.tc-br { bottom: -1px; right: -1px; border-left: none; border-top: none; }

.tech-card-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.85rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 8px;
}
.tech-card-value {
    font-family: 'Share Tech Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1;
}
.tech-card-value span {
    font-size: 0.95rem;
    color: #475569;
}
.tech-card-status {
    display: inline-block;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.72rem;
    font-weight: 500;
    padding: 3px 8px;
    background: rgba(0, 176, 255, 0.1);
    color: #00B0FF;
    border: 1px solid rgba(0, 176, 255, 0.2);
    margin-top: 10px;
    border-radius: 2px;
}

div.stButton > button:first-child {
    background: #020408 !important;
    color: #00E676 !important;
    border: 1px solid #00E676 !important;
    border-radius: 4px !important;
    padding: 14px 28px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
    transition: all 0.25s ease !important;
    width: 100%;
    box-shadow: 0 0 10px rgba(0, 230, 118, 0.1) !important;
}
div.stButton > button:first-child:hover {
    background: #00E676 !important;
    color: #020408 !important;
    box-shadow: 0 0 20px rgba(0, 230, 118, 0.45) !important;
    transform: none !important;
}

div[data-testid="stRadio"] > div {
    gap: 4px !important;
    background: rgba(4, 8, 16, 0.95);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 6px;
    padding: 5px;
    display: inline-flex !important;
    flex-wrap: wrap;
    box-shadow: 0 0 15px rgba(0, 0, 0, 0.5);
}
div[data-testid="stRadio"] label {
    background: transparent !important;
    border: none !important;
    border-radius: 4px !important;
    padding: 8px 18px !important;
    color: #64748b !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    cursor: pointer !important;
    transition: all 0.25s ease !important;
}
div[data-testid="stRadio"] label:hover {
    color: #ffffff !important;
    background: rgba(255, 255, 255, 0.04) !important;
}
div[data-testid="stRadio"] label[data-checked="true"],
div[data-testid="stRadio"] label[aria-checked="true"] {
    background: #00B0FF !important;
    color: #020408 !important;
    font-weight: 700 !important;
    box-shadow: 0 0 12px rgba(0, 176, 255, 0.4) !important;
}

.stProgress > div > div > div > div {
    background: #00B0FF !important;
    border-radius: 2px;
    box-shadow: 0 0 8px rgba(0, 176, 255, 0.5);
}

[data-testid="stChatMessage"] {
    background: rgba(4, 8, 16, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-left: 3px solid #00B0FF !important;
    border-radius: 4px !important;
    padding: 16px 20px !important;
    margin-bottom: 12px !important;
}

.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div > div {
    background: rgba(4, 8, 16, 0.9) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 4px !important;
    color: #ffffff !important;
    font-family: 'Space Grotesk', sans-serif !important;
}
.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus {
    border-color: #00B0FF !important;
    box-shadow: 0 0 8px rgba(0, 176, 255, 0.3) !important;
}

.stSlider [data-testid="stSlider"] .thumb {
    background: #00B0FF !important;
    border-radius: 50% !important;
}

[data-testid="stFormSubmitButton"] button {
    background: #020408 !important;
    color: #00E676 !important;
    border: 1px solid #00E676 !important;
    border-radius: 4px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    padding: 12px 24px !important;
    width: 100% !important;
    box-shadow: 0 0 10px rgba(0, 230, 118, 0.1) !important;
}
[data-testid="stFormSubmitButton"] button:hover {
    background: #00E676 !important;
    color: #020408 !important;
    box-shadow: 0 0 20px rgba(0, 230, 118, 0.45) !important;
}

.tech-insight {
    background: rgba(0, 230, 118, 0.03);
    border: 1px dashed rgba(0, 230, 118, 0.25);
    border-radius: 4px;
    padding: 18px 22px;
    margin: 15px 0;
    font-family: 'Space Grotesk', sans-serif;
}
.tech-insight p { color: #88f0b5; font-size: 0.95rem; line-height: 1.6; margin: 0; }

.tech-chip {
    display: inline-flex;
    align-items: center;
    font-family: 'Space Grotesk', sans-serif;
    background: rgba(0, 176, 255, 0.05);
    border: 1px solid rgba(0, 176, 255, 0.2);
    padding: 6px 12px;
    font-size: 0.82rem;
    color: #00B0FF;
    cursor: pointer;
    transition: all 0.2s ease;
    margin: 4px;
    border-radius: 4px;
}
.tech-chip:hover {
    background: rgba(0, 176, 255, 0.15);
    border-color: #00B0FF;
    box-shadow: 0 0 10px rgba(0, 176, 255, 0.2);
}

.tech-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0, 176, 255, 0.15), transparent);
    margin: 24px 0;
}

.tech-quote {
    border-left: 2px solid #00E676;
    padding-left: 15px;
    font-family: 'Space Grotesk', sans-serif;
    color: #88f0b5;
    font-size: 0.95rem;
    line-height: 1.6;
}

[data-testid="stChatInput"] {
    background-color: rgba(4, 8, 16, 0.95) !important;
    border: 1px solid rgba(0, 176, 255, 0.25) !important;
    border-radius: 4px !important;
    padding: 2px !important;
    box-shadow: 0 0 15px rgba(0, 176, 255, 0.08) !important;
}

[data-testid="stChatInput"] textarea {
    background-color: transparent !important;
    color: #ffffff !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.95rem !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #64748b !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

[data-testid="stChatInput"] button {
    background-color: transparent !important;
    color: #00E676 !important;
    border: none !important;
    transition: all 0.2s ease !important;
}
[data-testid="stChatInput"] button:hover {
    color: #00B0FF !important;
    text-shadow: 0 0 8px #00B0FF !important;
}
</style>
""", unsafe_allow_html=True)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "workout_logs" not in st.session_state:
    st.session_state.workout_logs = []
if "water_intake" not in st.session_state:
    st.session_state.water_intake = 0
if "target_water" not in st.session_state:
    st.session_state.target_water = 8
if "agent_thread_id" not in st.session_state:
    st.session_state.agent_thread_id = str(uuid.uuid4())
if "agent_memory" not in st.session_state and AGENTIC_DEPS_AVAILABLE:
    st.session_state.agent_memory = MemorySaver()

AGENT_TOOL_SPECS = [
    ("GoogleSearch", None),
    ("Wikipedia", {"maxResults": 5}),
    ("WebCrawler", {}),
    ("DuckDuckGo", {}),
    ("Weather", {}),
]

BASE_AGENT_INSTRUCTIONS = """# Notes
- When a tool is required to answer the user's query, use the appropriate tool from the provided list.
- If a tool does not exist in the provided list of tools, notify the user that you do not have the ability to fulfill the request.
You are Fitness Buddy – an AI-powered virtual fitness coach. You guide users with home workouts, healthy snack suggestions, nutrition plans, and motivational tips. Respond in a friendly and concise tone, like a personal trainer. Accept simple and short natural language queries.

If greeted, say: "Hi, I’m Fitness Buddy! Ready to help you get fitter. Ask me for workouts, snacks, or motivation!"
"""


def create_utility_agent_tool(tool_name, tool_params, api_client, **kwargs):
    utility_agent_tool = Toolkit(api_client=api_client).get_tool(tool_name)

    tool_description = utility_agent_tool.get("description")
    if kwargs.get("tool_description"):
        tool_description = kwargs.get("tool_description")
    elif utility_agent_tool.get("agent_description"):
        tool_description = utility_agent_tool.get("agent_description")

    tool_schema = utility_agent_tool.get("input_schema")
    if tool_schema is None:
        tool_schema = {
            "type": "object",
            "additionalProperties": False,
            "$schema": "http://json-schema.org/draft-07/schema#",
            "properties": {
                "input": {
                    "description": "input for the tool",
                    "type": "string"
                }
            }
        }

    def run_tool(**tool_input):
        query = tool_input
        if utility_agent_tool.get("input_schema") is None:
            query = tool_input.get("input")

        results = utility_agent_tool.run(
            input=query,
            config=tool_params
        )
        return results.get("output")

    return StructuredTool(
        name=tool_name,
        description=tool_description,
        func=run_tool,
        args_schema=tool_schema
    )


def build_agent(chat_model, tools, checkpointer, instructions):
    agent_kwargs = {
        "tools": tools,
        "checkpointer": checkpointer,
    }
    sig_params = inspect.signature(create_react_agent).parameters
    if "prompt" in sig_params:
        agent_kwargs["prompt"] = instructions
    else:
        agent_kwargs["state_modifier"] = instructions
    return create_react_agent(chat_model, **agent_kwargs)


def invoke_fitness_agent(user_prompt, profile_context="", thread_id=None):
    instructions = BASE_AGENT_INSTRUCTIONS
    if profile_context:
        instructions += f"\n\n{profile_context}"

    agent = build_agent(
        chat_model=chat_model,
        tools=agent_tools,
        checkpointer=st.session_state.agent_memory,
        instructions=instructions,
    )
    active_thread = thread_id or st.session_state.agent_thread_id
    result = agent.invoke(
        {"messages": [HumanMessage(content=user_prompt)]},
        {"configurable": {"thread_id": active_thread}},
    )
    msgs = result.get("messages", [])
    tools_used = []
    for msg in msgs:
        if getattr(msg, "type", "") == "tool" and getattr(msg, "name", None):
            if msg.name not in tools_used:
                tools_used.append(msg.name)
    last_message = msgs[-1].content if msgs else ""
    if isinstance(last_message, list):
        last_message = "\n".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in last_message
        )
    return last_message, tools_used


api_key = os.getenv("IBM_CLOUD_API_KEY", "").strip().strip("'\"")
space_id = os.getenv("SPACE_ID", "").strip().strip("'\"")
watsonx_url = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com").strip().strip("'\"")
model_id = os.getenv("MODEL_ID", "ibm/granite-3-3-8b-instruct").strip().strip("'\"")

is_connected = False
chat_model = None
agent_tools = []
loaded_tool_names = []
auth_error = ""

if not AGENTIC_DEPS_AVAILABLE:
    auth_error = (
        f"Missing agentic AI dependencies ({AGENTIC_IMPORT_ERROR}). "
        "Run: pip install -r requirements.txt"
    )
elif api_key and api_key != "your_ibm_cloud_api_key_here":
    try:
        credentials = Credentials(url=watsonx_url, api_key=api_key)
        client = APIClient(credentials)

        if space_id:
            try:
                client.set.default_space(space_id)
            except Exception as se:
                auth_error += f"Space ID Configuration warning: {str(se)}. "

        supported_model_ids = []
        try:
            specs = client.foundation_models.get_specs()
            resources = specs.get("resources", [])
            supported_model_ids = [r.get("model_id") for r in resources if r.get("model_id")]
        except Exception:
            pass

        active_model_id = model_id
        fallback_active = False

        if supported_model_ids and (model_id not in supported_model_ids):
            fallback_priorities = [
                "ibm/granite-3-3-8b-instruct",
                "meta-llama/llama-3-3-70b-instruct",
                "mistralai/mistral-small-3-1-24b-instruct-2503",
                "ibm/granite-3-1-8b-instruct",
                "ibm/granite-8b-code-instruct",
                "meta-llama/llama-3-1-8b-instruct",
            ]
            for fb in fallback_priorities:
                if fb in supported_model_ids:
                    active_model_id = fb
                    fallback_active = True
                    break
            else:
                instruct_models = [m for m in supported_model_ids if "instruct" in m.lower() or "chat" in m.lower()]
                if instruct_models:
                    active_model_id = instruct_models[0]
                    fallback_active = True
                elif supported_model_ids:
                    active_model_id = supported_model_ids[0]
                    fallback_active = True

        model_params = {
            "frequency_penalty": 0,
            "max_tokens": 2000,
            "presence_penalty": 0,
            "temperature": 0,
            "top_p": 1,
        }

        chat_model = ChatWatsonx(
            model_id=active_model_id,
            url=watsonx_url,
            space_id=space_id if space_id else None,
            params=model_params,
            watsonx_client=client,
        )

        # Load watsonx utility agent tools matching Fitness-Buddy.ipynb
        tool_warnings = []
        for t_name, t_config in AGENT_TOOL_SPECS:
            try:
                agent_tools.append(create_utility_agent_tool(t_name, t_config, client))
                loaded_tool_names.append(t_name)
            except Exception as te:
                tool_warnings.append(f"{t_name}: {te}")

        if tool_warnings:
            auth_error += f"Some tools could not be loaded: {'; '.join(tool_warnings)}. "

        is_connected = True

        if fallback_active:
            auth_error += f"Model '{model_id}' was unsupported in this environment. Automatically redirected to '{active_model_id}'."
            model_id = active_model_id
    except Exception as e:
        is_connected = False
        auth_error += str(e)

net_status = "Online" if is_connected else "Authentication Failure"
net_color = "#00E676" if is_connected else "#ef4444"
agent_badge = f"Agentic AI • {len(loaded_tool_names)} Tools" if is_connected else "Agentic AI • Offline"

st.markdown(f"""
<div class="tech-header">
    <div class="tech-brand">Fitness Buddy</div>
    <div style="display:flex; align-items:center; gap:16px;">
        <span class="status-pill" style="color:{net_color}; border-color:{net_color}; box-shadow:0 0 10px {net_color}33;">System Status: {net_status}</span>
        <span style="font-family:'Space Grotesk', sans-serif; font-size:0.85rem; color:#00B0FF; background:rgba(0,176,255,0.06); padding:6px 12px; border:1px solid rgba(0,176,255,0.25); border-radius:4px;">{agent_badge}</span>
        <span style="font-family:'Space Grotesk', sans-serif; font-size:0.85rem; color:#8a9bb0; background:rgba(255,255,255,0.03); padding:6px 12px; border:1px solid rgba(255,255,255,0.06); border-radius:4px;">Engine: {model_id.split('/')[-1]}</span>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<div class='page-wrapper'>", unsafe_allow_html=True)

active_page = st.radio(
    "nav",
    ["Dashboard", "AI Coach", "Workout", "Nutrition", "Calculators", "Tracker"],
    horizontal=True,
    label_visibility="collapsed"
)

if active_page == "Dashboard":
    st.markdown("<div style='margin-bottom: 25px;'></div>", unsafe_allow_html=True)

    with st.container():
        st.markdown("<div class='cyber-panel'>", unsafe_allow_html=True)
        st.markdown("<div class='panel-title'><span class='panel-title-dot'></span> Biometric Analysis Console</div>", unsafe_allow_html=True)
        st.markdown("<div class='panel-sub'>Enter your physical metrics to diagnose baseline physiological state</div>", unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            gender = st.selectbox("Biological Sex", ["Male", "Female", "Other"], key="profile_gender")
        with col2:
            age = st.number_input("Age (Years)", min_value=10, max_value=100, value=25, step=1, key="profile_age")
        with col3:
            weight = st.number_input("Weight (kg)", min_value=30.0, max_value=300.0, value=72.0, step=0.5, key="profile_weight")
        with col4:
            height = st.number_input("Height (cm)", min_value=100.0, max_value=250.0, value=175.0, step=0.5, key="profile_height")
        st.markdown("</div>", unsafe_allow_html=True)

    bmi = weight / ((height / 100) ** 2)
    if gender == "Male":
        bmr = (10 * weight) + (6.25 * height) - (5 * age) + 5
    else:
        bmr = (10 * weight) + (6.25 * height) - (5 * age) - 161
    tdee = bmr * 1.55

    if bmi < 18.5:
        bmi_label, bmi_color = "Underweight", "#00B0FF"
    elif bmi < 25:
        bmi_label, bmi_color = "Optimal", "#00E676"
    elif bmi < 30:
        bmi_label, bmi_color = "Overweight", "#f59e0b"
    else:
        bmi_label, bmi_color = "Obese", "#ef4444"

    st.markdown(f"""
    <div class="tech-grid">
        <div class="tech-card">
            <div class="tc-corner tc-tl"></div><div class="tc-corner tc-tr"></div>
            <div class="tc-corner tc-bl"></div><div class="tc-corner tc-br"></div>
            <div class="tech-card-label">Body Mass Index (BMI)</div>
            <div class="tech-card-value">{bmi:.1f}</div>
            <div class="tech-card-status" style="color:{bmi_color}; border-color:{bmi_color}55; background:{bmi_color}11;">{bmi_label}</div>
        </div>
        <div class="tech-card">
            <div class="tc-corner tc-tl"></div><div class="tc-corner tc-tr"></div>
            <div class="tc-corner tc-bl"></div><div class="tc-corner tc-br"></div>
            <div class="tech-card-label">Basal Metabolic Rate (BMR)</div>
            <div class="tech-card-value">{int(bmr)} <span>kcal</span></div>
            <div class="tech-card-status">Resting Metabolism</div>
        </div>
        <div class="tech-card">
            <div class="tc-corner tc-tl"></div><div class="tc-corner tc-tr"></div>
            <div class="tc-corner tc-bl"></div><div class="tc-corner tc-br"></div>
            <div class="tech-card-label">Daily Energy Expenditure (TDEE)</div>
            <div class="tech-card-value">{int(tdee)} <span>kcal</span></div>
            <div class="tech-card-status">Active Target</div>
        </div>
        <div class="tech-card">
            <div class="tc-corner tc-tl"></div><div class="tc-corner tc-tr"></div>
            <div class="tc-corner tc-bl"></div><div class="tc-corner tc-br"></div>
            <div class="tech-card-label">Daily Protein Target</div>
            <div class="tech-card-value">{int(weight*1.8)} <span>g</span></div>
            <div class="tech-card-status">Optimal Recovery</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_g1, col_g2 = st.columns([1, 1])

    with col_g1:
        st.markdown("<div class='cyber-panel cp-green'>", unsafe_allow_html=True)
        st.markdown("<div class='panel-title'><span class='panel-title-dot panel-title-dot-green'></span> Body Mass Index Classification</div>", unsafe_allow_html=True)

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=bmi,
            number={"font": {"color": bmi_color, "size": 36, "family": "Space Grotesk"}, "suffix": " Index"},
            gauge={
                "axis": {"range": [10, 40], "tickwidth": 1, "tickcolor": "#334155", "tickfont": {"color": "#64748b", "family": "Space Grotesk"}},
                "bar": {"color": bmi_color, "thickness": 0.25},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [10, 18.5], "color": "rgba(0,176,255,0.1)"},
                    {"range": [18.5, 25], "color": "rgba(0,230,118,0.1)"},
                    {"range": [25, 30], "color": "rgba(245,158,11,0.1)"},
                    {"range": [30, 40], "color": "rgba(239,68,68,0.1)"}
                ],
                "threshold": {"line": {"color": "#ffffff", "width": 2}, "thickness": 0.8, "value": bmi}
            }
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=240, margin=dict(l=30, r=30, t=30, b=10),
            font=dict(family="Space Grotesk", color="#94a3b8")
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_g2:
        st.markdown("<div class='cyber-panel'>", unsafe_allow_html=True)
        st.markdown("<div class='panel-title'><span class='panel-title-dot'></span> Daily Macronutrient Recommendations</div>", unsafe_allow_html=True)

        protein_g = weight * 1.8
        carbs_g = (tdee * 0.45) / 4
        fat_g = (tdee * 0.25) / 9

        fig2 = go.Figure(data=[go.Pie(
            labels=["Protein", "Carbohydrates", "Fats"],
            values=[protein_g * 4, carbs_g * 4, fat_g * 9],
            hole=0.6,
            marker=dict(
                colors=["#00E676", "#00B0FF", "#ec4899"],
                line=dict(color="#020408", width=3)
            ),
            textinfo="percent",
            textfont=dict(color="#f0f2f8", size=13, family="Space Grotesk"),
            hovertemplate="<b>%{label}</b><br>%{value:.0f} kcal<extra></extra>"
        )])
        fig2.add_annotation(
            text=f"<b>{int(tdee)}</b><br><span style='font-size:10px'>Total kcal</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="#f0f2f8", family="Space Grotesk"),
            align="center"
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            showlegend=True, height=240,
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(font=dict(color="#94a3b8", size=11, family="Space Grotesk"), orientation="v", x=1.05, y=0.5)
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='cyber-panel cp-green'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'><span class='panel-title-dot panel-title-dot-green'></span> Daily Hydration Target Tracker</div>", unsafe_allow_html=True)
    col_h1, col_h2, col_h3 = st.columns([1, 2, 1])
    with col_h1:
        if st.button("Log Cup Intake", key="dash_add"):
            st.session_state.water_intake = min(st.session_state.water_intake + 1, 20)
            st.rerun()
    with col_h2:
        pct = min(st.session_state.water_intake / st.session_state.target_water, 1.0)
        st.markdown(f"<div style='text-align:center; margin-bottom:8px; font-family:\"Space Grotesk\", sans-serif;'><span style='font-size:1.6rem; font-weight:800; color:#00B0FF;'>{st.session_state.water_intake}</span><span style='color:#475569; font-size:0.9rem;'> / {st.session_state.target_water} Cups Consumed</span></div>", unsafe_allow_html=True)
        st.progress(pct)
    with col_h3:
        if st.button("Reset Intake Count", key="dash_reset"):
            st.session_state.water_intake = 0
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

elif active_page == "AI Coach":
    weight = st.session_state.get("profile_weight", 72.0)
    height = st.session_state.get("profile_height", 175.0)
    age = st.session_state.get("profile_age", 25)
    gender = st.session_state.get("profile_gender", "Male")
    bmi = weight / ((height / 100) ** 2)

    st.markdown("""
    <div style='margin-bottom: 15px;'>
        <h3 style='font-family: "Space Grotesk", sans-serif; font-weight: 700; color: #ffffff; margin-bottom: 4px;'>AI Coaching Console</h3>
        <p style='color: #64748b; font-size: 0.9rem; text-transform: uppercase;'>Real-time physiological guidance and health consulting engine</p>
    </div>
    """, unsafe_allow_html=True)

    if not is_connected:
        st.error(f"⚠️ Watsonx Connection Offline. Reason: {auth_error if auth_error else 'Check IBM_CLOUD_API_KEY in .env file.'}")
    else:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""
                <div style="display: flex; justify-content: flex-end; margin-bottom: 16px;">
                    <div style="background: rgba(0, 176, 255, 0.08); border: 1px solid rgba(0, 176, 255, 0.3); padding: 14px 20px; max-width: 75%; border-radius: 12px 12px 0px 12px; box-shadow: 0 4px 15px rgba(0, 176, 255, 0.05);">
                        <div style="font-family: 'Share Tech Mono', monospace; font-size: 0.75rem; color: #00B0FF; margin-bottom: 4px; text-transform: uppercase;">USER</div>
                        <div style="font-size: 0.95rem; color: #f0f4f8; line-height: 1.5; font-family: 'Space Grotesk', sans-serif;">{msg["content"]}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                tools_note = ""
                if msg.get("tools_used"):
                    tools_list = ", ".join(msg["tools_used"])
                    tools_note = f"<div style=\"font-family: 'Share Tech Mono', monospace; font-size: 0.7rem; color: #00B0FF; margin-top: 8px; opacity: 0.85;\">TOOLS USED: {tools_list}</div>"
                st.markdown(f"""
                <div style="display: flex; justify-content: flex-start; margin-bottom: 16px;">
                    <div style="background: rgba(0, 230, 118, 0.06); border: 1px solid rgba(0, 230, 118, 0.25); padding: 14px 20px; max-width: 75%; border-radius: 12px 12px 12px 0px; box-shadow: 0 4px 15px rgba(0, 230, 118, 0.05);">
                        <div style="font-family: 'Share Tech Mono', monospace; font-size: 0.75rem; color: #00E676; margin-bottom: 4px; text-transform: uppercase; display: flex; align-items: center; gap: 6px;">
                            <span style="display: inline-block; width: 6px; height: 6px; background: #00E676; border-radius: 50%; box-shadow: 0 0 6px #00E676;"></span>FITNESS BUDDY AGENT
                        </div>
                        <div style="font-size: 0.95rem; color: #f0f4f8; line-height: 1.5; font-family: 'Space Grotesk', sans-serif;">{msg["content"]}</div>
                        {tools_note}
                    </div>
                </div>
                """, unsafe_allow_html=True)

        user_input = st.chat_input("Message Fitness Buddy... (e.g., Ask about customized splits, macro distributions, or recovery plans)")

        if user_input:
            st.markdown(f"""
            <div style="display: flex; justify-content: flex-end; margin-bottom: 16px;">
                <div style="background: rgba(0, 176, 255, 0.08); border: 1px solid rgba(0, 176, 255, 0.3); padding: 14px 20px; max-width: 75%; border-radius: 12px 12px 0px 12px; box-shadow: 0 4px 15px rgba(0, 176, 255, 0.05);">
                    <div style="font-family: 'Share Tech Mono', monospace; font-size: 0.75rem; color: #00B0FF; margin-bottom: 4px; text-transform: uppercase;">USER</div>
                    <div style="font-size: 0.95rem; color: #f0f4f8; line-height: 1.5; font-family: 'Space Grotesk', sans-serif;">{user_input}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.session_state.chat_history.append({"role": "user", "content": user_input})

            response = None
            tools_used = []
            with st.spinner("Agent thinking & checking tools..."):
                try:
                    profile_ctx = (
                        f"Client profile: {gender}, {age} years, {weight}kg, {height}cm, BMI {bmi:.1f}. "
                        "Give specific, actionable advice. Use bullet points and clear structure. "
                        "Be encouraging and professional."
                    )
                    response, tools_used = invoke_fitness_agent(user_input, profile_context=profile_ctx)
                except Exception as e:
                    st.error(f"Failed to generate agent response: {e}")

            if response:
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response,
                    "tools_used": tools_used,
                })
                st.rerun()

        if st.session_state.chat_history:
            if st.button("Clear Chat Console", key="clear_chat"):
                st.session_state.chat_history = []
                st.session_state.agent_thread_id = str(uuid.uuid4())
                st.rerun()

elif active_page == "Workout":
    weight = st.session_state.get("profile_weight", 72.0)
    height = st.session_state.get("profile_height", 175.0)
    age = st.session_state.get("profile_age", 25)
    gender = st.session_state.get("profile_gender", "Male")

    st.markdown("<div class='cyber-panel'>", unsafe_allow_html=True)
    st.markdown("""
    <div class="panel-title"><span class="panel-title-dot"></span> Weekly Workout Architecture</div>
    <div class="panel-sub">Generate routine schedules customized by experience, goals, and capacity</div>
    """, unsafe_allow_html=True)

    col_w1, col_w2 = st.columns(2)
    with col_w1:
        goal = st.selectbox("Fitness Objective", [
            "Lose Fat & Get Toned", "Build Muscle Mass", "Increase Strength & Power",
            "Boost Cardiovascular Endurance", "Improve Flexibility & Mobility"
        ])
        level = st.selectbox("Experience Status", [
            "Beginner (Less than 6 months)", "Intermediate (6 months – 2 years)", "Advanced (2+ years)"
        ])
        days = st.slider("Weekly Frequency Target", 2, 7, 4)
    with col_w2:
        equipment = st.selectbox("Equipment Parameters", [
            "Full Gym (Barbells, Machines, Cables)", "Dumbbells & Bench Only",
            "Resistance Bands & Bodyweight", "No Equipment (Calisthenics)"
        ])
        limitation = st.text_input("Injuries or Motion Limits", placeholder="e.g. Bad knees, shoulder injury, or None")
        session_length = st.slider("Preferred Session Length (Minutes)", 20, 120, 45, step=5)

    if st.button("Generate Custom Workout Blueprint"):
        if not is_connected:
            st.error(f"⚠️ Watsonx Connection Offline. Reason: {auth_error if auth_error else 'Check IBM_CLOUD_API_KEY in .env file.'}")
        else:
            with st.spinner("Assembling custom workout blueprint..."):
                prompt = f"""You are a certified strength and conditioning coach. Create a detailed weekly workout plan:
Goal: {goal} | Level: {level} | Days/week: {days}
Equipment: {equipment} | Limitations: {limitation or 'None'} | Session: {session_length} min
Client: {gender}, {age}yo, {weight}kg, {height}cm

Format clearly: Day 1, Day 2, etc. For each day list: target muscles, exercises with sets/reps/rest, warm-up and cool-down."""
                try:
                    result, tools_used = invoke_fitness_agent(
                        prompt,
                        thread_id=f"{st.session_state.agent_thread_id}-workout-{uuid.uuid4().hex[:6]}",
                    )
                    st.success("Custom Workout Blueprint Assembled.")
                    if tools_used:
                        st.caption(f"Agent tools used: {', '.join(tools_used)}")
                    st.markdown(result)
                    st.download_button("Download Workout Blueprint", data=result, file_name="workout_plan.txt", mime="text/plain")
                except Exception as e:
                    st.error(f"Failed to generate program: {e}")

    st.markdown("</div>", unsafe_allow_html=True)

elif active_page == "Nutrition":
    weight = st.session_state.get("profile_weight", 72.0)
    height = st.session_state.get("profile_height", 175.0)
    age = st.session_state.get("profile_age", 25)
    gender = st.session_state.get("profile_gender", "Male")
    if gender == "Male":
        bmr = (10 * weight) + (6.25 * height) - (5 * age) + 5
    else:
        bmr = (10 * weight) + (6.25 * height) - (5 * age) - 161
    tdee = bmr * 1.55

    st.markdown("<div class='cyber-panel'>", unsafe_allow_html=True)
    st.markdown("""
    <div class="panel-title"><span class="panel-title-dot"></span> Custom Meal Blueprint</div>
    <div class="panel-sub">Formulate full daily nutrient allocations matching physical energy targets</div>
    """, unsafe_allow_html=True)

    col_n1, col_n2 = st.columns(2)
    with col_n1:
        diet = st.selectbox("Diet Style Category", [
            "Standard / No Restrictions", "High-Protein (Athletic)", "Vegetarian",
            "Vegan", "Ketogenic / Low-Carb", "Mediterranean"
        ])
        allergies = st.text_input("Allergy Exclusions", placeholder="e.g. Dairy, Gluten, Peanuts or None")
        meals = st.slider("Daily Meal Targets", 2, 6, 4)
    with col_n2:
        cal_target = st.number_input("Target Calorie Intake (kcal)", min_value=1000, max_value=7000, value=int(tdee), step=50)
        protein_level = st.selectbox("Protein Target Setting", [
            "High Protein (2g+ per kg bodyweight)", "Moderate Protein (1.4-1.8g per kg)", "Standard (0.8g per kg)"
        ])
        preferences = st.text_input("Meal Preference Parameters", placeholder="e.g. Quick prep, budget-friendly, Indian food")

    if st.button("Generate Custom Meal Blueprint"):
        if not is_connected:
            st.error(f"⚠️ Watsonx Connection Offline. Reason: {auth_error if auth_error else 'Check IBM_CLOUD_API_KEY in .env file.'}")
        else:
            with st.spinner("Assembling custom nutrition plan..."):
                prompt = f"""You are a registered sports dietitian. Create a complete one-day meal plan:
Diet: {diet} | Calories: {cal_target} kcal | Meals: {meals}/day
Protein goal: {protein_level} | Avoid: {allergies or 'None'} | Preferences: {preferences or 'None'}
Client: {gender}, {age}yo, {weight}kg, {height}cm

For each meal include: meal name, foods with portions, estimated macros (protein/carbs/fats/calories). End with daily totals and hydration tips."""
                try:
                    result, tools_used = invoke_fitness_agent(
                        prompt,
                        thread_id=f"{st.session_state.agent_thread_id}-nutrition-{uuid.uuid4().hex[:6]}",
                    )
                    st.success("Custom Nutrition Blueprint Assembled.")
                    if tools_used:
                        st.caption(f"Agent tools used: {', '.join(tools_used)}")
                    st.markdown(result)
                    st.download_button("Download Meal Plan", data=result, file_name="nutrition_plan.txt", mime="text/plain")
                except Exception as e:
                    st.error(f"Failed to generate meal plan: {e}")

    st.markdown("</div>", unsafe_allow_html=True)

elif active_page == "Calculators":
    weight = st.session_state.get("profile_weight", 72.0)
    height = st.session_state.get("profile_height", 175.0)
    age = st.session_state.get("profile_age", 25)
    gender = st.session_state.get("profile_gender", "Male")

    st.markdown("<div class='cyber-panel'>", unsafe_allow_html=True)
    st.markdown("""
    <div class="panel-title"><span class="panel-title-dot"></span> Physiological Diagnostics Console</div>
    <div class="panel-sub">Baseline index analytics and calorie zone multipliers</div>
    """, unsafe_allow_html=True)

    col_c1, col_c2 = st.columns(2)

    with col_c1:
        st.markdown("<h4 style='color:#00E676; font-family:\"Space Grotesk\", sans-serif; font-weight:700; margin-bottom:16px;'>Body Mass Index (BMI)</h4>", unsafe_allow_html=True)
        bmi_w = st.number_input("Diagnostic Weight (kg)", value=weight, step=0.5, key="bmi_w")
        bmi_h = st.number_input("Diagnostic Height (cm)", value=height, step=0.5, key="bmi_h")
        bmi_val = bmi_w / ((bmi_h / 100) ** 2)

        if bmi_val < 18.5:
            bmi_cat, bmi_col = "Underweight", "#00B0FF"
        elif bmi_val < 25:
            bmi_cat, bmi_col = "Healthy Weight", "#00E676"
        elif bmi_val < 30:
            bmi_cat, bmi_col = "Overweight", "#f59e0b"
        else:
            bmi_cat, bmi_col = "Obese", "#ef4444"

        st.markdown(f"""
        <div class="tech-insight">
            <p>BMI Index: <strong style="color:{bmi_col}; font-size:1.5rem;">{bmi_val:.2f}</strong></p>
            <p style="margin-top:8px;">Classification: <strong style="color:{bmi_col};">{bmi_cat}</strong></p>
        </div>
        """, unsafe_allow_html=True)

    with col_c2:
        st.markdown("<h4 style='color:#00B0FF; font-family:\"Space Grotesk\", sans-serif; font-weight:700; margin-bottom:16px;'>Daily Energy Expenditure (TDEE)</h4>", unsafe_allow_html=True)
        tdee_w = st.number_input("Diagnostic Weight (kg)", value=weight, step=0.5, key="tdee_w")
        tdee_h = st.number_input("Diagnostic Height (cm)", value=height, step=0.5, key="tdee_h")
        tdee_age = st.number_input("Age Target", value=age, step=1, key="tdee_age")
        tdee_gen = st.selectbox("Biological Sex Setting", ["Male", "Female"], key="tdee_gen")
        activity = st.selectbox("Activity Level Coefficient", [
            "Sedentary (Little to no exercise)",
            "Lightly Active (1–3 days/week)",
            "Moderately Active (3–5 days/week)",
            "Very Active (6–7 days/week)",
            "Extremely Active (Athletes / Physical labor)"
        ])

        if tdee_gen == "Male":
            bmr_c = (10 * tdee_w) + (6.25 * tdee_h) - (5 * tdee_age) + 5
        else:
            bmr_c = (10 * tdee_w) + (6.25 * tdee_h) - (5 * tdee_age) - 161

        am = {
            "Sedentary (Little to no exercise)": 1.2,
            "Lightly Active (1–3 days/week)": 1.375,
            "Moderately Active (3–5 days/week)": 1.55,
            "Very Active (6–7 days/week)": 1.725,
            "Extremely Active (Athletes / Physical labor)": 1.9
        }
        tdee_c = bmr_c * am[activity]

        st.markdown(f"""
        <div class="tech-insight">
            <p>BMR: <strong style="color:#ffffff;">{int(bmr_c)} kcal</strong> &nbsp;|&nbsp; TDEE: <strong style="color:#00B0FF; font-size:1.4rem;">{int(tdee_c)} kcal/day</strong></p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)

        targets = ["Caloric Deficit (-750)", "Caloric Deficit (-500)", "Caloric Maintenance", "Clean Bulk (+250)", "Aggressive Bulk (+500)"]
        values = [int(tdee_c) - 750, int(tdee_c) - 500, int(tdee_c), int(tdee_c) + 250, int(tdee_c) + 500]
        colors = ["#00B0FF", "#f59e0b", "#00E676", "#6366f1", "#8b5cf6"]

        fig3 = go.Figure(go.Bar(
            x=targets, y=values,
            marker_color=colors,
            text=[f"{v}" for v in values],
            textposition="outside",
            textfont=dict(color="#ffffff", size=11, family="Space Grotesk")
        ))
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=200, margin=dict(l=0, r=0, t=20, b=0),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.04)", tickfont=dict(color="#475569", family="Space Grotesk")),
            xaxis=dict(tickfont=dict(color="#94a3b8", size=10, family="Space Grotesk")),
            font=dict(family="Space Grotesk")
        )
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

elif active_page == "Tracker":
    st.markdown("<div class='cyber-panel'>", unsafe_allow_html=True)
    st.markdown("""
    <div class="panel-title"><span class="panel-title-dot"></span> Session Telemetry Console</div>
    <div class="panel-sub">Real-time daily hydration logs and mechanical load trackers</div>
    """, unsafe_allow_html=True)

    col_t1, col_t2 = st.columns([1.1, 1.4])

    with col_t1:
        st.markdown("<h4 style='color:#00E676; font-family:\"Space Grotesk\", sans-serif; font-weight:700; margin-bottom:16px;'>Hydration Progression</h4>", unsafe_allow_html=True)

        st.session_state.target_water = st.number_input("Daily Intake Goal (Cups)", min_value=4, max_value=30, value=st.session_state.target_water, key="tracker_target")
        remaining = max(0, st.session_state.target_water - st.session_state.water_intake)

        fig_w = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=st.session_state.water_intake,
            delta={"reference": st.session_state.target_water, "increasing": {"color": "#00E676"}},
            number={"font": {"color": "#00E676", "size": 36, "family": "Space Grotesk"}, "suffix": " Cups"},
            gauge={
                "axis": {"range": [0, st.session_state.target_water], "tickcolor": "#334155", "tickfont": {"family": "Space Grotesk", "color": "#64748b"}},
                "bar": {"color": "#00E676", "thickness": 0.25},
                "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                "steps": [
                    {"range": [0, st.session_state.target_water * 0.4], "color": "rgba(0,176,255,0.12)"},
                    {"range": [st.session_state.target_water * 0.4, st.session_state.target_water * 0.8], "color": "rgba(245,158,11,0.12)"},
                    {"range": [st.session_state.target_water * 0.8, st.session_state.target_water], "color": "rgba(0,230,118,0.12)"}
                ]
            }
        ))
        fig_w.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=220, margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(fig_w, use_container_width=True)

        wa, wb, wc = st.columns(3)
        with wa:
            if st.button("Log 1 Cup", key="t_add"):
                st.session_state.water_intake = min(st.session_state.water_intake + 1, 30)
                st.rerun()
        with wb:
            if st.button("Remove 1 Cup", key="t_sub"):
                st.session_state.water_intake = max(st.session_state.water_intake - 1, 0)
                st.rerun()
        with wc:
            if st.button("Reset Daily Count", key="t_reset"):
                st.session_state.water_intake = 0
                st.rerun()

    with col_t2:
        st.markdown("<h4 style='color:#00B0FF; font-family:\"Space Grotesk\", sans-serif; font-weight:700; margin-bottom:16px;'>Exercise Overload Logger</h4>", unsafe_allow_html=True)

        with st.form("log_form", clear_on_submit=True):
            ex = st.text_input("Exercise Name", placeholder="e.g. Barbell Squat, Pull-ups")
            lf1, lf2, lf3 = st.columns(3)
            with lf1:
                sets = st.number_input("Sets Completed", min_value=1, max_value=20, value=3)
            with lf2:
                reps = st.number_input("Reps Completed", min_value=1, max_value=100, value=10)
            with lf3:
                load = st.number_input("Weight Load (kg)", min_value=0.0, max_value=500.0, value=20.0, step=2.5)

            submitted = st.form_submit_button("Record Exercise Set")
            if submitted and ex.strip():
                st.session_state.workout_logs.append({
                    "Time": pd.Timestamp.now().strftime("%H:%M"),
                    "Exercise": ex,
                    "Sets": int(sets),
                    "Reps": int(reps),
                    "Weight (kg)": float(load),
                    "Volume (kg)": int(sets * reps * load)
                })
                st.toast(f"Recorded {ex}", icon="💪")
                st.rerun()

        if st.session_state.workout_logs:
            df = pd.DataFrame(st.session_state.workout_logs)
            st.dataframe(df, use_container_width=True, hide_index=True)

            if len(df) > 1:
                fig_v = px.bar(
                    df, x="Exercise", y="Volume (kg)",
                    color="Volume (kg)",
                    color_continuous_scale=["#00B0FF", "#00E676"],
                    title="Load Volume Distribution (kg)"
                )
                fig_v.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Space Grotesk", color="#94a3b8"),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
                    height=200, margin=dict(l=0, r=0, t=35, b=0),
                    coloraxis_showscale=False
                )
                st.plotly_chart(fig_v, use_container_width=True)

            if st.button("Reset Logger Log", key="clear_log"):
                st.session_state.workout_logs = []
                st.rerun()
        else:
            st.markdown("<div class='tech-insight'><p>Status: Logger is empty. Enter workout data above.</p></div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)
