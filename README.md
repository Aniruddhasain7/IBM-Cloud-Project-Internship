# 🏋️‍♂️ Fitness Buddy — AI Health & Fitness Console

Fitness Buddy is an agentic AI health and fitness intelligence dashboard. This application combines **IBM Watsonx AI**, **LangGraph**, and watsonx utility agent tools to act as a personal trainer, sports dietitian, and biomechanical telemetry tracker.

---

## 🚀 Key Modules & Features

### 📊 1. Biometric Analysis Console (Dashboard)

- **Physiological Diagnostics**: Input physical parameters (Biological Sex, Age, Weight, Height) to calculate real-time baseline metrics:
  - **Body Mass Index (BMI)** with dynamic category classifications.
  - **Basal Metabolic Rate (BMR)** representing resting metabolic needs.
  - **Daily Energy Expenditure (TDEE)** for active calorie goals.
  - **Daily Protein Target** optimized for physical recovery.
- **Interactive Data Visualizations**:
  - A custom gauge chart displaying BMI category ranges.
  - A hollow donut pie chart detailing recommended macronutrient splits (Protein, Carbs, Fats) calibrated to TDEE.
- **Hydration Telemetry**: Track daily water intake target progress.

### 🤖 2. AI Coaching Console (Agentic AI)

- **ReAct Agent with Tool Calling**: Powered by LangGraph (`create_react_agent`) and `ChatWatsonx`, equipped with IBM watsonx utility agent tools:
  - **GoogleSearch** & **DuckDuckGo** for live web search.
  - **Wikipedia** (up to 5 results) for background knowledge.
  - **WebCrawler** for pulling content from web pages.
  - **Weather** for outdoor workout context.
- **Persistent Conversation Memory**: Uses LangGraph `MemorySaver` with per-session thread IDs (reset when clearing the chat console).
- **Tool Usage Visibility**: Shows which agent tools were invoked for each response (`TOOLS USED: ...`), plus an `Agentic AI • N Tools` badge in the top status bar.
- **Profile-Aware Context**: Feeds the client's current physical profile (sex, age, weight, height, BMI) into the agent instructions for tailored, structured guidance.
- **Smart Model Fallbacks**: If the default configured model is unavailable in your IBM Watsonx instance, the system automatically checks compatibility and redirects to supported models (such as Granite, LLaMA, or Mistral variants) to maintain uptime.

### 🔌 3. Weekly Workout Architecture

- **Bespoke Routine Builder**: Configure goal types (fat loss, strength, cardiovascular endurance, hypertrophy), experience status, training frequency, equipment constraints, and session duration.
- **Agent-Generated Plans**: Runs through the same ReAct fitness agent in an isolated thread, displaying any tools used to build the routine.
- **Limitation Processing**: Inputs injury guidelines and adjusts plans to bypass physical constraints.
- **Blueprint Exports**: Automatically assemble detailed workouts with exercises, sets, reps, warm-ups, and rests, then download them directly as a text file.

### 🍎 4. Custom Meal Blueprint

- **Macronutrient Architect**: Select diet categories (Standard, High-Protein, Vegan, Vegetarian, Keto, Mediterranean), specify allergen exclusions, set custom calorie levels, and outline meal preparation preferences.
- **Agent-Generated Meal Plans**: Runs through the ReAct fitness agent in an isolated thread, showing any tools invoked.
- **Structured Daily Meal Plans**: Generates portioned meals detailing macros per serving, daily calorie counts, and sports hydration advice.
- **Blueprint Exports**: Download meal plans instantly.

### 🧮 5. Diagnostics Calculators

- **Caloric Zone Multipliers**: Analyze metabolic calorie goals across target outcomes:
  - _Caloric Deficit (-750 kcal)_
  - _Caloric Deficit (-500 kcal)_
  - _Maintenance_
  - _Clean Bulk (+250 kcal)_
  - _Aggressive Bulk (+500 kcal)_
- **Interactive Target Bar Chart**: Displays the caloric targets visually, powered by Plotly.

### 📈 6. Session Telemetry Console (Tracker)

- **Hydration Progression**: Real-time logging widget allowing increments/decrements of water cups.
- **Exercise Overload Logger**: Input exercise telemetry (Sets, Reps, Weight load) to record sets.
- **Load Volume Analytics**: Automatically calculates and tracks total completed volume (Sets × Reps × Weight) and displays it on a dynamic color-scaled Plotly distribution bar chart.

---

## 🛠️ Technology Stack

- **Framework**: [Streamlit](https://streamlit.io/) (Data application environment with custom CSS/HTML injection).
- **AI & Agentic Core**:
  - [IBM Watsonx AI SDK](https://github.com/IBM/watson-machine-learning-sdk) (`ibm-watsonx-ai`) including utility agent `Toolkit` (`GoogleSearch`, `Wikipedia`, `WebCrawler`, `DuckDuckGo`, `Weather`).
  - [LangChain IBM](https://python.langchain.com/docs/integrations/providers/ibm/) (`langchain-ibm`) & `langchain-core` for `ChatWatsonx`, messages, and `StructuredTool` wrappers.
  - [LangGraph](https://langchain-ai.github.io/langgraph/) (`langgraph`) for the ReAct agent (`create_react_agent`) and `MemorySaver` conversation checkpointing.
- **Visualizations**: [Plotly](https://plotly.com/) (Gauge indicators, Pie macros, and Bar chart volumes).
- **Data Processing**: [Pandas](https://pandas.pydata.org/) (Workout logging telemetry dataframe manipulation).
- **Config Support**: [Python-dotenv](https://github.com/theofidry/django-dotenv-files) (Runtime environment variable loading).

---

## 📦 File Architecture

```bash
├── .env                  # IBM Cloud credentials & model configuration
├── Fitness-Buddy.py      # Core Streamlit app, agentic AI setup & styling
├── Fitness-Buddy.ipynb   # Agentic AI prototype notebook & experiments
├── requirements.txt      # Python library dependencies
└── README.md             # Project documentation (this file)
```

---

## 🔧 Installation & Local Setup

### 1. Clone or Download the Project

Extract the code files to a local directory:

```bash
cd "Fitness Buddy"
```

### 2. Set Up a Virtual Environment (Recommended)

Create and activate a local Python virtual environment to manage dependencies:

```bash
# Create environment
python -m venv venv

# Activate environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activate environment (Mac/Linux Bash)
source venv/bin/activate
```

### 3. Install Dependencies

Run the installation command using `pip`:

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a file named `.env` in the root folder (or modify the existing one) with your IBM Watsonx credentials:

```env
IBM_CLOUD_API_KEY=your_ibm_cloud_api_key_here
SPACE_ID=your_watsonx_space_id_here
WATSONX_URL=https://us-south.ml.cloud.ibm.com
MODEL_ID=ibm/granite-3-3-8b-instruct
```

> [!NOTE]
> Ensure that the user credentials assigned to your `IBM_CLOUD_API_KEY` have access to your specified Watsonx `SPACE_ID` or workspace.

### 5. Launch the Application

Start the Streamlit server from your terminal:

```bash
streamlit run Fitness-Buddy.py
```

The app will initialize and open automatically in your default browser at `http://localhost:8501`.


