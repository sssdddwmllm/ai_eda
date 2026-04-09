import os
from dotenv import load_dotenv

load_dotenv()

APP_TITLE = "AI 自动化数据探索分析工具"
APP_ICON = "📊"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none").lower()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

HIGH_MISSING_THRESHOLD = float(os.getenv("HIGH_MISSING_THRESHOLD", "0.3"))
CATEGORICAL_UNIQUE_THRESHOLD = int(os.getenv("CATEGORICAL_UNIQUE_THRESHOLD", "20"))
ID_UNIQUE_RATIO_THRESHOLD = float(os.getenv("ID_UNIQUE_RATIO_THRESHOLD", "0.95"))
MAX_PREVIEW_ROWS = int(os.getenv("MAX_PREVIEW_ROWS", "10"))
MAX_CHART_COLUMNS = int(os.getenv("MAX_CHART_COLUMNS", "4"))