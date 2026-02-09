from enum import Enum
from dataclasses import dataclass
from typing import Optional, Dict, List

class ModelName(Enum):
    # OpenAI Models (Updated Feb 2026)
    GPT_5_3_CODEX = "gpt-5.3-codex"
    GPT_5_2 = "gpt-5.2"
    GPT_5_1 = "gpt-5.1"
    GPT_OSS_120B = "gpt-oss-120b"
    GPT_OSS_20B = "gpt-oss-20b"
    
    # Google Gemini Models (Updated Feb 2026)
    GEMINI_3_PRO = "gemini-3-pro"
    GEMINI_3_FLASH = "gemini-3-flash"
    GEMINI_2_5_PRO = "gemini-2.5-pro"
    GEMINI_2_5_FLASH = "gemini-2.5-flash"
    GEMINI_2_5_FLASH_LITE = "gemini-2.5-flash-lite"

@dataclass
class ModelConfig:
    name: str
    api_name: str  # Actual API model name
    provider: str  # "openai" or "google"
    max_tokens: int
    temperature: float
    cost_per_1k: float
    avg_latency_ms: int
    use_case: str
    capabilities: List[str]

# Model Registry with Latest Models
MODELS: Dict[ModelName, ModelConfig] = {
    # OpenAI Models
    ModelName.GPT_5_3_CODEX: ModelConfig(
        name="GPT-5.3-Codex",
        api_name="gpt-5.3-codex",
        provider="openai",
        max_tokens=8192,
        temperature=0.2,
        cost_per_1k=0.05,
        avg_latency_ms=2200,
        use_case="Technical coding, debugging, dev workflows",
        capabilities=["code", "debugging", "refactoring", "technical", "agentic"]
    ),
    ModelName.GPT_5_2: ModelConfig(
        name="GPT-5.2",
        api_name="gpt-5.2",
        provider="openai",
        max_tokens=8192,
        temperature=0.3,
        cost_per_1k=0.06,
        avg_latency_ms=3000,
        use_case="Complex reasoning, math, multi-step logic",
        capabilities=["reasoning", "math", "complex", "thinking", "analysis"]
    ),
    ModelName.GPT_5_1: ModelConfig(
        name="GPT-5.1",
        api_name="gpt-5.1",
        provider="openai",
        max_tokens=4096,
        temperature=0.7,
        cost_per_1k=0.03,
        avg_latency_ms=1800,
        use_case="General purpose, fast high-intelligence",
        capabilities=["general", "fast", "conversation", "writing"]
    ),
    ModelName.GPT_OSS_120B: ModelConfig(
        name="GPT-OSS-120B",
        api_name="gpt-oss-120b",
        provider="openai",
        max_tokens=4096,
        temperature=0.5,
        cost_per_1k=0.02,
        avg_latency_ms=1500,
        use_case="Agentic tool use, open-weight performance",
        capabilities=["tools", "agentic", "function-calling", "automation"]
    ),
    ModelName.GPT_OSS_20B: ModelConfig(
        name="GPT-OSS-20B",
        api_name="gpt-oss-20b",
        provider="openai",
        max_tokens=2048,
        temperature=0.7,
        cost_per_1k=0.005,
        avg_latency_ms=800,
        use_case="Edge deployment, efficient processing",
        capabilities=["edge", "efficient", "fast", "lightweight"]
    ),
    
    # Google Gemini Models
    ModelName.GEMINI_3_PRO: ModelConfig(
        name="Gemini 3 Pro",
        api_name="gemini-2.0-flash-exp",  # Using available model as placeholder
        provider="google",
        max_tokens=8192,
        temperature=0.4,
        cost_per_1k=0.05,
        avg_latency_ms=2500,
        use_case="Advanced research, complex coding, multimodal analysis",
        capabilities=["research", "complex", "multimodal", "thinking", "advanced"]
    ),
    ModelName.GEMINI_3_FLASH: ModelConfig(
        name="Gemini 3 Flash",
        api_name="gemini-2.0-flash-exp",  # Using currently available model
        provider="google",
        max_tokens=4096,
        temperature=0.5,
        cost_per_1k=0.015,
        avg_latency_ms=800,
        use_case="Pro-level reasoning at Flash speeds",
        capabilities=["fast", "reasoning", "balanced", "default"]
    ),
    ModelName.GEMINI_2_5_PRO: ModelConfig(
        name="Gemini 2.5 Pro",
        api_name="gemini-1.5-pro",  # Using available model
        provider="google",
        max_tokens=8192,
        temperature=0.5,
        cost_per_1k=0.03,
        avg_latency_ms=2000,
        use_case="High context window, legacy balanced",
        capabilities=["context", "balanced", "vertex", "long-context"]
    ),
    ModelName.GEMINI_2_5_FLASH: ModelConfig(
        name="Gemini 2.5 Flash",
        api_name="gemini-1.5-flash",  # Using available model
        provider="google",
        max_tokens=2048,
        temperature=0.7,
        cost_per_1k=0.008,
        avg_latency_ms=500,
        use_case="Low-latency tasks, high-frequency API",
        capabilities=["speed", "latency", "api", "frequent"]
    ),
    ModelName.GEMINI_2_5_FLASH_LITE: ModelConfig(
        name="Gemini 2.5 Flash Lite",
        api_name="gemini-1.5-flash-8b",  # Using available 8B model as lite version
        provider="google",
        max_tokens=1024,
        temperature=0.7,
        cost_per_1k=0.002,
        avg_latency_ms=300,
        use_case="Ultra-low cost, simple text processing",
        capabilities=["cost", "simple", "volume", "basic"]
    ),
}

# Router Model Configuration (fast model for routing decisions)
ROUTER_MODEL = ModelConfig(
    name="Gemini 3 Flash Router",
    api_name="gemini-2.0-flash-exp",  # Using currently available fast model
    provider="google",
    max_tokens=500,
    temperature=0.1,
    cost_per_1k=0.015,
    avg_latency_ms=600,
    use_case="Routing decisions",
    capabilities=["routing", "fast-decision", "analysis"]
)