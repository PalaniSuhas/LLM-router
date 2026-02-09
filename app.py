import streamlit as st
import time
from core.router import LLMRouter
from config.models import MODELS, ModelName

# Page configuration
st.set_page_config(
    page_title="LLM Router Chatbot - Pure AI Routing",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .model-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.8em;
        font-weight: 600;
        margin-left: 8px;
    }
    .openai-model { background-color: #10b981; color: white; }
    .google-model { background-color: #3b82f6; color: white; }
    .code-model { background-color: #8b5cf6; color: white; }
    .reasoning-model { background-color: #f59e0b; color: white; }
    
    .stat-card {
        background: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .ai-routing-badge {
        background: linear-gradient(45deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 0.75em;
        font-weight: 700;
        display: inline-block;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize router with proper caching
@st.cache_resource
def get_router():
    return LLMRouter()

router = get_router()

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "mode" not in st.session_state:
    st.session_state.mode = "smart"

# Sidebar
with st.sidebar:
    st.title("Configuration")
    
    st.markdown('<div class="ai-routing-badge">100% AI-POWERED ROUTING</div>', unsafe_allow_html=True)
    st.caption("No predefined rules - all routing decisions made by LLM")
    
    # Mode selection
    mode = st.radio(
        "Routing Mode",
        ["smart", "fast"],
        index=0 if st.session_state.mode == "smart" else 1,
        help="**Smart**: Quality-first, uses best model\n**Fast**: Speed-first, prefers faster models"
    )
    st.session_state.mode = mode
    
    st.markdown("---")
    
    # Model information
    st.subheader("Available Models (Feb 2026)")
    
    st.markdown("**OpenAI Models**")
    for model_enum in [ModelName.GPT_5_3_CODEX, ModelName.GPT_5_2, ModelName.GPT_5_1, 
                       ModelName.GPT_OSS_120B, ModelName.GPT_OSS_20B]:
        config = MODELS[model_enum]
        st.markdown(f"""
        <div style='margin-bottom: 10px; padding: 8px; background: #f0fdf4; border-radius: 6px;'>
            <strong>{config.name}</strong>
            <span class='model-badge openai-model'>{config.avg_latency_ms}ms</span>
            <br/>
            <small style='color: #666;'>{config.use_case}</small>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("**Google Gemini Models**")
    for model_enum in [ModelName.GEMINI_3_PRO, ModelName.GEMINI_3_FLASH, 
                       ModelName.GEMINI_2_5_PRO, ModelName.GEMINI_2_5_FLASH, 
                       ModelName.GEMINI_2_5_FLASH_LITE]:
        config = MODELS[model_enum]
        st.markdown(f"""
        <div style='margin-bottom: 10px; padding: 8px; background: #eff6ff; border-radius: 6px;'>
            <strong>{config.name}</strong>
            <span class='model-badge google-model'>{config.avg_latency_ms}ms</span>
            <br/>
            <small style='color: #666;'>{config.use_case}</small>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Statistics
    st.subheader("Performance Stats")
    stats = router.get_stats()
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Cache Hit Rate", stats['hit_rate'])
        st.metric("Cache Size", stats['cache_size'])
    with col2:
        st.metric("Total Queries", stats['total_queries'])
        st.metric("Messages", stats['conversation_length'])
    
    st.markdown("**Routing Method:**")
    st.write(f"- Cache: {stats['routing_stats']['cache_hits']}")
    st.write(f"- AI Router: {stats['routing_stats']['llm_routing']}")
    
    st.markdown("---")
    
    # Router info
    st.info("**Router Model:** Gemini 3 Flash\n\nMakes intelligent routing decisions in ~600ms")
    
    st.markdown("---")
    
    # Reset button
    if st.button("Reset Conversation", use_container_width=True):
        router.reset()
        st.session_state.messages = []
        st.rerun()

# Main chat interface
st.title("LLM Router Chatbot")
st.markdown('<div class="ai-routing-badge">PURE AI ROUTING - ZERO HARDCODED RULES</div>', unsafe_allow_html=True)
st.caption(f"Mode: **{st.session_state.mode.upper()}** | AI router analyzes every query with Gemini 3 Flash")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        if message["role"] == "assistant" and "metadata" in message:
            meta = message["metadata"]
            
            # Determine badge class
            if "gpt" in meta['model'].lower():
                badge_class = "openai-model"
            elif "gemini" in meta['model'].lower():
                badge_class = "google-model"
            else:
                badge_class = "openai-model"
            
            if "codex" in meta['model'].lower():
                badge_class = "code-model"
            elif "5.2" in meta['model']:
                badge_class = "reasoning-model"
            
            cache_indicator = "Cache " if meta['cache_hit'] else "AI Router "
            routing_info = ""
            if not meta['cache_hit']:
                routing_info = f" | Router: {meta['routing_time_ms']}ms"
            
            st.markdown(f"""
            <div style='font-size: 0.85em; color: #666; margin-top: 8px; padding: 8px; background: #f9fafb; border-radius: 6px;'>
                {cache_indicator}<strong>{meta['model']}</strong> 
                <span class='model-badge {badge_class}'>{meta['latency_ms']}ms</span>
                <br/>
                <em>{meta['reason']}</em> (confidence: {meta['confidence']:.2f}){routing_info}
            </div>
            """, unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("Ask me anything..."):
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("AI Router analyzing query..."):
            response, model_used, metadata = router.route_and_generate(
                prompt, 
                mode=st.session_state.mode
            )
        
        st.markdown(response)
        
        # Display metadata
        if "gpt" in model_used.lower():
            badge_class = "openai-model"
        elif "gemini" in model_used.lower():
            badge_class = "google-model"
        else:
            badge_class = "openai-model"
        
        if "codex" in model_used.lower():
            badge_class = "code-model"
        elif "5.2" in model_used:
            badge_class = "reasoning-model"
        
        cache_indicator = "Cache " if metadata['cache_hit'] else "AI Router "
        routing_info = ""
        if not metadata['cache_hit']:
            routing_info = f" | Router: {metadata['routing_time_ms']}ms"
        
        st.markdown(f"""
        <div style='font-size: 0.85em; color: #666; margin-top: 8px; padding: 8px; background: #f9fafb; border-radius: 6px;'>
            {cache_indicator}<strong>{model_used}</strong> 
            <span class='model-badge {badge_class}'>{metadata['latency_ms']}ms</span>
            <br/>
            <em>{metadata['reason']}</em> (confidence: {metadata['confidence']:.2f}){routing_info}
        </div>
        """, unsafe_allow_html=True)
    
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "metadata": metadata
    })

# Footer
st.markdown("---")
st.caption("The AI router (Gemini 3 Flash) analyzes every query and intelligently selects the optimal model. Zero hardcoded rules!")