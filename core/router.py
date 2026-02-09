import time
import json
from typing import Tuple, Dict, List
from config.models import MODELS, ModelName, ROUTER_MODEL
from config.routing_rules import (
    ROUTER_SYSTEM_PROMPT, 
    ROUTER_PROMPT_TEMPLATE,
    MODE_INSTRUCTIONS
)
from core.llm_clients import LLMClient
from core.cache_manager import SemanticCache
from core.conversation_manager import ConversationManager

class LLMRouter:
    """
    Pure LLM-based routing orchestrator:
    Layer 0: Semantic cache (embedding similarity)
    Layer 1: LLM-based routing decision (Gemini 3 Flash)
    Layer 2: Execute on selected model
    
    NO predefined rules - all routing decisions made by LLM
    """
    
    def __init__(self):
        self.llm_client = LLMClient()
        self.cache = SemanticCache(similarity_threshold=0.95)
        self.conversation = ConversationManager(max_messages=10)
        self.routing_stats = {
            "cache_hits": 0,
            "llm_routing": 0
        }
    
    def route_and_generate(
        self, 
        query: str, 
        mode: str = "smart"
    ) -> Tuple[str, str, Dict]:
        """
        Main routing and generation pipeline - PURE LLM BASED
        Returns: (response, model_used, metadata)
        """
        start_time = time.time()
        metadata = {
            "routing_layer": None,
            "model": None,
            "confidence": 0.0,
            "reason": "",
            "latency_ms": 0,
            "cache_hit": False,
            "routing_time_ms": 0
        }
        
        # LAYER 0: Check semantic cache
        query_embedding = self.llm_client.get_embedding(query)
        cache_result = self.cache.search(query_embedding)
        
        if cache_result:
            response, model, similarity = cache_result
            metadata.update({
                "routing_layer": "cache",
                "model": model,
                "confidence": similarity,
                "reason": f"Cache hit (similarity: {similarity:.3f})",
                "latency_ms": int((time.time() - start_time) * 1000),
                "cache_hit": True,
                "routing_time_ms": 0
            })
            self.routing_stats["cache_hits"] += 1
            self.conversation.add_message("user", query)
            self.conversation.add_message("assistant", response, model)
            return response, model, metadata
        
        # LAYER 1: LLM-based routing (Gemini 3 Flash)
        routing_start = time.time()
        model_name, confidence, reason = self._llm_based_routing(query, mode)
        routing_time = int((time.time() - routing_start) * 1000)
        
        metadata.update({
            "routing_layer": "llm",
            "model": model_name,
            "confidence": confidence,
            "reason": reason,
            "routing_time_ms": routing_time
        })
        self.routing_stats["llm_routing"] += 1
        
        # LAYER 2: Generate response using selected model
        response = self._generate_response(query, model_name)
        
        # Cache the result
        self.cache.add(query, query_embedding, response, model_name)
        
        # Update conversation history
        self.conversation.add_message("user", query)
        self.conversation.add_message("assistant", response, model_name)
        
        metadata["latency_ms"] = int((time.time() - start_time) * 1000)
        
        return response, model_name, metadata
    
    def _llm_based_routing(self, query: str, mode: str) -> Tuple[str, float, str]:
        """
        Pure LLM-based routing - NO predefined rules
        Uses Gemini 3 Flash to analyze query and select model
        """
        # Get conversation context
        context_str = self.conversation.get_context_string(last_n=3)
        
        # Get mode-specific instructions
        mode_instruction = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["smart"])
        
        # Build routing prompt
        prompt = ROUTER_PROMPT_TEMPLATE.format(
            query=query,
            context=context_str,
            mode=mode.upper(),
            mode_instruction=mode_instruction
        )
        
        messages = [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]
        
        try:
            # Call routing LLM (Gemini 3 Flash)
            response = self.llm_client.generate(
                provider=ROUTER_MODEL.provider,
                model=ROUTER_MODEL.api_name,
                messages=messages,
                temperature=0.1,
                max_tokens=500
            )
            
            # Parse JSON response
            # Clean response (remove markdown if present)
            clean_response = response.strip()
            if clean_response.startswith("```json"):
                clean_response = clean_response[7:]
            if clean_response.startswith("```"):
                clean_response = clean_response[3:]
            if clean_response.endswith("```"):
                clean_response = clean_response[:-3]
            clean_response = clean_response.strip()
            
            result = json.loads(clean_response)
            
            model = result.get("model", "gemini-3-flash")
            confidence = result.get("confidence", 0.7)
            reason = result.get("reason", "LLM routing decision")
            
            # Validate model exists
            valid_models = [m.value for m in ModelName]
            if model not in valid_models:
                # Fallback to Gemini 3 Flash if invalid
                model = "gemini-3-flash"
                reason = f"Invalid model selected, using fallback: {reason}"
            
            return model, confidence, reason
            
        except Exception as e:
            # Fallback to fast model if routing fails
            return "gemini-3-flash", 0.5, f"Routing error, using fallback: {str(e)}"
    
    def _generate_response(self, query: str, model_name: str) -> str:
        """Generate response using selected model"""
        # Get model config
        model_enum = ModelName(model_name)
        config = MODELS[model_enum]
        
        # Build messages with conversation context
        messages = self.conversation.get_context(last_n=5)
        messages.append({"role": "user", "content": query})
        
        # Generate response
        response = self.llm_client.generate(
            provider=config.provider,
            model=config.api_name,
            messages=messages,
            temperature=config.temperature,
            max_tokens=config.max_tokens
        )
        
        return response
    
    def get_stats(self) -> Dict:
        """Get routing and cache statistics"""
        cache_stats = self.cache.get_stats()
        return {
            **cache_stats,
            "routing_stats": self.routing_stats,
            "conversation_length": len(self.conversation.messages)
        }
    
    def reset(self):
        """Reset conversation and cache"""
        self.conversation.clear()
        self.cache.clear()
        self.routing_stats = {
            "cache_hits": 0,
            "llm_routing": 0
        }