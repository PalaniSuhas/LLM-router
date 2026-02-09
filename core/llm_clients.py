import os
from typing import Dict, Any, List, Optional
from openai import OpenAI
from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential
from dotenv import load_dotenv
import json

load_dotenv()

class LLMClient:
    """Unified interface for OpenAI and Google models with latest APIs"""
    
    def __init__(self):
        # Initialize OpenAI with minimal config
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        try:
            # Fixed initialization - remove problematic parameters
            self.openai_client = OpenAI(
                api_key=api_key,
                timeout=30.0,
                max_retries=2,
                # Removed http_client parameter that was causing issues
            )
        except Exception as e:
            print(f"Error initializing OpenAI client: {e}")
            raise
        
        # Initialize Google GenAI
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables")
        
        try:
            self.google_client = genai.Client(api_key=google_api_key)
        except Exception as e:
            print(f"Error initializing Google client: {e}")
            raise
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def generate_openai(
        self, 
        model: str, 
        messages: List[Dict[str, str]], 
        temperature: float = 0.7,
        max_tokens: int = 2048
    ) -> str:
        """Call OpenAI API"""
        try:
            response = self.openai_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"OpenAI API error: {str(e)}")
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def generate_google(
        self, 
        model: str, 
        messages: List[Dict[str, str]], 
        temperature: float = 0.7,
        max_tokens: int = 2048
    ) -> str:
        """Call Google GenAI API (new SDK)"""
        try:
            # Convert messages to Google format
            contents = []
            
            for msg in messages:
                role = "user" if msg["role"] in ["user", "system"] else "model"
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part(text=msg["content"])]
                    )
                )
            
            # Generate with new SDK
            response = self.google_client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                )
            )
            
            return response.text
            
        except Exception as e:
            raise Exception(f"Google API error: {str(e)}")
    
    def generate(
        self, 
        provider: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048
    ) -> str:
        """Unified generation method"""
        if provider == "openai":
            return self.generate_openai(model, messages, temperature, max_tokens)
        elif provider == "google":
            return self.generate_google(model, messages, temperature, max_tokens)
        else:
            raise ValueError(f"Unknown provider: {provider}")
    
    def get_embedding(self, text: str) -> List[float]:
        """Get text embedding for semantic caching"""
        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            raise Exception(f"Embedding error: {str(e)}")