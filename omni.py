# coding: utf-8

# Author: Du Mingzhe (mingzhe@nus.edu.sg)
# Date: 2025-08-20


import os
import io
import base64
from enum import Enum
from dotenv import load_dotenv
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, List, Union, BinaryIO

import openai
import anthropic
import google.generativeai as genai


load_dotenv()


class LLMProvider(Enum):
    OPENAI = "openai"
    CLAUDE = "claude"
    GEMINI = "gemini"

class BaseLLMProvider(ABC):
    @abstractmethod
    def inference(self, doc_path: str, prompt: str, **kwargs) -> str:
        pass
    
    def _read_document(self, doc_path: str) -> str:
        """Read document content from file object based on file type"""
        with open(doc_path, "rb") as file:
            base64_pdf = base64.b64encode(file.read()).decode('utf-8')
        return base64_pdf
    
    
class OpenAIProvider(BaseLLMProvider):
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4-turbo"):
        try:
            self.client = openai.OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
            self.model = model
        except ImportError:
            raise ImportError("OpenAI package not found. Install with: pip install openai")
        
    def inference(self, doc_path: str, prompt: str, **kwargs) -> str:
        doc_content = self._read_document(doc_path)
        combined_prompt = f"Document Content:\n{doc_content}\n\nQuestion: {prompt}"
        
        response = self.client.responses.create(
            model="gpt-5",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_file",
                            "filename": "document.pdf",
                            "file_data": f"data:application/pdf;base64,{doc_content}",
                        },
                        {
                            "type": "input_text",
                            "text": combined_prompt,
                        },
                    ],
                },
            ]
        )

        return response.output_text

class GeminiProvider(BaseLLMProvider):
    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-1.5-pro"):
        try:
            
            genai.configure(api_key=api_key or os.getenv("GOOGLE_API_KEY"))
            self.model = genai.GenerativeModel(model)
        except ImportError:
            raise ImportError("Google GenerativeAI package not found. Install with: pip install google-generativeai")
    
    def inference(self, doc_path: str, prompt: str, **kwargs) -> str:
        uploaded_file = genai.upload_file(path=doc_path)
        content = [uploaded_file, prompt]
        response = self.model.generate_content(content, **kwargs)
        return response.text
        
class ClaudeProvider(BaseLLMProvider):
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022"):
        try:
            self.client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
            self.model = model
        except ImportError:
            raise ImportError("Anthropic package not found. Install with: pip install anthropic")
    
    def inference(self, doc_path: str, prompt: str, **kwargs) -> str:
        doc_content = self._read_document(doc_path)
        combined_prompt = f"Document Content:\n{doc_content}\n\nQuestion: {prompt}"
        response = self.client.messages.create(
            model=self.model,
            max_tokens=4000,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": doc_content
                            }
                        },
                        {
                            "type": "text",
                            "text": combined_prompt
                        }
                    ]
                }
            ],
            **kwargs
        )
        return response.content[0].text
        
        
if __name__ == "__main__":
    # llm = ClaudeProvider(model="claude-3-5-sonnet-20241022")
    # print(llm.inference(doc_path="/Users/mingzhe/Projects/Cisco_UC3/converted_docs/V2-CR1-expect_pass.pdf", prompt="What is the start time of the change?"))
    
    # llm = OpenAIProvider(model="gpt-5")
    # print(llm.inference(doc_path="/Users/mingzhe/Projects/Cisco_UC3/converted_docs/V2-CR1-expect_pass.pdf", prompt="What is the start time of the change?"))
    
    # llm = GeminiProvider(model="gemini-1.5-pro")
    # print(llm.inference(doc_path="/Users/mingzhe/Projects/Cisco_UC3/converted_docs/V2-CR1-expect_pass.pdf", prompt="What is the start time of the change?"))