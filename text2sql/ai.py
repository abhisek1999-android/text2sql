"""
AI Module - Simplified interface for language models with tool support
"""

import json
import logging
import os
from typing import List, Optional, Union

import backoff
import openai
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    messages_to_dict,
)
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate

# Type hint for messages
Message = Union[AIMessage, HumanMessage, SystemMessage]

# Setup
logger = logging.getLogger(__name__)
load_dotenv()


class AI:
    """
    AI interface for Groq language models with tool calling support.

    Simple wrapper for LangChain ChatGroq with added functionality for:
    - Structured output via Pydantic templates
    - Tool calling and execution
    - Conversation management
    """

    def __init__(self, temperature=0.1, streaming=False):
        """
        Initialize AI with Groq model.

        Args:
            temperature: Controls randomness (0.0-1.0)
            streaming: Enable streaming output
        """
        self.temperature = temperature
        self.streaming = streaming
        self.model_name = "llama-3.3-70b-versatile"
        self.access_token = os.getenv("GROQ_API_KEY")

        # Suppress noisy logs
        logging.getLogger("httpx").setLevel(logging.WARNING)

        self.llm = self._create_chat_model()

    def next(
        self,
        messages: List[Message],
        prompt: Optional[str] = None,
        *,
        step_name: str,
        template=None,
    ) -> List[Message]:
        """
        Advance conversation by getting LLM response.

        Args:
            messages: Conversation history
            prompt: Optional new user message
            step_name: Name for logging
            template: Optional Pydantic model for structured output

        Returns:
            Updated message list with AI response
        """
        # Add new user message if provided
        if prompt:
            messages.append(HumanMessage(content=prompt))

        logger.debug("Creating chat completion")

        # Get response
        response = self.backoff_inference(messages, template)

        # Add to conversation
        messages.append(response)
        logger.debug("Chat completion finished")

        return messages

    @backoff.on_exception(backoff.expo, openai.RateLimitError, max_tries=7, max_time=45)
    def backoff_inference(self, messages: List[Message], template=None):
        """
        Invoke LLM with exponential backoff for rate limits.

        Args:
            messages: Conversation history
            template: Optional Pydantic model for structured output

        Returns:
            AI response message
        """
        if template:
            # Use structured output with Pydantic template
            parser = PydanticOutputParser(pydantic_object=template)

            prompt_template = """Answer the user query carefully.
            You must respond ONLY with a JSON object in the requested format, enclosed within ```json and ```.
            Do not include any additional text, explanations, or content outside the JSON.

            {format_instructions}

            {query}
            """

            # Format messages as query
            formatted_query = "\n\n".join([f"{m.type}: {m.content}" for m in messages])

            # Create prompt with format instructions
            prompt = PromptTemplate(
                template=prompt_template,
                input_variables=["query"],
                partial_variables={
                    "format_instructions": parser.get_format_instructions()
                },
            )

            # Chain and invoke
            chain = prompt | self.llm
            return chain.invoke({"query": formatted_query})
        else:
            # Regular invocation without template
            return self.llm.invoke(messages)

    @staticmethod
    def serialize_messages(messages: List[Message]) -> str:
        """Serialize messages to JSON string."""
        return json.dumps(messages_to_dict(messages))

    def _create_chat_model(self) -> BaseChatModel:
        """Create ChatGroq model instance."""
        return ChatGroq(
            groq_api_key=self.access_token,
            model=self.model_name,
            callbacks=[StreamingStdOutCallbackHandler()],
            temperature=self.temperature,
            streaming=self.streaming
        )


# Convenience function
def serialize_messages(messages: List[Message]) -> str:
    """Serialize messages to JSON string."""
    return AI.serialize_messages(messages)
