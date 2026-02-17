import json
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel

load_dotenv()

import ai
from tools.query_tools import DataQueryTools


class AIHelper:
    """
    AIHelper that uses proper LangChain tool calling with ToolMessages.
    The LLM decides which tools to call and processes the results.
    """

    def __init__(self):
        """Initialize AI agent and data query tools."""
        self.ai_agent = ai.AI()
        self.data_tools = DataQueryTools()

        self.tool_llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model="llama-3.3-70b-versatile",  # Tool-capable model
            temperature=0.1
        )

        # Get tools and bind them to the tool-capable LLM
        self.tools = self.data_tools.get_tools()
        self.llm_with_tools = self.tool_llm.bind_tools(self.tools)

        # Create a tool name -> function mapping for execution
        self.tool_map = {
            "list_tables": self.data_tools._list_tables,
            "get_schema": self.data_tools._get_schema,
            "get_sample_data": self.data_tools._get_sample_data,
            "execute_query": self.data_tools._execute_query,
        }

    def _execute_tool_calls(self, ai_message: AIMessage) -> list:
        """
        Execute tool calls from an AI message and return ToolMessages.

        Args:
            ai_message: AI message containing tool_calls

        Returns:
            List of ToolMessage objects with results
        """
        tool_messages = []

        for tool_call in ai_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call.get("args", {})
            tool_id = tool_call["id"]

            # Get the tool function
            tool_func = self.tool_map.get(tool_name)

            if tool_func:
                try:
                    # Execute based on tool type
                    if tool_name == "list_tables":
                        # No arguments needed
                        result = tool_func()
                    elif tool_name in ["get_schema", "get_sample_data"]:
                        # Requires table_name
                        table_name = tool_args.get("table_name", "")
                        result = tool_func(table_name)
                    elif tool_name == "execute_query":
                        # Requires query_code
                        query_code = tool_args.get("query_code", "")
                        result = tool_func(query_code)
                    else:
                        result = json.dumps({"error": f"Unknown tool: {tool_name}"})
                except Exception as e:
                    result = json.dumps({"error": str(e), "error_type": type(e).__name__})
            else:
                result = json.dumps({"error": f"Unknown tool: {tool_name}"})

            # Create ToolMessage with the result
            tool_messages.append(
                ToolMessage(
                    content=result,
                    tool_call_id=tool_id,
                    name=tool_name
                )
            )

        return tool_messages

    def _run_tool_calling_loop(self, messages: list, max_iterations: int = 5) -> list:
        """
        Run the tool calling loop until the LLM stops calling tools.

        Args:
            messages: Conversation messages
            max_iterations: Maximum number of tool calling iterations

        Returns:
            Updated messages list
        """
        for _ in range(max_iterations):
            # Get LLM response with tools
            response = self.llm_with_tools.invoke(messages)
            messages.append(response)

            # Check if there are tool calls
            if not response.tool_calls:
                break

            # Execute tool calls and add results
            tool_messages = self._execute_tool_calls(response)
            messages.extend(tool_messages)

        return messages

    def generate_response_with_template(self, template: BaseModel, **kwargs):
        """
        Generate response using proper tool calling.

        Args:
            template: Pydantic model for structured output
            **kwargs: Must include 'user_query'

        Returns:
            AI response with actual query results
        """
        user_query = kwargs.get('user_query', '')

        # System message that instructs the LLM to use tools
        system_prompt = """You are a data analyst assistant that answers questions using data from tables.

                            You have access to the following tools:
                            - list_tables: List all available tables with row/column counts
                            - get_schema: Get schema for a specific table (columns, types, nulls)
                            - get_sample_data: Get sample rows from a table
                            - execute_query: Execute pandas queries on the data

                            WORKFLOW:
                            1. First, use list_tables to see what data is available
                            2. Use get_schema and get_sample_data for relevant tables
                            3. Use execute_query to run a pandas query and get actual results
                            4. Based on the results, provide the final answer

                            For execute_query, use pandas syntax. Available dataframes:
                            - customers (can join with orders on CustomerID)
                            - orders
                            - employee_performance
                            - students_records
                            - hospital_patients

                            IMPORTANT RULES FOR QUERIES:
                            - Always return a DataFrame with ALL columns the user asked for
                            - Use .reset_index() after groupby to preserve all columns
                            - Never return just a Series - always include all relevant columns
                            - Example: pd.merge(customers, orders, on='CustomerID').groupby(['CustomerName', 'Region'])['Quantity'].sum().reset_index()

                            Example pandas queries:
                            - customers[customers['Age'] > 30]
                            - pd.merge(customers, orders, on='CustomerID').groupby(['CustomerName', 'Region'])['Quantity'].sum().reset_index()
                            - employee_performance[employee_performance['Department'] == 'Sales']

                            Always execute a query to get real data before answering."""

        # Build initial messages
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_query)
        ]

        # Run tool calling loop - LLM decides which tools to call
        messages = self._run_tool_calling_loop(messages)

        # Extract results from the conversation
        actual_answer_text = ""

        # Find the executed query and its result from tool messages
        for msg in messages:
            if isinstance(msg, ToolMessage) and msg.name == "execute_query":
                try:
                    result = json.loads(msg.content)
                    if result.get("success"):
                        actual_result = result.get("result", "")
                        if isinstance(actual_result, list):
                            if len(actual_result) > 0:
                                actual_answer_text = '\n'.join([str(row) for row in actual_result])
                            else:
                                actual_answer_text = "No results found"
                        elif isinstance(actual_result, dict):
                            actual_answer_text = '\n'.join([f"{k}: {v}" for k, v in actual_result.items()])
                        else:
                            actual_answer_text = str(actual_result)
                    else:
                        actual_answer_text = f"Query error: {result.get('error', 'Unknown error')}"
                except Exception as e:
                    actual_answer_text = f"Error parsing result: {str(e)}"

        # If no query was executed, use last AI message content
        if not actual_answer_text and messages:
            last_ai = [m for m in messages if isinstance(m, AIMessage)]
            if last_ai:
                actual_answer_text = last_ai[-1].content or "No data retrieved"

        # Generate SQL query directly from user query
        sql_query = ""
        sql_messages = [
            SystemMessage(content="Convert this natural language query to SQL. Respond with ONLY the SQL query, no explanations."),
            HumanMessage(content=user_query)
        ]
        sql_response = self.ai_agent.llm.invoke(sql_messages)
        sql_query = sql_response.content.strip()

        # Clean up SQL
        if '```' in sql_query:
            lines = sql_query.split('\n')
            sql_query = '\n'.join([l for l in lines if l and not l.startswith('```')]).strip()

        # Format final response with template
        final_messages = [
            SystemMessage(content=f"""Format this as JSON:
                                    - sql_query: "{sql_query}"
                                    - actual_answer: "{actual_answer_text}"

                                    Respond in the exact JSON format requested."""),
            HumanMessage(content=f"User query: {user_query}")
        ]

        final_response = self.ai_agent.next(final_messages, step_name="final", template=template)

        return final_response
