
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum
from collections import Counter


class SqlOutputTemplate(BaseModel):
    sql_query: str = Field(description="SQL query generated for the user's request")
    actual_answer: str = Field(description="The actual answer retrieved from executing the query")
