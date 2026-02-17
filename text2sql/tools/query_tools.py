from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
import pandas as pd
from pathlib import Path
from typing import Dict, Optional
import json


# Define input schemas for tools
class EmptyInput(BaseModel):
    """Input for tools that don't require parameters."""
    pass


class TableNameInput(BaseModel):
    """Input schema for table-related tools."""
    table_name: str = Field(description="Name of the table (e.g., 'customers', 'orders', 'employee_performance', 'students_records', 'hospital_patients')")


class QueryInput(BaseModel):
    """Input schema for query execution."""
    query_code: str = Field(description="Valid Python pandas code to execute")


class DataQueryTools:
    """Tools for querying Excel data files using LangChain."""

    def __init__(self, data_path: Optional[str] = None):
        if data_path is None:
            tools_dir = Path(__file__).resolve().parent
            self.data_path = tools_dir.parent.parent / "data"
        else:
            self.data_path = Path(data_path)

        self.dataframes: Dict[str, pd.DataFrame] = {}
        self._load_data()

        # Create tools with proper schemas
        self.list_tables_tool = self._create_list_tables_tool()
        self.get_schema_tool = self._create_get_schema_tool()
        self.get_sample_data_tool = self._create_get_sample_data_tool()
        self.execute_query_tool = self._create_execute_query_tool()

    def _load_data(self):
        """Load all Excel files from the data directory into pandas DataFrames."""
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path does not exist: {self.data_path}")

        file_mapping = {
            'customers.xlsx': 'customers',
            'orders.xlsx': 'orders',
            'employee_performance.xlsx': 'employee_performance',
            'students_records.xlsx': 'students_records',
            'hospital_patients.xlsx': 'hospital_patients'
        }

        for file_name, table_name in file_mapping.items():
            file_path = self.data_path / file_name
            if file_path.exists():
                try:
                    self.dataframes[table_name] = pd.read_excel(file_path, engine="openpyxl")
                except Exception as e:
                    print(f"Error loading {file_name}: {e}")
            else:
                print(f"Warning: {file_name} not found in {self.data_path}")

    def _list_tables(self) -> str:
        """List all available tables with row counts."""
        tables_info = {}
        for table_name, df in self.dataframes.items():
            tables_info[table_name] = {
                "rows": len(df),
                "columns": len(df.columns)
            }
        return json.dumps(tables_info, indent=2)

    def _get_schema(self, table_name: str) -> str:
        """Get the schema for a specific table."""
        if table_name not in self.dataframes:
            return json.dumps({
                "error": f"Table '{table_name}' not found. Available tables: {list(self.dataframes.keys())}"
            })

        df = self.dataframes[table_name]
        schema_info = {
            "table_name": table_name,
            "columns": [
                {
                    "name": col,
                    "dtype": str(df[col].dtype),
                    "non_null_count": int(df[col].count()),
                    "null_count": int(df[col].isnull().sum())
                }
                for col in df.columns
            ]
        }
        return json.dumps(schema_info, indent=2)

    def _get_sample_data(self, table_name: str) -> str:
        """Get sample rows from a specific table."""
        if table_name not in self.dataframes:
            return json.dumps({
                "error": f"Table '{table_name}' not found. Available tables: {list(self.dataframes.keys())}"
            })

        df = self.dataframes[table_name]
        sample_data = df.head(5).to_dict(orient='records')

        return json.dumps({
            "table_name": table_name,
            "sample_rows": sample_data
        }, indent=2, default=str)

    def _execute_query(self, query_code: str) -> str:
        """Execute a pandas query on the loaded dataframes."""
        try:
            local_vars = {
                'pd': pd,
                'customers': self.dataframes.get('customers'),
                'orders': self.dataframes.get('orders'),
                'employee_performance': self.dataframes.get('employee_performance'),
                'students_records': self.dataframes.get('students_records'),
                'hospital_patients': self.dataframes.get('hospital_patients')
            }

            if '```' in query_code:
                lines = query_code.split('\n')
                query_code = '\n'.join([l for l in lines if l and not l.startswith('```')])

            if '\n' not in query_code.strip() and not query_code.strip().startswith('#'):
                result = eval(query_code, {"__builtins__": {}}, local_vars)
            else:
                exec_code = query_code.strip()
                lines = exec_code.split('\n')
                last_line = lines[-1].strip()

                if last_line and not any(last_line.startswith(kw) for kw in ['print', 'import', '#']):
                    if '=' not in last_line or last_line.count('=') == last_line.count('=='):
                        lines[-1] = f'__result__ = {last_line}'
                        exec_code = '\n'.join(lines)
                    else:
                        var_name = last_line.split('=')[0].strip()
                        exec_code = exec_code + f'\n__result__ = {var_name}'
                else:
                    exec_code = exec_code + '\n__result__ = None'

                exec(exec_code, {"__builtins__": {}, "pd": pd}, local_vars)
                result = local_vars.get('__result__')

            if isinstance(result, pd.DataFrame):
                return json.dumps({
                    "success": True,
                    "result": result.to_dict(orient='records'),
                    "row_count": len(result)
                }, indent=2, default=str)
            elif isinstance(result, pd.Series):
                return json.dumps({
                    "success": True,
                    "result": result.to_dict(),
                    "length": len(result)
                }, indent=2, default=str)
            else:
                return json.dumps({
                    "success": True,
                    "result": str(result)
                }, indent=2)

        except Exception as e:
            return json.dumps({
                "success": False,
                "error": str(e),
                "error_type": type(e).__name__
            }, indent=2)

    def _create_list_tables_tool(self):
        return StructuredTool.from_function(
            func=self._list_tables,
            name="list_tables",
            description="Lists all available tables (Excel files) with their row and column counts. Use this first to see what data is available. No input required.",
            args_schema=EmptyInput
        )

    def _create_get_schema_tool(self):
        return StructuredTool.from_function(
            func=self._get_schema,
            name="get_schema",
            description="Get the schema (column names, data types, null counts) for a specific table.",
            args_schema=TableNameInput
        )

    def _create_get_sample_data_tool(self):
        return StructuredTool.from_function(
            func=self._get_sample_data,
            name="get_sample_data",
            description="Get sample rows from a specific table to understand the data structure.",
            args_schema=TableNameInput
        )

    def _create_execute_query_tool(self):
        return StructuredTool.from_function(
            func=self._execute_query,
            name="execute_query",
            description=(
                "Execute a pandas query on the loaded dataframes. "
                "Available dataframes: customers, orders, employee_performance, students_records, hospital_patients. "
                "Example: \"customers[customers['Age'] > 30]\" or \"pd.merge(customers, orders, on='CustomerID')\""
            ),
            args_schema=QueryInput
        )

    def get_tools(self):
        """Return list of all available tools."""
        return [
            self.list_tables_tool,
            self.get_schema_tool,
            self.get_sample_data_tool,
            self.execute_query_tool
        ]
