
import ai_helper
from template.sql_output_template import SqlOutputTemplate
import json
import re


def extract_and_display_results(response):
    """
    Extract and display results from the AI response in a formatted way.

    Args:
        response: AI response (list of messages or single message)
    """
    # Get the final message content
    if isinstance(response, list):
        content = response[-1].content
    else:
        content = str(response)

    try:
        # Extract JSON from markdown code blocks if present
        if '```json' in content:
            json_match = re.search(r'```json\s*(\{.*?\})\s*```', content, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                json_str = content
        elif '```' in content:
            json_match = re.search(r'```\s*(\{.*?\})\s*```', content, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                json_str = content
        else:
            json_str = content

        data = json.loads(json_str)
        sql_query = data.get('sql_query', 'N/A')
        actual_answer = data.get('actual_answer', 'N/A')

        print("\nRESPONSE GENERATED :)")
        print("-"*70)
        print(f"\nSQL QUERY: {sql_query}")
        print("-"*70)
        print("ACTUAL ANSWER ↓")
        print("-"*70)

        if actual_answer and actual_answer != 'N/A':
            # Try to parse as list of dicts or single dict
            if actual_answer.startswith('[{') or actual_answer.startswith("{'"):
                try:
                    import ast
                    parsed = ast.literal_eval(actual_answer)
                    if isinstance(parsed, list):
                        for i, row_dict in enumerate(parsed, 1):
                            if isinstance(row_dict, dict):
                                print(f"\nRow {i}:")
                                for key, value in row_dict.items():
                                    print(f"  {key}: {value}")
                            else:
                                print(f"\nRow {i}: {row_dict}")
                    elif isinstance(parsed, dict):
                        print("\nRow 1:")
                        for key, value in parsed.items():
                            print(f"  {key}: {value}")
                    else:
                        print(actual_answer)
                except:
                    # Fallback: split by newlines for row-by-row format
                    rows = actual_answer.split('\n')
                    for i, row in enumerate(rows, 1):
                        if row.strip():
                            print(f"  {row.strip()}")
            else:
                print(actual_answer)
        else:
            print("No results")

        print("\n")

        return {
            'sql_query': sql_query,
            'actual_answer': actual_answer
        }

    except json.JSONDecodeError as e:
        print(f"\n[ERROR] Failed to parse JSON: {e}")
        print("\nRaw response:")
        print(content)
        return None
    except Exception as e:
        print(f"\n[ERROR] {e}")
        print("\nRaw response:")
        print(content)
        return None


print("-"*70)
print("TEXT2SQL - AI with Tool Calling")
print("-"*70)

# Initialize AI helper (includes data tools)
print("\nInitializing AI helper...")
helper = ai_helper.AIHelper()


while(input("\nPress Enter to continue or type 'exit' to quit: ").strip().lower() != 'exit'):
    query = input("\nEnter your query: ").strip()
    print(f"Query: {query}\n")
    print("Processing (AI will call tools to get actual data)...")

    response = helper.generate_response_with_template(
        template=SqlOutputTemplate,
        user_query=query
    )
    extract_and_display_results(response)

if __name__ == "__main__":
    pass
