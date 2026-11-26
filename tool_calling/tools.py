from langchain_core.tools import tool
from langsmith import traceable

# Mock user database
_USERS = {
    "101": {"name": "John", "age": 25},
    "102": {"name": "Alice", "age": 30},
}


# Order matters: @tool on top, @traceable directly on the function.
# @traceable keeps the signature and docstring, so @tool still builds the
# schema correctly. It is a no-op when tracing is disabled.


@tool
@traceable(name="add_numbers_fn", run_type="tool", tags=["math"])
def add_numbers(a: int, b: int) -> int:
    """Add two integers and return their sum.

    Use this for any addition request instead of doing the math yourself.

    Args:
        a: The first integer.
        b: The second integer.
    """
    return a + b


@tool
@traceable(name="get_weather_fn", run_type="tool", tags=["weather", "external-api"])
def get_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: City name in plain English, e.g. 'Dhaka' or 'London'.
    """
    # Mock weather API
    return f"Weather in {city}: Sunny, 30°C"


@tool
@traceable(name="get_user_info_fn", run_type="tool", tags=["users", "database"])
def get_user_info(user_id: str) -> dict | str:
    """Look up a user's profile (name and age) by their numeric user ID.

    Args:
        user_id: The user's ID as a string, e.g. '101'.
    """
    user = _USERS.get(str(user_id).strip())
    if user is None:
        return (
            f"No user found with ID '{user_id}'. "
            "Tell the user the ID does not exist; do not guess."
        )
    return user