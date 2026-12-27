""" The tools of Gemstone's own harness: what the model reads about them, and what runs (SPEC S1.6). """
from dataclasses import dataclass
from typing import ClassVar

from . import calculator, calendar, currency, stored, weather, web_search


@dataclass
class FunctionCalling:
    schemas: list[dict]
    implementations: dict

    DISABLED: ClassVar['FunctionCalling'] = None
    DEFAULT: ClassVar['FunctionCalling'] = None


class FunctionSchema(dict):
    def __init__(self, name: str, description: str, parameters: dict, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.update({
            "name": name,
            "description": description,
            "parameters": parameters
        })

    @property
    def name(self) -> str:
        return self['name']

    @name.setter
    def name(self, value: str):
        self['name'] = value

    @property
    def description(self) -> str:
        return self['description']

    @description.setter
    def description(self, value: str):
        self['description'] = value

    @property
    def parameters(self) -> dict:
        return self['parameters']


FunctionCalling.DISABLED = FunctionCalling(schemas=[], implementations={})
FunctionCalling.DEFAULT = FunctionCalling(
    schemas=[
        FunctionSchema(
            name="get_weather",
            description="Get current weather information for a location",
            parameters={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Place name in English"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"]
                    }
                },
                "required": ["location"]
            }
        ),
        FunctionSchema(
            name="get_weather_forecast",
            description="Get weather forecast for a location",
            parameters={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Place name in English"
                    },
                    "days": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 15
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"]
                    }
                },
                "required": ["location"]
            }
        ),
        FunctionSchema(
            name="get_calendar_events",
            description="Get calendar events (holidays and special observances) for a specific date",
            parameters={
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "YYYY-MM-DD"
                    },
                    "country": {
                        "type": "string",
                        "description": "ISO country code, e.g. KR",
                        "default": "US"
                    }
                },
                "required": ["date"]
            }
        ),
        FunctionSchema(
            name="get_upcoming_holidays",
            description="Get upcoming holidays within the specified number of days",
            parameters={
                "type": "object",
                "properties": {
                    "country": {
                        "type": "string",
                        "description": "ISO country code, e.g. KR",
                        "default": "US"
                    },
                    "days": {
                        "type": "integer",
                        "default": 30,
                        "minimum": 1,
                        "maximum": 365
                    }
                },
                "required": []
            }
        ),
        FunctionSchema(
            name="get_exchange_rate",
            description="Get exchange rate and convert currency amount",
            parameters={
                "type": "object",
                "properties": {
                    "from_currency": {
                        "type": "string",
                        "description": "Currency code, e.g. USD"
                    },
                    "to_currency": {
                        "type": "string",
                        "description": "Currency code, e.g. KRW"
                    },
                    "amount": {
                        "type": "number",
                        "default": 1.0,
                        "minimum": 0.01
                    }
                },
                "required": ["from_currency", "to_currency"]
            }
        ),
        FunctionSchema(
            name="calculate",
            description="Perform mathematical calculations",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string"
                    }
                },
                "required": ["expression"]
            }
        ),
        FunctionSchema(
            name="search_web",
            description="Search the web",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string"
                    },
                    "max_results": {
                        "type": "integer",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 50
                    },
                    "engine": {
                        "type": "string",
                        "enum": ["google", "bing", "duckduckgo"],
                        "default": "google"
                    }
                },
                "required": ["query"]
            }
        ),
        FunctionSchema(
            name="search_website",
            description="Search within one website",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string"
                    },
                    "site_url": {
                        "type": "string",
                        "description": "Domain, e.g. docs.python.org"
                    },
                    "max_results": {
                        "type": "integer",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 50
                    }
                },
                "required": ["query"]
            }
        ),
        FunctionSchema(
            name="fetch_webpage",
            description="Fetch and parse content from a specific webpage URL",
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string"
                    },
                    "extract_text": {
                        "type": "boolean",
                        "default": True
                    }
                },
                "required": ["url"]
            }
        ),
        FunctionSchema(
            name="get_cache_data",
            description="Get the result of a previous tool call from the session cache",
            parameters={
                "type": "object",
                "properties": {
                    "tool_call_cache_id": {
                        "type": "string",
                        "description": "The ID in <cached_result:ID>"
                    }
                },
                "required": ["tool_call_cache_id"]
            }
        )
    ],

    implementations=dict(
        get_weather=weather.get_weather,
        get_weather_forecast=weather.get_weather_forecast,
        get_calendar_events=calendar.get_calendar_events,
        get_upcoming_holidays=calendar.get_upcoming_holidays,
        get_exchange_rate=currency.get_exchange_rate,
        calculate=calculator.calculate,
        search_web=web_search.search_web,
        search_website=web_search.search_website,
        fetch_webpage=web_search.fetch_webpage,
        get_cache_data=stored.get_cache_data
    )
)
