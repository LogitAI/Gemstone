from datetime import datetime
from typing import Iterable


def clean_text(problematic_text: str) -> str:
    """ Clear non-UTF8 characters (such as emojis) to avoid UnicodeEncodeError """
    try:
        clean = problematic_text.encode('utf-8', 'surrogatepass').decode('utf-8', 'ignore')
        clean.encode('utf-8')
        return clean
    except UnicodeDecodeError:  # Safe fallback for surrogate pairs
        return "".join(char for char in problematic_text if ord(char) < 0xD800 or ord(char) > 0xDFFF)
    except Exception:  # Non-string input handling
        return problematic_text


def time_prefix(now: datetime | None = None) -> str:
    """ The user's time, to the minute, with its distance from UTC. Every conversation reads it, so it is short. """
    now = (now or datetime.now()).astimezone()
    offset = now.strftime("%z")
    day = now.strftime("%a").upper()
    return f"The user's local time is {now:%Y-%m-%d %H:%M} {day} ({now.tzname()}, UTC{offset[:3]}:{offset[3:5]}). "


class ChatHistory(list):
    """ Chat history class """
    def __init__(self, *args, time_prefix: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.time_prefix = time_prefix

    def append(self, role: str | Iterable[str], content: str | Iterable[str]):
        if isinstance(content, str):
            if isinstance(role, str):
                super().append({'role': role, 'content': clean_text(content)})
            else:
                raise ValueError("Role must be a string when content is a string")
        else:
            if isinstance(role, str):
                role = [role for _ in content]
            for r, c in zip(role, content):
                super().append({'role': r, 'content': clean_text(c)})

    def extend(self, history: Iterable):
        for item in history:
            try:
                self.append(**item)
            except TypeError:
                if (
                    (isinstance(item, dict) and 'role' in item and 'content' in item
                    and isinstance(item['role'], str) and isinstance(item['content'], str))
                    or (isinstance(item, dict) and 'role' in item and 'tool_calls' in item
                        and isinstance(item['role'], str) and isinstance(item['tool_calls'], list))
                ):
                    super().append({k: clean_text(v) for k, v in item.items()})
                else:
                    raise ValueError("Each item must be a dictionary with 'role' and 'content' keys or a Message object. But got: " + str(item))

    def create_prompt(self, system_prompt: str, user_prompt: str = ""):
        """
        The messages of a request. The time is a system message of its own, after the model's: a chat template
        writes the tools between the two, so all that is the same in every conversation comes first (SPEC S1.4).
        """
        prefix = self.time_prefix if self.time_prefix is not None else time_prefix()
        return [
            *([{'role': "system", 'content': system_prompt}] if system_prompt else []),
            {
                'role': "system",
                'content': prefix
            },
            *self,
            {
                'role': "user",
                'content': user_prompt
            }
        ]
