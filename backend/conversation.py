"""
Conversation history management
"""

import json
from typing import List, Dict, Optional


class ConversationManager:
    """Manages conversation state and memory"""

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.history: List[Dict[str, str]] = []

    def add_turn(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-(self.max_turns * 2):]

    def get_history(self) -> List[Dict[str, str]]:
        return self.history.copy()

    def clear(self):
        self.history.clear()

    def export_to_file(self, filepath: str):
        with open(filepath, "w") as f:
            json.dump(self.history, f, indent=2)

    def load_from_file(self, filepath: str):
        with open(filepath, "r") as f:
            self.history = json.load(f)
