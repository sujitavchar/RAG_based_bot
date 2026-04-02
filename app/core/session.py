from app.core.config import MAX_HISTORY

# In-memory store — keyed by session_id
# Terminal: session_id = "terminal"
# WhatsApp: session_id = phone number (drop-in)
_sessions: dict[str, list[dict]] = {}


def get_history(session_id: str) -> list[dict]:
    return _sessions.get(session_id, [])


def add_turn(session_id: str, user_msg: str, bot_reply: str):
    if session_id not in _sessions:
        _sessions[session_id] = []

    _sessions[session_id].append({"role": "user", "content": user_msg})
    _sessions[session_id].append({"role": "assistant", "content": bot_reply})

    # Keep only last MAX_HISTORY messages
    _sessions[session_id] = _sessions[session_id][-MAX_HISTORY:]


def clear_session(session_id: str):
    _sessions[session_id] = []