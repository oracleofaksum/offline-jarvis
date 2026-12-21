"""Four-language UI localization catalogs for Offline JARVIS.

Supported UI languages only: English (eng), Amharic (amh),
Afaan Oromo (orm), and Tigrinya (tir).
"""
from __future__ import annotations

from . import config

SUPPORTED_UI_LANGUAGES: tuple[str, ...] = config.SUPPORTED_LANGUAGES

UI_STRINGS: dict[str, dict[str, str]] = {
    "eng": {
        "header_subtitle": "Local AI · Internet not required",
        "offline_badge": "Offline mode",
        "language_label": "Language",
        "new_chat": "New Chat",
        "doc_library_title": "Document Library",
        "upload_btn": "Upload",
        "summarize_btn": "Summarize",
        "delete_btn": "Delete",
        "tools_drawer_title": "Local Tools & Scheduler",
        "mcp_tools_heading": "Local MCP Tools",
        "scheduled_tasks_heading": "Scheduled Tasks",
        "arduino_heading": "Arduino Serial",
        "voice_status_heading": "Offline Voice (STT & TTS)",
        "voice_limitation_notice": "English voice (STT & TTS) is primary offline. Amharic, Afaan Oromo, and Tigrinya voice support is limited/experimental or uses fallback voices.",
        "empty_greeting": "Good day, sir.",
        "empty_prompt": "Ask me anything in English, Amharic, Afaan Oromo or Tigrinya.",
        "empty_new_chat": "New conversation started.",
        "input_placeholder": "Message JARVIS...",
        "send_btn": "Send",
        "input_hint": "Enter to send · Shift+Enter for a new line · Runs locally on this computer",
        "mic_start": "Speak",
        "mic_stop": "Stop",
        "mic_transcribing": "Transcribing...",
        "mic_unavailable": "Microphone unavailable or permission denied in this browser.",
        "speak_btn": "Read aloud",
        "speaking_btn": "Playing...",
    },
    "amh": {
        "header_subtitle": "አካባቢያዊ አርቴፊሻል ኢንተለጀንስ · ኢንተርኔት አያስፈልግም",
        "offline_badge": "ከመስመር ውጭ",
        "language_label": "ቋንቋ",
        "new_chat": "አዲስ ውይይት",
        "doc_library_title": "የሰነድ ቤተ-መጻሕፍት",
        "upload_btn": "ስቀል",
        "summarize_btn": "አጠቃል",
        "delete_btn": "ሰርዝ",
        "tools_drawer_title": "አካባቢያዊ መሳሪያዎች እና መርሃ-ግብር",
        "mcp_tools_heading": "አካባቢያዊ MCP መሳሪያዎች",
        "scheduled_tasks_heading": "የተመደቡ ስራዎች",
        "arduino_heading": "አርዱዊኖ ሲሪያል",
        "voice_status_heading": "ከመስመር ውጭ ድምጽ (STT እና TTS)",
        "voice_limitation_notice": "የእንግሊዝኛ ድምጽ (STT እና TTS) ዋናው ከመስመር ውጭ አገልግሎት ነው። የአማርኛ፣ ኦሮምኛ እና ትግርኛ ድምጽ ድጋፍ ውስን/ሙከራዊ ወይም ተለዋጭ ድምጽ ይጠቀማል።",
        "empty_greeting": "ሰላም፣ ጌታዬ።",
        "empty_prompt": "በእንግሊዝኛ፣ አማርኛ፣ አፋን ኦሮሞ ወይም ትግርኛ ማንኛውንም ነገር ይጠይቁኝ።",
        "empty_new_chat": "አዲስ ውይይት ተጀምሯል።",
        "input_placeholder": "ለJARVIS መልዕክት ይጻፉ...",
        "send_btn": "ላክ",
        "input_hint": "ለመላክ Enter · ለአዲስ መስመር Shift+Enter · በዚህ ኮምፒውተር ላይ ብቻ ይሰራል",
        "mic_start": "ተናገር",
        "mic_stop": "አቁም",
        "mic_transcribing": "በመገልበጥ ላይ...",
        "mic_unavailable": "ማይክሮፎን አይገኝም ወይም ፈቃድ ተከልክሏል።",
        "speak_btn": "ድምጽ አሰማ",
        "speaking_btn": "በመጫወት ላይ...",
    },
    "orm": {
        "header_subtitle": "AI Naannoo · Interneetii hin barbaachisu",
        "offline_badge": "Toora malee",
        "language_label": "Afaan",
        "new_chat": "Haasaa Haaraa",
        "doc_library_title": "Mana Kitaabaa Sanadootaa",
        "upload_btn": "Olkaa'i",
        "summarize_btn": "Gabaabsi",
        "delete_btn": "Haqi",
        "tools_drawer_title": "Meeshaalee Naannoo fi Sagantaa",
        "mcp_tools_heading": "Meeshaalee MCP Naannoo",
        "scheduled_tasks_heading": "Hojiiwwan Saganteeffaman",
        "arduino_heading": "Arduwiinoo Siiriyaalii",
        "voice_status_heading": "Sagalee Toora Malee (STT fi TTS)",
        "voice_limitation_notice": "Sagaleen Ingilizii (STT fi TTS) tajaajila jalqabaa toora maleeti. Deeggarsi sagalee Afaan Amaaraa, Afaan Oromoo fi Afaan Tigiree daangeffamaa/yaalii yookaan sagalee bakka bu'aa fayyadama.",
        "empty_greeting": "Akkam jirtu, gooftaa.",
        "empty_prompt": "Afaan Ingilizii, Amaaraa, Afaan Oromoo yookaan Tigireetiin waan barbaaddan na gaafadhaa.",
        "empty_new_chat": "Haasaan haaraan eegalameera.",
        "input_placeholder": "JARVIS'f ergaa barreessi...",
        "send_btn": "Ergi",
        "input_hint": "Erguuf Enter · Sarara haaraaf Shift+Enter · Kompiitara kana qofa irratti hojjeta",
        "mic_start": "Dubbadhu",
        "mic_stop": "Dhaabi",
        "mic_transcribing": "Gara barreeffamaatti jijjiiraa jira...",
        "mic_unavailable": "Maayikiroofooniin hin argamne yookaan hayyamni dhorkameera.",
        "speak_btn": "Sagaleedhaan dubbisi",
        "speaking_btn": "Taphachaa jira...",
    },
    "tir": {
        "header_subtitle": "ናይ ከባቢ ኣርቴፊሻል ኢንተለጀንስ · ኢንተርኔት ኣየድልን",
        "offline_badge": "ብዘይ ኢንተርኔት",
        "language_label": "ቋንቋ",
        "new_chat": "ሓድሽ ዝርርብ",
        "doc_library_title": "ቤተ-መጻሕፍቲ ሰነዳት",
        "upload_btn": "ጽዓን",
        "summarize_btn": "ኣሕጽር",
        "delete_btn": "ደምስስ",
        "tools_drawer_title": "ናይ ከባቢ መሳርሒታትን መደብን",
        "mcp_tools_heading": "ናይ ከባቢ MCP መሳርሒታት",
        "scheduled_tasks_heading": "ዝተመደቡ ስራሕቲ",
        "arduino_heading": "ኣርዱዊኖ ሲሪያል",
        "voice_status_heading": "ብዘይ ኢንተርኔት ድምጺ (STT እና TTS)",
        "voice_limitation_notice": "ናይ እንግሊዝኛ ድምጺ (STT እና TTS) ቀንዲ ብዘይ ኢንተርኔት ኣገልግሎት እዩ። ናይ ኣምሓርኛ፣ ኦሮምኛን ትግርኛን ድምጺ ደገፍ ውሱን/ፈተነ ወይ ተለዋዋጢ ድምጺ ይጥቀም።",
        "empty_greeting": "ሰላም፣ ጐይታይ።",
        "empty_prompt": "ብእንግሊዝኛ፣ ኣምሓርኛ፣ ኣፋን ኦሮሞ ወይ ትግርኛ ዝኾነ ሕቶ ሕተቱኒ።",
        "empty_new_chat": "ሓድሽ ዝርርብ ተጀሚሩ ኣሎ።",
        "input_placeholder": "ንJARVIS መልእኽቲ ጽሓፉ...",
        "send_btn": "ስደድ",
        "input_hint": "ንምስዳድ Enter · ንሓድሽ መስመር Shift+Enter · ኣብዚ ኮምፒተር ጥራይ ይሰርሕ",
        "mic_start": "ተዛረብ",
        "mic_stop": "ኣቋርጽ",
        "mic_transcribing": "ናብ ጽሑፍ ይቕየር ኣሎ...",
        "mic_unavailable": "ማይክሮፎን ኣይተረኽበን ወይ ፍቓድ ተኸልኪሉ ኣሎ።",
        "speak_btn": "ብድምጺ ኣንብብ",
        "speaking_btn": "ይጻወት ኣሎ...",
    },
}


def get_ui_strings(language: str) -> dict[str, str]:
    """Return a copy of the UI string catalog for one supported language."""
    if not config.is_supported_language(language):
        raise ValueError(
            f"Unsupported UI language {language!r}. Supported: {', '.join(SUPPORTED_UI_LANGUAGES)}"
        )
    return dict(UI_STRINGS[language])


def get_all_ui_strings() -> dict[str, dict[str, str]]:
    """Return copies of all four UI language catalogs."""
    return {code: dict(UI_STRINGS[code]) for code in SUPPORTED_UI_LANGUAGES}

