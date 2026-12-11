"""Terminal plugin: chat with Tron from the console.

Contract:
- harnessStartup(api): called once by the harness at startup.
- deliver(text): called by the harness to show an outbound message.
- Public functions (e.g. say) are callable by the model via IPC.
"""

import sys
import threading

_callback = None
_stop = threading.Event()


def harnessStartup(api):
    global _callback
    _callback = lambda msg: api.insert_plugin_msg("terminal", msg)

    def reader():
        print("Tron> (type a message; Ctrl+C or empty line to quit)")
        while not _stop.is_set():
            try:
                line = input()
            except EOFError:
                api.shutdown()
                return
            except KeyboardInterrupt:
                api.shutdown()
                return
            line = line.strip()
            if line:
                _callback(line)

    threading.Thread(target=reader, daemon=True).start()


def say(text: str) -> str:
    """Model-facing: send a message to the user on this plugin."""
    print(f"\nTron: {text}\n> ", end="", flush=True)
    return "sent"
