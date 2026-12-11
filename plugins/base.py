"""Plugin contract (documentation only, not loaded).

A plugin is a module in tron/plugins/. The harness injects each plugin into
the model's python as an object of the same name, so the model can call:

    plugins_dir.discord.say("build passed", channel="ci")

Routing decisions (which channel, thread, etc.) belong INSIDE the plugin.

A plugin may define:

    def harnessStartup(api):
        # Called once at harness startup. `api` has:
        #   api.insert_plugin_msg(plugin_name, content) -> inbound message to Tron.
        #     content: str, or {"text": caption, "image": path} for image messages.
        #   api.shutdown()                            -> stop the harness
        #   api.get_state()                           -> 'idle' | 'thinking' | 'running'
        #   api.on_state_change(callback)             -> notified on every state
        #     transition (e.g. for typing indicators)

    def say(text, ...):
        # Model-facing (callable over IPC). Send a message to the user.
        # Return a status string; e.g. "sent" or "ERROR: ...".

Inbound flow follows plan.md: the plugin wires a callback that calls
insert_plugin_msg, e.g.

    xyz.callback = lambda msg: api.insert_plugin_msg("xyz", msg)

Any other public function in the module is also callable by the model via IPC.
"""
