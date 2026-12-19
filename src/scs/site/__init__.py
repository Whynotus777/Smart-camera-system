"""Store deployment kit: one YAML per store drives recording, live inference, clips, retention and status.

Everything a store install needs beyond the model code lives here, so adding store N is a
config file and an env file, never a code change. `python -m scs.site --help` lists the roles.
"""
