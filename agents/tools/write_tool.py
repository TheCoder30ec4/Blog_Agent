"""No real-disk write tools by design.

Agents write only to the Deep Agents virtual (state) filesystem via the built-in
`write_file`/`edit_file`; the guard (agents.utils.guards) blocks everything else.
"""
