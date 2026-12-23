"""The refusal of a command before anything ran (``Refused``): a missing authorization or an invalid input. Every
harness's command refuses with it (``mapnav_agent.command``), and so does the import of a method plug-in
(``method_plugins``)."""


class Refused(Exception):
    """A missing authorization or an invalid input, found before any record, model call or motion."""
