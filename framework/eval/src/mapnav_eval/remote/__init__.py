"""mapnav_eval.remote: the simulator server on a remote site, the method on this machine.

The models run where their command-line logins are; Isaac Sim needs only a GPU and the stage, so it can run on another
machine (an ssh host, a Slurm cluster) where nobody logs in to a model. ``launch_server(args, site=FILE)`` starts the
server there instead of here; everything above it (``EpisodeServers``, the runner, the method's client) is unchanged:

    launch_server -> shim (this machine)  ==link==  host (the site, in the Slurm job)  -> mapnav_eval.sim.server

- ``site``: the site schema (a machine fact: the machine profile's ``sim_site``), validated with one-line refusals.
- ``plan``: the server's command line and environment moved to the site, by the server's own option declaration
  (``sim.server.OPTION_KINDS``) and ``plan.ENV_RULES``: inputs checked there by sha256 or copied there, output folders
  copied back, the tokens only inside the launch spec.
- ``shim``: on this machine, the server's stand-in for ``sim.client`` (the socket, the ready file, the exit status).
- ``host``: on the site, next to the server: the input checks, the site's GPU lock, the heartbeat watch, the clean end.
- ``link``: the frames between them, the exit statuses a remote launch adds (78 refused, 75 no capacity, 255 link
  lost) and the digests.

Standard library and the harness only, so the shim runs in the runner's Python and the host in a site's Isaac Python.
``framework/eval/src/mapnav_eval/remote/README.md`` says how to set up a site and what was measured.
"""
