"""mapnav_eval.probes: the perception probe, a measurement of a harness's vision tool against truth. EVALUATION SIDE
ONLY.

hm_rd's Stage-0 probe (fw-23), generalised from its Jev step check to any vision tool (Jev today, a VLM tool later):
frames are captured along the shortest route with the true pose of each (``capture``), labelled from truth for every
route target (``labels``: distance, bearing, in view, reached, seen, passed, the steer), turned into questions with
options, the target's description in the map's words (``describe``) and a truth answer, and asked of a tool (``replay``: the ``VisionTool`` seam; ``RecordedTool`` serves
recorded answers, which the tests use) and scored (``scoring``: accuracy and a confusion matrix per question kind and
phase, the "wake" errors, latency and tokens). ``README.md`` beside this file gives the caveats. Running it on Jev
costs Jev calls: ``replay`` refuses a paid tool without ``allow_paid``, which needs the owner's yes on
``replay.estimate``.
"""
