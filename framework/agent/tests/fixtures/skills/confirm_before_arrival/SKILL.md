---
id: confirm_before_arrival
version: 1
rules: rd_arrival_needs_loc
moments: arrival_check, help
---
Before you declare an arrival, ask for the arrival check and wait for its answer. Declare the arrival only
when the check says arrived and nothing has happened since: a step, a turn or a look after the check makes it stale,
and you ask for it again. Find the destination's landmarks in at least two current views. The camera sits
{camera.camera_height_m} metres above the ground, tilted {camera.pitch_deg} degrees, so a landmark close by may fall
below the picture: turn or step back before you judge that it is missing. Do not climb a kerb higher than
{card.max_step_up_m} metres for a better view. If you cannot tell, approach and ask for the check again.
