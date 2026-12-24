-- VITAXMB (VXMB00001, a homebrew launcher): decline the offer it boots on, open the Memory
-- Stick's list of installed applications, start the first one, and see IT running.
-- last verified: 2026-12-22, next-work tree (desktop headless, SMP)
--
-- NEEDS LEFT SEAT INSTALLED BESIDE IT, and first in the list (the list is alphabetical):
--   vitaslop --game <vitaxmb> --app <left seat> [--app <any other title>] --headless <out> ...
-- The launch REPLACES the running title; the playbook carries on across it, on the new title's
-- frames. That is what the last phase reads.
--
-- HOW THE CUES WERE FOUND: read off the frame (960x544). The background's colour is the month's,
-- so every cue is WHITE furniture, which does not change with it:
--
--   menu        the rule under the selected row              642 px, 0 over the offer
--   list        the arrow at the left edge of the app list    96 px, 0 elsewhere
--   launched    the started title's own menu (its dark red QUIT tile), 4000 px

local W = { 255, 255, 255 }
local row_rule = cue.pixels{ x = 290, y = 269, w = 640, h = 4, rgb = W, tol = 40 }:above(500)
local app_list = cue.pixels{ x = 0, y = 255, w = 16, h = 30, rgb = W, tol = 60 }:above(60)
local launching = cue.call("sceAppMgrLaunchAppByUri"):happened()
local launched = cue.pixels{ x = 800, y = 440, w = 100, h = 40, rgb = { 52, 20, 40 }, tol = 12 }:above(3000)

phase("boot", { timeout = 60 }, function()
  -- Each early boot opens on an offer (the plugin, then sorting the apps into columns), and
  -- circle turns either one down. On the menu itself circle does nothing.
  idle(120)
  shot("offer")
  repeat tap("circle") until try_wait(row_rule, 3)
  shot("menu")
end)

phase("apps", { timeout = 60 }, function()
  repeat tap("cross") until try_wait(app_list, 3)            -- Game > Memory Stick
  idle(90)                                                   -- the icon and the backdrop fade in
  shot("apps")
end)

phase("launch", { timeout = 120 }, function()
  repeat tap("cross") until try_wait(launching, 3)
  split("launch")
  wait(launched)
  shot("launched")
end)
