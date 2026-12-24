-- LEFT SEAT (SKYH00001, homebrew): the menu, OPEN WORLD, the engine panel on the back touch pad,
-- QUICK START, flaps 10 and full throttle down the runway, rotate, and a climb that is still
-- flying ten seconds later.
-- last verified: 2026-12-22, next-work tree (desktop headless, SMP)
--
-- HOW THE CUES WERE FOUND: read off the frame (960x544), measured on shots of every screen of the
-- route. The game calls nothing that marks a screen.
--
--   menu        the dark red QUIT tile                   4000 px in the box, 0 on every other screen
--   panel       the green QUICK START button             2618 px, 0 with the gauges up
--   running     the green ENGINE RUNNING line            142 px, 0 with the engine off
--   ground      the end of the status line: ON GROUND reaches x=407, AIRBORNE stops at x=394
--
-- CONTROLS (its own CONTROLS page): left stick pitch and roll, right stick up/down throttle (it
-- STAYS where it is left) and left/right rudder, circle flaps down, a double tap on the back
-- switches the gauges for the engine panel. "Takeoff (K-4): flaps 10, full throttle, hold right
-- rudder, rotate at 55 kt, climb at 74 kt." Touch is in PANEL coordinates (the screen doubled).

local menu = cue.pixels{ x = 800, y = 440, w = 100, h = 40, rgb = { 52, 20, 40 }, tol = 12 }
local menu_up = menu:above(3000)
local menu_gone = menu:below(100)
local panel = cue.pixels{ x = 860, y = 448, w = 70, h = 40, rgb = { 45, 115, 80 }, tol = 25 }
local panel_up = panel:above(1500)
local panel_gone = panel:below(100)
local running = cue.pixels{ x = 20, y = 528, w = 75, h = 14, rgb = { 90, 200, 120 }, tol = 60 }:above(60)
local status_end = cue.pixels{ x = 397, y = 518, w = 13, h = 16, rgb = { 220, 220, 220 }, tol = 70 }
local on_ground = status_end:above(3)
local airborne = status_end:below(1)

local function tap_at(x, y, after)
  touch(x, y)
  idle(6)
  untouch()
  idle(after or 20)
end

local function double_tap_back()
  for _ = 1, 2 do
    back_touch(960, 440)
    idle(4)
    back_untouch()
    idle(6)
  end
end

phase("menu", { timeout = 60 }, function()
  wait(menu_up)
  shot("menu")
  repeat tap_at(300, 440) until try_wait(menu_gone, 2)       -- the OPEN WORLD tile
end)

phase("engine", { timeout = 60 }, function()
  wait(on_ground)
  shot("cockpit")
  repeat double_tap_back() until try_wait(panel_up, 2)
  repeat tap_at(1790, 936) until try_wait(running, 3)        -- QUICK START
  shot("engine")
  repeat double_tap_back() until try_wait(panel_gone, 2)
end)

phase("takeoff", { timeout = 120 }, function()
  wait(on_ground)
  tap("circle")                                              -- one notch of flaps is 10 degrees
  stick("right", 128, 0)                                     -- throttle up, to the stop
  idle(180)
  stick("right", 150, 128)                                   -- a little right rudder against the torque
  idle(480)
  shot("roll")
  stick("left", 128, 170)                                    -- ease the nose up until it flies off
  repeat                                                     -- a bounce is not a takeoff
    wait(airborne)
    idle(30)
  until try_wait(airborne, 0.1)
  stick("right", 128, 128)
  split("airborne")
  shot("airborne")
end)

phase("climb", { timeout = 40 }, function()
  stick("left", 128, 185)                                    -- hold the climb the takeoff started
  for i = 1, 4 do
    idle(150)
    shot("climb" .. i)
    check(airborne, "still flying")
  end
end)
