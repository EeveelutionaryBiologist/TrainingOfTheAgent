# Observation spec, version 8

Status: version 1 built 2026-11-16 and reviewed 2026-11-18; version 2 carried out that review; version 3 (2026-12-10)
adds reviewed views for `flaky_test`, `spaghetti_code`, `microservice`, and `monolith`; version 4 (2026-12-13) adds
Floor-2 carryover entities (`race_condition`, `jira_ticket`, `deprecation_warning`) and `infinite_loop` + `loop_segment`;
version 5 (2026-12-13) completes **100% of Floor 1** by adding `hallucination` (disguised as its pickup until revealed),
`stakeholder`, non-Terms `Pedestal` (with visible item & price columns), and familiars (`Duck`, `UnitTest`);
version 6 (2026-12-21) completes **100% of Floor 2 (Legacy Codebase)** by adding `merge_conflict`, `zombie_process`,
`graphics_glitch`, `stack_trace`, `rogue_swarm` (`boss_rogue_agent_a..d`), and Terms of Service (`Pedestal.terms` +
`TermsNotice`, 12 clauses in `vocab.terms_clauses`);
version 7 (2026-12-22) completes **100% of Floor 3 (Forgotten Branches)** by adding `cherry_pick`, `stale_branch`,
`detached_head` + `detached_head_tag`, `orphan_commit`, and `octopus_merge` + `octo_arm` tips (`num_sprites: 47 → 60`,
byte layout unchanged at `8,196` B/env);
version 8 (2026-12-22) completes **100% of Floor 4 (Dependency Hell) & Floor 5 (Production)** by adding `scope_creep`,
`honeypot`, `rolling_release` (+ `_open`), `rate_limiter`, `port_scanner` + `port_scanner_port`, `trojan` (disguised
in `tiles`/`tile_prop` until revealed, strict §3.3), `friday_deploy` (+ `_hot`), `reviewer` (+ `_angry`), `memory_hog`
(+ `_frag`, `shot_bit`), and `tile_hazard` (`9 × 15` u1: `0 = none`, `1 = mem_warn`, `2 = mem_spike` for Memory Hog's
`ReservedMemory` floor spikes; `num_sprites: 60 → 75`, `8,328` B/env).
Code: `js/core/observe.js`. Frozen layout: `schema/obs_v8.json` (`obs_v1.json`–`obs_v7.json` are kept as records).
Tests: `js/test/observe.test.js` (what it may contain), `tests/test_observation.py` (transport).

## The rule and how it is enforced

REQUIREMENTS §3.3: the model never receives state a human player could not see on screen at that moment.

1. **Allowlist.** `observe.js` writes each value with an explicit extractor. Nothing is copied from game state and
   filtered afterwards. Each field below names the place in the game's renderer where the value is drawn.
2. **The screen is the reference, mechanically.** The tests run the game's own drawing code
   (`Renderer.drawRoom`, `HUD.draw`) against a recording canvas and require the observation to say the same:
   every sprite drawn is observed with the same type and position, and nothing is observed that was not drawn.
   Entity types *are* sprite names, so a disguised enemy can only ever be observed as its disguise.
3. **Non-interference.** The tests change hidden state (RNG, seed, hit points, timers, other rooms, the item
   list, internal velocities) and require the observation bytes to stay identical.
4. **Review gate.** Everything in the room needs a reviewed view. If something has none, the scenario is refused
   at reset, or the episode ends as truncated with reason `unreviewed`. The thing is neither shown nor silently
   hidden from a model that keeps playing.
5. **Tied to the game version.** On first use the observer checks the loaded game against what was reviewed
   (sprite names, behaviours without drawing hooks of their own, vocabularies). A mismatch is a fault.
6. **Versioned (R9).** Any change to fields or vocabularies fails a test until the version is raised and the
   snapshot rewritten. `describe()["obs"]` carries id, version and a layout hash for checkpoints.

## Fields

Units: positions in room pixels (960 × 576, origin top left), velocities in pixels per second, health in half
hearts. Type indices start at 1; 0 means none. Nothing is normalised; that is the trainer's choice.

| Field | Shape | Content |
|---|---|---|
| `player` | 29 | position, velocity, pose, and the HUD bar values |
| `hud` | 11 | floor number, clock, boss bar, list totals |
| `enemies`, `enemy_mask` | 32 × 20, 32 | visible enemies & reviewed bosses, nearest first |
| `shots`, `shot_mask` | 96 × 8, 96 | projectiles of both sides and bombs, nearest first |
| `pickups`, `pickup_mask` | 16 × 14, 16 | things on the floor (pickups, pedestals incl. Terms, trapdoor, pipe, disguised mimics), nearest first |
| `familiars`, `familiar_mask` | 16 × 8, 16 | active familiars (`Duck`, `UnitTest`), nearest first |
| `tiles` | 9 × 15 | tile class as drawn |
| `tile_hazard` | 9 × 15 | dynamic floor hazard overlay (`0 = none`, `1 = mem_warn`, `2 = mem_spike`) |
| `tile_prop`, `tile_damaged` | 9 × 15 each | kind of destructible prop on a tile, and whether it shows damage |
| `doors` | 4 × 5 | per side (up, right, down, left): present, kind, locked, closed, crack |
| `minimap` | 5 × 7 × 8 | the minimap window around the current room |
| `items`, `item_mask` | 64, 64 | passive items held, in pickup order |

8,196 bytes per environment. Lists are sorted by distance to the player's sprite, then by position. Above a cap
the nearest are kept and `hud.*_total` reports how many are on screen.

### `player`

| Column | Where it is on screen |
|---|---|
| `x`, `y` | the player sprite (`player.js draw`) |
| `vx`, `vy`, `fresh` | displacement of the sprite over the last frame × 60. `fresh` = 1 when there is no previous frame to compare with (after reset, after entering a room); velocity is then 0 |
| `facing` | which of the four player sprites is drawn (0 up, 1 down, 2 left, 3 right) |
| `invulnerable` | the sprite blinks. How long it will keep blinking is not observed |
| `floating` | the sprite hovers above its shadow (To the Moon) |
| `hearts_visible`, `health`, `max_health`, `guardrails` | the heart row (`hud.js drawHearts`) |
| `credits`, `pushes`, `approvals` | the three counters (`drawCounter`) |
| `stats_visible`, `damage`, `fire_rate`, `speed`, `range`, `shot_speed`, `luck` | the stat block (`drawStats`), rounded exactly as printed: two decimals, range and luck as integers. `fire_rate` is the printed rate, not the internal delay |
| `active_visible`, `active_item`, `active_charge`, `active_max` | the active item box and its charge bar (`drawActive`) |
| `lock_active`, `lock_pushes`, `lock_fire` | the "LOCKED" / "ENCRYPTED" stamps (`drawEncrypted`) |

### `hud`

| Column | Where it is on screen |
|---|---|
| `depth` | "FLOOR n" (`drawFloorLabel`) |
| `clock` | the mm:ss clock, in whole seconds |
| `minimap_visible` | 0 while the map is under glitch static |
| `boss_bar`, `boss_ratio`, `boss_type`, `boss_side_quest` | the boss bar (`drawBossBar`): fill ratio over the whole boss group, the printed name, the "SIDE QUEST:" prefix |
| `enemies_total`, `shots_total`, `pickups_total` | how many are drawn (the lists hold at most their cap) |
| `items_total` | how many passive items are held (the list holds at most 64) |

### `enemies`

| Column | Where it is on screen |
|---|---|
| `type` | the sprite drawn (`AI.drawBody`), index into `vocab.sprites` |
| `x`, `y`, `vx`, `vy`, `fresh` | sprite position and its displacement over the last frame |
| `r` | radius of the shadow under it (`renderer.js drawShadow`) |
| `scale` | sprite scale (a Memory Leak grows) |
| `alpha` | sprite opacity, including the fade-in while an enemy wakes up after spawning |
| `flip` | the sprite is mirrored (it moves left) |
| `flash` | hit flash |
| `frozen` | frost shimmer |
| `flying` | the shadow is drawn lower |
| `hp_shown`, `hp_ratio` | the health bar, only while the Code Review item draws it (`drawHpBar`; never on bosses) |
| `z` | visual height of the sprite above its ground/shadow baseline in px (`boss.js` `lift + air` for Monolith; 0 for grounded/ordinary enemies) |
| `telegraph_kind` | visible telegraph drawn on/around the enemy (`vocab.telegraph_kinds`: 0 none, 1 `windup` glow/ring/mark, 2 `ring` expanding ground stomp ring, 3 `target` landing target ring) |
| `telegraph` | visual progress / intensity in `[0, 1]` of the drawn telegraph (0 when none is drawn) |
| `tx`, `ty` | room coordinates of the drawn ground target ring when `telegraph_kind == target` (e.g. Monolith leap), else `0, 0` |

An enemy with neither a visible sprite nor a shadow is not listed.

### `shots`

| Column | Where it is on screen |
|---|---|
| `type` | `shot_player` or `shot_enemy` (the plain circle in the side's colour), `bomb`, or a shot's own sprite |
| `x`, `y`, `vx`, `vy`, `fresh` | position and displacement over the last frame |
| `r` | radius of the circle |
| `urgent` | a bomb in its last 0.6 s blinks faster. The exact fuse is not observed |

### `pickups`

| Column | Where it is on screen |
|---|---|
| `type` | the sprite: a pickup type, `pickup_chest_open`, `pedestal`, `trapdoor`, `pipe` (disguised `Hallucination` reports its disguise pickup sprite here and is omitted from `enemies`) |
| `x`, `y`, `vx`, `vy`, `fresh` | position and displacement (drops slide a little) |
| `r` | size |
| `alpha` | a pipe is drawn half transparent until it is active |
| `price` | the price tag of a shop pickup or pedestal item, 0 otherwise |
| `item_kind` | item category floating above a `pedestal` (`vocab.item_kinds`: 0 none/empty, 1 `passive`, 2 `active`) |
| `item_id` | index into `vocab.passive_items` (when `item_kind == 1`) or `vocab.active_items` (when `item_kind == 2`), 0 otherwise |
| `terms_marked` | 1 when the pedestal displays the gold Terms of Service ribbon (`q.terms`), 0 otherwise |
| `terms_clause` | index into `vocab.terms_clauses` (`1..12`) **only while `TermsNotice.fade > 0`** (while standing near the Terms pedestal); exact `0` before the clause banner appears |
| `terms_read` | read/sign progress in `[0, 1]` drawn by `TermsNotice` while `fade > 0`, else `0` |

### `familiars`

| Column | Where it is on screen |
|---|---|
| `type` | the sprite drawn (`familiar_duck` or `orbital_test`) |
| `x`, `y`, `vx`, `vy`, `fresh` | position and displacement over the last frame |
| `r` | shadow / hitbox radius |
| `flash` | hit flash (`UnitTest` blocking a shot or dealing contact damage) |

### Room

- `tiles`: 0 floor, 1 wall, 2 rock, 3 block, 4 pit, 5 spikes, 6 door, 7 prop, 8 cactus. A hidden door reads as
  wall.
- `tile_prop`: index into `vocab.prop_kinds` (sprite `prop_<kind>`); `tile_damaged`: the damaged frame is shown.
- `doors`: `kind` indexes `vocab.door_kinds` (frame style, signs); `locked` = padlock and chain; `closed` = the
  door leaves are shut (combat, or locked); `crack` = the crack the game draws on the wall over a hidden door
  (`renderer.js bakeBackground`, always drawn, for every hidden door). `crack` is only ever set where `present`
  is 0.

### `items`

Indices into `vocab.passive_items`, in the order the items were picked up, repeats included; the first 64 are
kept and `hud.items_total` counts all of them. The active item is not in this list; it is in the HUD box
(`player.active_item`).

This is the one field that is not on the screen of the current frame. It is a record of what was on screen
earlier: every passive item reaches the player through `Player.giveItem`, which puts the item's name in a
banner, and the game has no way of removing an item again. The pause screen shows the same list. Whether the
model receives it is the trainer's choice; a strictly "this frame only" model drops the field.

### `minimap`

The 7 × 5 window of `hud.js drawMinimap`, current room in the middle (row 2, column 3). Per cell:

| Channel | Meaning |
|---|---|
| `state` | 0 not shown, 1 seen (outline), 2 visited, 3 current |
| `icon` | room icon: boss, treasure, shop, secret, terms |
| `link_up`, `link_right`, `link_down`, `link_left` | a connection bar is drawn in the gap on that side |
| `scan` | coloured outline from Deep Packet Inspection (boss or secret) |
| `scan_edge` | a dot on the window edge pointing at a scanned room outside the window |

The conditions are the HUD's own: a room appears once seen; connections are drawn from visited rooms (from all
seen rooms after README.md); secret rooms stay out until their door is open.

## Reviewed content

Only these may appear. Everything else in the game is behind the gate.

| Thing | What it shows | What stays hidden |
|---|---|---|
| **Bug** (`bug`, behaviour `wander`) | Body only: walks in straight lines, turns at random or when it bumps into something. No telegraph exists. | When it will turn next and where to (`state.wanderT`, RNG). Hit points. |
| **Null Pointer** (`null_pointer`, `fly_chase`) | Body only, flying: heads for the player with a wobble. | The wobble phase. Hit points. |
| **Memory Leak** (`memory_leak`, `split`) | Body only; grows slowly (visible as `scale` and `r`); splits into Leaklets when killed. | Hit points. How many Leaklets come out (two, three if fully grown; the size that decides it is visible). |
| **Leaklet** (`leaklet`, `chase`) | Body only: walks toward the player around obstacles. Fades in for 0.3 s after the split. | Its path plan. Hit points. |
| **Microservice** (`microservice`, `chase`) | Body only: Monolith's Phase-2 minion; walks toward the player around obstacles. | Its path plan. Hit points. |
| **Spaghetti Code** (`spaghetti_code`, `shooter`) | Body only: walks slowly, stops and wobbles (`scale = 1 + 0.06 sin(...)`, visible in `scale`) for 0.42 s before firing a 3-shot fan (`shot_enemy`). | Internal shot cooldown and remaining tell timer. Hit points. |
| **Flaky Test** (`flaky_test`, `blink`, `drawOver`) | Body + contracting white ring (`drawOver`) during the last 0.35 s before firing (`telegraph_kind = windup`, `telegraph = k ∈ [0, 1]`). Fades (`alpha` drops to `0.08`) and teleports with its faint sprite & shadow moving to the destination. | Exact teleport timer, whether already fired when `left ≥ 0.35 s`, hit points. |
| **The Monolith** (`monolith`, boss `monolith`, `draw`) | Swaps sprite from `boss_monolith` to `boss_monolith_cracked` in Phase 2; visual height `z = lift + air` above shadow; `telegraph_kind = ring` + progress `k` during stomp ground ring; `telegraph_kind = target` + `(tx, ty)` + progress during `leapPrep`/`leap` target ring; `telegraph_kind = windup` during glowing-eye `volley`/`decompose`. Boss bar in `hud`. Spawns `microservice` minions and `shot_enemy` projectiles. | Last attack chosen, ring offset, remaining volley count, minion spawn cooldown, idle/walk/recover timers. |
| **Race Condition** (`race_condition`, `zigzag`) | Body only: fast erratic zigzag chaser with occasional sprint bursts. No custom draw hook. | Next zigzag flip timer, sprint timer, zigzag sign. Hit points. |
| **Jira Ticket** (`jira_ticket`, `turret`, `drawUnder`) | Body + 4 red ground rays (`drawUnder`) during the last 0.45 s before firing a 4-way ring (`telegraph_kind = windup`, `telegraph = (0.45 - max(0, cd)) / 0.45`) and body scale pump during the last 0.35 s (visible in `scale`). | Exact cooldown when `cd ≥ 0.45 s`, next `+`/`×` parity when `cd ≥ 0.45 s`. Hit points. |
| **Deprecation Warning** (`deprecation_warning`, `orbit`, `drawOver`) | Body (flying, orbits player) + yellow `"!"` mark (`drawOver`) while `tell > 0` before firing an aimed shot (`telegraph_kind = windup`, `telegraph = 1`). | Exact remaining `tell` timer, shot cooldown, orbit direction/radius. Hit points. |
| **The Infinite Loop** (`infinite_loop`, boss `infinite_loop`, `draw`) | Flying worm head (`boss_infinite_loop`, `z = 0`); red glow + `"!"` mark while `huntTell > 0` (`telegraph_kind = windup`, `telegraph = 1`). Fires 3-shot `shot_enemy` fans during hunts. Boss bar in `hud`. | Phase flag (inferred from boss bar/path), remaining `huntT`/`huntTell`/`hunting`/`pulseT`/`biteCd` timers, ellipse/lemniscate parameters. |
| **Infinite Loop Segment** (`loop_segment`, `worm_segment`, `draw`) | Flying worm body segment (`boss_infinite_loop_segment`); cyan glow while charged (`tellIn < 0 && fireIn >= 0` → `telegraph_kind = windup`, `telegraph = 1 - fireIn / 0.5`). Fades (`alpha *= 0.6`) while intangible/popping after head death; no frost shimmer (`frozen = 0`). Fires perpendicular or X-pattern `shot_enemy` pulses. | Queued `tellIn` before glow starts, pulse pattern (`perp`/`x`), `popIn` timer, proxy multiplier. |
| **Hallucination** (`hallucination`, `mimic`, `draw`) | **Disguised (`mode == 'disguised'`):** reported *only* in `pickups` as its disguise pickup sprite (`r = pt.r`, `price = 0`), omitted from `enemies` and `hud.enemies_total` — 100% indistinguishable from a real pickup. **Revealed (`reveal`/`chase`):** disappears from `pickups` and appears in `enemies` as `enemy_hallucination` (flying). | Whether a floor pickup is a mimic before reveal, exact reveal distance (`120 px`), remaining `reveal` stun timer. Hit points. |
| **The Stakeholder** (`stakeholder`, boss `stakeholder`, `draw`) | Floating boss (`flying = 1`), swaps sprite `boss_stakeholder` → `boss_stakeholder_angry` in Phase 2 (`hp ≤ 40%`); `spiralTell` contracting purple ring + `"?"` (`telegraph_kind = ring`, progress `k`); `retarget` stage-0 orange glow (`windup`, progress `k`); `rechange` yellow glow + shake (`windup`, `1`); `fans` `firstTell` `"!"` (`windup`, `1`). Boss bar in `hud`. | Attack queue, remaining fan count, spin angle/direction, waypoint target, held retarget projectiles before stop. |
| **Merge Conflict** (`merge_conflict`, `charger`, `drawUnder`) | Body + red charge ray (`drawUnder`) during `windup` (`telegraph_kind = target`, `telegraph = 1 - windup / 0.45`, `(tx, ty)` = visible ray endpoint). | Cooldown between charges, remaining `chargeT`/`recoverT`. Hit points. |
| **Zombie Process** (`zombie_process`, `zombie`, `draw`) | Body; when playing dead, sprite draws at `alpha *= 0.7` and unflipped (`flip = 0`). After reviving, swaps sprite to `enemy_zombie_process_angry`. | Hidden `s.down` / `s.reviveIn` / `s.revived` flags (never exposed directly; only the visual alpha/sprite swap). Hit points. |
| **Graphics Glitch** (`graphics_glitch`, `glitch`, `drawUnder`) | Body + flickering translucent ghost copies at the destination during teleport `warn` (`telegraph_kind = target`, `telegraph = 1 - warn / 0.55`, `(tx, ty)` = ghost center). Scrambles HUD areas frame-by-frame. | Hidden `tpCd`, `glitchCd`, next HUD area target. Hit points. |
| **Stack Trace** (`stack_trace`, `tentacle`, `drawUnder`) | Anchor body (`enemy_stack_trace_head`); dotted aim line + target ring during `trace` (`telegraph_kind = target`, `telegraph = 1 - traceT / 0.52`, `(tx, ty)` = target); extended lash tip during `sting`/`hold` (`telegraph_kind = target`, `(tx, ty)` = drawn tip). | Idle cooldown, remaining retract/hold timers, internal bend phase. Hit points. |
| **The Rogue Swarm** (`rogue_swarm`, boss `rogue_swarm`, `draw`) | 4-member boss group (`boss_rogue_agent_a..d`, flying); flickering `alpha` while dying; formation glow (`telegraph_kind = windup`, progress `k`); solo dash line (`target`, `(tx, ty)` = aim end); solo spiral ring (`ring`, progress `k`). Boss bar in `hud`. | Formation sequence/timers, solo attack queue, member HP split, survivor heal amount. |
| **Cherry-Pick** (`cherry_pick`, `cherry`, `draw`) | Paired hoppers (`enemy_cherry_pick` / `enemy_cherry_pick_angry` when enraged); hop height `z = s.h`; `puff` coral glow (`telegraph_kind = windup`, progress `k`). | Remaining `angry` timer, `spitCD`, hop landing target, `orbitDir`, `widowed`. Hit points. |
| **Stale Branch** (`stale_branch`, `stale`, `draw`) | Aging sprite progression (`enemy_stale_branch` → `_yellow` → `_brown` → `_bare`); bare lunge coral aim ray (`telegraph_kind = target`, progress `k`, `(tx, ty)` = visible ray end). | Exact `age`, lunge cooldown `cd`, remaining `lunge`/`recover` timers. Hit points. |
| **Detached HEAD** (`detached_head`, `detached_body`, `drawUnder`) | Swaps sprite `enemy_detached_head` → `enemy_detached_head_lost` when tag dies; draws dashed tether under body. | `sayCd`, `wanderT`, `snapT`. Hit points. |
| **Detached HEAD Tag** (`detached_head_tag`, `detached_tag`, `draw`) | Flying orbiting tag (`enemy_detached_head_tag` / `_glow` during warn), arrow flipped toward player (`flip = p.x < e.x`); amber eye glow (`telegraph_kind = windup`, progress `k`). | Shot cooldown when `!warn`, `linked`/`panic` mode flag, `swing`, `turnT`. Hit points. |
| **Orphan Commit** (`orphan_commit`, `orphan`, `draw`) | Bonus credit runner (`enemy_orphan_commit`); fades/blinks (`alpha`) during the last `fadeAt` (3 s) before garbage collection. | Remaining `life` while `life >= fadeAt`, credit drop count. Hit points. |
| **Octopus Merge** (`octopus_merge` + `octo_arm`, boss `octopus_merge`, `draw`) | Flying root hub (`boss_octopus_merge`) + 8 visible arm tips (`boss_octopus_merge_tip`, inner segments draw no sprite and are omitted so total = 9). Hub Phase-2 stream tell (`windup` + ray `(tx, ty)`) and stream fire (`ring`); arm tips report `slamTell` (`target`, `(tx, ty)`), `sweepTell` (`ring`, midpoint `(tx, ty)`), and tip shot glow (`windup`). Boss bar in `hud`. | Merge threshold, attack cooldowns, stream direction, waypoint target, arm merge queue, `popIn` timers. |
| Projectiles (`Projectile`) | A circle in the side's colour with its radius, or its own sprite. | Damage, remaining range, flags such as homing or piercing (their effect shows only as motion). |
| Bomb (`Bomb`) | Sprite, blinking; faster in the last 0.6 s. | Exact fuse, damage, blast radius. |
| Pickups (`Pickup`), all 11 types | Sprite, price tag, the opened chest. | The short delay before a fresh drop can be collected. What a chest holds. |
| Pedestal (`Pedestal`, incl. Terms of Service) | `pedestal` sprite + visible item (`item_kind`, `item_id`) + shop `price` (0 when empty or free) + `terms_marked` gold ribbon. While `TermsNotice` is visible (`fade > 0`), also exposes `terms_clause` (`1..12`) and `terms_read` (`0..1`). | Stored active-item charge on a swapped pedestal, touch/denied cooldowns, hidden Terms clause before approaching the pedestal (`TermsNotice.fade == 0`). |
| Trapdoor, Pipe | Sprite; the pipe is half transparent while inactive. | Where a pipe leads. |
| Props (crate, bush, package, carton, sandcastle) | Sprite on the tile, damaged frame below half health. | Exact hit points. |
| Familiars (`Duck`, `UnitTest`) | `familiar_duck` / `orbital_test` sprite, position/kinematics, `r`, `flash` (in `familiars` list). | Duck shoot cooldown & quack timer, UnitTest per-enemy hit cooldown map. |

"Body only" means the enemy's behaviour has no drawing code of its own, so everything it shows is what
`AI.drawBody` and the shadow draw. The observer verifies this against the loaded game.

Not reviewed, therefore refused for now: remaining 28 enemy ids (among them Trojan), 9 further bosses,
shots with sprites of their own.

## The special cases of §3.3

| Case | Status (v7) | Test |
|---|---|---|
| Hallucination | **Reviewed in v5:** while disguised, reported exclusively in `pickups` as its disguise pickup sprite (never in `enemies` or `enemies_total`); moves to `enemies` only once revealed. Cross-checked against renderer. | "obs_v5: hallucination disguise/reveal" |
| Trojan | Refused by the gate. Its later view must also paint the tile grid as a prop. | "review gate" tests |
| Secret rooms | The crack on the wall is observed (`doors.crack`), since the game draws it for every hidden door. Otherwise a hidden door is absent from `doors`, its tile reads as wall, and the room and its connection are not on the map: a plain wall differs only in the crack flag. After a Force Push opens it, door, map cell and icon appear and the crack is gone. The crack is cross-checked against the background bake. | "secret rooms" |
| Floor map | Compared with the HUD's drawing in every room of five floors, with README.md and the scanner. | "the minimap is what the HUD draws", "floor map" |
| Enemy health | Zero unless the health bar is drawn; then the drawn ratio. | "enemy health" |
| Boss bar | Always, as the HUD draws it. | "boss bar" |
| Graphics Glitch | The scrambled area (hearts, stats, active item or minimap) is zeroed with its `*_visible` flag at 0 on exactly the frames the HUD scrambles it. In the last second the HUD flickers on its own clock; the values are observed in the gaps, as a human reads them. Cross-checked frame by frame against the HUD's drawing. Without the game clock (`write(B)` with no clock) the area stays masked for the whole glitch. | "Graphics Glitch" |
| Enemy internals | Not read. | "hidden state does not reach the observation" |
| Pedestals, Terms of Service | **Reviewed in v6:** `pedestal` + visible `item_kind`/`item_id`/`price` + `terms_marked`; `terms_clause` and `terms_read` stay exact `0` until `TermsNotice.fade > 0`. | "obs_v6: Terms of Service" & "review gate" tests |
| RNG state, seed, other rooms | Not read. | "hidden state does not reach the observation" |
| Inventory | The passive items held are observed as a list (`items`), justified by the pickup banner that names each one. Optional for the trainer. | "passive items" |

## Visible to a human but not observed

Safe under the rule, but the model has less than a human in these points:

- Banners themselves ("secret room found", animation timing) and the item held overhead — note that the static fair item text rendered in pickup banners (`name`, `tagline`) and the pause screen (`desc`, `maxCharge`) is mirrored in `schema/item_catalog.json` so `Hippocampus` can resolve observed `item_id`s into human-readable text for `Cortex` without exposing any hidden state.
- Enemy speech text, particle effects, explosion flashes, scenery (fireflies, rain, tumbleweed), screen shake.
- Projectile colour beyond the side it belongs to.
- Sprite animation frames, including which exact frames the player sprite is hidden while blinking.
- The Swap File bar under the hearts.

## Review of version 1 (2026-11-18)

| Question | Decision | Version 2 |
|---|---|---|
| Secret-door crack | Observe it. A perfect human player spots it every time. | `doors.crack` |
| Passive items | Expose them as a list; the trainer may leave it out, and probably will at first (most items are a net gain anyway). | `items`, `item_mask`, `hud.items_total` |
| List caps | Kept: 32 enemies, 96 shots, 16 pickups per observation, nearest kept, totals reported. | unchanged |
| Glitch flicker | Follow the screen exactly. | masks follow `hud.js glitchFor` frame by frame |

## Adding a view

1. Read the entity's update and draw code in the pinned game; write down what it draws and what it keeps hidden.
2. Add it to the reviewed table in `observe.js` (and to the vocabulary if it draws a new sprite); extend the
   extractor only with values that are drawn.
3. Add a row to "Reviewed content" above, and extend the screen cross-check so the entity occurs in it.
4. Raise the version, rewrite the snapshot (`node js/node/schema.js --write`), run both suites.
