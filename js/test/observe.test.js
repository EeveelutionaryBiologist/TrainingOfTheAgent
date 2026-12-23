/*
 * Observation v2: the screen is the reference. These tests run the game's own drawing code against a recording
 * canvas (render_probe.js) and require the observation to say the same, and they change hidden state and require
 * the observation not to move.
 */
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { createEnv, getGame, Env, Observe, Scenario, Sim } = require('../node/index.js');
const RP = require('./render_probe.js');
const { decode, bytes, L, V } = require('./obs_helpers.js');

const near = (a, b, tol) => Math.abs(a - b) <= (tol === undefined ? 1e-3 : tol);
const f32 = Math.fround;
const obsOf = (env) => decode(env.observation());
/** Write the observation of the current frame directly (no step), with the clock the HUD draws on, ignoring the review gate's verdict */
const rewrite = (env) => { const missing = env.observer.write(env.B, env.sim.host.clockMs); return { o: obsOf(env), missing }; };

// ---------------------------------------------------------------------------------------------------------------
test('the layout is the frozen version 8', () => {
  const frozen = JSON.parse(fs.readFileSync(path.join(__dirname, '..', '..', 'schema', 'obs_v8.json'), 'utf8'));
  assert.deepEqual(JSON.parse(JSON.stringify(L)), frozen,
    'fields or vocabularies changed: that is a new observation version (bump VERSION, then node js/node/schema.js --write)');
  assert.equal(L.id, 'v8');
  assert.equal(L.version, 8);
  assert.equal(L.bytes % 4, 0);
  for (const f of L.fields) if (f.dtype === 'f4') assert.equal(f.offset % 4, 0, `${f.name} is aligned`);
  const env = createEnv();
  env.reset({ kind: 'test_room', seed: 'O-LAYOUT-1', enemies: ['bug'] });
  assert.equal(env.observer.raw.length, L.bytes);
  assert.deepEqual(Object.keys(env.observation()), L.fields.map((f) => f.name));
});

// ---------------------------------------------------------------------------------------------------------------
/** Everything Renderer.drawRoom draws must be in the observation, and the other way round */
function assertRoomMatchesScreen(env, label) {
  const B = env.B, g = B.game, o = obsOf(env);
  const d = RP.drawRoom(B);
  const take = (list, pred, what) => {
    const i = list.findIndex(pred);
    assert.ok(i >= 0, `${label}: drawn but not observed: ${what}`);
    return list.splice(i, 1)[0];
  };

  // enemies & reviewed bosses: sprite, position and the visible attributes of the body
  const enemies = o.enemies.slice();
  const drawnEnemies = d.sprites.filter((x) => {
    if (!(x.name.startsWith('enemy_') || x.name.startsWith('boss_'))) return false;
    // Stack Trace tail frames/stinger are visual appendages of enemy_stack_trace, not separate enemies
    if (x.name === 'enemy_stack_trace_frame' || x.name === 'enemy_stack_trace_stinger') return false;
    // Graphics Glitch drawUnder draws translucent ghost copies at the landing tile (alpha <= 0.43)
    if (x.name === 'enemy_graphics_glitch' && x.opts && x.opts.alpha < 0.5 && !enemies.some((q) => q.typeName === 'enemy_graphics_glitch' && q.x === f32(x.x) && q.y === f32(x.y))) return false;
    return true;
  });
  for (const s of drawnEnemies) {
    if (s.name.startsWith('boss_monolith')) {
      const e = take(enemies, (q) => q.typeName === s.name && near(q.x, s.x, 4.05) && near(q.y - 26 - q.z, s.y, 1e-2), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: boss flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: boss alpha`);
    } else if (s.name === 'boss_infinite_loop') {
      const e = take(enemies, (q) => q.typeName === s.name && q.x === f32(s.x) && q.y === f32(s.y), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: boss flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: boss alpha`);
      assert.equal(e.scale, f32(s.opts.scale === undefined ? 1 : s.opts.scale), `${label}: boss scale`);
    } else if (s.name.startsWith('boss_stakeholder')) {
      const e = take(enemies, (q) => q.typeName === s.name && near(q.x, s.x, 4.05) && near(q.y - 30, s.y, 6.05), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: boss flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: boss alpha`);
    } else if (s.name.startsWith('boss_rogue_agent_')) {
      const e = take(enemies, (q) => q.typeName === s.name && q.x === f32(s.x) && near(q.y - 14, s.y, 3.05), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: boss flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: boss alpha`);
    } else if (s.name === 'enemy_merge_conflict') {
      const e = take(enemies, (q) => q.typeName === s.name && near(q.x, s.x, 3.05) && near(q.y, s.y, 3.05), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: alpha`);
      assert.equal(e.scale, f32(s.opts.scale), `${label}: scale`);
    } else if (s.name === 'enemy_zombie_process' || s.name === 'enemy_zombie_process_angry') {
      const e = take(enemies, (q) => q.typeName === s.name && q.x === f32(s.x) && (near(q.y, s.y, 1e-2) || near(q.y + 6, s.y, 1e-2)), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flip, s.opts.flipX ? 1 : 0, `${label}: flip`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: alpha`);
      assert.equal(e.scale, f32(s.opts.scale), `${label}: scale`);
    } else if (s.name === 'enemy_cherry_pick' || s.name === 'enemy_cherry_pick_angry') {
      const e = take(enemies, (q) => q.typeName === s.name && q.x === f32(s.x) && near(q.y - q.z, s.y, 1e-2), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flip, s.opts.flipX ? 1 : 0, `${label}: flip`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: alpha`);
    } else if (s.name === 'enemy_detached_head_tag' || s.name === 'enemy_detached_head_tag_glow') {
      const e = take(enemies, (q) => q.typeName === s.name && q.x === f32(s.x) && near(q.y, s.y, 3.05), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flip, s.opts.flipX ? 1 : 0, `${label}: flip`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: alpha`);
    } else if (s.name.startsWith('enemy_stale_branch') || s.name === 'enemy_orphan_commit') {
      const e = take(enemies, (q) => q.typeName === s.name && near(q.x, s.x, 4.05) && near(q.y, s.y, 4.05), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flip, s.opts.flipX ? 1 : 0, `${label}: flip`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: alpha`);
    } else if (s.name === 'boss_octopus_merge' || s.name === 'boss_octopus_merge_tip') {
      const e = take(enemies, (q) => q.typeName === s.name && q.x === f32(s.x) && q.y === f32(s.y), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: boss flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: boss alpha`);
    } else if (s.name.startsWith('boss_friday_deploy')) {
      const e = take(enemies, (q) => q.typeName === s.name && near(q.x, s.x, 4.05) && near(q.y - 18, s.y, 1e-2), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: boss flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: boss alpha`);
    } else if (s.name.startsWith('boss_reviewer')) {
      const e = take(enemies, (q) => q.typeName === s.name && near(q.x, s.x, 4.5) && near(q.y, s.y, 3.5), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: boss flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: boss alpha`);
    } else if (s.name.startsWith('boss_memory_hog')) {
      const e = take(enemies, (q) => q.typeName === s.name && near(q.x, s.x, 4.05) && near(q.y - 14, s.y, 1e-2), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: boss flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: boss alpha`);
    } else if (s.name === 'enemy_honeypot' || s.name === 'enemy_rolling_release' || s.name === 'enemy_rolling_release_open' || s.name === 'enemy_rate_limiter' || s.name === 'enemy_port_scanner' || s.name === 'enemy_port_scanner_port' || s.name === 'enemy_trojan') {
      const e = take(enemies, (q) => q.typeName === s.name && near(q.x, s.x, 4.05) && near(q.y, s.y, 50), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: flash`);
    } else {
      const e = take(enemies, (q) => q.typeName === s.name && q.x === f32(s.x) && q.y === f32(s.y), `${s.name} at ${s.x},${s.y}`);
      assert.equal(e.flip, s.opts.flipX ? 1 : 0, `${label}: flip`);
      assert.equal(e.flash, s.opts.flash ? 1 : 0, `${label}: flash`);
      assert.equal(e.alpha, f32(s.opts.alpha), `${label}: alpha`);
      assert.equal(e.scale, f32(s.opts.scale), `${label}: scale`);
    }
  }
  const remaining = enemies.filter((e) => !(
    (e.typeName === 'enemy_port_scanner' && e.alpha < 0.6) ||
    (e.typeName === 'enemy_trojan' && e.telegraph_kind === 1)
  ));
  assert.equal(remaining.length, 0, `${label}: observed but not drawn: ${JSON.stringify(remaining[0])}`);

  // shadows show the radius and whether something flies (noShadow entities skip shadow check)
  const shadows = d.calls.filter((c) => c.m === 'ellipse' && c.fill === 'rgba(0,0,0,0.16)');
  for (const e of o.enemies) {
    if (e.typeName === 'boss_octopus_merge_tip' || e.typeName === 'enemy_honeypot' || e.typeName === 'enemy_port_scanner_port' || e.typeName === 'enemy_port_scanner' || e.typeName === 'enemy_trojan') continue;
    assert.ok(shadows.some((c) => f32(c.a[0]) === e.x && near(c.a[2], e.r, 1e-3) && near(c.a[1], e.y + e.r * 0.75 + (e.flying ? 10 : 0), 1e-2)),
      `${label}: shadow of ${e.typeName} shows r ${e.r}, flying ${e.flying}`);
  }

  // things on the floor (pickups, pedestals, trapdoor, pipe, disguised mimics)
  const pickups = o.pickups.slice();
  for (const s of d.sprites.filter((x) => x.name.startsWith('pickup_') || x.name === 'trapdoor' || x.name === 'pipe' || x.name === 'pedestal')) {
    if (s.name === 'pedestal') {
      const q = take(pickups, (k) => k.typeName === 'pedestal' && k.x === f32(s.x) && near(k.y + 10, s.y, 1e-2), `${s.name} at ${s.x},${s.y}`);
      if (q.item_kind > 0) {
        const itemName = q.item_kind === 1 ? V.passive_items[q.item_id - 1] : V.active_items[q.item_id - 1];
        const wantSprite = B.ITEMS[itemName] && B.ITEMS[itemName].sprite;
        assert.ok(d.sprites.some((it) => it.name === wantSprite && f32(it.x) === q.x && near(q.y - 28, it.y, 4.05)),
          `${label}: pedestal item sprite "${wantSprite}" drawn above pedestal`);
      }
    } else {
      const q = take(pickups, (k) => k.typeName === s.name && k.x === f32(s.x) && near(k.y, s.y, 2.01), `${s.name} at ${s.x},${s.y}`);
      if (s.name === 'pipe') assert.equal(q.alpha, f32(s.opts.alpha));
    }
  }
  assert.equal(pickups.length, 0, `${label}: observed but not drawn: ${JSON.stringify(pickups[0])}`);
  const prices = d.calls.filter((c) => c.m === 'fillText' && /^\d+¢$/.test(String(c.a[0])) && c.fill !== 'rgba(0,0,0,0.6)');
  assert.deepEqual(prices.map((c) => parseInt(c.a[0], 10)).sort(), o.pickups.filter((q) => q.price).map((q) => q.price).sort(), `${label}: price tags`);

  // familiars (Duck, UnitTest)
  const fams = o.familiars.slice();
  for (const s of d.sprites.filter((x) => x.name === 'familiar_duck' || x.name === 'orbital_test')) {
    if (s.name === 'familiar_duck') {
      take(fams, (k) => k.typeName === 'familiar_duck' && k.x === f32(s.x) && near(k.y - 10, s.y, 2.05), `${s.name} at ${s.x},${s.y}`);
    } else {
      const k = take(fams, (k) => k.typeName === 'orbital_test' && k.x === f32(s.x) && near(k.y, s.y, 1.55), `${s.name} at ${s.x},${s.y}`);
      assert.equal(k.flash, s.opts.flash ? 1 : 0, `${label}: orbital flash`);
    }
  }
  assert.equal(fams.length, 0, `${label}: familiar observed but not drawn: ${JSON.stringify(fams[0])}`);

  // bombs & sprite shots (sprite) and plain shots (a filled circle of the shot's radius)
  const shots = o.shots.slice();
  for (const s of d.sprites.filter((x) => x.name === 'bomb' || x.name === 'shot_bit')) take(shots, (q) => q.typeName === s.name && q.x === f32(s.x) && q.y === f32(s.y), s.name);
  // plain shots are circles in the shot colours; other circles are scenery (fireflies) or highlights
  const shotColors = new Set([B.COLORS.shotPlayer, B.COLORS.shotEnemy, ...g.room.projectiles.map((q) => q.color)]);
  const circles = d.calls.filter((c) => c.m === 'arc' && shotColors.has(c.fill) && c.a[2] <= 20 && c.alpha >= 0.99);
  for (const c of circles) {
    take(shots, (q) => q.typeName !== 'bomb' && q.typeName !== 'shot_bit' && q.x === f32(c.a[0]) && q.y === f32(c.a[1]) && q.r === c.a[2], `shot at ${c.a[0]},${c.a[1]}`);
  }
  assert.equal(shots.length, 0, `${label}: observed but not drawn: ${JSON.stringify(shots[0])}`);
  const teams = new Map(g.room.projectiles.filter((q) => q.constructor === B.Projectile).map((q) => [`${f32(q.x)},${f32(q.y)}`, q.team]));
  for (const q of o.shots) {
    if (q.typeName === 'bomb' || q.typeName === 'shot_bit') continue;
    assert.equal(q.typeName, teams.get(`${q.x},${q.y}`) === 'enemy' ? 'shot_enemy' : 'shot_player', `${label}: shot team`);
  }

  // props: sprite prop_<kind> on a tile, frame 1 when damaged
  const drawnProps = d.sprites.filter((x) => x.name.startsWith('prop_')).map((s) => `${Math.floor(s.x / 64 + 0.05)},${Math.floor(s.y / 64)},${s.name.slice(5)},${s.opts.frame}`).sort();
  const seenProps = [];
  for (let r = 0; r < 9; r++) for (let c = 0; c < 15; c++) { const p = o.prop(c, r); if (p.kind) { seenProps.push(`${c},${r},${p.kind},${p.damaged}`); assert.equal(o.tile(c, r), B.TILES.PROP); } }
  assert.deepEqual(seenProps.sort(), drawnProps, `${label}: props`);

  // player
  const ps = d.sprites.find((x) => x.name.startsWith('player'));
  if (ps) {
    assert.equal(o.player.x, f32(ps.x), `${label}: player x`);
    assert.ok(near(o.player.y, ps.y + 8, 9.01), `${label}: player y`);
    if (/^player_(up|down|left|right)$/.test(ps.name)) assert.equal(V.facings[o.player.facing], ps.name.slice(7), `${label}: facing`);
  } else assert.ok(o.player.invulnerable === 1 || g.player.dead, `${label}: the player sprite is only missing while it blinks`);

  // health bars
  const bars = d.calls.filter((c) => c.m === 'fillRect' && c.fill === '#e04848');
  assert.equal(bars.length, o.enemies.filter((e) => e.hp_shown).length, `${label}: health bars drawn`);
  for (const c of bars) {
    const e = o.enemies.find((q) => q.hp_shown && near(q.x - Math.max(24, q.r * 2) / 2, c.a[0], 1e-2));
    assert.ok(e && near(c.a[2], Math.max(24, e.r * 2) * e.hp_ratio, 1e-3), `${label}: health bar width is the observed ratio`);
  }
}

test('what the renderer draws in the room is what is observed (fight with props, shots and bombs)', () => {
  const env = createEnv();
  let checked = 0, withShots = 0, withBomb = 0, withProps = 0, fading = 0;
  // one room per prop family: crates (floor 2), bushes (3), packages and cartons (4), sandcastles (6)
  for (const [seed, depth] of [['O-ROOM-1', 2], ['O-ROOM-2', 3], ['O-ROOM-3', 4], ['O-ROOM-4', 6]]) {
    env.reset({ kind: 'test_room', seed, depth, layout: 'generated', enemies: [{ id: 'bug', count: 3 }, 'null_pointer', 'memory_leak'], endOn: [], player: { god: true, pushes: 9 } });
    assertRoomMatchesScreen(env, `${seed} reset`);
    fading += obsOf(env).enemies.filter((e) => e.alpha < 1).length;
    const rnd = Sim.mulberry32(Sim.hashString(seed));
    for (let i = 0; i < 260; i++) {
      const ep = env.step(Math.floor(rnd() * 9), Math.floor(rnd() * 5), rnd() < 0.04 ? 1 : 0, 0);
      assert.equal(ep.done, false, ep.fault && ep.fault.message);
      if (i % 3) continue;
      assertRoomMatchesScreen(env, `${seed} decision ${i}`);
      const o = obsOf(env);
      checked++;
      withShots += o.shots.some((q) => q.typeName === 'shot_player') ? 1 : 0;
      withBomb += o.shots.some((q) => q.typeName === 'bomb') ? 1 : 0;
      withProps += env.game.room.props.size ? 1 : 0;
    }
  }
  assert.ok(checked > 300 && withShots > 50 && withBomb > 10 && withProps > 50 && fading > 0, `coverage: ${checked} frames, ${withShots} with shots, ${withBomb} with a bomb, ${withProps} with props, ${fading} fading in`);
});

test('what the renderer draws in the room is what is observed (things on the floor, health bars)', () => {
  const env = createEnv();
  env.reset({ kind: 'test_room', seed: 'O-FLOOR-1', enemies: ['bug', 'bug', 'leaklet'], endOn: [], player: { god: true, credits: 4 } });
  const B = env.B, room = env.game.room;
  let x = 120;
  for (const type of Object.keys(B.PICKUP_TYPES)) { room.pickups.push(new B.Pickup(type, x, 150)); x += 60; }
  room.pickups.push(new B.Pickup('heart', 200, 400, { price: 3 }), new B.Pickup('guardrail', 300, 400, { price: 6 }));
  const opened = new B.Pickup('chest', 400, 400); opened.opened = true; room.pickups.push(opened);
  room.pickups.push(new B.Trapdoor(600, 400), new B.Pipe(700, 400));
  env.game.player.x = 880; env.game.player.y = 500;
  env.game.player.flags.showHp = true;
  for (const e of room.enemies) e.hurt(3, env.game);
  for (let i = 0; i < 80; i++) {
    const ep = env.step(0, 0, 0, 0);
    assert.equal(ep.done, false, ep.fault && ep.fault.message);
    assertRoomMatchesScreen(env, `decision ${i}`);
  }
  const o = obsOf(env);
  assert.equal(o.hud.pickups_total, o.pickups.length);
  assert.ok(o.pickups.length >= 14);
  for (const name of ['pickup_chest_open', 'trapdoor', 'pipe', 'pickup_readme', 'pickup_chest_locked']) assert.ok(o.pickups.some((q) => q.typeName === name), name);
  assert.deepEqual(o.pickups.filter((q) => q.price).map((q) => `${q.typeName}:${q.price}`).sort(), ['pickup_guardrail:6', 'pickup_heart:3']);
  assert.equal(o.pickups.find((q) => q.typeName === 'pipe').alpha, 1, 'the pipe is armed after 0.8 s');
  assert.ok(o.enemies.every((e) => e.hp_shown === 1 && e.hp_ratio < 1));
});

// ---------------------------------------------------------------------------------------------------------------
function assertMinimapMatchesHud(env, label) {
  const B = env.B, { o } = rewrite(env);
  const mm = RP.minimapFromHud(RP.drawHud(B));
  assert.equal(o.hud.minimap_visible, 1);
  let shown = 0;
  for (let gy = 0; gy < 5; gy++) {
    for (let gx = 0; gx < 7; gx++) {
      const want = mm.cells.get(`${gx},${gy}`) || { state: 0, icon: null, scan: null };
      const got = o.map(gx, gy);
      const at = `${label}: map cell ${gx},${gy}`;
      assert.equal(got.state, want.state, `${at} state`);
      assert.equal(V.map_icons[got.icon - 1] || null, want.icon, `${at} icon`);
      assert.equal(V.scan_types[got.scan - 1] || null, want.scan, `${at} scan outline`);
      assert.equal(got.link_right, mm.links.has(`${gx},${gy},right`) ? 1 : 0, `${at} link right`);
      assert.equal(got.link_left, mm.links.has(`${gx - 1},${gy},right`) ? 1 : 0, `${at} link left`);
      assert.equal(got.link_down, mm.links.has(`${gx},${gy},down`) ? 1 : 0, `${at} link down`);
      assert.equal(got.link_up, mm.links.has(`${gx},${gy - 1},down`) ? 1 : 0, `${at} link up`);
      shown += want.state ? 1 : 0;
    }
  }
  // dots on the edge for scanned rooms outside the window
  const dotCells = new Set(mm.edgeDots.map((dot) => {
    const gx = dot.x < RP.MAP.bx + 10 ? 0 : dot.x > RP.MAP.bx + RP.MAP.pw - 10 ? 6 : Math.round((dot.x - RP.MAP.bx - RP.MAP.gap - RP.MAP.cw / 2) / (RP.MAP.cw + RP.MAP.gap));
    const gy = dot.y < RP.MAP.by + 10 ? 0 : dot.y > RP.MAP.by + RP.MAP.ph - 10 ? 4 : Math.round((dot.y - RP.MAP.by - RP.MAP.gap - RP.MAP.ch / 2) / (RP.MAP.ch + RP.MAP.gap));
    return `${gx},${gy}`;
  }));
  const obsDots = new Set();
  for (let gy = 0; gy < 5; gy++) for (let gx = 0; gx < 7; gx++) if (o.map(gx, gy).scan_edge) obsDots.add(`${gx},${gy}`);
  assert.deepEqual([...obsDots].sort(), [...dotCells].sort(), `${label}: edge dots`);
  return { shown, dots: dotCells.size, scans: [...mm.cells.values()].filter((c) => c.scan).length, icons: [...mm.cells.values()].filter((c) => c.icon).length };
}

test('the minimap is what the HUD draws, room by room, with README, scanner and nothing else', () => {
  const env = createEnv();
  const seen = { rooms: 0, cells: 0, dots: 0, scans: 0, icons: 0 };
  const add = (r) => { seen.rooms++; seen.cells += r.shown; seen.dots += r.dots; seen.scans += r.scans; seen.icons += r.icons; };
  for (const [seed, depth] of [['O-MAP-1', 1], ['O-MAP-2', 1], ['O-MAP-3', 2], ['O-MAP-4', 4], ['O-MAP-5', 6]]) {
    env.reset({ kind: 'full_run', seed, depth, player: { god: true } });
    const B = env.B, g = env.game, floor = g.floor;
    const cells = [...floor.cells.values()];
    const hiddenTotal = cells.filter((c) => !c.room.seen).length;
    assert.ok(hiddenTotal > 3, 'most of the floor is unknown at the start');
    add(assertMinimapMatchesHud(env, `${seed} start`));
    const order = cells.filter((c) => c.type !== 'secret');
    order.forEach((cell, i) => {
      if (i === 2) g.player.flags.scanMap = true;                // Deep Packet Inspection from the third room on
      if (i === Math.floor(order.length / 2)) floor.documentMap();   // README.md halfway through
      g.teleport(cell.room);
      add(assertMinimapMatchesHud(env, `${seed} room ${i} (${cell.type})`));
    });
    // what was never seen is not in the observation, wherever the window is
    for (const cell of cells) {
      if (cell.room.seen) continue;
      assert.equal(cell.type, 'secret', 'after the README only secret rooms are still unknown');
      const gx = cell.x - g.room.cell.x + 3, gy = cell.y - g.room.cell.y + 2;
      if (gx >= 0 && gy >= 0 && gx < 7 && gy < 5) {
        const m = obsOf(env).map(gx, gy);
        assert.equal(m.state, 1, 'scanned: outlined like a seen room');
        assert.equal(V.scan_types[m.scan - 1], 'secret');
      }
    }
    g.player.flags.scanMap = false;
    add(assertMinimapMatchesHud(env, `${seed} scanner off`));
  }
  assert.ok(seen.rooms > 40 && seen.cells > 300 && seen.scans > 5 && seen.icons > 40 && seen.dots > 0, JSON.stringify(seen));
});

test('floor map: unseen rooms are absent until the game shows them', () => {
  const env = createEnv();
  env.reset({ kind: 'full_run', seed: 'O-MAP-9', player: { god: true } });
  const g = env.game, cur = g.room.cell;
  const o = obsOf(env);
  let visible = 0;
  for (let gy = 0; gy < 5; gy++) for (let gx = 0; gx < 7; gx++) visible += o.map(gx, gy).state ? 1 : 0;
  const neighbours = Object.values(g.room.doors).filter((d) => !d.edge.hidden).length;
  assert.equal(visible, 1 + neighbours, 'the start room and the rooms behind its visible doors');
  assert.equal(o.map(3, 2).state, 3, 'the current room is in the middle of the window');
  for (const cell of g.floor.cells.values()) {
    const gx = cell.x - cur.x + 3, gy = cell.y - cur.y + 2;
    if (gx < 0 || gy < 0 || gx >= 7 || gy >= 5) continue;
    if (!cell.room.seen) assert.deepEqual(Object.values(o.map(gx, gy)), [0, 0, 0, 0, 0, 0, 0, 0], `room type ${cell.type} at ${gx},${gy} is not on the map yet`);
  }
});

// ---------------------------------------------------------------------------------------------------------------
/** Door sides on whose wall the background bake draws the crack of a hidden door (renderer.js bakeBackground) */
function cracksDrawn(B) {
  const { calls } = RP.bakeRoom(B);
  const sides = new Set();
  let at = null, dots = 0;
  const flush = () => {
    if (at && dots >= 14) {
      for (const dir of V.door_dirs) {
        const dt = B.C.DOOR_TILES[dir];
        if (at[0] === dt.col * 64 + 32 && at[1] === dt.row * 64 + 32) sides.add(dir);
      }
    }
  };
  for (const c of calls) {
    if (c.m === 'translate') { flush(); at = c.a; dots = 0; }
    else if (c.m === 'fillRect' && c.a[2] === 3 && c.a[3] === 3 && c.fill === 'rgba(0,0,0,0.65)') dots++;
  }
  flush();
  return sides;
}

test('secret rooms: a crack on the wall, nothing else, until the door has been blown open', () => {
  const env = createEnv();
  let found = null;
  for (let k = 0; k < 60 && !found; k++) {
    env.reset({ kind: 'full_run', seed: `O-SECRET-${k}`, player: { god: true, pushes: 3 } });
    for (const cell of env.game.floor.cells.values()) {
      if (cell.type === 'secret' || cell.type === 'boss') continue;
      for (const dir of Object.keys(cell.room.doors)) if (cell.room.doors[dir].edge.hidden && !found) found = { cell, dir };
    }
  }
  assert.ok(found, 'a floor with a hidden door');
  const B = env.B, g = env.game, room = found.cell.room, dir = found.dir, door = room.doors[dir];
  room.plannedEnemies = []; room.looseLoot = []; room.props.clear();   // a quiet room: this test is about the door
  for (let i = 0; i < room.tiles.length; i++) if (room.tiles[i] === B.TILES.PROP) room.tiles[i] = B.TILES.FLOOR;
  g.teleport(room);
  const dt = B.C.DOOR_TILES[dir], d = B.DIRS[dir];
  const tx = dt.col - d.dx, ty = dt.row - d.dy;
  g.player.x = tx * 64 + 32; g.player.y = ty * 64 + 32;   // on the floor tile in front of the hidden door
  let ep = env.step(0, 0, 0, 0);
  assert.equal(ep.done, false, ep.fault && ep.fault.message);

  const before = obsOf(env);
  assert.deepEqual(before.doors[dir], { present: 0, kind: null, locked: 0, closed: 0, crack: 1 }, 'no door, only the crack');
  assert.deepEqual([...cracksDrawn(B)], [dir], 'the renderer draws the crack on exactly that wall');
  for (const other of V.door_dirs) if (other !== dir) assert.equal(before.doors[other].crack, 0, `no crack ${other}`);
  assert.equal(before.tile(dt.col, dt.row), B.TILES.WALL, 'the door tile reads as wall');
  assert.equal(room.tiles[dt.row * 15 + dt.col], B.TILES.DOOR, '(the game state knows better)');
  const sgx = 3 + d.dx, sgy = 2 + d.dy;
  assert.deepEqual(Object.values(before.map(sgx, sgy)), [0, 0, 0, 0, 0, 0, 0, 0], 'the secret room is not on the map');
  assert.equal(before.map(3, 2)['link_' + dir], 0, 'and no connection leads to it');
  assertMinimapMatchesHud(env, 'hidden');
  // the same room with an ordinary wall there instead differs by the crack and nothing else
  const hidden = env.observation().doors.slice();
  const hiddenBytes = bytes(env);
  const saved = room.doors[dir];
  delete room.doors[dir];
  room.tiles[dt.row * 15 + dt.col] = B.TILES.WALL;
  env.observer.write(B);
  assert.equal(cracksDrawn(B).size, 0, 'a plain wall has no crack');
  const crackAt = L.fields.find((x) => x.name === 'doors').offset + V.door_dirs.indexOf(dir) * 5 + 4;
  const diff = [];
  for (let i = 0; i < hiddenBytes.length; i++) if (bytes(env)[i] !== hiddenBytes[i]) diff.push(i);
  assert.deepEqual(diff, [crackAt], 'a hidden door and a plain wall differ only in the crack flag');
  assert.equal(hidden[V.door_dirs.indexOf(dir) * 5 + 4], 1);
  room.doors[dir] = saved;
  room.tiles[dt.row * 15 + dt.col] = B.TILES.DOOR;

  // Force Push next to it, through the action space, and wait for the fuse
  ep = env.step(0, 0, 1, 0);
  for (let i = 0; i < 40 && door.edge.hidden; i++) ep = env.step(0, 0, 0, 0);
  assert.equal(door.edge.hidden, false, 'the explosion opened it');
  assert.equal(ep.done, false);
  const after = obsOf(env);
  assert.deepEqual(after.doors[dir], { present: 1, kind: 'secret', locked: 0, closed: 0, crack: 0 });
  assert.equal(cracksDrawn(B).size, 0, 'the crack is gone once the door is open');
  assert.equal(after.tile(dt.col, dt.row), B.TILES.DOOR);
  assert.equal(after.map(sgx, sgy).state, 1, 'now seen on the map');
  assert.equal(V.map_icons[after.map(sgx, sgy).icon - 1], 'secret');
  assert.equal(after.map(3, 2)['link_' + dir], 1);
  assertMinimapMatchesHud(env, 'opened');
});

// ---------------------------------------------------------------------------------------------------------------
test('enemy health: only while the Code Review item draws health bars', () => {
  const env = createEnv();
  env.reset({ kind: 'test_room', seed: 'O-HP-1', enemies: ['bug', 'bug'], endOn: [], player: { god: true } });
  env.step(0, 0, 0, 0);
  const before = bytes(env);
  const [a, b] = env.game.room.enemies;
  a.hp = 3; b.hp = 7;
  env.observer.write(env.B);
  assert.ok(bytes(env).equals(before), 'hit points changed, the observation did not');
  assert.ok(obsOf(env).enemies.every((e) => e.hp_shown === 0 && e.hp_ratio === 0));

  env.game.player.flags.showHp = true;
  env.observer.write(env.B);
  const shown = obsOf(env).enemies.map((e) => e.hp_ratio).sort();
  assert.deepEqual(shown, [f32(3 / 8), f32(7 / 8)]);
  assertRoomMatchesScreen(env, 'bars on');
  a.noHpBar = true;
  env.observer.write(env.B);
  assert.deepEqual(obsOf(env).enemies.map((e) => e.hp_shown).sort(), [0, 1], 'an enemy that suppresses its bar stays unknown');
  assertRoomMatchesScreen(env, 'one bar suppressed');
});

test('boss bar: the ratio the HUD draws, and nothing about a boss before the fight is on screen', () => {
  const env = createEnv({ observe: 'none' });   // megalith has no reviewed view yet, so check bar on bare observer
  const obs = Observe.create(Observe.ID);
  env.reset({ kind: 'test_room', seed: 'O-BOSS-1', boss: 'megalith', player: { god: true } });
  const B = env.B, boss = env.game.room.enemies.find((e) => e.isBoss);
  const missing = obs.write(B);
  assert.deepEqual(missing, ['enemy:megalith'], 'the boss itself is not reviewed');
  let o = decode(obs.f);
  assert.equal(o.enemies.length, 0, 'and is left out');
  assert.deepEqual([o.hud.boss_bar, o.hud.boss_ratio, V.bosses[o.hud.boss_type - 1], o.hud.boss_side_quest], [1, 1, 'megalith', 0]);
  boss.hp = boss.maxHp * 0.25;
  obs.write(B);
  o = decode(obs.f);
  assert.equal(o.hud.boss_ratio, 0.25);
  const bar = RP.drawHud(B).calls.filter((c) => c.m === 'fillRect' && c.a[2] > 0 && c.a[3] === 14 && typeof c.fill === 'object');
  assert.ok(bar.some((c) => near(c.a[2], 460 * 0.25)), 'the red part of the bar is a quarter of 460 px');
  boss.dead = true;
  obs.write(B);
  assert.equal(decode(obs.f).hud.boss_bar, 0, 'no bar without a living boss');
});

// ---------------------------------------------------------------------------------------------------------------
test('Graphics Glitch: the scrambled HUD area is masked exactly on the frames the HUD scrambles it', () => {
  const env = createEnv();
  env.reset({ kind: 'full_run', seed: 'O-GLITCH-1', player: { god: true, health: 3, guardrails: 2, credits: 5 } });
  env.step(0, 0, 0, 0);
  const g = env.game;
  g.player.active = { id: 'ctrl_z', charge: 1 };
  const clean = rewrite(env).o;
  assert.deepEqual([clean.player.health, clean.player.max_health, clean.player.guardrails], [3, 6, 2]);
  assert.deepEqual([clean.player.hearts_visible, clean.player.stats_visible, clean.player.active_visible, clean.hud.minimap_visible], [1, 1, 1, 1]);
  assert.equal(V.active_items[clean.player.active_item - 1], 'ctrl_z');
  assert.ok(clean.player.active_max >= 1 && clean.player.active_charge === 1);
  assert.equal(clean.player.damage, f32(+g.player.stats.damage.toFixed(2)));
  assert.equal(clean.player.fire_rate, f32(+(1 / g.player.stats.fireDelay).toFixed(2)), 'the rate as printed, not the internal delay');

  const areas = {
    hearts: ['hearts_visible', 'health', 'max_health', 'guardrails'],
    stats: ['stats_visible', 'damage', 'fire_rate', 'speed', 'range', 'shot_speed', 'luck'],
    items: ['active_visible', 'active_item', 'active_charge', 'active_max'],
  };
  // Is `kind` scrambled on the HUD as drawn right now? Noise boxes over hearts / active item / minimap, garbled stats.
  const STATIC = 'rgba(16,12,22,0.92)';
  const scrambledOnScreen = (kind) => {
    const hud = RP.drawHud(env.B);
    if (kind === 'minimap') return RP.minimapFromHud(hud).static;
    if (kind === 'stats') {
      const printed = hud.calls.filter((c) => c.m === 'fillText').map((c) => String(c.a[0]));
      return !printed.includes(g.player.stats.damage.toFixed(2));
    }
    const box = kind === 'items' ? [5, 3, 74, 58] : [83, 3, 134, 58];
    return hud.calls.some((c) => c.m === 'fillRect' && c.fill === STATIC && box.every((v, i) => c.a[i] === v));
  };
  const host = env.sim.host, clock0 = host.clockMs;
  for (const kind of ['hearts', 'stats', 'items', 'minimap']) {
    const seen = { masked: 0, shown: 0 };
    // 2.5 s: steady; 0.4 s: the fading phase, where the HUD flickers on its clock. 30 consecutive frames each.
    for (const t of [2.5, 0.4]) for (let fr = 0; fr < 30; fr++) {
      host.clockMs = (fr + 1000) * (1000 / 60);
      g.hudGlitch = { kind, t, dur: 3 };
      const o = rewrite(env).o;
      const onScreen = scrambledOnScreen(kind);
      if (t > 1) assert.equal(onScreen, true, `${kind}: steady glitch is drawn`);
      const masked = kind === 'minimap' ? o.hud.minimap_visible === 0 : o.player[areas[kind][0]] === 0;
      assert.equal(masked, onScreen, `${kind} at t ${t}, frame ${fr}: masked exactly when the HUD scrambles it`);
      seen[masked ? 'masked' : 'shown']++;
      for (const [area, cols] of Object.entries(areas)) {
        for (const c of cols) {
          if (area === kind && masked) assert.equal(o.player[c], 0, `${kind} glitch hides ${c}`);
          else assert.equal(o.player[c], clean.player[c], `${c} is shown as printed`);
        }
      }
      assert.equal(o.hud.minimap_visible, kind === 'minimap' && masked ? 0 : 1);
      let cells = 0;
      for (let gy = 0; gy < 5; gy++) for (let gx = 0; gx < 7; gx++) cells += Object.values(o.map(gx, gy)).reduce((a, b) => a + b, 0);
      assert.equal(cells === 0, kind === 'minimap' && masked, 'the map is blank exactly while the minimap is under static');
      assert.deepEqual([o.player.credits, o.player.pushes, o.player.approvals], [5, clean.player.pushes, 0], 'the counters are never scrambled');
    }
    assert.ok(seen.shown >= 10 && seen.masked >= 40, `${kind}: the fading phase shows the values about half the time (${JSON.stringify(seen)})`);
    // without the clock the observer cannot know the flicker phase and masks the whole glitch
    g.hudGlitch = { kind, t: 0.4, dur: 3 };
    env.observer.write(env.B);
    const o = obsOf(env);
    assert.equal(kind === 'minimap' ? o.hud.minimap_visible : o.player[areas[kind][0]], 0, `${kind}: no clock, masked`);
  }
  host.clockMs = clock0;
  g.hudGlitch = null;
  assert.ok(Buffer.from(env.observer.raw).length && rewrite(env).o.player.health === 3);
});

// ---------------------------------------------------------------------------------------------------------------
test('hidden state does not reach the observation; visible state does', () => {
  const env = createEnv();
  env.reset({ kind: 'test_room', seed: 'O-HIDDEN-1', enemies: ['bug', 'bug', 'memory_leak'], endOn: [], player: { god: true, pushes: 5 } });
  const rnd = Sim.mulberry32(77);
  for (let i = 0; i < 40; i++) env.step(Math.floor(rnd() * 9), 1 + Math.floor(rnd() * 4), i === 30 ? 1 : 0, 0);
  const B = env.B, g = env.game, room = g.room, p = g.player;
  room.pickups.push(new B.Pickup('credit', 300, 300));
  env.observer.write(B);
  const base = bytes(env);
  assert.ok(obsOf(env).shots.length >= 2 && obsOf(env).shots.some((q) => q.typeName === 'bomb'), 'a busy frame');
  const same = (label, change) => { change(); env.observer.write(B); assert.ok(bytes(env).equals(base), `${label} must not change the observation`); };
  const differs = (label, change, undo) => {
    change(); env.observer.write(B);
    assert.ok(!bytes(env).equals(base), `${label} must change the observation`);
    undo(); env.observer.write(B);
    assert.ok(bytes(env).equals(base), `${label} undone`);
  };

  // RNG, seed, bookkeeping
  same('RNG state', () => { g.rng.state = (g.rng.state ^ 0x5a5a5a5a) >>> 0; });
  same('seed', () => { g.seed = 'SOMETHING-ELSE'; });
  same('score and run statistics', () => { g.score.rooms += 3; g.runStats.kills += 7; g.runStats.rooms += 2; });
  // enemy internals
  for (const e of room.enemies) {
    same(`hit points of ${e.id}`, () => { e.hp = Math.max(1, e.hp - 2); e.maxHp += 5; });
    same(`behaviour state of ${e.id}`, () => { e.state.wanderT = 99; e.state.wanderVX = -1; e.state.bumped = true; e.state.secret = 42; });
    same(`timers and parameters of ${e.id}`, () => { e.params.count = 9; e.speed *= 2; e.contactDamage = 5; e.t += 0.01; });
    same(`internal velocity of ${e.id} (as long as the sprite is not mirrored)`, () => { e.vy += 500; e.vx = e.vx < -5 ? -400 : 400; });
  }
  // player internals
  same('fire cooldown', () => { p.fireCooldown = 0.77; });
  same('item state and flags that draw nothing', () => { p.itemState.x = 1; p.flags.homing = true; p.flags.multishot = 3; });
  same('internal velocity and knockback of the player', () => { p.vx += 300; p.vy -= 300; p.kbx = 50; p.kby = 50; });
  // projectiles, bombs, pickups
  for (const q of room.projectiles) {
    if (q instanceof B.Bomb) same('bomb fuse within the slow-blink phase and its damage', () => { q.fuse = Math.max(0.61, q.fuse - 0.2); q.damage = 99; q.radius = 300; });
    else same('shot damage, range, flags, velocity', () => { q.damage = 50; q.range = 9999; q.travel += 5; q.flags.homing = true; q.vx *= 2; });
  }
  same('pickup collect delay', () => { for (const q of room.pickups) q.spawnT = 5; });
  // the rest of the floor
  same('contents of other rooms', () => {
    for (const cell of g.floor.cells.values()) {
      if (cell.room === room) continue;
      cell.room.plannedEnemies = ['trojan', 'hallucination']; cell.room.looseLoot = ['chest']; cell.room.hasReadme = true; cell.room.bossId = 'x';
      cell.room.tiles.fill(B.TILES.PIT); cell.room.cleared = !cell.room.cleared;
    }
  });
  same('type of rooms that are not on the map', () => { for (const cell of g.floor.cells.values()) if (!cell.room.seen) cell.type = 'treasure'; });
  same('floor bookkeeping', () => { g.floor.keyRoom = null; g.floor.readmeRoom = null; g.pipeCooldown = 3; g.pendingBossIntro = true; });
  same('room bookkeeping', () => { room.guaranteedKey = true; room.hasPipe = true; room.spawnPoints.length = 0; room.flowTarget = 5; });

  // positive controls: what is on screen does move it
  differs('player position', () => { p.x += 1; }, () => { p.x -= 1; });
  differs('credits', () => { p.credits += 1; }, () => { p.credits -= 1; });
  differs('health', () => { p.health -= 1; }, () => { p.health += 1; });
  differs('an enemy position', () => { room.enemies[0].y += 2; }, () => { room.enemies[0].y -= 2; });
  differs('an enemy being hit', () => { room.enemies[0].flash = 0.1; }, () => { room.enemies[0].flash = 0; });
  differs('an enemy turning left', () => { room.enemies[0].__vx = room.enemies[0].vx; room.enemies[0].vx = room.enemies[0].__vx < -5 ? 10 : -10; }, () => { room.enemies[0].vx = room.enemies[0].__vx; delete room.enemies[0].__vx; });
  differs('doors closing', () => { room.combatClosed = !room.combatClosed; }, () => { room.combatClosed = !room.combatClosed; });
  differs('a rock', () => { room.tiles[3 * 15 + 3] = B.TILES.ROCK; }, () => { room.tiles[3 * 15 + 3] = B.TILES.FLOOR; });
  differs('the player blinking after a hit', () => { p.invuln = 0.5; }, () => { p.invuln = 0; });
  p.invuln = 0.5; env.observer.write(B);
  const blinking = bytes(env);
  p.invuln = 0.2; env.observer.write(B);
  assert.ok(bytes(env).equals(blinking), 'how long the blinking will last is not observed');
  p.invuln = 0; env.observer.write(B);
  const ghost = room.enemies[0];
  differs('an enemy with neither sprite nor shadow is not listed', () => { ghost.alpha = 0; ghost.noShadow = true; }, () => { ghost.alpha = 1; ghost.noShadow = false; });
  ghost.alpha = 0; ghost.noShadow = true; env.observer.write(B);
  assert.equal(obsOf(env).enemies.length, room.enemies.length - 1);
  assert.equal(obsOf(env).hud.enemies_total, room.enemies.length - 1);
  ghost.alpha = 1; ghost.noShadow = false; env.observer.write(B);
  differs('the floor number', () => { g.depth += 1; }, () => { g.depth -= 1; });
  differs('a passive item held (named on screen by its pickup banner)', () => { p.items.push('rubber_duck'); }, () => { p.items.pop(); });
  differs('the bomb about to go off', () => { for (const q of room.projectiles) if (q instanceof B.Bomb) { q.__f = q.fuse; q.fuse = 0.3; } }, () => { for (const q of room.projectiles) if (q instanceof B.Bomb) { q.fuse = q.__f; delete q.__f; } });
});

// ---------------------------------------------------------------------------------------------------------------
test('passive items: the ones held, in pickup order, each of which was named on screen when it was picked up', () => {
  const env = createEnv();
  env.reset({ kind: 'test_room', seed: 'O-ITEMS-1', enemies: ['bug'], endOn: [], player: { god: true, items: ['cold_brew', 'linter', 'cold_brew'] } });
  const B = env.B, g = env.game, p = g.player;
  let o = obsOf(env);
  assert.deepEqual(o.items, ['cold_brew', 'linter', 'cold_brew'], 'pickup order, repeats included');
  assert.equal(o.hud.items_total, 3);
  assert.equal(o.player.active_item, 0, 'the active item is not in the list (the HUD box shows it)');

  // every way an item reaches the player names it on screen: giveItem sets the banner
  for (const id of ['regex', 'calculator']) {
    p.giveItem(id, g);
    assert.equal(g.bannerState.title, B.ITEMS[id].name, `banner names ${id}`);
  }
  assert.deepEqual(rewrite(env).o.items, ['cold_brew', 'linter', 'cold_brew', 'regex', 'calculator']);

  // beyond the cap the first ones are kept and the total is reported
  while (p.items.length < 70) p.items.push('dark_mode');
  ({ o } = rewrite(env));
  assert.equal(o.items.length, 64);
  assert.deepEqual(o.items.slice(0, 5), ['cold_brew', 'linter', 'cold_brew', 'regex', 'calculator']);
  assert.equal(o.hud.items_total, 70);

  // an id outside the reviewed vocabulary is not shown and is reported to the review gate
  p.items.length = 2;
  p.items.push('not_an_item');
  const r = rewrite(env);
  assert.deepEqual(r.missing, ['item:not_an_item']);
  assert.deepEqual(r.o.items, ['cold_brew', 'linter']);
});

// ---------------------------------------------------------------------------------------------------------------
test('velocities are differences of displayed positions over the last frame', () => {
  const spec = { kind: 'test_room', seed: 'O-VEL-1', enemies: ['bug', 'null_pointer'], endOn: [], player: { god: true, pushes: 3 } };
  const fine = createEnv({ frameSkip: 1 }), coarse = createEnv({ frameSkip: 4 });
  fine.reset(spec); coarse.reset(spec);
  const start = obsOf(coarse);
  assert.ok(start.player.fresh === 1 && start.enemies.every((e) => e.fresh === 1 && e.vx === 0 && e.vy === 0), 'nothing has moved on screen yet');
  const rnd = Sim.mulberry32(5);
  let moving = 0;
  for (let i = 0; i < 120; i++) {
    const a = [Math.floor(rnd() * 9), Math.floor(rnd() * 5)];
    let prev = null, last = null;
    for (let k = 0; k < 4; k++) { prev = last; fine.step(a[0], a[1], 0, 0); last = { p: { x: fine.game.player.x, y: fine.game.player.y }, e: fine.game.room.enemies.map((e) => ({ x: e.x, y: e.y })) }; }
    coarse.step(a[0], a[1], 0, 0);
    const o = obsOf(coarse);
    assert.equal(o.player.fresh, 0);
    assert.equal(o.player.vx, f32((last.p.x - prev.p.x) * 60));
    assert.equal(o.player.vy, f32((last.p.y - prev.p.y) * 60));
    // the same one-frame difference is what the frame-skip-1 environment reports
    const of = obsOf(fine);
    assert.equal(of.player.vx, o.player.vx);
    const byX = (list) => list.slice().sort((x, y) => x.x - y.x);
    byX(o.enemies).forEach((e, n) => {
      const want = byX(last.e.map((q, j) => ({ x: q.x, y: q.y, px: prev.e[j].x, py: prev.e[j].y })))[n];
      assert.equal(e.vx, f32((want.x - want.px) * 60));
      assert.equal(e.vy, f32((want.y - want.py) * 60));
      assert.equal(e.fresh, 0);
    });
    moving += Math.abs(o.player.vx) + Math.abs(o.player.vy) > 1 ? 1 : 0;
  }
  assert.ok(moving > 60);
  // the engine's own velocity is not what is reported: against a wall the player's vx stays set, the sprite stands still
  const walled = createEnv();
  walled.reset({ kind: 'test_room', seed: 'O-VEL-2', enemies: ['bug'], endOn: [], player: { god: true } });
  let o = null;
  for (let i = 0; i < 120; i++) { walled.step(3, 0, 0, 0); o = obsOf(walled); }
  assert.equal(o.player.vx, 0, 'pressed against the left wall');
  assert.ok(Math.abs(walled.game.player.vx) > 50, '(while the engine still holds a velocity)');

  // something that appears in the last frame has no velocity yet
  const one = createEnv({ frameSkip: 1 });
  one.reset(spec);
  one.step(0, 0, 1, 0);
  const bomb = obsOf(one).shots.find((q) => q.typeName === 'bomb');
  assert.deepEqual([bomb.fresh, bomb.vx, bomb.vy], [1, 0, 0]);
  one.step(0, 0, 0, 0);
  assert.equal(obsOf(one).shots.find((q) => q.typeName === 'bomb').fresh, 0);
});

test('lists are ordered by distance on screen; beyond the cap the nearest are kept and the total is reported', () => {
  const env = createEnv();
  env.reset({ kind: 'test_room', seed: 'O-CAP-1', enemies: [{ id: 'bug', count: 40 }], endOn: [], player: { god: true } });
  for (let i = 0; i < 20; i++) env.step(0, 0, 0, 0);
  const o = obsOf(env), p = env.game.player;
  assert.equal(o.hud.enemies_total, 40);
  assert.equal(o.enemies.length, 32);
  const dist = (e) => Math.hypot(e.x - p.x, e.y - p.y);
  const listed = o.enemies.map(dist);
  for (let i = 1; i < listed.length; i++) assert.ok(listed[i] >= listed[i - 1] - 1e-3, 'nearest first');
  const all = env.game.room.enemies.map(dist).sort((a, b) => a - b);
  assert.ok(near(listed[31], all[31], 1e-2), 'the 32 listed are the 32 nearest');
  assert.equal(env.episode.done, false, 'overflow is not an error');
});

// ---------------------------------------------------------------------------------------------------------------
test('review gate: scenarios with unreviewed content are refused', () => {
  const env = createEnv();
  const refused = (spec, what) => assert.throws(() => env.reset(spec), (err) => err instanceof Scenario.ScenarioError && !err.retryable && err.message.includes(`no reviewed view for: ${what}`), JSON.stringify(spec));
  refused({ kind: 'test_room', seed: 'O-GATE-1', enemies: ['cosine_similarity'] }, 'enemy:cosine_similarity');
  refused({ kind: 'test_room', seed: 'O-GATE-1', enemies: ['bug', 'heisenbug'] }, 'enemy:heisenbug');
  refused({ kind: 'test_room', seed: 'O-GATE-1', enemies: ['bit_bucket'] }, 'enemy:bit_bucket');
  refused({ kind: 'test_room', seed: 'O-GATE-1', boss: 'megalith' }, 'enemy:megalith');
  assert.equal(env.episode, null);
  assert.equal(env.reset({ kind: 'test_room', seed: 'O-GATE-1', depth: 4, enemies: ['bug', 'null_pointer', 'memory_leak', 'leaklet', 'flaky_test', 'spaghetti_code', 'microservice', 'race_condition', 'jira_ticket', 'deprecation_warning', 'hallucination', 'merge_conflict', 'zombie_process', 'graphics_glitch', 'stack_trace', 'scope_creep', 'honeypot', 'rolling_release', 'rate_limiter', 'port_scanner', 'trojan'] }).done, false, 'all reviewed enemies are fine');
  assert.equal(env.reset({ kind: 'test_room', seed: 'O-GATE-1', boss: 'monolith' }).done, false, 'monolith is reviewed');
  assert.equal(env.reset({ kind: 'test_room', seed: 'O-GATE-1', depth: 2, boss: 'infinite_loop' }).done, false, 'infinite_loop is reviewed');
  assert.equal(env.reset({ kind: 'test_room', seed: 'O-GATE-1', boss: 'stakeholder' }).done, false, 'stakeholder is reviewed');
  assert.equal(env.reset({ kind: 'test_room', seed: 'O-GATE-1', depth: 2, boss: 'rogue_swarm' }).done, false, 'rogue_swarm is reviewed');
  assert.equal(env.reset({ kind: 'test_room', seed: 'O-GATE-1', depth: 3, boss: 'octopus_merge' }).done, false, 'octopus_merge is reviewed');
  assert.equal(env.reset({ kind: 'test_room', seed: 'O-GATE-1', depth: 4, boss: 'friday_deploy' }).done, false, 'friday_deploy is reviewed');
  assert.equal(env.reset({ kind: 'test_room', seed: 'O-GATE-1', depth: 4, boss: 'reviewer' }).done, false, 'reviewer is reviewed');
  assert.equal(env.reset({ kind: 'test_room', seed: 'O-GATE-1', depth: 4, boss: 'memory_hog' }).done, false, 'memory_hog is reviewed');
  const ids = Object.keys(env.B.ENEMIES);
  assert.deepEqual(L.reviewed.enemies, ['bug', 'null_pointer', 'memory_leak', 'leaklet', 'flaky_test', 'spaghetti_code', 'microservice', 'race_condition', 'jira_ticket', 'deprecation_warning', 'loop_segment', 'hallucination', 'merge_conflict', 'zombie_process', 'graphics_glitch', 'stack_trace', 'cherry_pick', 'stale_branch', 'detached_head', 'detached_head_tag', 'orphan_commit', 'octo_arm', 'scope_creep', 'honeypot', 'rolling_release', 'rate_limiter', 'port_scanner', 'port_scanner_port', 'trojan']);
  assert.deepEqual(L.reviewed.bosses, ['monolith', 'infinite_loop', 'stakeholder', 'rogue_swarm', 'octopus_merge', 'friday_deploy', 'reviewer', 'memory_hog']);
  assert.deepEqual(L.reviewed.familiars, ['Duck', 'UnitTest']);
  assert.ok(ids.length > 30, 'everything else in the game is still behind the gate');
});

test('obs_v8: Floor-4 & Floor-5 enemies, Trojan prop disguise, friday_deploy, reviewer, and memory_hog ReservedMemory obey §3.3', () => {
  const env = createEnv({ frameSkip: 1 });

  // 1. Trojan §3.3 disguise: invisible in enemies/enemies_total while disguised, identical to a real prop in tiles/tile_prop
  env.reset({ kind: 'test_room', seed: 'O-V8-TROJ', depth: 5, layout: 'empty', enemies: ['trojan'], endOn: [], player: { god: true } });
  const tr = env.game.room.enemies.find((e) => e.id === 'trojan');
  assert.ok(tr && tr.state.mode === 'disguised');
  env.game.player.x = 120; env.game.player.y = 120;
  tr.x = 736; tr.y = 416; // tile (11, 6), far from player
  env.observer.write(env.B, env.sim.host.clockMs);
  let o = obsOf(env);
  assert.equal(o.hud.enemies_total, 0, 'disguised Trojan must NOT count in enemies_total');
  assert.equal(o.enemies.length, 0, 'disguised Trojan must NOT appear in enemies');
  assert.equal(o.tile(11, 6), env.B.TILES.PROP, 'disguised Trojan renders as PROP tile');
  assert.equal(o.prop(11, 6).kind, tr.state.kind, 'disguised Trojan tile_prop matches drawn prop sprite');
  assertRoomMatchesScreen(env, 'disguised trojan');
  // Approach to trigger reveal -> bursts into visible enemy_trojan
  env.game.player.x = tr.x - 40; env.game.player.y = tr.y;
  let sawReveal = false, sawChase = false;
  for (let step = 0; step < 90; step++) {
    env.step(0, 0, 0, 0);
    o = obsOf(env);
    if (o.enemies.some((e) => e.typeName === 'enemy_trojan' && e.telegraph_kind === 1)) sawReveal = true;
    if (tr.state.mode === 'chase' && o.enemies.some((e) => e.typeName === 'enemy_trojan')) {
      sawChase = true;
      assert.equal(o.tile(11, 6), env.B.TILES.FLOOR, 'revealed Trojan clears prop tile');
      break;
    }
  }
  assert.ok(sawReveal && sawChase, JSON.stringify({ sawReveal, sawChase }));

  // 2. Floor-4 & Floor-5 enemies: scope_creep, honeypot, rolling_release, rate_limiter, port_scanner + ports
  env.reset({
    kind: 'test_room', seed: 'O-V8-F45-EN', depth: 5, layout: 'empty',
    enemies: ['scope_creep', 'honeypot', 'rolling_release', 'rate_limiter', 'port_scanner'],
    endOn: [], player: { god: true },
  });
  let sawHpPull = false, sawRrAim = false, sawRlAim = false, sawPsTravel = false, sawPsPortLit = false;
  for (let step = 0; step < 540; step++) {
    const ep = env.step(step % 60 < 30 ? 3 : 4, 0, 0, 0);
    assert.equal(ep.done, false);
    o = obsOf(env);
    if (step % 30 === 0) assertRoomMatchesScreen(env, `obs_v8 enemies step ${step}`);
    for (const e of o.enemies) {
      if (e.typeName === 'enemy_honeypot' && e.telegraph_kind === 2) sawHpPull = true;
      if (e.typeName === 'enemy_rolling_release' && e.telegraph_kind === 3) sawRrAim = true;
      if (e.typeName === 'enemy_rate_limiter' && e.telegraph_kind === 3) sawRlAim = true;
      if (e.typeName === 'enemy_port_scanner' && e.telegraph_kind === 3) sawPsTravel = true;
      if (e.typeName === 'enemy_port_scanner_port' && e.telegraph_kind === 1) sawPsPortLit = true;
    }
  }
  assert.ok(sawHpPull && sawRrAim && sawRlAim && sawPsTravel && sawPsPortLit,
    JSON.stringify({ sawHpPull, sawRrAim, sawRlAim, sawPsTravel, sawPsPortLit }));

  // 3. Floor-4 & Floor-5 bosses: friday_deploy (P2 hot sprite + rollbackTell), reviewer (P2 angry + laser/stamp), memory_hog (ReservedMemory tile_hazard + shot_bit)
  for (const bossId of ['friday_deploy', 'reviewer', 'memory_hog']) {
    env.reset({ kind: 'test_room', seed: `O-V8-${bossId.toUpperCase().replace(/_/g, '-')}`, depth: 4, boss: bossId, layout: 'empty', endOn: [], player: { god: true } });
    let sawP2 = false, sawTell = false, sawMemWarn = false, sawMemSpike = false;
    for (let step = 0; step < 720; step++) {
      if (step === 360) {
        const b = env.game.room.enemies.find((e) => e.isBoss && !e.dead);
        if (b) b.hurt(b.maxHp * 0.55, env.game, null);
      }
      const ep = env.step(step % 60 < 30 ? 3 : 4, 0, 0, 0);
      assert.equal(ep.done, false);
      o = obsOf(env);
      if (step % 40 === 0) assertRoomMatchesScreen(env, `obs_v8 ${bossId} step ${step}`);
      const bo = o.enemies.find((e) => e.typeName.startsWith(`boss_${bossId}`));
      if (bo && bo.typeName !== `boss_${bossId}`) sawP2 = true;
      if (bo && bo.telegraph_kind > 0 && bo.telegraph > 0) sawTell = true;
      if (bossId === 'memory_hog') {
        const hz = env.observer.f.tile_hazard;
        for (let k = 0; k < hz.length; k++) {
          if (hz[k] === 1) sawMemWarn = true;
          if (hz[k] === 2) sawMemSpike = true;
        }
      }
    }
    assert.ok(sawP2 && sawTell, `${bossId}: ${JSON.stringify({ sawP2, sawTell })}`);
    if (bossId === 'memory_hog') assert.ok(sawMemWarn && sawMemSpike, `memory_hog hazards: ${JSON.stringify({ sawMemWarn, sawMemSpike })}`);
  }

  // 4. Exhaustive Floor-4 & Floor-5 sweep: 15 random Floor-4 + 15 random Floor-5 dungeons pass obs_v8 with zero gaps
  for (const depth of [4, 5]) {
    for (let i = 0; i < 15; i++) {
      env.reset({ kind: 'full_run', depth, seed: `O-V8-SWEEP-F${depth}-${i}`, player: { god: true } });
      for (const cell of env.game.floor.cells.values()) {
        env.game.teleport(cell.room);
        if (env.game.state === 'bossIntro') env.game.state = 'play';
        const miss = env.observer.write(env.B, env.sim.host.clockMs);
        assert.equal(miss, null, `seed O-V8-SWEEP-F${depth}-${i} room ${cell.type} had unreviewed: ${JSON.stringify(miss)}`);
      }
    }
  }
});

test('obs_v7: Floor-3 enemies (cherry_pick, stale_branch, detached_head+tag, orphan_commit) and octopus_merge obey §3.3', () => {
  const env = createEnv({ frameSkip: 1 });

  // 1. Floor-3 enemies: cherry_pick pair + angry + puff tell + hop z, detached_head + tag + glow tell + lost sprite, orphan_commit fade
  env.reset({
    kind: 'test_room', seed: 'O-V7-F3-EN', depth: 3, layout: 'empty',
    enemies: ['cherry_pick', 'cherry_pick', 'detached_head', 'orphan_commit'],
    endOn: [], player: { god: true },
  });
  let sawCherryAngry = false, sawCherryPuff = false, sawCherryHop = false;
  let sawTagGlow = false, sawDetachedLost = false, sawOrphanFade = false;
  for (let step = 0; step < 720; step++) {
    if (step === 60) {
      // Hurt one cherry to enrage its partner, and kill detached_head_tag so body becomes lost
      const ch = env.game.room.enemies.find((e) => e.id === 'cherry_pick' && !e.dead);
      if (ch) ch.hurt(2, env.game, null);
    }
    if (step === 280) {
      const tag = env.game.room.enemies.find((e) => e.id === 'detached_head_tag' && !e.dead);
      if (tag) tag.hurt(999, env.game, null);
    }
    const ep = env.step(step % 40 < 20 ? 3 : 4, 0, 0, 0);
    assert.equal(ep.done, false);
    const o = obsOf(env);
    if (step % 15 === 0) assertRoomMatchesScreen(env, `obs_v7 enemies step ${step}`);
    for (const e of o.enemies) {
      if (e.typeName === 'enemy_cherry_pick_angry') sawCherryAngry = true;
      if (e.typeName === 'enemy_cherry_pick_angry' && e.telegraph_kind === 1 && e.telegraph > 0) sawCherryPuff = true;
      if ((e.typeName === 'enemy_cherry_pick' || e.typeName === 'enemy_cherry_pick_angry') && e.z > 2) sawCherryHop = true;
      if (e.typeName === 'enemy_detached_head_tag_glow' && e.telegraph_kind === 1 && e.telegraph > 0) sawTagGlow = true;
      if (e.typeName === 'enemy_detached_head_lost') sawDetachedLost = true;
      if (e.typeName === 'enemy_orphan_commit' && e.alpha < 0.9) sawOrphanFade = true;
    }
  }
  assert.ok(sawCherryAngry && sawCherryHop && sawTagGlow && sawDetachedLost && sawOrphanFade,
    JSON.stringify({ sawCherryAngry, sawCherryPuff, sawCherryHop, sawTagGlow, sawDetachedLost, sawOrphanFade }));

  // Verify orphan_commit hidden s.life does NOT leak while life >= fadeAt (§3.3)
  env.reset({ kind: 'test_room', seed: 'O-V7-ORPHAN', depth: 3, enemies: ['orphan_commit'], layout: 'empty', endOn: [], player: { god: true } });
  for (let k = 0; k < 40; k++) env.step(0, 0, 0, 0);
  const orp = env.game.room.enemies.find((e) => e.id === 'orphan_commit');
  assert.ok(orp && orp.state.life > 5);
  const snapOrp = bytes(env);
  orp.state.life -= 1.0;
  env.observer.write(env.B, env.sim.host.clockMs);
  assert.ok(snapOrp.equals(bytes(env)), 'orphan_commit hidden life timer must not leak before fadeAt');

  // 2. Stale Branch: aging sprite progression (_yellow/_brown/_bare) + bare lunge windup ray telegraph
  env.reset({ kind: 'test_room', seed: 'O-V7-STALE', depth: 3, enemies: ['stale_branch'], layout: 'empty', endOn: [], player: { god: true } });
  const sb = env.game.room.enemies.find((e) => e.id === 'stale_branch');
  sb.state.age = 16.0; // advance to bare stage to test windup ray
  let sawBare = false, sawStaleWindup = false;
  for (let step = 0; step < 300; step++) {
    env.step(0, 0, 0, 0);
    const o = obsOf(env);
    if (o.enemies[0] && o.enemies[0].typeName === 'enemy_stale_branch_bare') sawBare = true;
    if (o.enemies[0] && o.enemies[0].telegraph_kind === 3 && o.enemies[0].telegraph > 0) {
      sawStaleWindup = true;
      assertRoomMatchesScreen(env, 'stale_branch bare windup');
      break;
    }
  }
  assert.ok(sawBare && sawStaleWindup, JSON.stringify({ sawBare, sawStaleWindup }));

  // 3. Octopus Merge: hub + 8 visible tips ONLY (inner segments hidden -> total=9), arm & Phase-2 stream telegraphs
  env.reset({ kind: 'test_room', seed: 'O-V7-OCTO', depth: 3, boss: 'octopus_merge', layout: 'special_pillars', endOn: [], player: { god: true } });
  let sawHubAnd8Tips = false, sawArmTell = false, sawTipGlow = false, sawStreamTell = false;
  for (let step = 0; step < 900; step++) {
    if (step === 360) {
      // Push Octopus Merge to Phase 2 (<= 50% HP) to verify stream tell & fire
      const hub = env.game.room.enemies.find((e) => e.id === 'octopus_merge');
      if (hub) hub.hurt(hub.maxHp * 0.55, env.game, null);
    }
    const ep = env.step(step % 60 < 30 ? 3 : 4, 0, 0, 0);
    assert.equal(ep.done, false);
    const o = obsOf(env);
    if (step % 20 === 0) assertRoomMatchesScreen(env, `octopus_merge step ${step}`);
    const tips = o.enemies.filter((e) => e.typeName === 'boss_octopus_merge_tip');
    const hubO = o.enemies.find((e) => e.typeName === 'boss_octopus_merge');
    if (hubO && tips.length === 8 && o.hud.enemies_total === 9) sawHubAnd8Tips = true;
    if (tips.some((t) => (t.telegraph_kind === 2 || t.telegraph_kind === 3) && t.telegraph > 0)) sawArmTell = true;
    if (tips.some((t) => t.telegraph_kind === 1 && t.telegraph > 0)) sawTipGlow = true;
    if (hubO && hubO.telegraph_kind === 1 && hubO.telegraph > 0) sawStreamTell = true;
    if (sawHubAnd8Tips && sawArmTell && sawTipGlow && sawStreamTell) break;
  }
  assert.ok(sawHubAnd8Tips && sawArmTell && sawTipGlow && sawStreamTell,
    JSON.stringify({ sawHubAnd8Tips, sawArmTell, sawTipGlow, sawStreamTell }));

  // 4. Exhaustive Floor-3 sweep: every room across 15 random Floor-3 seeds passes obs_v7 with zero unreviewed flags
  for (let i = 0; i < 15; i++) {
    env.reset({ kind: 'full_run', depth: 3, seed: `O-V7-SWEEP-${i}`, player: { god: true } });
    for (const cell of env.game.floor.cells.values()) {
      env.game.teleport(cell.room);
      if (env.game.state === 'bossIntro') env.game.state = 'play';
      const miss = env.observer.write(env.B, env.sim.host.clockMs);
      assert.equal(miss, null, `seed O-V7-SWEEP-${i} room ${cell.type} had unreviewed: ${JSON.stringify(miss)}`);
    }
  }
});

test('obs_v6: Floor-2 enemies (merge_conflict, zombie_process, graphics_glitch, stack_trace), rogue_swarm, and Terms of Service obey §3.3', () => {
  const env = createEnv({ frameSkip: 1 });

  // 1. Floor-2 enemies: merge_conflict windup ray, zombie_process down/revive + angry sprite, graphics_glitch warn target, stack_trace trace/sting
  env.reset({ kind: 'test_room', seed: 'O-V6-F2-EN', depth: 2, enemies: ['merge_conflict', 'zombie_process', 'graphics_glitch', 'stack_trace'], endOn: [], player: { god: true } });
  let sawMergeTell = false, sawGlitchTell = false, sawStackTell = false, sawZombieDown = false, sawZombieAngry = false;
  for (let step = 0; step < 600; step++) {
    if (step === 60) {
      // Knock zombie_process into down state to verify alpha=0.7 & hidden s.down non-interference
      const zp = env.game.room.enemies.find((e) => e.id === 'zombie_process');
      if (zp) zp.hurt(999, env.game, null);
    }
    const ep = env.step(step % 40 < 20 ? 3 : 4, 0, 0, 0);
    assert.equal(ep.done, false);
    const o = obsOf(env);
    if (step % 10 === 0) assertRoomMatchesScreen(env, `obs_v6 enemies step ${step}`);
    for (const e of o.enemies) {
      if (e.typeName === 'enemy_merge_conflict' && e.telegraph_kind === 3 && e.telegraph > 0) sawMergeTell = true;
      if (e.typeName === 'enemy_graphics_glitch' && e.telegraph_kind === 3 && e.telegraph > 0) sawGlitchTell = true;
      if (e.typeName === 'enemy_stack_trace' && e.telegraph_kind === 3 && e.telegraph > 0) sawStackTell = true;
      if (e.typeName === 'enemy_zombie_process' && e.alpha < 0.75) {
        sawZombieDown = true;
        // Hidden s.down countdown must NOT leak into observation bytes (§3.3)
        const zp = env.game.room.enemies.find((x) => x.id === 'zombie_process');
        if (zp && zp.state.down > 0.3) {
          const snapA = bytes(env);
          const orig = zp.state.down;
          zp.state.down = orig - 0.2;
          env.observer.write(env.B, env.sim.host.clockMs);
          assert.ok(snapA.equals(bytes(env)), 'zombie_process hidden down countdown must not leak');
          zp.state.down = orig;
          env.observer.write(env.B, env.sim.host.clockMs);
        }
      }
      if (e.typeName === 'enemy_zombie_process_angry') sawZombieAngry = true;
    }
  }
  assert.ok(sawGlitchTell && sawStackTell && sawZombieDown && sawZombieAngry,
    JSON.stringify({ sawMergeTell, sawGlitchTell, sawStackTell, sawZombieDown, sawZombieAngry }));

  // Force merge_conflict alignment to verify windup telegraph + renderer match
  env.reset({ kind: 'test_room', seed: 'O-V6-MERGE', depth: 2, enemies: ['merge_conflict'], layout: 'empty', endOn: [], player: { god: true } });
  const mc = env.game.room.enemies[0];
  mc.x = 300; mc.y = 288; env.game.player.x = 600; env.game.player.y = 288;
  for (let step = 0; step < 180; step++) {
    env.step(0, 0, 0, 0);
    const o = obsOf(env);
    if (o.enemies[0] && o.enemies[0].telegraph_kind === 3 && o.enemies[0].telegraph > 0) {
      sawMergeTell = true;
      assertRoomMatchesScreen(env, 'merge_conflict windup');
      break;
    }
  }
  assert.ok(sawMergeTell, 'merge_conflict windup ray observed');

  // 2. Rogue Agent Swarm: all 4 member sprites, formation glow tell, dying ghost, solo dashTell target
  env.reset({ kind: 'test_room', seed: 'O-V6-SWARM', depth: 2, boss: 'rogue_swarm', layout: 'special_pillars', endOn: [], player: { god: true } });
  let sawAll4 = false, sawFormTell = false, sawGhost = false, sawDashTell = false;
  for (let step = 0; step < 900; step++) {
    if (step === 220) {
      // Eliminate 3 members to reach solo phase
      const alive = env.game.room.enemies.filter((e) => !e.dead && e.state.mode !== 'dying');
      for (let k = 0; k < Math.min(3, alive.length - 1); k++) alive[k].hurt(9999, env.game, null);
    }
    const ep = env.step(step % 60 < 30 ? 1 : 2, 0, 0, 0);
    assert.equal(ep.done, false);
    const o = obsOf(env);
    if (step % 15 === 0) assertRoomMatchesScreen(env, `rogue_swarm step ${step}`);
    const names = new Set(o.enemies.map((e) => e.typeName));
    if (names.size === 4 && [...names].every((n) => n.startsWith('boss_rogue_agent_'))) sawAll4 = true;
    if (o.enemies.some((e) => e.telegraph_kind === 1 && e.telegraph > 0)) sawFormTell = true;
    if (o.enemies.some((e) => e.alpha < 0.85)) sawGhost = true;
    if (o.enemies.some((e) => e.telegraph_kind === 3 && e.telegraph > 0)) sawDashTell = true;
    if (sawAll4 && sawFormTell && sawGhost && sawDashTell) break;
  }
  assert.ok(sawAll4 && sawFormTell && sawGhost && sawDashTell,
    JSON.stringify({ sawAll4, sawFormTell, sawGhost, sawDashTell }));

  // 3. Terms of Service (§3.3 fairness): clause & read progress hidden until player enters readRadius (fade > 0)
  let foundTerms = false;
  for (let i = 0; i < 20 && !foundTerms; i++) {
    env.reset({ kind: 'full_run', depth: 2, seed: `O-V6-TERMS-${i}`, player: { god: true } });
    if (!env.game.floor.termsRoom) continue;
    foundTerms = true;
    env.game.teleport(env.game.floor.termsRoom.room);
    // Keep player far (>150 px) from center pedestal
    env.game.player.x = 120; env.game.player.y = 288;
    env.step(0, 0, 0, 0);
    let o = obsOf(env);
    let ped = o.pickups.find((q) => q.typeName === 'pedestal');
    assert.ok(ped && ped.terms_marked === 1, 'Terms pedestal marks fine print from afar');
    assert.equal(ped.terms_clause, 0, 'clause MUST be hidden while TermsNotice fade == 0');
    assert.equal(ped.terms_read, 0, 'read progress MUST be hidden while TermsNotice fade == 0');
    assertRoomMatchesScreen(env, 'terms room afar');

    // Step within readRadius (<150 px) -> TermsNotice fades in -> clause & read progress become visible
    env.game.player.x = ped.x - 80; env.game.player.y = ped.y;
    for (let k = 0; k < 20; k++) env.step(0, 0, 0, 0);
    o = obsOf(env);
    ped = o.pickups.find((q) => q.typeName === 'pedestal');
    assert.ok(ped && ped.terms_marked === 1 && ped.terms_clause >= 1 && ped.terms_read > 0,
      `clause & read bar visible up close: ${JSON.stringify(ped)}`);
    assertRoomMatchesScreen(env, 'terms room close');
  }
  assert.ok(foundTerms, 'found at least one Floor-2 Terms room');

  // 4. Exhaustive Floor-2 sweep: every room across 15 random Floor-2 seeds passes obs_v6 with zero unreviewed flags
  for (let i = 0; i < 15; i++) {
    env.reset({ kind: 'full_run', depth: 2, seed: `O-V6-SWEEP-${i}`, player: { god: true } });
    for (const cell of env.game.floor.cells.values()) {
      env.game.teleport(cell.room);
      if (env.game.state === 'bossIntro') env.game.state = 'play';
      const miss = env.observer.write(env.B, env.sim.host.clockMs);
      assert.equal(miss, null, `seed O-V6-SWEEP-${i} room ${cell.type} had unreviewed: ${JSON.stringify(miss)}`);
    }
  }
});

test('obs_v5: hallucination disguise/reveal, stakeholder, pedestals, and familiars match renderer and obey §3.3', () => {
  const env = createEnv({ frameSkip: 1 });

  // 1. Hallucination (§3.3 mimic fairness): invisible to enemies/enemies_total while disguised, indistinguishable from pickup
  env.reset({ kind: 'test_room', seed: 'O-V5-MIMIC', enemies: ['hallucination'], endOn: [], player: { god: true, items: ['code_review'] } });
  const mim = env.game.room.enemies.find((e) => e.id === 'hallucination');
  mim.x = 760; mim.y = 288; // keep far (>120px) from player
  env.game.player.x = 200; env.game.player.y = 288;
  env.observer.write(env.B, env.sim.host.clockMs);
  let o = obsOf(env);
  assert.equal(o.enemies.length, 0, 'disguised hallucination must NEVER appear in enemies');
  assert.equal(o.hud.enemies_total, 0, 'disguised hallucination must NOT increment enemies_total');
  assert.equal(o.pickups.length, 1, 'disguised hallucination appears only in pickups');
  assert.equal(o.hud.pickups_total, 1);
  assert.equal(o.pickups[0].typeName, env.B.PICKUP_TYPES[mim.state.disguise].sprite);
  assertRoomMatchesScreen(env, 'hallucination disguised');

  // Walk right up to the mimic -> reveals -> vanishes from pickups and enters enemies as enemy_hallucination
  env.game.player.x = mim.x - 40; env.game.player.y = mim.y;
  env.step(0, 0, 0, 0);
  o = obsOf(env);
  assert.equal(o.pickups.length, 0, 'revealed hallucination leaves pickups');
  assert.equal(o.enemies.length, 1, 'revealed hallucination enters enemies');
  assert.equal(o.enemies[0].typeName, 'enemy_hallucination');
  assert.equal(o.enemies[0].hp_shown, 1, 'Code Review shows HP bar only after reveal');
  assertRoomMatchesScreen(env, 'hallucination revealed');

  // 2. The Stakeholder: Phase 1 spiralTell ring + fans "!" -> Phase 2 angry sprite + rechange + retarget
  env.reset({ kind: 'test_room', seed: 'O-V5-STAKE', boss: 'stakeholder', layout: 'special_pillars', endOn: [], player: { god: true } });
  let sawP1 = false, sawP2 = false, sawRing = false, sawWindup = false, sawShots = false;
  for (let step = 0; step < 2400; step++) {
    if (step === 300) {
      const b = env.game.room.enemies.find((e) => e.id === 'stakeholder');
      if (b) b.hp = b.maxHp * 0.35; // trigger Phase 2 rechange
    }
    const ep = env.step(step % 60 < 30 ? 3 : 4, 0, 0, 0);
    assert.equal(ep.done, false);
    o = obsOf(env);
    if (step % 8 === 0) assertRoomMatchesScreen(env, `stakeholder step ${step}`);
    const st = o.enemies.find((e) => e.typeName === 'boss_stakeholder' || e.typeName === 'boss_stakeholder_angry');
    assert.ok(st, `stakeholder present at step ${step}`);
    if (st.typeName === 'boss_stakeholder') sawP1 = true;
    if (st.typeName === 'boss_stakeholder_angry') sawP2 = true;
    if (st.telegraph_kind === 2 && st.telegraph > 0) sawRing = true;
    if (st.telegraph_kind === 1 && st.telegraph > 0) sawWindup = true;
    if (o.shots.some((s) => s.typeName === 'shot_enemy')) sawShots = true;
    if (sawP1 && sawP2 && sawRing && sawWindup && sawShots) break;
  }
  assert.ok(sawP1 && sawP2 && sawRing && sawWindup && sawShots,
    JSON.stringify({ sawP1, sawP2, sawRing, sawWindup, sawShots }));
  const sb = env.game.room.enemies.find((e) => e.id === 'stakeholder');
  const beforeStake = Buffer.from(env.observer.raw);
  sb.state.spin = 1.234; sb.state.spinDir = -sb.state.spinDir; sb.state.qi = 99;
  env.observer.write(env.B, env.sim.host.clockMs);
  assert.ok(beforeStake.equals(Buffer.from(env.observer.raw)), 'stakeholder hidden internals do not leak');

  // 3. Pedestals (Treasure & Shop) + Familiars (Duck & UnitTest)
  env.reset({ kind: 'full_run', seed: 'O-V5-FLOOR1', player: { god: true, items: ['rubber_duck', 'unit_tests'], credits: 99 } });
  const tr = env.game.floor.findType('treasure').room;
  const sh = env.game.floor.findType('shop').room;
  env.game.teleport(tr);
  env.step(0, 0, 0, 0);
  o = obsOf(env);
  const ped = o.pickups.find((q) => q.typeName === 'pedestal');
  assert.ok(ped && ped.item_kind >= 1 && ped.item_id >= 1 && ped.price === 0, `treasure pedestal observed: ${JSON.stringify(ped)}`);
  assert.equal(o.familiars.length, 3, '1 Duck + 2 UnitTest familiars observed');
  assert.deepEqual(o.familiars.map((f) => f.typeName).sort(), ['familiar_duck', 'orbital_test', 'orbital_test']);
  assertRoomMatchesScreen(env, 'treasure room with pedestal + familiars');

  // Shop room: priced pedestals & pickups match price tags
  env.game.teleport(sh);
  env.step(0, 0, 0, 0);
  o = obsOf(env);
  assert.ok(o.pickups.some((q) => q.typeName === 'pedestal' && q.price > 0), 'shop pedestal price observed');
  assertRoomMatchesScreen(env, 'shop room with priced pedestal');

  // 4. Exhaustive Floor-1 sweep: every room across 15 random Floor-1 seeds passes obs_v5 with zero unreviewed flags
  for (let i = 0; i < 15; i++) {
    env.reset({ kind: 'full_run', seed: `O-V5-SWEEP-${i}`, player: { god: true } });
    for (const cell of env.game.floor.cells.values()) {
      env.game.teleport(cell.room);
      if (env.game.state === 'bossIntro') env.game.state = 'play';
      const miss = env.observer.write(env.B, env.sim.host.clockMs);
      assert.equal(miss, null, `seed O-V5-SWEEP-${i} room ${cell.type} had unreviewed: ${JSON.stringify(miss)}`);
    }
  }
});

test('obs_v4: floor-2 enemies (race_condition, jira_ticket, deprecation_warning) and infinite_loop match renderer and hide internals', () => {
  const env = createEnv({ frameSkip: 1 });
  // 1. Floor 2 unseen enemies: race_condition, jira_ticket (rays + scale pump), deprecation_warning ("!" orbit)
  env.reset({ kind: 'test_room', seed: 'O-V4-F2', depth: 2, enemies: ['race_condition', 'jira_ticket', 'deprecation_warning'], endOn: [], player: { god: true } });
  let sawRace = false, sawJiraTell = false, sawJiraPump = false, sawDepTell = false, sawShots = false;
  for (let step = 0; step < 360; step++) {
    const ep = env.step(step % 40 < 20 ? 3 : 4, 0, 0, 0);
    assert.equal(ep.done, false);
    const o = obsOf(env);
    if (step % 5 === 0) assertRoomMatchesScreen(env, `floor2 step ${step}`);
    const rc = o.enemies.find((e) => e.typeName === 'enemy_race_condition');
    const jt = o.enemies.find((e) => e.typeName === 'enemy_jira_ticket');
    const dw = o.enemies.find((e) => e.typeName === 'enemy_deprecation_warning');
    if (rc) sawRace = true;
    if (jt && jt.telegraph_kind === 1 && jt.telegraph > 0) sawJiraTell = true;
    if (jt && jt.scale > 1.02) sawJiraPump = true;
    if (dw && dw.telegraph_kind === 1 && dw.telegraph === 1) sawDepTell = true;
    if (o.shots.some((s) => s.typeName === 'shot_enemy')) sawShots = true;
  }
  assert.ok(sawRace && sawJiraTell && sawJiraPump && sawDepTell && sawShots,
    JSON.stringify({ sawRace, sawJiraTell, sawJiraPump, sawDepTell, sawShots }));

  // Hidden floor-2 internals must not move observation bytes
  const rcE = env.game.room.enemies.find((e) => e.id === 'race_condition');
  const dwE = env.game.room.enemies.find((e) => e.id === 'deprecation_warning');
  const beforeF2 = Buffer.from(env.observer.raw);
  rcE.state.flip = 99.0; rcE.state.sprint = 0; dwE.state.radius = 199; dwE.state.dir = -dwE.state.dir;
  env.observer.write(env.B, env.sim.host.clockMs);
  assert.ok(beforeF2.equals(Buffer.from(env.observer.raw)), 'floor-2 hidden internals do not leak');

  // 2. The Infinite Loop: head + 9 segments, hunt telegraph, segment glow telegraph, and death popping
  env.reset({ kind: 'test_room', seed: 'O-V4-LOOP', depth: 2, boss: 'infinite_loop', layout: 'special_pillars', endOn: [], player: { god: true } });
  let sawHead = false, sawSegs = false, sawHuntTell = false, sawSegTell = false, sawLoopShots = false;
  for (let step = 0; step < 900; step++) {
    const ep = env.step(step % 60 < 30 ? 3 : 4, 0, 0, 0);
    assert.equal(ep.done, false);
    const o = obsOf(env);
    if (step % 6 === 0) assertRoomMatchesScreen(env, `infinite_loop step ${step}`);
    const head = o.enemies.find((e) => e.typeName === 'boss_infinite_loop');
    const segs = o.enemies.filter((e) => e.typeName === 'boss_infinite_loop_segment');
    if (head) sawHead = true;
    if (segs.length === 9) sawSegs = true;
    if (head && head.telegraph_kind === 1 && head.telegraph === 1) sawHuntTell = true;
    if (segs.some((s) => s.telegraph_kind === 1 && s.telegraph > 0)) sawSegTell = true;
    if (o.shots.some((s) => s.typeName === 'shot_enemy')) sawLoopShots = true;
    if (sawHead && sawSegs && sawHuntTell && sawSegTell && sawLoopShots) break;
  }
  assert.ok(sawHead && sawSegs && sawHuntTell && sawSegTell && sawLoopShots,
    JSON.stringify({ sawHead, sawSegs, sawHuntTell, sawSegTell, sawLoopShots }));

  // Hidden infinite_loop internals (pulseT, huntT, u, dir, queued tellIn > 0) must not move observation bytes
  const headE = env.game.room.enemies.find((e) => e.id === 'infinite_loop');
  const beforeLoop = Buffer.from(env.observer.raw);
  headE.state.pulseT = 99; headE.state.huntT = 88; headE.state.u = 1.234; headE.state.dir = -headE.state.dir;
  env.observer.write(env.B, env.sim.host.clockMs);
  assert.ok(beforeLoop.equals(Buffer.from(env.observer.raw)), 'infinite_loop hidden internals do not leak');
});

test('obs_v3: flaky_test, spaghetti_code, microservice and monolith telegraphs match renderer and hide internals', () => {
  const env = createEnv({ frameSkip: 1 });
  // 1. Ranged enemies: flaky_test contracting ring + fade/teleport, spaghetti_code scale wobble + 3-shot fan
  env.reset({ kind: 'test_room', seed: 'O-V3-RANGED', depth: 2, enemies: ['flaky_test', 'spaghetti_code'], endOn: [], player: { god: true } });
  let sawFlakyRing = false, sawFlakyFade = false, sawSpaghettiWobble = false, sawEnemyShots = false;
  for (let step = 0; step < 360; step++) {
    const ep = env.step(step % 40 < 20 ? 3 : 4, 0, 0, 0);
    assert.equal(ep.done, false);
    const o = obsOf(env);
    if (step % 5 === 0) assertRoomMatchesScreen(env, `ranged step ${step}`);
    const ft = o.enemies.find((e) => e.typeName === 'enemy_flaky_test');
    const sc = o.enemies.find((e) => e.typeName === 'enemy_spaghetti_code');
    if (ft && ft.telegraph_kind === 1 && ft.telegraph > 0) {
      const d = RP.drawRoom(env.B);
      const wantR = ft.r + 18 * (1 - ft.telegraph) + 4;
      assert.ok(d.calls.some((c) => c.m === 'arc' && near(c.a[0], ft.x, 1e-2) && near(c.a[1], ft.y, 1e-2) && near(c.a[2], wantR, 0.2)),
        'flaky_test telegraph matches drawn contracting white ring');
      sawFlakyRing = true;
    }
    if (ft && ft.alpha < 0.2) sawFlakyFade = true;
    if (sc && Math.abs(sc.scale - 1) > 0.01) sawSpaghettiWobble = true;
    if (o.shots.some((s) => s.typeName === 'shot_enemy')) sawEnemyShots = true;
  }
  assert.ok(sawFlakyRing && sawFlakyFade && sawSpaghettiWobble && sawEnemyShots,
    JSON.stringify({ sawFlakyRing, sawFlakyFade, sawSpaghettiWobble, sawEnemyShots }));

  // 2. The Monolith: Phase 1 stomp & volley -> Phase 2 cracked sprite, microservices, leap target ring + airborne z
  env.reset({ kind: 'test_room', seed: 'O-V3-MONO', boss: 'monolith', layout: 'special_pillars', endOn: [], player: { god: true } });
  let sawP1 = false, sawP2 = false, sawStomp = false, sawVolley = false, sawLeap = false, sawMicro = false;
  for (let step = 0; step < 3000; step++) {
    if (step === 220) {
      const b = env.game.room.enemies.find((e) => e.id === 'monolith');
      if (b) b.hp = b.maxHp * 0.45; // trigger Phase 2 decompose
    }
    const ep = env.step(step % 60 < 30 ? 3 : 4, 0, 0, 0);
    assert.equal(ep.done, false);
    const o = obsOf(env);
    if (step % 6 === 0) assertRoomMatchesScreen(env, `monolith step ${step}`);
    const m = o.enemies.find((e) => e.typeName === 'boss_monolith' || e.typeName === 'boss_monolith_cracked');
    assert.ok(m, `monolith present at step ${step}`);
    if (m.typeName === 'boss_monolith') sawP1 = true;
    if (m.typeName === 'boss_monolith_cracked') sawP2 = true;
    if (m.telegraph_kind === 1) sawVolley = true;
    if (m.telegraph_kind === 2) {
      const d = RP.drawRoom(env.B);
      assert.ok(d.calls.some((c) => c.m === 'ellipse' && c.stroke === '#ff5040' && near(c.a[0], m.x, 1e-2)),
        'monolith stomp telegraph matches drawn red ring');
      sawStomp = true;
    }
    if (m.telegraph_kind === 3 && m.z > 10) {
      assert.ok(m.tx > 0 && m.ty > 0, 'leap target ring coordinates observed');
      sawLeap = true;
    }
    if (o.enemies.some((e) => e.typeName === 'enemy_microservice')) sawMicro = true;
    if (sawP1 && sawP2 && sawStomp && sawVolley && sawLeap && sawMicro) break;
  }
  assert.ok(sawP1 && sawP2 && sawStomp && sawVolley && sawLeap && sawMicro,
    JSON.stringify({ sawP1, sawP2, sawStomp, sawVolley, sawLeap, sawMicro }));

  // Hidden monolith internals (last attack, ringOff, spawnCd) must not move observation bytes
  const b = env.game.room.enemies.find((e) => e.id === 'monolith');
  const before = Buffer.from(env.observer.raw);
  b.state.last = 'stomp'; b.state.ringOff = 2.718; b.state.spawnCd = 99.0;
  env.observer.write(env.B, env.sim.host.clockMs);
  assert.ok(before.equals(Buffer.from(env.observer.raw)), 'monolith hidden internals do not leak');
});

test('review gate: an unreviewed thing appearing mid-episode ends the episode, not the game instance', () => {
  const env = createEnv();
  const start = () => env.reset({ kind: 'full_run', seed: 'O-GATE-2', player: { god: true } });
  const cases = [
    ['an unreviewed deep enemy (Cosine Similarity)', (B, g) => g.spawnEnemy('cosine_similarity', 300, 300), 'enemy:cosine_similarity'],
    ['an unreviewed boss (Megalith)', (B, g) => g.spawnBoss('megalith', 480, 200), 'enemy:megalith'],
    ['an unknown Terms of Service clause', (B, g) => { g.room.pickups.push(new B.Pedestal('cold_brew', 480, 288, { terms: { clause: { sec: '1.1', fx: 'test', add: {} } } })); }, 'terms clause:1.1'],
    ['an unreviewed familiar', (B, g) => g.followers.push(new (class Duck { constructor() { this.x = 0; this.y = 0; } update() {} draw() {} })()), 'familiar:Duck'],
    ['an unknown kind of projectile', (B, g) => g.room.projectiles.push(new (class Laser { constructor() { this.x = 5; this.y = 5; } update() {} draw() {} })()), 'projectile:Laser'],
    ['a shot with a sprite of its own', (B, g) => { const q = g.spawnProjectile({ x: 100, y: 100, vx: 0, vy: 0, team: 'enemy' }); q.sprite = 'enemy_bug_special'; const has = B.hasSprite; B.hasSprite = (n) => n === 'enemy_bug_special' || has(n); }, 'projectile sprite:enemy_bug_special'],
    ['a reviewed enemy that swaps its sprite', (B, g) => { const e = g.spawnEnemy('bug', 300, 300); e.spriteName = 'enemy_bug_angry'; }, 'enemy:bug'],
    ['an active item outside the vocabulary', (B, g) => { g.player.active = { id: 'mystery_box', charge: 0 }; }, 'active:mystery_box'],
  ];
  for (const [label, setup, what] of cases) {
    let ep = start();
    const built = env.instancesBuilt, inst = env.inst;
    assert.equal(env.step(0, 0, 0, 0).done, false);
    setup(env.B, env.game);
    ep = env.step(0, 0, 0, 0);
    assert.equal(ep.done, true, label);
    assert.deepEqual([ep.reason, ep.truncated, ep.terminated], ['unreviewed', true, false], label);
    assert.equal(ep.fault.kind, 'unreviewed');
    assert.ok(ep.fault.what.includes(what), `${label}: ${ep.fault.what}`);
    assert.equal(ep.fault.seed, 'O-GATE-2');
    assert.equal(env.broken, false, 'the game itself did nothing wrong');
    const o = obsOf(env);
    assert.equal(o.enemies.filter((e) => !['enemy_bug', 'enemy_null_pointer', 'enemy_memory_leak', 'enemy_leaklet'].includes(e.typeName)).length, 0, 'the unreviewed thing is not shown');
    if (label.includes('sprite of its own')) { env.inst = null; env.sim = null; }   // that case patched the instance: drop it
    else { start(); assert.equal(env.instancesBuilt, built); assert.equal(env.inst, inst); }
  }
});

test('the views are tied to the reviewed game: a behaviour that starts drawing something is noticed', () => {
  const game = getGame();
  const make = () => { const inst = game.createInstance(); inst.B.BEHAVIORS.wander.drawOver = () => {}; return inst; };
  const env = new Env(make, {});
  const ep = env.reset({ kind: 'test_room', seed: 'O-DRIFT-1', enemies: ['bug'] });
  assert.equal(ep.reason, 'fault');
  assert.match(ep.fault.message, /differs from the reviewed version.*"wander".*draws something of its own/);
  assert.ok(Buffer.from(env.observer.raw).every((b) => b === 0), 'and nothing is shown');
  assert.doesNotThrow(() => Observe.verifyGame(game.createInstance().B));
});

test('observe "none": no observation, no gate; after a game fault the observation is blank', () => {
  const none = createEnv({ observe: 'none' });
  assert.equal(none.observer, null);
  assert.equal(none.observation(), null);
  assert.equal(none.reset({ kind: 'test_room', seed: 'O-NONE-1', enemies: ['hallucination', 'trojan'], endOn: [] }).done, false);
  assert.throws(() => createEnv({ observe: 'v0' }), /unknown observation/);

  const env = createEnv();
  env.reset({ kind: 'test_room', seed: 'O-NONE-2', enemies: ['bug'] });
  env.step(0, 0, 0, 0);
  assert.ok(Buffer.from(env.observer.raw).some((b) => b !== 0));
  env.game.room.update = () => { throw new Error('boom'); };
  assert.equal(env.step(0, 0, 0, 0).reason, 'fault');
  assert.ok(Buffer.from(env.observer.raw).every((b) => b === 0));
});

test('the observation is the same for both load profiles and does not disturb the game', () => {
  const spec = { kind: 'test_room', seed: 'O-DET-1', layout: 'generated', enemies: ['bug', 'bug', 'null_pointer', 'memory_leak'], maxPlayFrames: 1200, player: { pushes: 2 } };
  const lean = createEnv({ record: true }), full = createEnv({ profile: 'full', record: true }), blind = createEnv({ observe: 'none', record: true });
  let a = lean.reset(spec), b = full.reset(spec), c = blind.reset(spec);
  const rnd = Sim.mulberry32(11);
  while (!a.done) {
    const act = [Math.floor(rnd() * 9), Math.floor(rnd() * 5), rnd() < 0.02 ? 1 : 0, 0];
    a = lean.step(...act); b = full.step(...act); c = blind.step(...act);
    assert.ok(bytes(lean).equals(bytes(full)), `decision ${a.decisions}`);
  }
  assert.deepEqual([b.done, c.done, b.reason, c.reason], [true, true, a.reason, a.reason]);
  assert.equal(lean.transcript().signature, blind.transcript().signature, 'observing changes nothing in the game');
  assert.equal(lean.transcript().signature, full.transcript().signature);
});
