/*
 * observe.js — the fair observation, version 5 (REQUIREMENTS §3.3, R7–R9). Spec: docs/observation-spec.md.
 *
 * HARD RULE: the model never receives state a human player could not see on screen at that moment.
 * This file is therefore an ALLOWLIST. Every value it writes is produced by an explicit extractor that names the
 * place in the game's renderer where the value becomes visible (src/render/renderer.js, src/render/hud.js, the
 * entity's own draw method). Nothing is copied from game state by default and filtered afterwards.
 *
 * Review gate: every thing in the room must have a reviewed view, i.e. an entry below that says what it shows.
 * Anything else (an enemy id, projectile class, pickup class, prop kind, familiar, sprite) is reported by
 * write() as "unreviewed"; the environment then ends the episode instead of showing the model something
 * nobody has checked, or hiding something a human would see.
 *
 * Kinematics are differences of displayed positions between the last two frames, never the engine's vx/vy.
 *
 * One field is a memory of the screen rather than the screen of this frame: `items`, the passive items held, in
 * pickup order. Every passive item reaches the player through Player.giveItem, which puts its name on screen in
 * a banner. A trainer that wants the strict "this frame only" view drops the field.
 *
 * Deliberately NOT observed (a human sees them, the model does not; safe, but a known gap):
 *   banners themselves, the item held overhead after a pickup, floating enemy text, projectile colour, particle
 *   effects.
 *
 * No Node dependencies: CommonJS module in Node, global `BotaObserve` in a browser page.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.BotaObserve = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const ID = 'v8';
  const VERSION = 8;
  const FPS = 60;

  // ---- vocabularies (frozen for version 8; index 0 always means "none") -------------------------------------
  // Entity types are the names of the sprites the game draws, so "type" is what is on screen by construction.
  const SPRITES = [
    'enemy_bug', 'enemy_null_pointer', 'enemy_memory_leak', 'enemy_leaklet',
    'shot_player', 'shot_enemy', 'bomb',
    'pickup_heart_half', 'pickup_heart', 'pickup_guardrail', 'pickup_credit', 'pickup_credit5', 'pickup_push',
    'pickup_push2', 'pickup_approval', 'pickup_chest', 'pickup_readme', 'pickup_chest_locked', 'pickup_chest_open',
    'trapdoor', 'pipe',
    'enemy_flaky_test', 'enemy_spaghetti_code', 'enemy_microservice',
    'boss_monolith', 'boss_monolith_cracked',
    'enemy_race_condition', 'enemy_jira_ticket', 'enemy_deprecation_warning',
    'boss_infinite_loop', 'boss_infinite_loop_segment',
    'enemy_hallucination', 'boss_stakeholder', 'boss_stakeholder_angry',
    'pedestal', 'familiar_duck', 'orbital_test',
    'enemy_merge_conflict', 'enemy_zombie_process', 'enemy_zombie_process_angry',
    'enemy_graphics_glitch', 'enemy_stack_trace',
    'boss_rogue_swarm', 'boss_rogue_agent_a', 'boss_rogue_agent_b', 'boss_rogue_agent_c', 'boss_rogue_agent_d',
    'enemy_cherry_pick', 'enemy_cherry_pick_angry',
    'enemy_stale_branch', 'enemy_stale_branch_yellow', 'enemy_stale_branch_brown', 'enemy_stale_branch_bare',
    'enemy_detached_head', 'enemy_detached_head_lost',
    'enemy_detached_head_tag', 'enemy_detached_head_tag_glow',
    'enemy_orphan_commit',
    'boss_octopus_merge', 'boss_octopus_merge_tip',
    'enemy_scope_creep', 'enemy_honeypot', 'enemy_rolling_release', 'enemy_rolling_release_open',
    'enemy_rate_limiter', 'enemy_port_scanner', 'enemy_port_scanner_port', 'enemy_trojan',
    'boss_friday_deploy', 'boss_friday_deploy_hot',
    'boss_reviewer', 'boss_reviewer_angry',
    'boss_memory_hog', 'boss_memory_hog_frag',
    'shot_bit',
  ];
  const TELEGRAPH_KINDS = ['windup', 'ring', 'target'];
  const TILE_HAZARDS = ['mem_warn', 'mem_spike'];
  const ITEM_KINDS = ['passive', 'active'];
  const TERMS_CLAUSES = ['4.2', '7.1', '9.3', '12.8', '15.4', '18.6', '2.1', '3.7', '11.2', '14.9', '21.5', '30.0'];
  const DOOR_KINDS = ['normal', 'boss', 'treasure', 'shop', 'terms', 'secret'];
  const DOOR_DIRS = ['up', 'right', 'down', 'left'];
  const PROP_KINDS = ['crate', 'bush', 'package', 'carton', 'sandcastle'];
  const ACTIVE_ITEMS = ['regenerate_response', 'stop_generating', 'rm_rf', 'compact', 'ctrl_z'];
  const PASSIVE_ITEMS = ['cold_brew', 'extra_gpu', 'offbrand_gpu', 'mech_keyboard', 'stack_overflow', 'context_window',
    'prompt_caching', 'tab_completion', 'max_effort', 'monorepo', 'kubernetes', 'blockchain', 'technical_debt',
    'temperature', 'few_shot', 'regex', 'chain_of_thought', 'confident_hallucination', 'linter', 'dark_mode',
    'microservices', 'vibe_coding', 'the_cloud', 'rlhf', 'long_term_support', 'swap_file', 'electron_app',
    'reserved_instances', 'graceful_degradation', 'calculator', 'deep_packet_inspection', 'von_neumann',
    'sharp_left_turn', 'to_the_moon', 'constitutional_guardrails', 'retry_backoff', 'code_review', 'daily_standup',
    'lgtm', 'off_by_one', 'yaml_config', 'git_blame', 'rubber_duck', 'unit_tests', 'copy_paste', 'on_call_pager',
    'garbage_collector', 'seed_funding', 'benchmark_overfitting', 'feature_flag'];
  const BOSSES = ['monolith', 'stakeholder', 'friday_deploy', 'infinite_loop', 'rogue_swarm', 'agent_swarm', 'reviewer',
    'octopus_merge', 'nested_loop', 'megalith', 'shareholder', 'memory_hog', 'ransomware', 'system_prompt'];
  const MAP_ICONS = ['boss', 'treasure', 'shop', 'secret', 'terms'];
  const SCAN_TYPES = ['boss', 'secret'];
  const TILE_CLASSES = ['floor', 'wall', 'rock', 'block', 'pit', 'spikes', 'door', 'prop', 'cactus'];
  const FACINGS = ['up', 'down', 'left', 'right'];

  // ---- reviewed enemies & bosses ------------------------------------------------------------------------------
  // `customDraw`: null = body-only (AI.drawBody + shadow, no custom draw/drawUnder/drawOver hooks);
  // 'drawOver' / 'drawUnder' / 'draw' = reviewed custom draw hook (verified by verifyGame).
  const ENEMIES = {
    bug: { sprite: 'enemy_bug', behavior: 'wander', customDraw: null },
    null_pointer: { sprite: 'enemy_null_pointer', behavior: 'fly_chase', customDraw: null },
    memory_leak: { sprite: 'enemy_memory_leak', behavior: 'split', customDraw: null },
    leaklet: { sprite: 'enemy_leaklet', behavior: 'chase', customDraw: null },
    flaky_test: { sprite: 'enemy_flaky_test', behavior: 'blink', customDraw: 'drawOver' },
    spaghetti_code: { sprite: 'enemy_spaghetti_code', behavior: 'shooter', customDraw: null },
    microservice: { sprite: 'enemy_microservice', behavior: 'chase', customDraw: null },
    race_condition: { sprite: 'enemy_race_condition', behavior: 'zigzag', customDraw: null },
    jira_ticket: { sprite: 'enemy_jira_ticket', behavior: 'turret', customDraw: 'drawUnder' },
    deprecation_warning: { sprite: 'enemy_deprecation_warning', behavior: 'orbit', customDraw: 'drawOver' },
    loop_segment: { sprite: 'boss_infinite_loop_segment', behavior: 'worm_segment', customDraw: 'draw' },
    hallucination: { sprite: 'enemy_hallucination', behavior: 'mimic', customDraw: 'draw' },
    merge_conflict: { sprite: 'enemy_merge_conflict', behavior: 'charge', customDraw: 'draw' },
    zombie_process: { sprite: 'enemy_zombie_process', altSprites: ['enemy_zombie_process_angry'], behavior: 'revive', customDraw: 'draw' },
    graphics_glitch: { sprite: 'enemy_graphics_glitch', behavior: 'glitch', customDraw: 'drawUnder' },
    stack_trace: { sprite: 'enemy_stack_trace', behavior: 'stack_trace', customDraw: 'draw' },
    cherry_pick: { sprite: 'enemy_cherry_pick', altSprites: ['enemy_cherry_pick_angry'], behavior: 'cherry', customDraw: 'draw' },
    stale_branch: { sprite: 'enemy_stale_branch', altSprites: ['enemy_stale_branch_yellow', 'enemy_stale_branch_brown', 'enemy_stale_branch_bare'], behavior: 'stale', customDraw: 'draw' },
    detached_head: { sprite: 'enemy_detached_head', altSprites: ['enemy_detached_head_lost'], behavior: 'detached_body', customDraw: 'drawUnder' },
    detached_head_tag: { sprite: 'enemy_detached_head_tag', altSprites: ['enemy_detached_head_tag_glow'], behavior: 'detached_tag', customDraw: 'draw' },
    orphan_commit: { sprite: 'enemy_orphan_commit', behavior: 'orphan', customDraw: 'draw' },
    octo_arm: { sprite: 'boss_octopus_merge_tip', behavior: 'octo_arm', customDraw: 'draw' },
    scope_creep: { sprite: 'enemy_scope_creep', behavior: 'grow', customDraw: null },
    honeypot: { sprite: 'enemy_honeypot', behavior: 'honeypot', customDraw: 'draw' },
    rolling_release: { sprite: 'enemy_rolling_release', altSprites: ['enemy_rolling_release_open'], behavior: 'rolling_release', customDraw: 'draw' },
    rate_limiter: { sprite: 'enemy_rate_limiter', behavior: 'rate_limiter', customDraw: 'draw' },
    port_scanner: { sprite: 'enemy_port_scanner', behavior: 'port_scanner', customDraw: 'draw' },
    port_scanner_port: { sprite: 'enemy_port_scanner_port', behavior: 'scanner_port', customDraw: 'draw' },
    trojan: { sprite: 'enemy_trojan', behavior: 'trojan', customDraw: 'draw' },
  };
  const REVIEWED_BOSSES = {
    monolith: { sprite: 'boss_monolith', phase2Sprite: 'boss_monolith_cracked', behavior: 'monolith' },
    infinite_loop: { sprite: 'boss_infinite_loop', behavior: 'infinite_loop' },
    stakeholder: { sprite: 'boss_stakeholder', phase2Sprite: 'boss_stakeholder_angry', behavior: 'stakeholder' },
    rogue_swarm: { sprite: 'boss_rogue_swarm', memberSprites: ['boss_rogue_agent_a', 'boss_rogue_agent_b', 'boss_rogue_agent_c', 'boss_rogue_agent_d'], behavior: 'rogue_swarm' },
    octopus_merge: { sprite: 'boss_octopus_merge', behavior: 'octopus_merge' },
    friday_deploy: { sprite: 'boss_friday_deploy', phase2Sprite: 'boss_friday_deploy_hot', behavior: 'friday_deploy' },
    reviewer: { sprite: 'boss_reviewer', phase2Sprite: 'boss_reviewer_angry', behavior: 'reviewer' },
    memory_hog: { sprite: 'boss_memory_hog', phase2Sprite: 'boss_memory_hog_frag', behavior: 'memory_hog' },
  };

  // ---- layout -------------------------------------------------------------------------------------------------
  const CAP = { enemies: 32, shots: 96, pickups: 16, items: 64, familiars: 16 };
  const MAP_W = 7, MAP_H = 5;      // the minimap window, as in hud.js
  const COLS = 15, ROWS = 9;

  const PLAYER = ['x', 'y', 'vx', 'vy', 'fresh', 'facing', 'invulnerable', 'floating',
    'hearts_visible', 'health', 'max_health', 'guardrails',
    'credits', 'pushes', 'approvals',
    'stats_visible', 'damage', 'fire_rate', 'speed', 'range', 'shot_speed', 'luck',
    'active_visible', 'active_item', 'active_charge', 'active_max',
    'lock_active', 'lock_pushes', 'lock_fire'];
  const HUD = ['depth', 'clock', 'minimap_visible', 'boss_bar', 'boss_type', 'boss_ratio', 'boss_side_quest',
    'enemies_total', 'shots_total', 'pickups_total', 'items_total'];
  const ENEMY = ['type', 'x', 'y', 'vx', 'vy', 'fresh', 'r', 'scale', 'alpha', 'flip', 'flash', 'frozen', 'flying',
    'hp_shown', 'hp_ratio', 'z', 'telegraph_kind', 'telegraph', 'tx', 'ty'];
  const SHOT = ['type', 'x', 'y', 'vx', 'vy', 'fresh', 'r', 'urgent'];
  const PICKUP = ['type', 'x', 'y', 'vx', 'vy', 'fresh', 'r', 'alpha', 'price', 'item_kind', 'item_id',
    'terms_marked', 'terms_clause', 'terms_read'];
  const FAMILIAR = ['type', 'x', 'y', 'vx', 'vy', 'fresh', 'r', 'flash'];
  const DOOR = ['present', 'kind', 'locked', 'closed', 'crack'];
  const MINIMAP = ['state', 'icon', 'link_up', 'link_right', 'link_down', 'link_left', 'scan', 'scan_edge'];

  // Order matters only inside each dtype group; floats come first so every float field is 4-byte aligned.
  const FIELDS = [
    { name: 'player', dtype: 'f4', shape: [PLAYER.length], columns: PLAYER },
    { name: 'hud', dtype: 'f4', shape: [HUD.length], columns: HUD },
    { name: 'enemies', dtype: 'f4', shape: [CAP.enemies, ENEMY.length], columns: ENEMY },
    { name: 'shots', dtype: 'f4', shape: [CAP.shots, SHOT.length], columns: SHOT },
    { name: 'pickups', dtype: 'f4', shape: [CAP.pickups, PICKUP.length], columns: PICKUP },
    { name: 'familiars', dtype: 'f4', shape: [CAP.familiars, FAMILIAR.length], columns: FAMILIAR },
    { name: 'tiles', dtype: 'u1', shape: [ROWS, COLS] },
    { name: 'tile_prop', dtype: 'u1', shape: [ROWS, COLS] },
    { name: 'tile_damaged', dtype: 'u1', shape: [ROWS, COLS] },
    { name: 'tile_hazard', dtype: 'u1', shape: [ROWS, COLS] },
    { name: 'doors', dtype: 'u1', shape: [4, DOOR.length], columns: DOOR },
    { name: 'minimap', dtype: 'u1', shape: [MAP_H, MAP_W, MINIMAP.length], columns: MINIMAP },
    { name: 'enemy_mask', dtype: 'u1', shape: [CAP.enemies] },
    { name: 'shot_mask', dtype: 'u1', shape: [CAP.shots] },
    { name: 'pickup_mask', dtype: 'u1', shape: [CAP.pickups] },
    { name: 'familiar_mask', dtype: 'u1', shape: [CAP.familiars] },
    { name: 'items', dtype: 'u1', shape: [CAP.items] },
    { name: 'item_mask', dtype: 'u1', shape: [CAP.items] },
  ];
  const SIZE = { f4: 4, u1: 1 };
  let BYTES = 0;
  for (const f of FIELDS) {
    f.count = f.shape.reduce((a, b) => a * b, 1);
    f.offset = BYTES;
    BYTES += f.count * SIZE[f.dtype];
  }
  BYTES = (BYTES + 3) & ~3;

  const LAYOUT = {
    id: ID, version: VERSION, bytes: BYTES,
    fields: FIELDS.map((f) => ({ name: f.name, dtype: f.dtype, shape: f.shape, offset: f.offset, columns: f.columns || null })),
    vocab: {
      sprites: SPRITES, door_kinds: DOOR_KINDS, door_dirs: DOOR_DIRS, prop_kinds: PROP_KINDS, active_items: ACTIVE_ITEMS,
      passive_items: PASSIVE_ITEMS, bosses: BOSSES, map_icons: MAP_ICONS, scan_types: SCAN_TYPES, tile_classes: TILE_CLASSES, facings: FACINGS,
      telegraph_kinds: TELEGRAPH_KINDS,
      tile_hazards: TILE_HAZARDS,
      item_kinds: ITEM_KINDS,
      terms_clauses: TERMS_CLAUSES,
      map_states: ['none', 'seen', 'visited', 'current'],
    },
    reviewed: {
      enemies: Object.keys(ENEMIES),
      bosses: Object.keys(REVIEWED_BOSSES),
      projectiles: ['Projectile', 'Bomb'],
      pickups: ['Pickup', 'Pedestal', 'TermsNotice', 'Trapdoor', 'Pipe', 'ReservedMemory'],
      props: PROP_KINDS,
      familiars: ['Duck', 'UnitTest'],
    },
    units: 'positions in room pixels (960 x 576, origin top left), velocities in pixels per second, health in half hearts',
  };

  const index1 = (list, name) => list.indexOf(name) + 1;   // 0 = not in the vocabulary
  // The same lookups, prepared for the per-decision path
  const SPRITE_INDEX = new Map(SPRITES.map((n, i) => [n, i + 1]));
  const ACTIVE_INDEX = new Map(ACTIVE_ITEMS.map((n, i) => [n, i + 1]));
  const PASSIVE_INDEX = new Map(PASSIVE_ITEMS.map((n, i) => [n, i + 1]));
  const TERMS_INDEX = new Map(TERMS_CLAUSES.map((s, i) => [s, i + 1]));
  const ENEMY_VIEW = new Map(Object.keys(ENEMIES).map((id) => {
    const def = ENEMIES[id];
    const allowed = new Set([def.sprite, ...(def.altSprites || [])]);
    return [id, { sprite: def.sprite, allowedSprites: allowed, type: SPRITES.indexOf(def.sprite) + 1 }];
  }));
  const BOSS_VIEW = new Map(Object.keys(REVIEWED_BOSSES).map((id) => {
    const b = REVIEWED_BOSSES[id];
    return [id, {
      sprite: b.sprite,
      type: SPRITES.indexOf(b.sprite) + 1,
      phase2Sprite: b.phase2Sprite || null,
      phase2Type: b.phase2Sprite ? SPRITES.indexOf(b.phase2Sprite) + 1 : 0,
      memberSprites: b.memberSprites ? new Set(b.memberSprites) : null,
    }];
  }));
  const T_TEL_WINDUP = TELEGRAPH_KINDS.indexOf('windup') + 1;
  const T_TEL_RING = TELEGRAPH_KINDS.indexOf('ring') + 1;
  const T_TEL_TARGET = TELEGRAPH_KINDS.indexOf('target') + 1;
  const T_ITEM_PASSIVE = ITEM_KINDS.indexOf('passive') + 1;
  const T_ITEM_ACTIVE = ITEM_KINDS.indexOf('active') + 1;
  const T_BOMB = SPRITES.indexOf('bomb') + 1, T_SHOT_PLAYER = SPRITES.indexOf('shot_player') + 1, T_SHOT_ENEMY = SPRITES.indexOf('shot_enemy') + 1;
  const T_TRAPDOOR = SPRITES.indexOf('trapdoor') + 1, T_PIPE = SPRITES.indexOf('pipe') + 1, T_CHEST_OPEN = SPRITES.indexOf('pickup_chest_open') + 1;
  const T_PEDESTAL = SPRITES.indexOf('pedestal') + 1;
  const T_FAM_DUCK = SPRITES.indexOf('familiar_duck') + 1, T_FAM_UNIT = SPRITES.indexOf('orbital_test') + 1;
  const col = (names) => { const o = {}; names.forEach((n, i) => { o[n] = i; }); return o; };
  const P = col(PLAYER), H = col(HUD), E = col(ENEMY), S = col(SHOT), K = col(PICKUP), F = col(FAMILIAR), D = col(DOOR), M = col(MINIMAP);
  // door directions in DOOR_DIRS order: minimap link column of that side, of the opposite side, and the step
  const LINK = DOOR_DIRS.map((d) => M['link_' + d]);
  const LINK_BACK = [M.link_down, M.link_left, M.link_up, M.link_right];
  const STEP_X = [0, 1, 0, -1], STEP_Y = [-1, 0, 1, 0];

  // Sort keys are derived from the screen only: distance to the player's sprite, then position.
  let sortX = 0, sortY = 0;
  function byDistance(a, b) {
    const da = (a.x - sortX) * (a.x - sortX) + (a.y - sortY) * (a.y - sortY);
    const db = (b.x - sortX) * (b.x - sortX) + (b.y - sortY) * (b.y - sortY);
    return da - db || a.y - b.y || a.x - b.x;
  }

  /** Check that the loaded game is the one these views were reviewed against. Throws otherwise. */
  function verifyGame(B) {
    const problems = [];
    for (const id of Object.keys(ENEMIES)) {
      const def = B.ENEMIES[id], want = ENEMIES[id];
      if (!def) { problems.push(`enemy "${id}" does not exist`); continue; }
      if (def.sprite !== want.sprite) problems.push(`enemy "${id}" draws "${def.sprite}", reviewed as "${want.sprite}"`);
      if (def.behavior !== want.behavior) problems.push(`enemy "${id}" has behaviour "${def.behavior}", reviewed as "${want.behavior}"`);
      const beh = B.BEHAVIORS[def.behavior];
      if (!beh) { problems.push(`behaviour "${def.behavior}" of "${id}" does not exist`); continue; }
      if (want.customDraw === null) {
        if (beh.draw || beh.drawUnder || beh.drawOver) problems.push(`behaviour "${def.behavior}" of "${id}" draws something of its own that was not reviewed`);
      } else if (want.customDraw === 'drawOver') {
        if (beh.draw || beh.drawUnder || typeof beh.drawOver !== 'function') problems.push(`behaviour "${def.behavior}" of "${id}" draw hooks differ from reviewed drawOver`);
      } else if (want.customDraw === 'drawUnder') {
        if (beh.draw || beh.drawOver || typeof beh.drawUnder !== 'function') problems.push(`behaviour "${def.behavior}" of "${id}" draw hooks differ from reviewed drawUnder`);
      } else if (want.customDraw === 'draw') {
        if (beh.drawUnder || beh.drawOver || typeof beh.draw !== 'function') problems.push(`behaviour "${def.behavior}" of "${id}" draw hooks differ from reviewed draw`);
      }
      if (want.altSprites) for (const sp of want.altSprites) if (!B.hasSprite(sp)) problems.push(`enemy "${id}" alt sprite "${sp}" missing`);
    }
    for (const id of Object.keys(REVIEWED_BOSSES)) {
      const def = B.BOSSES[id], want = REVIEWED_BOSSES[id];
      if (!def) { problems.push(`boss "${id}" does not exist`); continue; }
      if (def.sprite !== want.sprite) problems.push(`boss "${id}" draws "${def.sprite}", reviewed as "${want.sprite}"`);
      if (def.behavior !== want.behavior) problems.push(`boss "${id}" has behaviour "${def.behavior}", reviewed as "${want.behavior}"`);
      const beh = B.BOSS_BEHAVIORS[def.behavior];
      if (!beh || typeof beh.draw !== 'function') problems.push(`boss behaviour "${def.behavior}" of "${id}" missing reviewed draw`);
      if (want.phase2Sprite && !B.hasSprite(want.phase2Sprite)) problems.push(`boss "${id}" phase-2 sprite "${want.phase2Sprite}" missing`);
      if (want.memberSprites) for (const sp of want.memberSprites) if (!B.hasSprite(sp)) problems.push(`boss "${id}" member sprite "${sp}" missing`);
    }
    if (!B.TEXT || !Array.isArray(B.TEXT.TERMS_CLAUSES)) problems.push('TERMS_CLAUSES missing');
    else {
      for (const cl of B.TEXT.TERMS_CLAUSES) if (!TERMS_INDEX.has(cl.sec)) problems.push(`terms clause "${cl.sec}" is not in the vocabulary`);
    }
    for (const type of Object.keys(B.PICKUP_TYPES)) {
      if (!SPRITES.includes(B.PICKUP_TYPES[type].sprite)) problems.push(`pickup type "${type}" draws "${B.PICKUP_TYPES[type].sprite}", which is not in the vocabulary`);
    }
    if (!B.hasSprite('pedestal')) problems.push('pedestal sprite missing');
    if (!B.Duck || !B.hasSprite('familiar_duck')) problems.push('Duck familiar or sprite missing');
    if (!B.UnitTest || !B.hasSprite('orbital_test')) problems.push('UnitTest familiar or sprite missing');
    for (const id of ACTIVE_ITEMS) if (!B.ITEMS[id] || !B.ITEMS[id].active) problems.push(`active item "${id}" does not exist`);
    for (const id of Object.keys(B.ITEMS)) if (B.ITEMS[id].active && !ACTIVE_ITEMS.includes(id)) problems.push(`active item "${id}" is not in the vocabulary`);
    for (const id of PASSIVE_ITEMS) if (!B.ITEMS[id] || B.ITEMS[id].active) problems.push(`passive item "${id}" does not exist`);
    for (const id of Object.keys(B.ITEMS)) if (!B.ITEMS[id].active && !PASSIVE_INDEX.has(id)) problems.push(`passive item "${id}" is not in the vocabulary`);
    for (const id of Object.keys(B.BOSSES)) if (!BOSSES.includes(id)) problems.push(`boss "${id}" is not in the vocabulary`);
    for (const k of Object.keys(B.PROP_KINDS || {})) if (!PROP_KINDS.includes(k)) problems.push(`prop kind "${k}" is not in the vocabulary`);
    const T = B.TILES;
    TILE_CLASSES.forEach((name, i) => { if (T[name.toUpperCase()] !== i) problems.push(`tile class "${name}" is not ${i}`); });
    if (B.C.COLS !== COLS || B.C.ROWS !== ROWS) problems.push('room size differs');
    if (problems.length) throw new Error(`[observe ${ID}] the game differs from the reviewed version: ${problems.join('; ')}`);
  }

  /**
   * The HUD area scrambled on this frame, or null: exactly hud.js glitchFor. In its last second the glitch
   * flickers on the HUD's clock (performance.now() / 1000, ten half-periods a second), and a human reads the
   * values in the gaps, so they are observed there too.
   */
  function glitchedArea(gl, clockMs) {
    if (!gl || !(gl.t > 0)) return null;
    if (gl.t < 1 && clockMs !== undefined && Math.floor((clockMs / 1000) * 10) % 2) return null;
    return gl.kind;
  }

  class Observer {
    /** buffer/byteOffset: where to write (default: own memory). byteOffset must be a multiple of 4. */
    constructor(buffer, byteOffset) {
      this.layout = LAYOUT;
      this.bytes = BYTES;
      this.verified = new WeakSet();
      // Positions as displayed one frame before the observation (mark()), for the velocity fields
      this.prev = new Map();
      this.prevX = new Float64Array(512);
      this.prevY = new Float64Array(512);
      this.prevRoom = null;
      this.lists = { enemies: [], shots: [], pickups: [], familiars: [] };
      this.missing = null;                                  // unreviewed things found by the current write()
      this.statIn = new Float64Array(4).fill(NaN);          // stats as last printed: toFixed is not free
      this.statOut = new Float64Array(4);
      this.bind(buffer || new ArrayBuffer(BYTES), byteOffset || 0);
    }

    bind(buffer, byteOffset) {
      if (byteOffset % 4) throw new RangeError('observation buffers must be 4-byte aligned');
      this.buffer = buffer;
      this.byteOffset = byteOffset;
      this.raw = new Uint8Array(buffer, byteOffset, BYTES);
      this.f = {};
      for (const fd of FIELDS) {
        this.f[fd.name] = fd.dtype === 'f4' ? new Float32Array(buffer, byteOffset + fd.offset, fd.count) : new Uint8Array(buffer, byteOffset + fd.offset, fd.count);
      }
    }

    /** Forget remembered positions (new episode) */
    reset() { this.prev.clear(); this.prevRoom = null; }

    /** All zeros: used when the game state cannot be read (after a fault) */
    blank() { this.raw.fill(0); }

    /**
     * Remember where everything is drawn right now. The environment calls this before the last frame of a
     * decision; write() then reports the displacement over that one frame as velocity.
     */
    mark(B) {
      const g = B.game, room = g.room, prev = this.prev, xs = this.prevX, ys = this.prevY, cap = xs.length;
      prev.clear();
      this.prevRoom = room;
      if (!room) return;
      let n = 0;
      const p = g.player;
      if (p) { prev.set(p, n); xs[n] = p.x; ys[n] = p.y; n++; }
      for (const list of [room.enemies, room.projectiles, room.pickups, g.followers || []]) {
        for (let i = 0; i < list.length && n < cap; i++) { const o = list[i]; prev.set(o, n); xs[n] = o.x; ys[n] = o.y; n++; }
      }
    }

    _flag(what) {
      if (!this.missing) this.missing = [];
      if (!this.missing.includes(what)) this.missing.push(what);
    }

    /** A stat as the HUD prints it (two decimals), cached on its input */
    _printed(slot, value) {
      if (this.statIn[slot] !== value) { this.statIn[slot] = value; this.statOut[slot] = +value.toFixed(2); }
      return this.statOut[slot];
    }

    /** Write x, y, vx, vy, fresh at `at` of `out` for the thing `o` */
    _kin(out, at, o, sameRoom) {
      out[at + 1] = o.x;
      out[at + 2] = o.y;
      const i = sameRoom ? this.prev.get(o) : undefined;
      if (i === undefined) { out[at + 3] = 0; out[at + 4] = 0; out[at + 5] = 1; return; }
      out[at + 3] = (o.x - this.prevX[i]) * FPS;
      out[at + 4] = (o.y - this.prevY[i]) * FPS;
      out[at + 5] = 0;
    }

    /**
     * Write the observation of the current frame. Returns null, or the list of things in the room that have no
     * reviewed view (they are left out of the observation; the caller must end the episode).
     * clockMs: what the game's performance.now() returns while this frame is drawn. The HUD flickers a fading
     * Graphics Glitch on that clock; without it the glitched area is masked for the whole glitch.
     */
    write(B, clockMs) {
      if (!this.verified.has(B)) { verifyGame(B); this.verified.add(B); }
      const g = B.game, room = g.room, p = g.player;
      this.raw.fill(0);
      if (!room || !p) return ['game:no room'];
      this.missing = null;
      const sameRoom = this.prevRoom === room;
      const f = this.f;
      const glitch = glitchedArea(g.hudGlitch, clockMs);

      // ---- room: tiles and doors (renderer.js bakeBackground, drawObstacle, drawProps, drawDoor) ----
      const T = B.TILES, tiles = f.tiles;
      tiles.set(room.tiles);
      for (let d = 0; d < 4; d++) {
        const dir = DOOR_DIRS[d], door = room.doors[dir], dt = B.C.DOOR_TILES[dir];
        const ti = dt.row * COLS + dt.col;
        const at = d * DOOR.length;
        if (!door) { tiles[ti] = T.WALL; continue; }
        if (door.edge.hidden) {                       // drawn as wall, with a crack on it (renderer.js bakeBackground)
          tiles[ti] = T.WALL;
          f.doors[at + D.crack] = 1;
          continue;
        }
        tiles[ti] = T.DOOR;
        f.doors[at + D.present] = 1;
        f.doors[at + D.kind] = index1(DOOR_KINDS, door.edge.kind) || 1;   // unknown kinds are drawn in the normal style
        f.doors[at + D.locked] = door.edge.locked ? 1 : 0;                // padlock and chain
        f.doors[at + D.closed] = door.edge.locked || room.combatClosed ? 1 : 0;   // door leaves shut
      }
      if (room.props.size) for (const [key, pr] of room.props) {
        const comma = key.indexOf(',');
        const c = +key.slice(0, comma), r = +key.slice(comma + 1);
        if (room.tileAt(c, r) !== T.PROP) continue;           // drawProps skips these too
        const kind = index1(PROP_KINDS, pr.kind);
        if (!kind) { this._flag(`prop:${pr.kind}`); tiles[r * COLS + c] = T.FLOOR; continue; }
        f.tile_prop[r * COLS + c] = kind;                     // sprite prop_<kind>
        f.tile_damaged[r * COLS + c] = pr.hp < pr.max * 0.5 ? 1 : 0;   // sprite frame 1
      }

      // ---- player (player.js draw) ----
      const pl = f.player;
      this._kin(pl, P.x - 1, p, sameRoom);
      pl[P.facing] = Math.max(0, FACINGS.indexOf(p.facing));
      pl[P.invulnerable] = p.invuln > 0 ? 1 : 0;     // the sprite blinks
      pl[P.floating] = p.floating ? 1 : 0;           // drawn hovering above its shadow

      // ---- HUD bar (hud.js draw) ----
      if (glitch !== 'hearts') {                     // drawHearts
        pl[P.hearts_visible] = 1;
        pl[P.health] = p.health; pl[P.max_health] = p.maxHealth; pl[P.guardrails] = p.guardrails;
      }
      pl[P.credits] = p.credits; pl[P.pushes] = p.pushes; pl[P.approvals] = p.approvals;   // drawCounter, never glitched
      if (glitch !== 'stats') {                      // drawStats, with the rounding it prints
        const s = p.stats;
        pl[P.stats_visible] = 1;
        pl[P.damage] = this._printed(0, s.damage);
        pl[P.fire_rate] = this._printed(1, 1 / s.fireDelay);
        pl[P.speed] = this._printed(2, s.speed);
        pl[P.range] = Math.round(s.range);
        pl[P.shot_speed] = this._printed(3, s.shotSpeed);
        pl[P.luck] = Math.round(s.luck);
      }
      if (glitch !== 'items') {                      // drawActive
        pl[P.active_visible] = 1;
        if (p.active) {
          const def = B.ITEMS[p.active.id];
          const type = index1(ACTIVE_ITEMS, p.active.id);
          if (!type || !def) this._flag(`active:${p.active.id}`);
          else {
            const max = Math.max(1, def.maxCharge || 1);
            pl[P.active_item] = type;
            pl[P.active_max] = max;
            pl[P.active_charge] = Math.min(max, p.active.charge);
          }
        }
      }
      // passive items held, in pickup order: each was named on screen by giveItem's banner (player.js giveItem)
      const held = p.items;
      let nItems = 0;
      for (let i = 0; i < held.length; i++) {
        const type = PASSIVE_INDEX.get(held[i]);
        if (!type) { this._flag(`item:${held[i]}`); continue; }
        if (nItems < CAP.items) { f.items[nItems] = type; f.item_mask[nItems] = 1; }
        nItems++;
      }
      const enc = p.encrypted || {};                 // drawEncrypted: stamps over the locked areas
      pl[P.lock_active] = enc.active ? 1 : 0; pl[P.lock_pushes] = enc.pushes ? 1 : 0; pl[P.lock_fire] = enc.fire ? 1 : 0;

      const hud = f.hud;
      hud[H.depth] = g.depth;                                              // drawFloorLabel "FLOOR n"
      hud[H.clock] = Math.floor((g.runStats && g.runStats.time) || 0);     // drawFloorLabel mm:ss
      hud[H.items_total] = nItems;

      // ---- boss bar (hud.js drawBossBar) ----
      let boss = null;
      for (const e of room.enemies) if (e.isBoss && !e.dead) { boss = e; break; }
      if (boss && g.state !== 'bossIntro') {
        const group = boss.bossGroup || [boss];
        let hpSum = 0, maxSum = 0;
        for (const m of group) { maxSum += m.maxHp; if (!m.dead) hpSum += Math.max(0, m.hp); }
        hud[H.boss_bar] = 1;
        hud[H.boss_ratio] = Math.max(0, Math.min(1, hpSum / Math.max(1, maxSum)));
        hud[H.boss_type] = index1(BOSSES, boss.id);            // the name printed above the bar
        hud[H.boss_side_quest] = boss.encounter ? 1 : 0;       // "SIDE QUEST:" prefix
      }

      // ---- minimap (hud.js drawMinimap, scanMarks) ----
      if (glitch !== 'minimap' && g.floor) {
        hud[H.minimap_visible] = 1;
        this._minimap(B, f.minimap);
      }

      // ---- enemies & reviewed bosses (renderer.js drawRoom, enemy.js / boss.js draw) ----
      sortX = p.x; sortY = p.y;
      const showHp = !!(p.flags && p.flags.showHp);
      const enemies = this.lists.enemies; enemies.length = 0;
      const pickups = this.lists.pickups; pickups.length = 0;
      for (const e of room.enemies) {
        if (e.dead) continue;
        if (e.isBoss) {
          const bview = BOSS_VIEW.get(e.id);
          if (!bview) { this._flag(`enemy:${e.id}`); continue; }
        } else {
          const view = ENEMY_VIEW.get(e.id);
          if (!view || (e.spriteName && !view.allowedSprites.has(e.spriteName))) { this._flag(`enemy:${e.id}`); continue; }
          // Hallucination (REQUIREMENTS §3.3): while disguised it is drawn identically to its disguise pickup
          // and must appear ONLY in `pickups` (never in `enemies` or `hud.enemies_total`).
          if (e.id === 'hallucination' && e.state && e.state.mode === 'disguised') {
            pickups.push(e);
            continue;
          }
          // Trojan (REQUIREMENTS §3.3): while disguised it is drawn identically to a room prop at tile center
          // and must appear ONLY in `tiles`/`tile_prop` (never in `enemies` or `hud.enemies_total`).
          if (e.id === 'trojan' && e.state && e.state.mode === 'disguised') {
            const tc = Math.floor(e.x / B.C.TILE), tr = Math.floor(e.y / B.C.TILE);
            if (tc >= 0 && tc < COLS && tr >= 0 && tr < ROWS) {
              const pkind = index1(PROP_KINDS, e.state.kind);
              if (!pkind) this._flag(`prop:${e.state.kind}`);
              else {
                tiles[tr * COLS + tc] = T.PROP;
                f.tile_prop[tr * COLS + tc] = pkind;
                f.tile_damaged[tr * COLS + tc] = 0;
              }
            }
            continue;
          }
          // Octopus Merge inner arm segments draw no sprite of their own (only tips draw `boss_octopus_merge_tip`).
          if (e.id === 'octo_arm' && !(e.state && e.state.tip)) continue;
        }
        if (e.alpha <= 0 && e.noShadow) continue;   // fully transparent and without a shadow: nothing of it is on screen
        enemies.push(e);
      }
      if (enemies.length > 1) enemies.sort(byDistance);
      hud[H.enemies_total] = enemies.length;
      for (let n = 0; n < enemies.length && n < CAP.enemies; n++) {
        const e = enemies[n], at = n * ENEMY.length, out = f.enemies;
        f.enemy_mask[n] = 1;
        this._kin(out, at, e, sameRoom);
        out[at + E.r] = e.r;                                                 // shadow size (drawShadow)
        out[at + E.flash] = e.flash > 0 ? 1 : 0;
        out[at + E.frozen] = e.frozen > 0 ? 1 : 0;                           // frost shimmer
        out[at + E.flying] = e.flying && !e.noShadow ? 1 : 0;                // shadow drawn lower

        if (e.isBoss) {
          const bview = BOSS_VIEW.get(e.id);
          const s = e.state || {};
          // Monolith (boss.js L452-484) & Stakeholder (boss.js L671): phase 2 swaps sprite;
          // Rogue Agent Swarm (boss.js L1246, L1445): each member draws s.sprite (boss_rogue_agent_a..d)
          const isP2 = s.phase === 2 && bview.phase2Type > 0;
          if (bview.memberSprites && s.sprite && bview.memberSprites.has(s.sprite)) {
            out[at + E.type] = SPRITE_INDEX.get(s.sprite);
          } else {
            out[at + E.type] = isP2 ? bview.phase2Type : bview.type;
          }
          out[at + E.scale] = 1;
          out[at + E.alpha] = e.spawnDelay > 0 ? 0.6 : (e.id === 'rogue_swarm' ? e.alpha : 1);
          out[at + E.flip] = 0;
          if (e.id === 'monolith') {
            out[at + E.z] = (s.lift || 0) + (s.air || 0);                    // sprite offset above ground baseline
            if (s.mode === 'stomp') {
              const dur = Math.max(1e-6, s.dur || 0.75);
              out[at + E.telegraph_kind] = T_TEL_RING;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / dur));
            } else if (s.mode === 'leapPrep' || s.mode === 'leap') {
              const dur = Math.max(1e-6, s.dur || 0.8);
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = s.mode === 'leapPrep' ? 0.2 : Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / dur));
              out[at + E.tx] = s.to ? s.to.x : e.x;
              out[at + E.ty] = s.to ? s.to.y : e.y;
            } else if (s.mode === 'volley' || s.mode === 'decompose') {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;                     // glowing eyes / "!" / shake
              out[at + E.telegraph] = 1;
            }
          } else if (e.id === 'infinite_loop') {
            // Infinite Loop (boss.js L1111-1121): red glow + "!" while huntTell > 0
            if (s.huntTell > 0) {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = 1;
            }
          } else if (e.id === 'stakeholder') {
            // Stakeholder (boss.js draw): spiralTell contracting purple ring + "?", retarget orange glow,
            // rechange flashing yellow glow + shake, fans firstTell "!"
            if (s.mode === 'spiralTell') {
              out[at + E.telegraph_kind] = T_TEL_RING;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / 0.65));
            } else if (s.mode === 'retarget' && s.stage === 0) {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / 0.6));
            } else if (s.mode === 'rechange' || (s.mode === 'fans' && s.firstTell)) {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = 1;
            }
          } else if (e.id === 'rogue_swarm') {
            // Rogue Agent Swarm (boss.js draw): formation glow before shot, solo dashTell dashed line + target ring,
            // solo spiral glow
            const cfg = (s.group && s.group.cfg) || { tell: 0.45, soloDashTell: 0.65 };
            if (s.telling && s.mode === 'formation') {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.cd) / Math.max(1e-6, cfg.tell)));
            } else if (s.mode === 'dashTell' && s.to) {
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / Math.max(1e-6, cfg.soloDashTell)));
              out[at + E.tx] = s.to.x;
              out[at + E.ty] = s.to.y;
            } else if (s.mode === 'spiral') {
              out[at + E.telegraph_kind] = T_TEL_RING;
              out[at + E.telegraph] = 0.5;
            }
          } else if (e.id === 'octopus_merge') {
            // Octopus Merge (boss.js draw): stream tell glow + 2 opposite rays, stream fire glowing hub
            if (s.stream === 'tell') {
              const k = Math.max(0, Math.min(1, 1 - Math.max(0, s.streamT) / 0.7));
              const rayLen = e.r + 4 + 90 + 120 * k;
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = k;
              out[at + E.tx] = e.x + Math.cos(s.streamAng || 0) * rayLen;
              out[at + E.ty] = e.y + Math.sin(s.streamAng || 0) * rayLen;
            } else if (s.stream === 'fire') {
              out[at + E.telegraph_kind] = T_TEL_RING;
              out[at + E.telegraph] = 1;
            }
          } else if (e.id === 'friday_deploy') {
            // Friday Deploy (boss.js draw): squash on bounce, dashed line + target ring on rollbackTell, hotfix ring on rollback
            out[at + E.scale] = s.squash > 0 ? 1 + s.squash * 0.6 : 1;
            if (s.mode === 'rollbackTell' && s.rb) {
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / 0.8));
              out[at + E.tx] = s.rb.x;
              out[at + E.ty] = s.rb.y;
            } else if (s.mode === 'rollback' && s.rb) {
              const dur = Math.max(1e-6, s.dur || 0.6);
              out[at + E.telegraph_kind] = T_TEL_RING;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / dur));
              out[at + E.tx] = s.rb.x;
              out[at + E.ty] = s.rb.y;
            }
          } else if (e.id === 'reviewer') {
            // The Antagonistic Reviewer (boss.js draw): laser aim/lock/fire from mouth (y + 26), REJECTED stamp target rings,
            // nitpick wall "!", enrage glow
            if (s.mode === 'laserAim' || s.mode === 'laserLock' || s.mode === 'laserFire') {
              const aimDur = s.phase === 2 ? 0.8 : 1.0;
              const mx = e.x, my = e.y + 26;
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = s.mode === 'laserAim' ? Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / aimDur)) : 1;
              out[at + E.tx] = mx + Math.cos(s.aim || 0) * 320;
              out[at + E.ty] = my + Math.sin(s.aim || 0) * 320;
            } else if (Array.isArray(s.stamps) && s.stamps.length) {
              let best = null, bestD = Infinity;
              for (const st of s.stamps) {
                if (st.hit) continue;
                const d = (st.x - p.x) * (st.x - p.x) + (st.y - p.y) * (st.y - p.y);
                if (d < bestD) { bestD = d; best = st; }
              }
              if (best) {
                out[at + E.telegraph_kind] = T_TEL_RING;
                out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, best.t) / Math.max(1e-6, best.dur || 1.0)));
                out[at + E.tx] = best.x;
                out[at + E.ty] = best.y;
              }
            } else if (s.mode === 'enrage' || (s.mode === 'wall' && s.firstTell)) {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = 1;
            }
          } else if (e.id === 'memory_hog') {
            // The Memory Hog (boss-memory-hog.js draw): Page Fault aim beam, Quill Dump rays, malloc/gcWarn spines
            if (s.mode === 'aim') {
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / Math.max(1e-6, s.dur || 0.95)));
              out[at + E.tx] = e.x + Math.cos(s.aim || 0) * 320;
              out[at + E.ty] = e.y + Math.sin(s.aim || 0) * 320;
            } else if (s.mode === 'dump') {
              out[at + E.telegraph_kind] = T_TEL_RING;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / Math.max(1e-6, s.dur || 0.85)));
            } else if (s.mode === 'gcWarn' || s.mode === 'malloc' || s.mode === 'phase') {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = 1;
            }
          }
        } else {
          const eview = ENEMY_VIEW.get(e.id);
          let spType = (e.spriteName && eview.allowedSprites.has(e.spriteName)) ? SPRITE_INDEX.get(e.spriteName) : eview.type;
          if (e.id === 'cherry_pick') {
            spType = (e.state && e.state.angry > 0) ? SPRITE_INDEX.get('enemy_cherry_pick_angry') : SPRITE_INDEX.get('enemy_cherry_pick');
          } else if (e.id === 'detached_head_tag') {
            spType = (e.state && e.state.warn) ? SPRITE_INDEX.get('enemy_detached_head_tag_glow') : SPRITE_INDEX.get('enemy_detached_head_tag');
          } else if (e.id === 'rolling_release' && e.state && e.state.mode === 'open') {
            spType = SPRITE_INDEX.get('enemy_rolling_release_open');
          }
          out[at + E.type] = spType;
          let sc = e.scale * (e.sizeMult || 1);
          if (e.id === 'rolling_release' && e.state && e.state.mode === 'open') {
            const openDur = (e.params && e.params.open) || 2.0;
            const k = Math.max(0, Math.min(1, (openDur - Math.max(0, e.state.t)) / 0.15));
            sc = 0.8 + 0.2 * k;
          } else if (e.id === 'port_scanner_port' && e.state) {
            const alive = !!(e.state.owner && !e.state.owner.dead);
            const k = alive ? 1 : Math.max(0, 1 - (e.state.closeT || 0) / 0.4);
            sc = 0.6 + 0.4 * k;
          }
          out[at + E.scale] = sc;
          const appear = e.spawnDelay > 0 ? 1 - e.spawnDelay / 0.5 : 1;      // fades in while it wakes up
          let alpha = e.alpha * Math.max(0, Math.min(1, 0.3 + 0.7 * appear));
          if (e.id === 'loop_segment' || e.id === 'octo_arm') {
            if (e.intangible) alpha *= 0.6;                                  // boss.js L1173 / L2316
            out[at + E.frozen] = 0;                                          // noFrost: true
          } else if (e.id === 'zombie_process' && e.state && e.state.down > 0) {
            alpha *= 0.7;                                                    // enemy.js L866: lying down at alpha 0.7
          } else if (e.id === 'orphan_commit' && e.state) {
            const fadeAt = (e.params && e.params.fadeAt) || 3;
            if (e.state.life < fadeAt) {
              const k = Math.max(0, e.state.life / fadeAt);
              alpha *= (0.35 + 0.65 * k) * (Math.floor(e.t * 8) % 2 ? 1 : 0.55);
            }
          } else if (e.id === 'port_scanner' && e.state && (e.state.mode === 'travel' || e.state.mode === 'tell')) {
            alpha = 0.5;                                                     // underground packet / ping indicator
          } else if (e.id === 'port_scanner_port' && e.state) {
            const alive = !!(e.state.owner && !e.state.owner.dead);
            alpha = alive ? 1 : Math.max(0, 1 - (e.state.closeT || 0) / 0.4);
          }
          out[at + E.alpha] = alpha;
          const isZombieDown = e.id === 'zombie_process' && e.state && e.state.down > 0;
          if (e.id === 'detached_head_tag') {
            out[at + E.flip] = p.x < e.x ? 1 : 0;                           // arrow always points toward player
          } else if (e.id === 'cherry_pick' || e.id === 'octo_arm') {
            out[at + E.flip] = 0;                                           // flipX: false in draw
          } else {
            out[at + E.flip] = (!isZombieDown && !e.def.noFlip && e.vx < -5) ? 1 : 0;   // the sprite is mirrored
          }
          if (e.id === 'cherry_pick' && e.state) {
            out[at + E.z] = e.state.h || 0;                                 // hop height above shadow
          }
          if (showHp && !e.noHpBar && !e.proxy) {                            // Code Review item: drawHpBar (never bosses)
            out[at + E.hp_shown] = 1;
            out[at + E.hp_ratio] = Math.max(0, e.hp / e.maxHp);
          }
          // Flaky Test (enemy.js L609-625): contracting white circle for 0.35 s before firing
          if (e.id === 'flaky_test' && e.state && e.state.mode === 'shown' && !e.state.shot) {
            const left = e.state.t - e.state.shotAt;
            if (left < 0.35) {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - left / 0.35));
            }
          } else if (e.id === 'jira_ticket' && e.state && e.state.cd < 0.45) {
            // Jira Ticket (enemy.js drawUnder): 4 red ground rays during last 0.45 s before firing
            out[at + E.telegraph_kind] = T_TEL_WINDUP;
            out[at + E.telegraph] = Math.max(0, Math.min(1, (0.45 - Math.max(0, e.state.cd)) / 0.45));
          } else if (e.id === 'deprecation_warning' && e.state && e.state.tell > 0) {
            // Deprecation Warning (enemy.js drawOver): yellow "!" mark while tell > 0
            out[at + E.telegraph_kind] = T_TEL_WINDUP;
            out[at + E.telegraph] = 1;
          } else if (e.id === 'loop_segment' && e.state && e.state.tellIn < 0 && e.state.fireIn >= 0) {
            // Infinite Loop segment (boss.js L1172): cyan glow with intensity 1 - fireIn / 0.5
            out[at + E.telegraph_kind] = T_TEL_WINDUP;
            out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - e.state.fireIn / 0.5));
          } else if (e.id === 'merge_conflict' && e.state && e.state.mode === 'windup') {
            // Merge Conflict (enemy.js L699-706): shaking + red "<<<<<<<"/">>>>>>>" + ground direction ray
            const dur = Math.max(1e-6, (e.params && e.params.windup) || 0.5);
            const k = Math.max(0, Math.min(1, 1 - Math.max(0, e.state.t) / dur));
            const rayLen = e.r + 46 + 50 * k;
            out[at + E.telegraph_kind] = T_TEL_TARGET;
            out[at + E.telegraph] = k;
            out[at + E.tx] = e.x + (e.state.dx || 0) * rayLen;
            out[at + E.ty] = e.y + (e.state.dy || 0) * rayLen;
          } else if (e.id === 'graphics_glitch' && e.state && e.state.mode === 'warn') {
            // Graphics Glitch (enemy.js drawUnder): ghost copies at landing tile (s.tx, s.ty)
            const dur = Math.max(1e-6, (e.params && e.params.warn) || 0.4);
            const k = Math.max(0, Math.min(1, 1 - Math.max(0, e.state.t) / dur));
            out[at + E.telegraph_kind] = T_TEL_TARGET;
            out[at + E.telegraph] = k;
            out[at + E.tx] = e.state.tx;
            out[at + E.ty] = e.state.ty;
          } else if (e.id === 'stack_trace' && e.state) {
            // Stack Trace (enemy.js L3229-3296): aim line + target ring during 'trace'; extended tail during 'sting'/'hold'
            const s = e.state, P = e.params || {};
            const reach = e.r + 4 + (s.n || 5) * (P.spacing || 30);
            const c = Math.cos(s.dir || 0), sn = Math.sin(s.dir || 0);
            if (s.mode === 'trace') {
              const tele = Math.max(1e-6, (P.track || 0.5) + (P.lock || 0.35));
              let free = reach;
              for (let dist = 6; dist <= reach; dist += 6) {
                if (room.isSolidAt(e.x + c * dist, e.y + sn * dist, 'shot', false)) { free = dist - 6; break; }
              }
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = Math.max(0, Math.min(1, s.t / tele));
              out[at + E.tx] = e.x + c * free;
              out[at + E.ty] = e.y + sn * free;
            } else if (s.mode === 'sting' || s.mode === 'hold') {
              const dist = reach * (s.ext || 0);
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = 1;
              out[at + E.tx] = e.x + c * dist;
              out[at + E.ty] = e.y + sn * dist;
            }
          } else if (e.id === 'cherry_pick' && e.state && e.state.mode === 'puff') {
            // Cherry-Pick (enemy.js draw): coral puff glow before spitting pit
            const dur = Math.max(1e-6, (e.params && e.params.puff) || 0.5);
            out[at + E.telegraph_kind] = T_TEL_WINDUP;
            out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, e.state.t) / dur));
          } else if (e.id === 'stale_branch' && e.state && e.state.mode === 'windup') {
            // Stale Branch (enemy.js draw): coral ground aim ray during bare lunge windup
            const dur = Math.max(1e-6, (e.params && e.params.windup) || 0.5);
            const k = Math.max(0, Math.min(1, 1 - Math.max(0, e.state.t) / dur));
            const rayLen = e.r + 6 + 60 + 110 * k;
            out[at + E.telegraph_kind] = T_TEL_TARGET;
            out[at + E.telegraph] = k;
            out[at + E.tx] = e.x + Math.cos(e.state.ang || 0) * rayLen;
            out[at + E.ty] = e.y + Math.sin(e.state.ang || 0) * rayLen;
          } else if (e.id === 'detached_head_tag' && e.state && e.state.warn && !(e.spawnDelay > 0)) {
            // Detached HEAD tag (enemy.js draw): amber eye glow before aimed shot
            const dur = Math.max(1e-6, (e.params && e.params.warn) || 0.4);
            out[at + E.telegraph_kind] = T_TEL_WINDUP;
            out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, e.state.cd) / dur));
          } else if (e.id === 'octo_arm' && e.state) {
            // Octopus Merge arm tip (boss.js draw): slam target ring, sweep arc, or tip amber shot glow
            const host = e.proxy;
            const arm = host && host.state && host.state.arms && host.state.arms[e.state.arm];
            if (arm && arm.mode === 'slamTell') {
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, arm.t) / 0.7));
              out[at + E.tx] = arm.tx;
              out[at + E.ty] = arm.ty;
            } else if (arm && arm.mode === 'sweepTell' && host) {
              const mid = ((arm.a0 || 0) + (arm.a1 || 0)) * 0.5;
              out[at + E.telegraph_kind] = T_TEL_RING;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, arm.t) / 0.75));
              out[at + E.tx] = host.x + Math.cos(mid) * 280;
              out[at + E.ty] = host.y + Math.sin(mid) * 280;
            } else if (e.state.glow > 0) {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = Math.max(0, Math.min(1, e.state.glow));
            }
          } else if (e.id === 'scope_creep' && e.state && e.state.tell > 0) {
            // Scope Creep (enemy.js grow): pulsing body right before 6-shot ring
            out[at + E.telegraph_kind] = T_TEL_RING;
            out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - e.state.tell / 0.45));
          } else if (e.id === 'honeypot' && e.state) {
            // Honeypot (enemy.js draw): lid pop + "!" on tell; active funnel + jaw target ring on pull
            const s = e.state, P = e.params || {};
            if (s.mode === 'tell') {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / Math.max(1e-6, P.tell || 0.7)));
            } else if (s.mode === 'pull') {
              const biteTell = P.biteTell || 0.5;
              out[at + E.telegraph_kind] = T_TEL_RING;
              out[at + E.telegraph] = s.t <= biteTell
                ? Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / Math.max(1e-6, biteTell)))
                : 0.35;
              out[at + E.tx] = e.x;
              out[at + E.ty] = e.y + (s.t <= biteTell ? 4 : 0);
            }
          } else if (e.id === 'rolling_release' && e.state) {
            // Rolling Release (enemy.js draw): dashed arrow on aim, radial rays + glow on quake
            const s = e.state, P = e.params || {};
            if (s.mode === 'aim') {
              const k = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / Math.max(1e-6, P.aim || 0.7)));
              const a = Math.atan2(s.dy || 1, s.dx || 1), len = e.r + 6 + 50 + 70 * k;
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = k;
              out[at + E.tx] = e.x + Math.cos(a) * len;
              out[at + E.ty] = e.y + Math.sin(a) * len;
            } else if (s.mode === 'quake') {
              out[at + E.telegraph_kind] = T_TEL_RING;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / Math.max(1e-6, P.quake || 0.6)));
            }
          } else if (e.id === 'rate_limiter' && e.state) {
            // Rate Limiter (enemy.js draw): cyan aim line on aim, amber 429 Retry-After ring on throttled
            const s = e.state, P = e.params || {};
            if (s.mode === 'aim') {
              const k = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / Math.max(1e-6, P.aim || 0.6)));
              const ang = Math.atan2(p.y - e.y, p.x - e.x);
              const len = Math.min(240, Math.hypot(p.x - e.x, p.y - e.y));
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = k;
              out[at + E.tx] = e.x + Math.cos(ang) * len;
              out[at + E.ty] = e.y + Math.sin(ang) * len;
            } else if (s.mode === 'throttled') {
              out[at + E.telegraph_kind] = T_TEL_RING;
              out[at + E.telegraph] = Math.max(0, Math.min(1, Math.max(0, s.t) / Math.max(1e-6, P.throttle || 2.5)));
            }
          } else if (e.id === 'port_scanner' && e.state) {
            // Port Scanner (enemy.js draw): scan line to port on travel, target ring on tell, aim line on aim
            const s = e.state, P = e.params || {};
            const port = s.idx >= 0 && s.ports ? s.ports[s.idx] : null;
            if (s.mode === 'travel' && port && !port.dead) {
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = 1;
              out[at + E.tx] = port.x;
              out[at + E.ty] = port.y;
            } else if (s.mode === 'tell') {
              out[at + E.telegraph_kind] = T_TEL_RING;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / Math.max(1e-6, P.tell || 0.7)));
              out[at + E.tx] = e.x;
              out[at + E.ty] = e.y + 4;
            } else if (s.mode === 'aim') {
              out[at + E.telegraph_kind] = T_TEL_TARGET;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, s.t) / Math.max(1e-6, P.aim || 0.55)));
              out[at + E.tx] = e.x + Math.cos(s.aimA || 0) * 200;
              out[at + E.ty] = e.y + Math.sin(s.aimA || 0) * 200;
            }
          } else if (e.id === 'port_scanner_port' && e.state) {
            // Port Scanner floor socket (enemy.js draw): lit cyan LED when scanner is here or en route
            const o = e.state.owner, os = o && !o.dead ? o.state : null;
            const mine = !!(os && os.ports && os.ports[os.idx] === e);
            if (mine && (os.mode === 'travel' || os.mode === 'tell' || os.mode === 'rise' || os.mode === 'aim' || os.mode === 'linger' || os.mode === 'dive')) {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = 1;
            }
          } else if (e.id === 'trojan' && e.state) {
            // Trojan (enemy-trojan.js draw): wobbling + "!" on reveal, magenta hatch glow before 3-shot fan
            if (e.state.mode === 'reveal') {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - Math.max(0, e.state.t) / 0.6));
            } else if (e.state.tell > 0) {
              out[at + E.telegraph_kind] = T_TEL_WINDUP;
              out[at + E.telegraph] = Math.max(0, Math.min(1, 1 - e.state.tell / 0.55));
            }
          }
        }
      }

      // ---- projectiles and bombs (projectile.js draw) ----
      const shots = this.lists.shots; shots.length = 0;
      for (const q of room.projectiles) {
        if (q.dead) continue;
        if (q instanceof B.Bomb) { shots.push(q); continue; }
        if (q.constructor !== B.Projectile) { this._flag(`projectile:${q.constructor && q.constructor.name}`); continue; }
        if (q.sprite && B.hasSprite(q.sprite) && !SPRITE_INDEX.has(q.sprite)) { this._flag(`projectile sprite:${q.sprite}`); continue; }
        shots.push(q);
      }
      if (shots.length > 1) shots.sort(byDistance);
      hud[H.shots_total] = shots.length;
      for (let n = 0; n < shots.length && n < CAP.shots; n++) {
        const q = shots[n], at = n * SHOT.length, out = f.shots;
        f.shot_mask[n] = 1;
        this._kin(out, at, q, sameRoom);
        if (q instanceof B.Bomb) {
          out[at + S.type] = T_BOMB;
          out[at + S.r] = 16;
          out[at + S.urgent] = q.fuse < 0.6 ? 1 : 0;                         // it blinks faster
        } else {
          out[at + S.type] = q.sprite && B.hasSprite(q.sprite) ? SPRITE_INDEX.get(q.sprite) : q.team === 'enemy' ? T_SHOT_ENEMY : T_SHOT_PLAYER;
          out[at + S.r] = q.r;
        }
      }

      // ---- things on the floor (pickup.js draw methods; disguised Hallucinations already pushed above) ----
      const termsNotices = new Map();
      for (const q of room.pickups) {
        if (q.dead) continue;
        const c = q.constructor;
        if (c === B.TermsNotice) {
          // Pure UI overlay popup for a Terms pedestal; its visible state is merged into that Pedestal row (§3.3)
          if (q.pd) termsNotices.set(q.pd, q);
          continue;
        }
        if (q.reservedMemory && q.cells) {
          // Memory Hog ReservedMemory floor overlay (boss-memory-hog.js draw): tile_mem_zero (1) / tile_mem_one (2)
          for (const cell of q.cells.values()) {
            if (cell.c < 0 || cell.c >= COLS || cell.r < 0 || cell.r >= ROWS) continue;
            if (cell.st === 'tell') f.tile_hazard[cell.r * COLS + cell.c] = 1;
            else if (cell.st === 'on') f.tile_hazard[cell.r * COLS + cell.c] = 2;
          }
          continue;
        }
        if (c === B.Pedestal) {
          if (q.itemId) {
            const def = B.ITEMS[q.itemId];
            if (!def || (!def.active && !PASSIVE_INDEX.has(q.itemId)) || (def.active && !ACTIVE_INDEX.has(q.itemId))) {
              this._flag(`pedestal item:${q.itemId}`);
              continue;
            }
          }
          if (q.terms && q.terms.clause && !TERMS_INDEX.has(q.terms.clause.sec)) {
            this._flag(`terms clause:${q.terms.clause.sec}`);
            continue;
          }
          pickups.push(q);
          continue;
        }
        if (c !== B.Pickup && c !== B.Trapdoor && c !== B.Pipe) { this._flag(`pickup:${c && c.name}`); continue; }
        if (c === B.Pickup && !q.opened && !SPRITE_INDEX.has(q.def.sprite)) { this._flag(`pickup sprite:${q.def.sprite}`); continue; }
        pickups.push(q);
      }
      if (pickups.length > 1) pickups.sort(byDistance);
      hud[H.pickups_total] = pickups.length;
      for (let n = 0; n < pickups.length && n < CAP.pickups; n++) {
        const q = pickups[n], at = n * PICKUP.length, out = f.pickups, c = q.constructor;
        f.pickup_mask[n] = 1;
        this._kin(out, at, q, sameRoom);
        out[at + K.r] = q.r;
        out[at + K.alpha] = 1;
        if (c === B.Trapdoor) out[at + K.type] = T_TRAPDOOR;
        else if (c === B.Pipe) { out[at + K.type] = T_PIPE; out[at + K.alpha] = q.armT > 0 ? 0.5 : 1; }
        else if (c === B.Pedestal) {
          out[at + K.type] = T_PEDESTAL;
          if (q.itemId) {
            const def = B.ITEMS[q.itemId];
            out[at + K.price] = q.price || 0;
            out[at + K.item_kind] = def.active ? T_ITEM_ACTIVE : T_ITEM_PASSIVE;
            out[at + K.item_id] = def.active ? ACTIVE_INDEX.get(q.itemId) : PASSIVE_INDEX.get(q.itemId);
            if (q.terms) {
              // "♥ + fine print" is always drawn below the pedestal; clause & read bar ONLY when TermsNotice fades in
              out[at + K.terms_marked] = 1;
              const tn = termsNotices.get(q);
              if (tn && tn.fade > 0) {
                out[at + K.terms_clause] = TERMS_INDEX.get(q.terms.clause.sec) || 0;
                const readMax = Math.max(1e-6, (B.TERMS && B.TERMS.readTime) || 1.0);
                out[at + K.terms_read] = Math.max(0, Math.min(1, (q.terms.readT || 0) / readMax));
              }
            }
          }
        } else if (c === B.Pickup) {
          out[at + K.type] = q.opened ? T_CHEST_OPEN : SPRITE_INDEX.get(q.def.sprite);
          out[at + K.price] = q.opened ? 0 : q.price || 0;                   // shop price tag
        } else {
          // Disguised Hallucination: identical sprite & columns to a real loose pickup of its disguise type
          const pt = (q.state && B.PICKUP_TYPES[q.state.disguise]) || B.PICKUP_TYPES.credit;
          out[at + K.type] = SPRITE_INDEX.get(pt.sprite);
        }
      }

      // ---- familiars (renderer.js drawRoom: game.followers; familiar.js Duck & UnitTest) ----
      const familiars = this.lists.familiars; familiars.length = 0;
      if (g.followers && g.followers.length) {
        for (const fo of g.followers) {
          if (fo.dead) continue;
          if (fo.constructor !== B.Duck && fo.constructor !== B.UnitTest) {
            this._flag(`familiar:${(fo.constructor && fo.constructor.name) || 'unknown'}`);
            continue;
          }
          familiars.push(fo);
        }
      }
      if (familiars.length > 1) familiars.sort(byDistance);
      for (let n = 0; n < familiars.length && n < CAP.familiars; n++) {
        const fo = familiars[n], at = n * FAMILIAR.length, out = f.familiars;
        f.familiar_mask[n] = 1;
        this._kin(out, at, fo, sameRoom);
        out[at + F.type] = fo.constructor === B.Duck ? T_FAM_DUCK : T_FAM_UNIT;
        out[at + F.r] = fo.r;
        out[at + F.flash] = fo.constructor === B.UnitTest && fo.flash > 0 ? 1 : 0;
      }

      return this.missing;
    }

    /** The 7 x 5 window around the current room, with exactly the conditions of hud.js drawMinimap and scanMarks */
    _minimap(B, out) {
      const g = B.game, floor = g.floor, cur = g.room.cell, C = MINIMAP.length;
      const reveal = !!(B.debug && B.debug.revealMap);
      const documented = !!floor.documented;
      const ox = (MAP_W >> 1) - cur.x, oy = (MAP_H >> 1) - cur.y;
      // Deep Packet Inspection: unvisited boss and secret rooms are outlined (hud.js scanMarks)
      const marks = g.player.flags && g.player.flags.scanMap && B.HUD && B.HUD.scanMarks ? B.HUD.scanMarks(g) : null;
      for (const cell of floor.cells.values()) {
        const room = cell.room;
        const vis = room.seen || reveal;
        const gx = cell.x + ox, gy = cell.y + oy;
        const inside = gx >= 0 && gy >= 0 && gx < MAP_W && gy < MAP_H;
        // connections: drawn from a visible room that is visited (or on a documented floor) to a visible neighbour.
        // The bar sits in the gap between the two cells: mark it on whichever of them is inside the window.
        if (vis && (room.visited || reveal || documented)) {
          for (let d = 0; d < 4; d++) {
            const door = room.doors[DOOR_DIRS[d]];
            if (!door || (door.edge.hidden && !reveal) || !(door.target.room.seen || reveal)) continue;
            if (inside) out[(gy * MAP_W + gx) * C + LINK[d]] = 1;
            const nx = gx + STEP_X[d], ny = gy + STEP_Y[d];
            if (nx >= 0 && ny >= 0 && nx < MAP_W && ny < MAP_H) out[(ny * MAP_W + nx) * C + LINK_BACK[d]] = 1;
          }
        }
        let mark = null;
        if (marks) for (const m of marks) if (m.cell === cell) mark = m;
        if ((!vis && !mark) || !inside) continue;
        const at = (gy * MAP_W + gx) * C;
        out[at + M.state] = cell === cur ? 3 : room.visited ? 2 : 1;
        out[at + M.icon] = index1(MAP_ICONS, cell.type);
        if (mark) out[at + M.scan] = index1(SCAN_TYPES, mark.type);
      }
      if (marks) for (const m of marks) {
        if (!m.off) continue;   // outside the window: a dot on the edge in its direction
        const gx = Math.max(0, Math.min(MAP_W - 1, m.gx)), gy = Math.max(0, Math.min(MAP_H - 1, m.gy));
        out[(gy * MAP_W + gx) * C + M.scan_edge] = index1(SCAN_TYPES, m.type);
      }
    }
  }

  /** observer id → factory. 'none' means no observation at all (and no review gate). */
  function create(id, buffer, byteOffset) {
    if (id === undefined || id === null || id === 'none') return null;
    if (id !== ID) throw new RangeError(`unknown observation "${id}"; available: none, ${ID}`);
    return new Observer(buffer, byteOffset);
  }

  const NONE = { id: 'none', version: 0, bytes: 0, fields: [], vocab: {}, reviewed: {} };
  const describe = (id) => (id === ID ? LAYOUT : NONE);

  return { create, describe, Observer, LAYOUT, NONE, ID, VERSION, BYTES, verifyGame, glitchedArea };
});
