"""Lua scripts for the Redis state store (:class:`parry._backends.RedisState`).

Kept apart from the Python so ``_backends.py`` stays small. ``_backends`` imports
every name back, so ``parry._backends._LUA_ADMIT`` still resolves.
"""

from __future__ import annotations

# Shared Lua prelude. ``load`` rolls a budget's window, purges expired holds
# (but keeps those of a strict scope, given its meta key: see "Leases" in the
# protocol document, they count until settled or until the window rolls)
# and returns {limit|false, spent, held, window start}, or nil when the scope
# doesn't exist. ``renew`` pushes out the expiry of a TTL scope (a run).
_LUA_PRELUDE = """
local function now()
  local t = redis.call('TIME')
  return tonumber(t[1]) + tonumber(t[2]) / 1000000
end
local function load(bkey, hkey, xkey, t, mkey)
  local v = redis.call('HMGET', bkey, 'lim', 'period', 'start', 'spent')
  if not v[4] then return nil end
  local lim = tonumber(v[1]) or false
  local period = tonumber(v[2])
  local start = tonumber(v[3]) or t
  local spent = tonumber(v[4]) or 0
  local rolled = false
  if period and period > 0 and t >= start + period then
    spent = 0
    local s = string.format('%.6f', math.floor(t / period) * period)
    redis.call('HSET', bkey, 'start', s, 'spent', '0')
    start = tonumber(s)
    rolled = true
  end
  local expired = redis.call('ZRANGEBYSCORE', xkey, '-inf', t)
  if #expired > 0 and (rolled or not mkey or redis.call('HGET', mkey, 'mode') ~= 'strict') then
    redis.call('HDEL', hkey, unpack(expired))
    redis.call('ZREMRANGEBYSCORE', xkey, '-inf', t)
  end
  local held = 0
  local vals = redis.call('HVALS', hkey)
  for i = 1, #vals do held = held + tonumber(vals[i]) end
  return {lim, spent, held, start}
end
local function renew(bkey, hkey, xkey, mkey)
  local ttl = tonumber(redis.call('HGET', mkey, 'ttl'))
  if ttl then
    local ms = math.ceil(ttl * 1000)
    redis.call('PEXPIRE', bkey, ms)
    redis.call('PEXPIRE', hkey, ms)
    redis.call('PEXPIRE', xkey, ms)
    redis.call('PEXPIRE', mkey, ms)
  end
end
local function f(x) return string.format('%.17g', x) end
"""

# KEYS: (budget, holds, hold-expiries) per scope, then (optional) one meta key
# per scope. ARGV: n, need, hold, charge, unpriced, exhausted_check, hold_id,
# ttl, then (optional, with the meta keys) strict ('1' when strict terms are
# given), strict_need ('' for unbounded), strict_hold.
# Returns {0, mask} or {1, mask, kind, index, committed, limit}. With the
# optional arguments: {0, mask, strict, start_1..start_n} ('' for an absent
# scope) or {1, mask, kind, index, committed, limit, strict}, strict being '0'
# or '1'. A scope whose meta has a TTL gets its keys' expiry renewed.
_LUA_ADMIT = (
    _LUA_PRELUDE
    + """
local n = tonumber(ARGV[1])
local need = tonumber(ARGV[2])
local hold = tonumber(ARGV[3])
local hold_arg = ARGV[3]
local charge = tonumber(ARGV[4])
local unpriced = ARGV[5] == '1'
local exhausted = ARGV[6] == '1'
local v2 = ARGV[9] ~= nil and #KEYS >= 4 * n
local t = now()
local states, mask = {}, ''
for i = 1, n do
  local st = load(KEYS[3*i-2], KEYS[3*i-1], KEYS[3*i], t, v2 and KEYS[3*n+i] or nil)
  states[i] = st or false
  mask = mask .. (st and '1' or '0')
end
local strict = false
if v2 and ARGV[9] == '1' then
  for i = 1, n do
    if states[i] and redis.call('HGET', KEYS[3*n+i], 'mode') == 'strict' then
      strict = true
      break
    end
  end
end
local unbounded = false
if strict then
  hold = tonumber(ARGV[11])
  hold_arg = ARGV[11]
  if ARGV[10] == '' then unbounded = true else need = tonumber(ARGV[10]) end
end
for i = 1, n do
  local st = states[i]
  if st and st[1] then
    local committed = st[2] + st[3]
    local kind = false
    if exhausted and committed >= st[1] then kind = 'exhausted'
    elseif unpriced then kind = 'unpriced'
    elseif unbounded then kind = 'unbounded'
    elseif committed + need > st[1] then kind = 'estimate' end
    if kind then
      local out = {1, mask, kind, i, f(committed), f(st[1])}
      if v2 then out[7] = strict and '1' or '0' end
      return out
    end
  end
end
for i = 1, n do
  if states[i] then
    if charge ~= 0 then redis.call('HINCRBYFLOAT', KEYS[3*i-2], 'spent', ARGV[4]) end
    if hold > 0 and ARGV[7] ~= '' then
      redis.call('HSET', KEYS[3*i-1], ARGV[7], hold_arg)
      redis.call('ZADD', KEYS[3*i], t + tonumber(ARGV[8]), ARGV[7])
    end
    if v2 then renew(KEYS[3*i-2], KEYS[3*i-1], KEYS[3*i], KEYS[3*n+i]) end
  end
end
if not v2 then return {0, mask} end
local out = {0, mask, strict and '1' or '0'}
for i = 1, n do out[3 + i] = states[i] and f(states[i][4]) or '' end
return out
"""
)

# KEYS: triples per scope, then (optional) one meta key per scope. ARGV: n,
# need, own_hold_id ('' for none).
# Returns {0} or {1, index, committed, limit}.
_LUA_CHECK = (
    _LUA_PRELUDE
    + """
local n = tonumber(ARGV[1])
local need = tonumber(ARGV[2])
local metas = #KEYS >= 4 * n
local t = now()
for i = 1, n do
  local st = load(KEYS[3*i-2], KEYS[3*i-1], KEYS[3*i], t, metas and KEYS[3*n+i] or nil)
  if st and st[1] then
    local own = 0
    if ARGV[3] ~= '' then own = tonumber(redis.call('HGET', KEYS[3*i-1], ARGV[3]) or '0') or 0 end
    local committed = st[2] + st[3] - own
    if committed + need > st[1] then return {1, i, f(committed), f(st[1])} end
  end
end
return {0}
"""
)

# KEYS: triples per scope, then (optional) one meta key per scope. ARGV: n,
# hold_id ('' for none), n charge amounts, then (optional, with the meta keys)
# n window starts ('' for none). A scope whose current window starts later than
# its given start gets no charge. A TTL scope's expiry is renewed.
_LUA_SETTLE = (
    _LUA_PRELUDE
    + """
local n = tonumber(ARGV[1])
local v2 = #KEYS >= 4 * n and #ARGV >= 2 + 2 * n
local t = now()
for i = 1, n do
  local amount = ARGV[2 + i]
  if tonumber(amount) ~= 0 then
    local st = load(KEYS[3*i-2], KEYS[3*i-1], KEYS[3*i], t, v2 and KEYS[3*n+i] or nil)
    if st then
      local closed = false
      if v2 and ARGV[2 + n + i] ~= '' then
        local w = tonumber(ARGV[2 + n + i])
        if w and st[4] > w then closed = true end
      end
      if not closed then redis.call('HINCRBYFLOAT', KEYS[3*i-2], 'spent', amount) end
    end
  end
  if ARGV[2] ~= '' then
    redis.call('HDEL', KEYS[3*i-1], ARGV[2])
    redis.call('ZREM', KEYS[3*i], ARGV[2])
  end
  if v2 then renew(KEYS[3*i-2], KEYS[3*i-1], KEYS[3*i], KEYS[3*n+i]) end
end
return 0
"""
)

# KEYS: (budget, holds, hold-expiries, meta) per scope. ARGV: hold_id, amount,
# ttl. A scope whose meta has a TTL gets its keys' expiry renewed, so a long
# stream keeps its run alive.
_LUA_RESIZE = (
    _LUA_PRELUDE
    + """
local t = now()
for i = 1, #KEYS / 4 do
  if redis.call('HEXISTS', KEYS[4*i-2], ARGV[1]) == 1 then
    redis.call('HSET', KEYS[4*i-2], ARGV[1], ARGV[2])
    redis.call('ZADD', KEYS[4*i-1], t + tonumber(ARGV[3]), ARGV[1])
    renew(KEYS[4*i-3], KEYS[4*i-2], KEYS[4*i-1], KEYS[4*i])
  end
end
return 0
"""
)

# KEYS: protocol record. ARGV: this worker's protocol. Writes it if the store
# has none (SET NX) and returns whatever is stored.
_LUA_PROTOCOL = """
if redis.call('SET', KEYS[1], ARGV[1], 'NX') then return ARGV[1] end
return redis.call('GET', KEYS[1])
"""

# KEYS: budget, scope-set, meta. ARGV: scope, limit ('' none), period ('' none),
# mode ('' keeps), parent_op (keep | clear | set), parent, ttl ('' none).
# A scope with a TTL is not added to the scope set (it expires by itself) and
# its budget and meta keys expire ``ttl`` seconds after the last configure.
_LUA_CONFIGURE = (
    _LUA_PRELUDE
    + """
local t = now()
local p = tonumber(ARGV[3])
local start = t
if p and p > 0 then start = math.floor(t / p) * p end
if redis.call('EXISTS', KEYS[1]) == 0 then
  redis.call('DEL', KEYS[3])
  redis.call('HSET', KEYS[1], 'lim', ARGV[2], 'period', ARGV[3],
             'start', string.format('%.6f', start), 'spent', '0')
else
  local old = redis.call('HGET', KEYS[1], 'period')
  redis.call('HSET', KEYS[1], 'lim', ARGV[2], 'period', ARGV[3])
  if old ~= ARGV[3] then redis.call('HSET', KEYS[1], 'start', string.format('%.6f', start)) end
end
if ARGV[4] ~= '' then redis.call('HSET', KEYS[3], 'mode', ARGV[4]) end
if ARGV[5] == 'set' then
  redis.call('HSET', KEYS[3], 'parent', ARGV[6])
elseif ARGV[5] == 'clear' then
  redis.call('HDEL', KEYS[3], 'parent')
end
if ARGV[7] ~= '' then redis.call('HSET', KEYS[3], 'ttl', ARGV[7]) end
local ttl = tonumber(redis.call('HGET', KEYS[3], 'ttl'))
if ttl then
  local ms = math.ceil(ttl * 1000)
  redis.call('PEXPIRE', KEYS[1], ms)
  redis.call('PEXPIRE', KEYS[3], ms)
else
  redis.call('SADD', KEYS[2], ARGV[1])
end
return 0
"""
)

# KEYS: budget, meta. Returns {} when the scope is absent, else
# {mode, parent ('' none), ttl ('' none)} as text.
_LUA_META = """
if redis.call('EXISTS', KEYS[1]) == 0 then return {} end
local v = redis.call('HMGET', KEYS[2], 'mode', 'parent', 'ttl')
return {v[1] or 'reserve', v[2] or '', v[3] or ''}
"""

# KEYS: budget, holds, hold-expiries, then (optional) meta. Returns {} or
# {limit|'', spent, held}.
_LUA_STATUS = (
    _LUA_PRELUDE
    + """
local st = load(KEYS[1], KEYS[2], KEYS[3], now(), KEYS[4])
if not st then return {} end
return {st[1] and f(st[1]) or '', f(st[2]), f(st[3])}
"""
)

# KEYS: budget, then (optional) holds, hold-expiries. Zero spend and restart the
# window, keeping the limit. Drops the expired holds a strict scope kept.
_LUA_RESET = (
    _LUA_PRELUDE
    + """
if redis.call('EXISTS', KEYS[1]) == 0 then return 0 end
local t = now()
-- The window restarts now, not at the aligned boundary, so a call admitted
-- before the reset sees a later start and is not billed to the new window.
redis.call('HSET', KEYS[1], 'spent', '0', 'start', string.format('%.6f', t))
if KEYS[3] then
  local expired = redis.call('ZRANGEBYSCORE', KEYS[3], '-inf', t)
  if #expired > 0 then
    redis.call('HDEL', KEYS[2], unpack(expired))
    redis.call('ZREMRANGEBYSCORE', KEYS[3], '-inf', t)
  end
end
return 0
"""
)

# KEYS: token bucket, request bucket. ARGV: tpm, rpm, burst, tokens ('' = none).
# Returns the wait in seconds as a string ('0' = admitted, slots taken).
_LUA_ACQUIRE = (
    _LUA_PRELUDE
    + """
local t = now()
local wait, updates = 0, {}
local function gcra(key, per_minute, burst, n)
  local interval = 60.0 / per_minute
  local tolerance = interval * burst
  local tat = tonumber(redis.call('GET', key)) or t
  if tat < t then tat = t end
  local new = tat + n * interval
  local w = new - t - tolerance
  if w > 0 then
    if w > wait then wait = w end
  else
    updates[#updates + 1] = {key, new}
  end
end
local tpm, rpm, burst = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
if tpm then
  local n = tonumber(ARGV[4]) or 0
  if n < 1 then n = 1 end
  if n > tpm then n = tpm end
  gcra(KEYS[1], tpm, tpm, n)
end
if rpm then gcra(KEYS[2], rpm, burst or rpm, 1) end
if wait > 0 then return f(wait) end
for i = 1, #updates do
  local ttl = math.ceil((updates[i][2] - t) * 1000) + 1000
  redis.call('SET', updates[i][1], string.format('%.6f', updates[i][2]), 'PX', ttl)
end
return '0'
"""
)
