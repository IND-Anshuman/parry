//! Token-bucket rate limiting per `(provider, model)`.
//!
//! Limits are configured as *rules* and instantiated as *buckets*. A rule
//! such as `"gpt-4o"` or `"openai:*"` is a template; every concrete
//! `provider:model` that matches it gets its own bucket, because providers
//! enforce limits per model. Lookup order for `(provider, model)`:
//!
//! 1. `provider:model`
//! 2. `model`
//! 3. `provider:*`
//! 4. `*`
//! 5. limits read from the provider's response headers (see `calibrate`)
//! 6. built-in default for the provider (see `DEFAULT_LIMITS`)
//!
//! The limiter never sleeps on its own in `try_acquire`: it returns how long
//! the caller should wait, so sync code can `time.sleep` and async code can
//! `await asyncio.sleep`.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};

use governor::clock::{Clock, DefaultClock};
use governor::middleware::StateInformationMiddleware;
use governor::state::{InMemoryState, NotKeyed};
use governor::{Quota, RateLimiter};
use parking_lot::{Mutex, RwLock};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Starting points, used only until the first response header arrives: OpenAI
/// usage tier 1, and the lowest request limit of Anthropic's Start tier.
/// Override with `set_limit`.
const DEFAULT_LIMITS: &[(&str, u32)] = &[("openai", 500), ("anthropic", 1000)];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    pub requests_per_minute: Option<u32>,
    pub tokens_per_minute: Option<u32>,
    pub burst: Option<u32>,
}

fn quota(per_minute: u32, burst: Option<u32>) -> Option<(Quota, u32)> {
    let rate = NonZeroU32::new(per_minute)?;
    let burst = burst.and_then(NonZeroU32::new).unwrap_or(rate);
    Some((Quota::per_minute(rate).allow_burst(burst), burst.get()))
}

type Governor = RateLimiter<NotKeyed, InMemoryState, DefaultClock, StateInformationMiddleware>;

/// One token bucket that also remembers its level, so a provider's "remaining"
/// figure can be compared with it.
struct Meter {
    limiter: Governor,
    capacity: u32,
    per_second: f64,
    level: Mutex<(Instant, u32)>,
}

impl Meter {
    fn new(per_minute: u32, burst: Option<u32>) -> Option<Self> {
        let (quota, capacity) = quota(per_minute, burst)?;
        Some(Self {
            limiter: RateLimiter::direct(quota).with_middleware::<StateInformationMiddleware>(),
            capacity,
            per_second: f64::from(per_minute) / 60.0,
            level: Mutex::new((Instant::now(), capacity)),
        })
    }

    /// Take `n` units, or return how long to wait. More than a full bucket
    /// could never pass, so it is let through.
    fn take(&self, n: u32) -> Option<Duration> {
        let n = NonZeroU32::new(n)?;
        match self.limiter.check_n(n) {
            Ok(Ok(snapshot)) => {
                *self.level.lock() = (Instant::now(), snapshot.remaining_burst_capacity());
                None
            }
            Ok(Err(not_until)) => Some(not_until.wait_time_from(DefaultClock::default().now())),
            Err(_insufficient) => None,
        }
    }

    /// Lower the level to `remaining` (never raise it: calls in flight are not
    /// in the provider's figure yet).
    fn drain_to(&self, remaining: u32) {
        let (at, level) = *self.level.lock();
        let refilled = f64::from(level) + at.elapsed().as_secs_f64() * self.per_second;
        let now = refilled.min(f64::from(self.capacity)) as u32;
        if now > remaining {
            let _ = self.take(now - remaining);
        }
    }
}

struct Bucket {
    requests: Option<Meter>,
    tokens: Option<Meter>,
}

impl Bucket {
    fn new(rule: Rule) -> Self {
        Self {
            requests: rule
                .requests_per_minute
                .and_then(|rpm| Meter::new(rpm, rule.burst)),
            tokens: rule.tokens_per_minute.and_then(|tpm| Meter::new(tpm, None)),
        }
    }

    /// Try to take one request (and `tokens` tokens). Returns the wait time if
    /// the bucket is empty. Tokens are checked first so a request slot is not
    /// burned when the token budget is what is exhausted.
    fn try_acquire(&self, tokens: u32) -> Option<Duration> {
        if let Some(meter) = &self.tokens
            && let Some(wait) = meter.take(tokens.clamp(1, meter.capacity.max(1)))
        {
            // A single request larger than the whole per-minute budget is
            // clamped to a full bucket above rather than left to hang.
            return Some(wait);
        }
        self.requests.as_ref().and_then(|meter| meter.take(1))
    }
}

/// What a provider's response headers said about one model.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reading {
    pub requests_per_minute: Option<u32>,
    pub requests_remaining: Option<u32>,
    pub tokens_per_minute: Option<u32>,
    pub tokens_remaining: Option<u32>,
    /// Hold every call to the model for this long.
    pub pause: Option<Duration>,
}

#[derive(Default)]
pub struct Limiter {
    rules: RwLock<HashMap<String, Rule>>,
    buckets: RwLock<HashMap<String, Arc<Bucket>>>,
    /// Limits read from response headers, per `provider:model`.
    calibrated: RwLock<HashMap<String, Rule>>,
    pauses: RwLock<HashMap<String, Instant>>,
}

impl Limiter {
    pub fn set_rule(&self, key: &str, rule: Rule) {
        self.rules.write().insert(key.to_owned(), rule);
        // Rules changed; rebuild buckets lazily on next use.
        self.buckets.write().clear();
    }

    pub fn remove_rule(&self, key: &str) -> bool {
        let removed = self.rules.write().remove(key).is_some();
        if removed {
            self.buckets.write().clear();
        }
        removed
    }

    /// The rule set with `set_rule` that covers this model, if any.
    fn explicit(&self, provider: &str, model: &str) -> Option<Rule> {
        let rules = self.rules.read();
        let candidates = [
            format!("{provider}:{model}"),
            model.to_owned(),
            format!("{provider}:*"),
            "*".to_owned(),
        ];
        candidates.iter().find_map(|key| rules.get(key).copied())
    }

    pub fn resolve(&self, provider: &str, model: &str) -> Rule {
        if let Some(rule) = self.explicit(provider, model) {
            return rule;
        }
        let key = format!("{provider}:{model}");
        if let Some(rule) = self.calibrated.read().get(&key) {
            return *rule;
        }
        let rpm = DEFAULT_LIMITS
            .iter()
            .find(|(p, _)| *p == provider)
            .map(|(_, rpm)| *rpm);
        Rule {
            requests_per_minute: rpm,
            tokens_per_minute: None,
            burst: None,
        }
    }

    fn bucket(&self, provider: &str, model: &str) -> Arc<Bucket> {
        let key = format!("{provider}:{model}");
        if let Some(bucket) = self.buckets.read().get(&key) {
            return Arc::clone(bucket);
        }
        let rule = self.resolve(provider, model);
        let mut buckets = self.buckets.write();
        Arc::clone(
            buckets
                .entry(key)
                .or_insert_with(|| Arc::new(Bucket::new(rule))),
        )
    }

    /// Apply what the provider reported. A rule set with `set_rule` is the
    /// caller's decision and wins, so the reading is then ignored. Returns
    /// whether it was applied.
    pub fn calibrate(&self, provider: &str, model: &str, reading: Reading) -> bool {
        if self.explicit(provider, model).is_some() {
            return false;
        }
        let key = format!("{provider}:{model}");
        let old = self.resolve(provider, model);
        let positive = |n: Option<u32>| n.filter(|n| *n > 0);
        let rule = Rule {
            requests_per_minute: positive(reading.requests_per_minute).or(old.requests_per_minute),
            tokens_per_minute: positive(reading.tokens_per_minute).or(old.tokens_per_minute),
            burst: None,
        };
        if rule != old {
            self.calibrated.write().insert(key.clone(), rule);
            self.buckets
                .write()
                .insert(key.clone(), Arc::new(Bucket::new(rule)));
        }
        let bucket = self.bucket(provider, model);
        for (meter, limit, remaining) in [
            (
                &bucket.requests,
                reading.requests_per_minute,
                reading.requests_remaining,
            ),
            (
                &bucket.tokens,
                reading.tokens_per_minute,
                reading.tokens_remaining,
            ),
        ] {
            // "Remaining" is only comparable when it counts the same window.
            if let (Some(meter), Some(_), Some(remaining)) = (meter, limit, remaining) {
                meter.drain_to(remaining);
            }
        }
        if let Some(until) = reading.pause.and_then(|p| Instant::now().checked_add(p)) {
            self.pauses.write().insert(key, until);
        }
        true
    }

    /// Time left on a pause the provider asked for, unless a rule set with
    /// `set_rule` covers the model.
    pub fn paused(&self, provider: &str, model: &str) -> Option<Duration> {
        if self.pauses.read().is_empty() || self.explicit(provider, model).is_some() {
            return None;
        }
        let until = *self.pauses.read().get(&format!("{provider}:{model}"))?;
        until
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
    }

    /// Returns `None` if the request may proceed now, else how long to wait.
    pub fn try_acquire(&self, provider: &str, model: &str, tokens: u32) -> Option<Duration> {
        if let Some(wait) = self.paused(provider, model) {
            return Some(wait);
        }
        self.bucket(provider, model).try_acquire(tokens)
    }

    pub fn reset(&self) {
        self.pauses.write().clear();
        self.buckets.write().clear();
    }
}

fn rule_from_args(
    requests_per_minute: Option<u32>,
    tokens_per_minute: Option<u32>,
    burst: Option<u32>,
) -> PyResult<Rule> {
    if requests_per_minute == Some(0) || tokens_per_minute == Some(0) || burst == Some(0) {
        return Err(PyValueError::new_err(
            "limits must be positive; pass None for 'unlimited'",
        ));
    }
    Ok(Rule {
        requests_per_minute,
        tokens_per_minute,
        burst,
    })
}

/// Per-model token-bucket rate limiter.
///
/// >>> rl = RateLimit()
/// >>> rl.set_limit("gpt-4o", requests_per_minute=60)
/// >>> rl.try_acquire("openai", "gpt-4o")   # 0.0 means "go"
/// 0.0
#[pyclass(name = "RateLimit", module = "parry._parry_native", frozen)]
#[derive(Default)]
pub struct PyRateLimit {
    inner: Limiter,
}

#[pymethods]
impl PyRateLimit {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Configure a limit. `key` is `"provider:model"`, `"model"`,
    /// `"provider:*"` or `"*"`. Passing no limits makes the key unlimited.
    #[pyo3(signature = (key, requests_per_minute = None, tokens_per_minute = None, burst = None))]
    fn set_limit(
        &self,
        key: &str,
        requests_per_minute: Option<u32>,
        tokens_per_minute: Option<u32>,
        burst: Option<u32>,
    ) -> PyResult<()> {
        let rule = rule_from_args(requests_per_minute, tokens_per_minute, burst)?;
        self.inner.set_rule(key, rule);
        Ok(())
    }

    /// Remove a configured rule, falling back to the next match. Returns True
    /// if the rule existed.
    fn remove_limit(&self, key: &str) -> bool {
        self.inner.remove_rule(key)
    }

    /// Take over the limits a provider reported in its response headers. They
    /// replace the built-in default for `provider:model`, never a limit set
    /// with `set_limit`. `*_remaining` lowers the bucket to the provider's own
    /// count, and `pause` holds the model for that many seconds. Returns False
    /// when a configured limit covers the model and nothing changed.
    #[pyo3(signature = (
        provider, model, *, requests_per_minute = None, requests_remaining = None,
        tokens_per_minute = None, tokens_remaining = None, pause = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn calibrate(
        &self,
        provider: &str,
        model: &str,
        requests_per_minute: Option<u32>,
        requests_remaining: Option<u32>,
        tokens_per_minute: Option<u32>,
        tokens_remaining: Option<u32>,
        pause: Option<f64>,
    ) -> bool {
        let reading = Reading {
            requests_per_minute,
            requests_remaining,
            tokens_per_minute,
            tokens_remaining,
            pause: pause
                .filter(|p| *p > 0.0)
                .and_then(|p| Duration::try_from_secs_f64(p).ok()),
        };
        self.inner.calibrate(provider, model, reading)
    }

    /// Seconds left on a pause set by `calibrate` (0.0 for none).
    fn paused_for(&self, provider: &str, model: &str) -> f64 {
        self.inner
            .paused(provider, model)
            .map_or(0.0, |d| d.as_secs_f64())
    }

    /// Non-blocking acquire. Returns 0.0 when the request may proceed, or the
    /// number of seconds to wait before trying again.
    #[pyo3(signature = (provider, model, tokens = 0))]
    fn try_acquire(&self, provider: &str, model: &str, tokens: u32) -> f64 {
        self.inner
            .try_acquire(provider, model, tokens)
            .map_or(0.0, |d| d.as_secs_f64().max(1e-6))
    }

    /// Blocking acquire with the GIL released. Returns False if no slot became
    /// free within `timeout` seconds (None waits forever).
    #[pyo3(signature = (provider, model, tokens = 0, timeout = None))]
    fn acquire(
        &self,
        py: Python<'_>,
        provider: &str,
        model: &str,
        tokens: u32,
        timeout: Option<f64>,
    ) -> bool {
        let deadline =
            timeout.map(|t| std::time::Instant::now() + Duration::from_secs_f64(t.max(0.0)));
        py.detach(|| {
            loop {
                let Some(wait) = self.inner.try_acquire(provider, model, tokens) else {
                    return true;
                };
                let wait = match deadline {
                    Some(deadline) => {
                        let now = std::time::Instant::now();
                        if now + wait > deadline {
                            return false;
                        }
                        wait
                    }
                    None => wait,
                };
                std::thread::sleep(wait);
            }
        })
    }

    /// The limit that applies to `(provider, model)`, as a dict.
    fn limit_for<'py>(
        &self,
        py: Python<'py>,
        provider: &str,
        model: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rule = self.inner.resolve(provider, model);
        let d = PyDict::new(py);
        d.set_item("requests_per_minute", rule.requests_per_minute)?;
        d.set_item("tokens_per_minute", rule.tokens_per_minute)?;
        d.set_item("burst", rule.burst)?;
        Ok(d)
    }

    /// Refill every bucket (rules are kept).
    fn reset(&self) {
        self.inner.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rpm(n: u32) -> Rule {
        Rule {
            requests_per_minute: Some(n),
            tokens_per_minute: None,
            burst: None,
        }
    }

    #[test]
    fn blocks_after_quota() {
        let l = Limiter::default();
        l.set_rule("gpt-4o", rpm(60));
        for i in 0..60 {
            assert!(
                l.try_acquire("openai", "gpt-4o", 0).is_none(),
                "request {i} blocked"
            );
        }
        let wait = l
            .try_acquire("openai", "gpt-4o", 0)
            .expect("61st must wait");
        assert!(wait <= Duration::from_secs(1) + Duration::from_millis(50));
    }

    #[test]
    fn buckets_are_per_model() {
        let l = Limiter::default();
        l.set_rule("openai:*", rpm(1));
        assert!(l.try_acquire("openai", "a", 0).is_none());
        assert!(l.try_acquire("openai", "b", 0).is_none());
        assert!(l.try_acquire("openai", "a", 0).is_some());
    }

    #[test]
    fn lookup_precedence() {
        let l = Limiter::default();
        l.set_rule("*", rpm(1));
        l.set_rule("openai:*", rpm(2));
        l.set_rule("gpt-4o", rpm(3));
        l.set_rule("azure:gpt-4o", rpm(4));
        assert_eq!(l.resolve("azure", "gpt-4o").requests_per_minute, Some(4));
        assert_eq!(l.resolve("openai", "gpt-4o").requests_per_minute, Some(3));
        assert_eq!(l.resolve("openai", "o3").requests_per_minute, Some(2));
        assert_eq!(l.resolve("anthropic", "x").requests_per_minute, Some(1));
    }

    #[test]
    fn provider_defaults_apply() {
        let l = Limiter::default();
        assert_eq!(l.resolve("openai", "gpt-4o").requests_per_minute, Some(500));
        assert_eq!(
            l.resolve("anthropic", "claude").requests_per_minute,
            Some(1000)
        );
        assert_eq!(l.resolve("other", "m").requests_per_minute, None);
        assert!(l.try_acquire("other", "m", 0).is_none());
    }

    fn requests(limit: u32, remaining: u32) -> Reading {
        Reading {
            requests_per_minute: Some(limit),
            requests_remaining: Some(remaining),
            ..Reading::default()
        }
    }

    #[test]
    fn calibration_replaces_the_default_and_drains() {
        let l = Limiter::default();
        assert!(l.calibrate("openai", "m", requests(10_000, 2)));
        assert_eq!(l.resolve("openai", "m").requests_per_minute, Some(10_000));
        assert_eq!(l.resolve("openai", "other").requests_per_minute, Some(500));
        let l = Limiter::default();
        l.calibrate("openai", "slow", requests(6, 2));
        assert!(l.try_acquire("openai", "slow", 0).is_none());
        assert!(l.try_acquire("openai", "slow", 0).is_none());
        assert!(l.try_acquire("openai", "slow", 0).is_some());
        // A higher "remaining" never refills the bucket.
        l.calibrate("openai", "slow", requests(6, 5));
        assert!(l.try_acquire("openai", "slow", 0).is_some());
    }

    #[test]
    fn calibration_never_overrides_a_configured_rule() {
        let l = Limiter::default();
        l.set_rule("openai:*", rpm(7));
        let mut reading = requests(1, 0);
        reading.pause = Some(Duration::from_secs(60));
        assert!(!l.calibrate("openai", "m", reading));
        assert_eq!(l.resolve("openai", "m").requests_per_minute, Some(7));
        assert!(l.try_acquire("openai", "m", 0).is_none());
    }

    #[test]
    fn pause_holds_the_model_only() {
        let l = Limiter::default();
        let reading = Reading {
            pause: Some(Duration::from_secs(60)),
            ..Reading::default()
        };
        l.calibrate("openai", "m", reading);
        assert!(l.try_acquire("openai", "m", 0).unwrap() > Duration::from_secs(50));
        assert!(l.try_acquire("openai", "n", 0).is_none());
    }

    #[test]
    fn unlimited_rule_never_blocks() {
        let l = Limiter::default();
        l.set_rule(
            "gpt-4o",
            Rule {
                requests_per_minute: None,
                tokens_per_minute: None,
                burst: None,
            },
        );
        for _ in 0..10_000 {
            assert!(l.try_acquire("openai", "gpt-4o", 0).is_none());
        }
    }

    #[test]
    fn token_budget() {
        let l = Limiter::default();
        l.set_rule(
            "m",
            Rule {
                requests_per_minute: None,
                tokens_per_minute: Some(1000),
                burst: None,
            },
        );
        assert!(l.try_acquire("p", "m", 600).is_none());
        assert!(l.try_acquire("p", "m", 600).is_some());
        // Oversized requests are clamped instead of waiting forever.
        l.reset();
        assert!(l.try_acquire("p", "m", 50_000).is_none());
    }

    #[test]
    fn changing_rules_rebuilds_buckets() {
        let l = Limiter::default();
        l.set_rule("m", rpm(1));
        assert!(l.try_acquire("p", "m", 0).is_none());
        assert!(l.try_acquire("p", "m", 0).is_some());
        l.set_rule("m", rpm(100));
        assert!(l.try_acquire("p", "m", 0).is_none());
    }
}
