//! Static pricing table and a thread-safe spend ledger.

use std::collections::HashMap;

use parking_lot::{Mutex, RwLock};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// A pricing tier that scales the whole call. Standard is the on-demand rate;
/// Batch is the asynchronous 50%-off queue; Fast is the priority/fast-mode
/// surcharge (OpenAI ~1.75×, Anthropic 2×).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Standard,
    Batch,
    Fast,
}

impl Tier {
    fn parse(s: &str) -> Option<Tier> {
        match s {
            "standard" => Some(Tier::Standard),
            "batch" => Some(Tier::Batch),
            "fast" => Some(Tier::Fast),
            _ => None,
        }
    }
}

/// A token breakdown for a single call. The cache fields default to zero, so a
/// plain `(input, output)` call costs exactly what it always did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Usage {
    /// Standard (uncached) input tokens.
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Input tokens served from a prompt cache (a cache *hit*).
    pub cached_input_tokens: u64,
    /// Input tokens written to a 5-minute prompt cache.
    pub cache_write_5m_tokens: u64,
    /// Input tokens written to a 1-hour prompt cache.
    pub cache_write_1h_tokens: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pricing {
    pub input_per_million: f64,
    pub output_per_million: f64,
    /// Prompts larger than this many input tokens are billed at the
    /// `long_*` rates (for models with a long-context price tier).
    pub long_context_threshold: Option<u64>,
    pub long_input_per_million: f64,
    pub long_output_per_million: f64,
    /// Prompt-caching rates (per million input tokens). `None` means the tier
    /// is not modelled for this entry, and those tokens fall back to the
    /// standard input rate — an upper bound, so parry never undercharges.
    pub cached_input_per_million: Option<f64>,
    pub cache_write_5m_per_million: Option<f64>,
    pub cache_write_1h_per_million: Option<f64>,
    /// Whole-call tier multipliers. `None` means the tier is not modelled and
    /// is billed at the standard rate (multiplier 1.0).
    pub batch_multiplier: Option<f64>,
    pub fast_multiplier: Option<f64>,
}

impl Pricing {
    const fn flat(input: f64, output: f64) -> Self {
        Self {
            input_per_million: input,
            output_per_million: output,
            long_context_threshold: None,
            long_input_per_million: input,
            long_output_per_million: output,
            cached_input_per_million: None,
            cache_write_5m_per_million: None,
            cache_write_1h_per_million: None,
            batch_multiplier: None,
            fast_multiplier: None,
        }
    }

    const fn tiered(input: f64, output: f64, threshold: u64, long_in: f64, long_out: f64) -> Self {
        Self {
            input_per_million: input,
            output_per_million: output,
            long_context_threshold: Some(threshold),
            long_input_per_million: long_in,
            long_output_per_million: long_out,
            cached_input_per_million: None,
            cache_write_5m_per_million: None,
            cache_write_1h_per_million: None,
            batch_multiplier: None,
            fast_multiplier: None,
        }
    }

    /// Every field spelled out. Used by the generated pricing table
    /// (`src/pricing_generated.rs`), where the sync tool knows each model's
    /// exact cache and batch rates from LiteLLM's data.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub const fn full(
        input_per_million: f64,
        output_per_million: f64,
        long_context_threshold: Option<u64>,
        long_input_per_million: f64,
        long_output_per_million: f64,
        cached_input_per_million: Option<f64>,
        cache_write_5m_per_million: Option<f64>,
        cache_write_1h_per_million: Option<f64>,
        batch_multiplier: Option<f64>,
        fast_multiplier: Option<f64>,
    ) -> Self {
        Self {
            input_per_million,
            output_per_million,
            long_context_threshold,
            long_input_per_million,
            long_output_per_million,
            cached_input_per_million,
            cache_write_5m_per_million,
            cache_write_1h_per_million,
            batch_multiplier,
            fast_multiplier,
        }
    }

    /// Fill in the tier rates that aren't hand-entered, from provider-standard
    /// ratios off the base input rate: cache read is 10% of input for both
    /// providers; Anthropic adds a 5-minute cache write at 1.25× and a 1-hour
    /// write at 2×; batch is 50% off for both; fast is 1.75× (OpenAI) or 2×
    /// (Anthropic). Later Phase 0 work replaces these ratios with the exact
    /// per-model rates synced from LiteLLM's table.
    pub fn with_provider_tiers(mut self, provider: &str) -> Self {
        let cache_read = self.input_per_million * 0.10;
        match provider {
            "anthropic" => {
                self.cached_input_per_million.get_or_insert(cache_read);
                self.cache_write_5m_per_million
                    .get_or_insert(self.input_per_million * 1.25);
                self.cache_write_1h_per_million
                    .get_or_insert(self.input_per_million * 2.00);
                self.batch_multiplier.get_or_insert(0.50);
                self.fast_multiplier.get_or_insert(2.00);
            }
            "openai" => {
                // OpenAI caches prompts automatically, so there is no separate
                // cache-write charge; only the cache-read discount applies.
                self.cached_input_per_million.get_or_insert(cache_read);
                self.batch_multiplier.get_or_insert(0.50);
                self.fast_multiplier.get_or_insert(1.75);
            }
            _ => {}
        }
        self
    }

    /// Standard-tier cost of a plain input/output call (no caching).
    pub fn cost(&self, input_tokens: u64, output_tokens: u64) -> f64 {
        self.cost_detailed(
            &Usage {
                input_tokens,
                output_tokens,
                ..Usage::default()
            },
            Tier::Standard,
        )
    }

    /// Cost of a call described by a full token breakdown at a given tier.
    pub fn cost_detailed(&self, u: &Usage, tier: Tier) -> f64 {
        let total_input = u.input_tokens
            + u.cached_input_tokens
            + u.cache_write_5m_tokens
            + u.cache_write_1h_tokens;
        let long = self.long_context_threshold.is_some_and(|t| total_input > t);
        let (in_rate, out_rate) = if long {
            (self.long_input_per_million, self.long_output_per_million)
        } else {
            (self.input_per_million, self.output_per_million)
        };
        // Unknown cache rates fall back to the standard input rate (upper bound).
        let read_rate = self.cached_input_per_million.unwrap_or(in_rate);
        let write_5m_rate = self.cache_write_5m_per_million.unwrap_or(in_rate);
        let write_1h_rate = self.cache_write_1h_per_million.unwrap_or(in_rate);
        let raw = u.input_tokens as f64 * in_rate
            + u.cached_input_tokens as f64 * read_rate
            + u.cache_write_5m_tokens as f64 * write_5m_rate
            + u.cache_write_1h_tokens as f64 * write_1h_rate
            + u.output_tokens as f64 * out_rate;
        let mult = match tier {
            Tier::Standard => 1.0,
            Tier::Batch => self.batch_multiplier.unwrap_or(1.0),
            Tier::Fast => self.fast_multiplier.unwrap_or(1.0),
        };
        raw * mult / 1_000_000.0
    }
}

pub struct ModelPricing {
    pub provider: &'static str,
    pub model: &'static str,
    pub pricing: Pricing,
    /// Largest completion the model can produce (LiteLLM `max_output_tokens`).
    pub max_output: Option<u64>,
    /// Largest prompt the model accepts (LiteLLM `max_input_tokens`).
    pub context_window: Option<u64>,
}

const fn p(provider: &'static str, model: &'static str, pricing: Pricing) -> ModelPricing {
    ModelPricing {
        provider,
        model,
        pricing,
        max_output: None,
        context_window: None,
    }
}

/// A model's token limits. Either half may be unknown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    pub max_output: Option<u64>,
    pub context_window: Option<u64>,
}

impl Limits {
    fn is_empty(&self) -> bool {
        self.max_output.is_none() && self.context_window.is_none()
    }
}

/// A pricing row loaded at runtime (`Cost.load_refreshed`). It sits below the
/// hand-curated rows on a tie and above the compiled-in generated rows.
#[derive(Clone, Debug)]
pub struct RefreshedRow {
    pub provider: String,
    pub model: String,
    pub pricing: Pricing,
    pub limits: Limits,
}

/// A borrowed view over a row from any static or refreshed tier.
#[derive(Clone, Copy)]
struct RowRef<'a> {
    provider: &'a str,
    model: &'a str,
    pricing: Pricing,
    limits: Limits,
}

impl<'a> RowRef<'a> {
    fn from_static(row: &'a ModelPricing) -> Self {
        Self {
            provider: row.provider,
            model: row.model,
            pricing: row.pricing,
            limits: Limits {
                max_output: row.max_output,
                context_window: row.context_window,
            },
        }
    }

    fn from_refreshed(row: &'a RefreshedRow) -> Self {
        Self {
            provider: &row.provider,
            model: &row.model,
            pricing: row.pricing,
            limits: row.limits,
        }
    }
}

// Pricing last verified 2026-10-25 from https://developers.openai.com/api/docs/pricing
// (standard tier, short-context rates) and https://docs.claude.com/en/docs/about-claude/pricing.
// Open an issue if anything here is outdated. Entries are matched by longest
// prefix on a `-`, `@` or `:` boundary, so dated snapshots resolve to their
// family (`gpt-4o-2024-08-06` -> `gpt-4o`) unless they have their own row.
// Prompt-caching discounts and batch/flex tiers are not modelled: recorded
// cost is an upper bound for those requests.
pub static PRICING: &[ModelPricing] = &[
    // --- OpenAI -----------------------------------------------------------
    p("openai", "gpt-6-astra", Pricing::flat(10.00, 50.00)),
    p("openai", "gpt-6.1-sol", Pricing::flat(2.00, 10.00)),
    p("openai", "gpt-6-sol", Pricing::flat(2.00, 10.00)),
    p("openai", "gpt-6-luna", Pricing::flat(0.10, 0.50)),
    p("openai", "gpt-5.6-sol", Pricing::flat(4.00, 20.00)),
    p("openai", "gpt-5.6-terra", Pricing::flat(2.00, 12.00)),
    p("openai", "gpt-5.6-luna", Pricing::flat(0.20, 1.20)),
    p("openai", "gpt-5.6-cyber", Pricing::flat(12.50, 75.00)),
    p("openai", "gpt-5.5", Pricing::flat(5.00, 30.00)),
    p("openai", "gpt-5.5-pro", Pricing::flat(30.00, 180.00)),
    p("openai", "gpt-5.5-cyber", Pricing::flat(12.50, 75.00)),
    p("openai", "gpt-5.4", Pricing::flat(2.50, 15.00)),
    p("openai", "gpt-5.4-pro", Pricing::flat(30.00, 180.00)),
    p("openai", "gpt-5.4-mini", Pricing::flat(0.75, 4.50)),
    p("openai", "gpt-5.4-nano", Pricing::flat(0.20, 1.25)),
    p("openai", "gpt-5.3-codex", Pricing::flat(1.75, 14.00)),
    p("openai", "gpt-5.2", Pricing::flat(1.75, 14.00)),
    p("openai", "gpt-5.2-pro", Pricing::flat(21.00, 168.00)),
    p("openai", "gpt-5.1", Pricing::flat(1.25, 10.00)),
    p("openai", "gpt-5", Pricing::flat(1.25, 10.00)),
    p("openai", "gpt-5-mini", Pricing::flat(0.25, 2.00)),
    p("openai", "gpt-5-nano", Pricing::flat(0.05, 0.40)),
    p("openai", "gpt-5-pro", Pricing::flat(15.00, 120.00)),
    p("openai", "gpt-5-search-api", Pricing::flat(1.25, 10.00)),
    p("openai", "chat-latest", Pricing::flat(5.00, 30.00)),
    p("openai", "gpt-4.1", Pricing::flat(2.00, 8.00)),
    p("openai", "gpt-4.1-mini", Pricing::flat(0.40, 1.60)),
    p("openai", "gpt-4.1-nano", Pricing::flat(0.10, 0.40)),
    p("openai", "gpt-4o", Pricing::flat(2.50, 10.00)),
    p("openai", "gpt-4o-2024-05-13", Pricing::flat(5.00, 15.00)),
    p("openai", "gpt-4o-mini", Pricing::flat(0.15, 0.60)),
    p("openai", "gpt-4-turbo", Pricing::flat(10.00, 30.00)),
    p("openai", "gpt-4", Pricing::flat(30.00, 60.00)),
    p("openai", "gpt-3.5-turbo", Pricing::flat(0.50, 1.50)),
    p("openai", "o1", Pricing::flat(15.00, 60.00)),
    p("openai", "o1-pro", Pricing::flat(150.00, 600.00)),
    p("openai", "o3", Pricing::flat(2.00, 8.00)),
    p("openai", "o3-pro", Pricing::flat(20.00, 80.00)),
    p("openai", "o3-mini", Pricing::flat(1.10, 4.40)),
    p("openai", "o4-mini", Pricing::flat(1.10, 4.40)),
    // --- Anthropic --------------------------------------------------------
    p("anthropic", "claude-fable-5-1", Pricing::flat(10.00, 50.00)),
    p("anthropic", "claude-fable-5", Pricing::flat(10.00, 50.00)),
    p(
        "anthropic",
        "claude-mythos-5-1",
        Pricing::flat(10.00, 50.00),
    ),
    p("anthropic", "claude-opus-5-5", Pricing::flat(4.00, 20.00)),
    p("anthropic", "claude-opus-5", Pricing::flat(5.00, 25.00)),
    p("anthropic", "claude-opus-4-8", Pricing::flat(5.00, 25.00)),
    p("anthropic", "claude-opus-4-7", Pricing::flat(5.00, 25.00)),
    p("anthropic", "claude-opus-4-6", Pricing::flat(5.00, 25.00)),
    p("anthropic", "claude-opus-4-5", Pricing::flat(5.00, 25.00)),
    p("anthropic", "claude-opus-4-1", Pricing::flat(15.00, 75.00)),
    p("anthropic", "claude-opus-4", Pricing::flat(15.00, 75.00)),
    p("anthropic", "claude-sonnet-5-5", Pricing::flat(2.00, 10.00)),
    p("anthropic", "claude-sonnet-5", Pricing::flat(2.00, 10.00)),
    p("anthropic", "claude-sonnet-4-6", Pricing::flat(3.00, 15.00)),
    p("anthropic", "claude-sonnet-4-5", Pricing::flat(3.00, 15.00)),
    p("anthropic", "claude-sonnet-4", Pricing::flat(3.00, 15.00)),
    p("anthropic", "claude-3-7-sonnet", Pricing::flat(3.00, 15.00)),
    p("anthropic", "claude-3-5-sonnet", Pricing::flat(3.00, 15.00)),
    p(
        "anthropic",
        "claude-haiku-5-5",
        Pricing::tiered(0.10, 0.50, 100_000, 0.50, 2.50),
    ),
    p("anthropic", "claude-haiku-4-5", Pricing::flat(1.00, 5.00)),
    p("anthropic", "claude-3-5-haiku", Pricing::flat(0.80, 4.00)),
    p("anthropic", "claude-3-haiku", Pricing::flat(0.25, 1.25)),
];

/// Reduce provider-specific spellings to the bare model name:
/// `ft:gpt-4o-mini-2024-07-18:org::id` -> `gpt-4o-mini-2024-07-18`,
/// `anthropic.claude-opus-5-5` (Bedrock) -> `claude-opus-5-5`,
/// `openai/gpt-4o` (routers) -> `gpt-4o`.
pub fn canonical_model(model: &str) -> &str {
    let mut m = model.trim();
    if let Some(rest) = m.strip_prefix("ft:") {
        m = rest.split(':').next().unwrap_or(rest);
    }
    if let Some((_, tail)) = m.rsplit_once('/') {
        m = tail;
    }
    for prefix in [
        "anthropic.",
        "us.anthropic.",
        "eu.anthropic.",
        "apac.anthropic.",
        "global.anthropic.",
    ] {
        if let Some(rest) = m.strip_prefix(prefix) {
            m = rest;
        }
    }
    m
}

pub(crate) fn prefix_matches(model: &str, prefix: &str) -> bool {
    match model.strip_prefix(prefix) {
        Some("") => true,
        Some(rest) => rest.starts_with(['-', '@', ':']),
        None => false,
    }
}

/// Best static match across the three non-user tiers. The longest matching
/// prefix wins; on an equal length the hand-curated row beats a refreshed row
/// and a refreshed row beats a compiled-in generated row, so a sync can add
/// breadth without overwriting a row parry maintains more accurately. With
/// `need_limits`, only rows that carry a limit are considered.
fn best_row<'a>(
    m: &str,
    hand: &'a [ModelPricing],
    generated: &'a [ModelPricing],
    refreshed: &'a [RefreshedRow],
    need_limits: bool,
) -> Option<RowRef<'a>> {
    // (prefix length, tier rank, row); rank: hand 3, refreshed 2, generated 1.
    let mut best: Option<(usize, u8, RowRef<'a>)> = None;
    {
        let mut consider = |rank: u8, row: RowRef<'a>| {
            if !prefix_matches(m, row.model) || (need_limits && row.limits.is_empty()) {
                return;
            }
            let key = (row.model.len(), rank);
            if best.as_ref().is_none_or(|(l, r, _)| key >= (*l, *r)) {
                best = Some((key.0, key.1, row));
            }
        };
        for row in generated {
            consider(1, RowRef::from_static(row));
        }
        for row in refreshed {
            consider(2, RowRef::from_refreshed(row));
        }
        for row in hand {
            consider(3, RowRef::from_static(row));
        }
    }
    best.map(|(_, _, row)| row)
}

#[cfg(test)]
pub fn lookup_static(model: &str) -> Option<Pricing> {
    let m = canonical_model(model);
    best_row(m, PRICING, crate::pricing_generated::GENERATED, &[], false)
        .map(|row| row.pricing.with_provider_tiers(row.provider))
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Totals {
    pub requests: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub unpriced_requests: u64,
    pub estimated_requests: u64,
}

impl Totals {
    fn add(&mut self, input: u64, output: u64, cost: Option<f64>, estimated: bool) {
        self.requests += 1;
        self.input_tokens += input;
        self.output_tokens += output;
        match cost {
            Some(c) => self.cost_usd += c,
            None => self.unpriced_requests += 1,
        }
        if estimated {
            self.estimated_requests += 1;
        }
    }
}

/// The memoised answer for one model name.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Resolved {
    pricing: Option<Pricing>,
    limits: Option<Limits>,
}

/// The memo is cleared when it reaches this many models, so a caller that
/// sends endless distinct model names cannot grow it without bound.
const MEMO_CAP: usize = 4096;

#[derive(Default)]
pub struct Ledger {
    /// User tier: prices set by `set_pricing` / `set_pricing_full`.
    overrides: RwLock<HashMap<String, Pricing>>,
    /// User tier: limits set by `set_limits`.
    user_limits: RwLock<HashMap<String, Limits>>,
    /// Refreshed tier: rows loaded at runtime from the upstream table.
    refreshed: RwLock<Vec<RefreshedRow>>,
    /// Per-model resolved price and limits. A synced table has thousands of
    /// rows and lookup is linear, so each model is resolved once. Every
    /// writer holds this lock while it changes a tier and clears the memo, so
    /// a reader can never store an answer computed from the old tiers.
    memo: Mutex<HashMap<String, Resolved>>,
    state: Mutex<(Totals, HashMap<String, Totals>)>,
}

impl Ledger {
    fn resolved(&self, model: &str) -> Resolved {
        let mut memo = self.memo.lock();
        if let Some(hit) = memo.get(model) {
            return *hit;
        }
        let r = self.resolve_in(model, PRICING, crate::pricing_generated::GENERATED);
        if memo.len() >= MEMO_CAP {
            memo.clear();
        }
        memo.insert(model.to_owned(), r);
        r
    }

    /// Resolve without the memo, against explicit static tables. The user
    /// tier and the static tiers compete on prefix length, the user tier
    /// winning ties, so overriding `gpt-4o` does not reprice `gpt-4o-mini`.
    fn resolve_in(
        &self,
        model: &str,
        hand: &[ModelPricing],
        generated: &[ModelPricing],
    ) -> Resolved {
        let m = canonical_model(model);
        let refreshed = self.refreshed.read();

        let static_price = best_row(m, hand, generated, &refreshed, false)
            .map(|r| (r.model.len(), r.pricing.with_provider_tiers(r.provider)));
        let overrides = self.overrides.read();
        let pricing = if let Some(exact) = overrides.get(model) {
            Some(*exact)
        } else {
            let custom = overrides
                .iter()
                .filter(|(k, _)| prefix_matches(m, k))
                .max_by_key(|(k, _)| k.len())
                .map(|(k, v)| (k.len(), *v));
            match (custom, static_price) {
                (Some((cl, c)), Some((sl, _))) if cl >= sl => Some(c),
                (Some(_), Some((_, s))) => Some(s),
                (Some((_, c)), None) => Some(c),
                (None, s) => s.map(|(_, p)| p),
            }
        };

        // Limits match on their own, among rows that carry a limit, so a
        // model whose price row has no limits still finds its family's.
        let static_limits =
            best_row(m, hand, generated, &refreshed, true).map(|r| (r.model.len(), r.limits));
        let user_limits = self.user_limits.read();
        let limits = if let Some(exact) = user_limits.get(model) {
            Some(*exact)
        } else {
            let custom = user_limits
                .iter()
                .filter(|(k, _)| prefix_matches(m, k))
                .max_by_key(|(k, _)| k.len())
                .map(|(k, v)| (k.len(), *v));
            match (custom, static_limits) {
                (Some((cl, c)), Some((sl, _))) if cl >= sl => Some(c),
                (Some(_), Some((_, s))) => Some(s),
                (Some((_, c)), None) => Some(c),
                (None, s) => s.map(|(_, l)| l),
            }
        };
        Resolved { pricing, limits }
    }

    pub fn pricing(&self, model: &str) -> Option<Pricing> {
        self.resolved(model).pricing
    }

    /// `(max_output_tokens, context_window)` for a model, or None.
    pub fn limits(&self, model: &str) -> Option<Limits> {
        self.resolved(model).limits
    }

    pub fn set_pricing(&self, model: &str, pricing: Pricing) {
        let mut memo = self.memo.lock();
        self.overrides.write().insert(model.to_owned(), pricing);
        memo.clear();
    }

    /// Set a user-tier limit row. Both halves `None` removes the row.
    pub fn set_limits(&self, model: &str, limits: Limits) {
        let mut memo = self.memo.lock();
        {
            let mut rows = self.user_limits.write();
            if limits.is_empty() {
                rows.remove(model);
            } else {
                rows.insert(model.to_owned(), limits);
            }
        }
        memo.clear();
    }

    /// Replace the refreshed tier. Returns the number of rows loaded.
    pub fn load_refreshed(&self, rows: Vec<RefreshedRow>) -> usize {
        let n = rows.len();
        let mut memo = self.memo.lock();
        *self.refreshed.write() = rows;
        memo.clear();
        n
    }

    pub fn compute(&self, model: &str, input: u64, output: u64) -> Option<f64> {
        self.pricing(model).map(|p| p.cost(input, output))
    }

    pub fn compute_tiered(&self, model: &str, usage: &Usage, tier: Tier) -> Option<f64> {
        self.pricing(model).map(|p| p.cost_detailed(usage, tier))
    }

    /// Record one completed request with a full token breakdown and tier.
    /// Cache tokens are folded into the input-token totals for accounting, but
    /// billed at their own tier rates. Returns the cost charged (None if the
    /// model is not in the pricing table).
    pub fn record_tiered(
        &self,
        provider: &str,
        model: &str,
        usage: &Usage,
        tier: Tier,
        estimated: bool,
    ) -> Option<f64> {
        let cost = self.compute_tiered(model, usage, tier);
        let total_in = usage.input_tokens
            + usage.cached_input_tokens
            + usage.cache_write_5m_tokens
            + usage.cache_write_1h_tokens;
        let mut state = self.state.lock();
        state.0.add(total_in, usage.output_tokens, cost, estimated);
        state
            .1
            .entry(format!("{provider}:{model}"))
            .or_default()
            .add(total_in, usage.output_tokens, cost, estimated);
        cost
    }

    /// Record one completed request. Returns the cost charged (None if the
    /// model is not in the pricing table).
    pub fn record(
        &self,
        provider: &str,
        model: &str,
        input: u64,
        output: u64,
        estimated: bool,
    ) -> Option<f64> {
        let cost = self.compute(model, input, output);
        let mut state = self.state.lock();
        state.0.add(input, output, cost, estimated);
        state
            .1
            .entry(format!("{provider}:{model}"))
            .or_default()
            .add(input, output, cost, estimated);
        cost
    }

    pub fn totals(&self) -> Totals {
        self.state.lock().0.clone()
    }

    pub fn per_model(&self) -> Vec<(String, Totals)> {
        let state = self.state.lock();
        let mut rows: Vec<_> = state
            .1
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        rows.sort_by(|a, b| {
            b.1.cost_usd
                .total_cmp(&a.1.cost_usd)
                .then_with(|| a.0.cmp(&b.0))
        });
        rows
    }

    pub fn reset(&self) {
        *self.state.lock() = Default::default();
    }
}

fn totals_dict<'py>(py: Python<'py>, t: &Totals) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("requests", t.requests)?;
    d.set_item("input_tokens", t.input_tokens)?;
    d.set_item("output_tokens", t.output_tokens)?;
    d.set_item("cost_usd", t.cost_usd)?;
    d.set_item("unpriced_requests", t.unpriced_requests)?;
    d.set_item("estimated_requests", t.estimated_requests)?;
    Ok(d)
}

fn row_err(key: &str, what: &str) -> PyErr {
    PyValueError::new_err(format!("refreshed pricing row: {key} {what}"))
}

fn row_str(d: &Bound<'_, PyDict>, key: &str) -> PyResult<String> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => v.extract().map_err(|_| row_err(key, "must be a string")),
        _ => Err(row_err(key, "is required")),
    }
}

fn row_f64(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<f64>> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => {
            let x: f64 = v.extract().map_err(|_| row_err(key, "must be a number"))?;
            if x.is_finite() && x >= 0.0 {
                Ok(Some(x))
            } else {
                Err(row_err(key, "must be finite and non-negative"))
            }
        }
        _ => Ok(None),
    }
}

fn row_u64(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<u64>> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => v
            .extract()
            .map(Some)
            .map_err(|_| row_err(key, "must be a non-negative integer")),
        _ => Ok(None),
    }
}

/// One `map_entry`-shaped dict -> a refreshed row. `input` and `output` are
/// required; `long_input` and `long_output` default to them.
fn parse_refreshed(d: &Bound<'_, PyDict>) -> PyResult<RefreshedRow> {
    let input = row_f64(d, "input")?.ok_or_else(|| row_err("input", "is required"))?;
    let output = row_f64(d, "output")?.ok_or_else(|| row_err("output", "is required"))?;
    let pricing = Pricing::full(
        input,
        output,
        row_u64(d, "long_threshold")?,
        row_f64(d, "long_input")?.unwrap_or(input),
        row_f64(d, "long_output")?.unwrap_or(output),
        row_f64(d, "cached_input")?,
        row_f64(d, "cache_write_5m")?,
        row_f64(d, "cache_write_1h")?,
        row_f64(d, "batch")?,
        row_f64(d, "fast")?,
    );
    Ok(RefreshedRow {
        provider: row_str(d, "provider")?,
        model: row_str(d, "model")?,
        pricing,
        limits: Limits {
            max_output: row_u64(d, "max_output")?,
            context_window: row_u64(d, "context_window")?,
        },
    })
}

/// Pricing lookup plus a running spend ledger.
///
/// >>> cost = Cost()
/// >>> cost.compute("gpt-4o", input_tokens=1_000_000, output_tokens=0)
/// 2.5
#[pyclass(name = "Cost", module = "parry._parry_native", frozen)]
#[derive(Default)]
pub struct PyCost {
    inner: Ledger,
}

#[pymethods]
impl PyCost {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// `(input_per_million, output_per_million)` for a model, or None.
    fn price(&self, model: &str) -> Option<(f64, f64)> {
        self.inner
            .pricing(model)
            .map(|p| (p.input_per_million, p.output_per_million))
    }

    /// Per-tier rates for a model, or None if the model is unknown. Keys:
    /// `cached_input_per_million`, `cache_write_5m_per_million`,
    /// `cache_write_1h_per_million`, `batch_multiplier`, `fast_multiplier`
    /// (each may itself be None when the tier is not modelled).
    fn tier_rates<'py>(
        &self,
        py: Python<'py>,
        model: &str,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(p) = self.inner.pricing(model) else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("cached_input_per_million", p.cached_input_per_million)?;
        d.set_item("cache_write_5m_per_million", p.cache_write_5m_per_million)?;
        d.set_item("cache_write_1h_per_million", p.cache_write_1h_per_million)?;
        d.set_item("batch_multiplier", p.batch_multiplier)?;
        d.set_item("fast_multiplier", p.fast_multiplier)?;
        Ok(Some(d))
    }

    /// Cost in USD of a call, or None if the model is unknown.
    #[pyo3(signature = (model, input_tokens, output_tokens = 0))]
    fn compute(&self, model: &str, input_tokens: u64, output_tokens: u64) -> Option<f64> {
        self.inner.compute(model, input_tokens, output_tokens)
    }

    /// Cost in USD of a call with a full token breakdown and pricing tier, or
    /// None if the model is unknown. `tier` is "standard", "batch" or "fast".
    #[pyo3(signature = (
        model,
        input_tokens,
        output_tokens = 0,
        *,
        cached_input_tokens = 0,
        cache_write_5m_tokens = 0,
        cache_write_1h_tokens = 0,
        tier = "standard",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compute_tiered(
        &self,
        model: &str,
        input_tokens: u64,
        output_tokens: u64,
        cached_input_tokens: u64,
        cache_write_5m_tokens: u64,
        cache_write_1h_tokens: u64,
        tier: &str,
    ) -> PyResult<Option<f64>> {
        let tier = Tier::parse(tier)
            .ok_or_else(|| PyValueError::new_err("tier must be 'standard', 'batch' or 'fast'"))?;
        let usage = Usage {
            input_tokens,
            output_tokens,
            cached_input_tokens,
            cache_write_5m_tokens,
            cache_write_1h_tokens,
        };
        Ok(self.inner.compute_tiered(model, &usage, tier))
    }

    /// Override or add pricing for a model (exact name or family prefix).
    #[pyo3(signature = (model, input_per_million, output_per_million))]
    fn set_pricing(
        &self,
        model: &str,
        input_per_million: f64,
        output_per_million: f64,
    ) -> PyResult<()> {
        if !(input_per_million.is_finite() && output_per_million.is_finite())
            || input_per_million < 0.0
            || output_per_million < 0.0
        {
            return Err(PyValueError::new_err(
                "prices must be finite and non-negative",
            ));
        }
        self.inner
            .set_pricing(model, Pricing::flat(input_per_million, output_per_million));
        Ok(())
    }

    /// Override or add pricing with every tier spelled out (user tier, the
    /// same tier as `set_pricing`). `long_input_per_million` and
    /// `long_output_per_million` default to the base rates. With `provider`,
    /// tier rates left unset are filled from that provider's standard ratios
    /// ("openai" or "anthropic"); without it they stay unmodelled and bill at
    /// the standard input rate.
    #[pyo3(signature = (
        model,
        input_per_million,
        output_per_million,
        *,
        long_context_threshold = None,
        long_input_per_million = None,
        long_output_per_million = None,
        cached_input_per_million = None,
        cache_write_5m_per_million = None,
        cache_write_1h_per_million = None,
        batch_multiplier = None,
        fast_multiplier = None,
        provider = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn set_pricing_full(
        &self,
        model: &str,
        input_per_million: f64,
        output_per_million: f64,
        long_context_threshold: Option<u64>,
        long_input_per_million: Option<f64>,
        long_output_per_million: Option<f64>,
        cached_input_per_million: Option<f64>,
        cache_write_5m_per_million: Option<f64>,
        cache_write_1h_per_million: Option<f64>,
        batch_multiplier: Option<f64>,
        fast_multiplier: Option<f64>,
        provider: Option<&str>,
    ) -> PyResult<()> {
        let all = [
            Some(input_per_million),
            Some(output_per_million),
            long_input_per_million,
            long_output_per_million,
            cached_input_per_million,
            cache_write_5m_per_million,
            cache_write_1h_per_million,
            batch_multiplier,
            fast_multiplier,
        ];
        if all.iter().flatten().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(PyValueError::new_err(
                "prices and multipliers must be finite and non-negative",
            ));
        }
        let mut pricing = Pricing::full(
            input_per_million,
            output_per_million,
            long_context_threshold,
            long_input_per_million.unwrap_or(input_per_million),
            long_output_per_million.unwrap_or(output_per_million),
            cached_input_per_million,
            cache_write_5m_per_million,
            cache_write_1h_per_million,
            batch_multiplier,
            fast_multiplier,
        );
        if let Some(provider) = provider {
            pricing = pricing.with_provider_tiers(provider);
        }
        self.inner.set_pricing(model, pricing);
        Ok(())
    }

    /// Set a model's token limits (user tier). Passing neither removes the
    /// override.
    #[pyo3(signature = (model, max_output_tokens = None, context_window = None))]
    fn set_limits(
        &self,
        model: &str,
        max_output_tokens: Option<u64>,
        context_window: Option<u64>,
    ) -> PyResult<()> {
        if max_output_tokens == Some(0) || context_window == Some(0) {
            return Err(PyValueError::new_err("limits must be positive"));
        }
        self.inner.set_limits(
            model,
            Limits {
                max_output: max_output_tokens,
                context_window,
            },
        );
        Ok(())
    }

    /// `(max_output_tokens, context_window)` for a model, or None when no row
    /// that matches it carries a limit. Either half may be None.
    fn limits(&self, model: &str) -> Option<(Option<u64>, Option<u64>)> {
        self.inner
            .limits(model)
            .map(|l| (l.max_output, l.context_window))
    }

    /// Replace the refreshed pricing tier with `rows` (dicts shaped like the
    /// output of `parry._pricing.map_entry`) and return the row count. The
    /// swap is all or nothing: a malformed row raises and changes nothing.
    fn load_refreshed(&self, rows: Vec<Bound<'_, PyDict>>) -> PyResult<usize> {
        let mut parsed = Vec::with_capacity(rows.len());
        for row in &rows {
            parsed.push(parse_refreshed(row)?);
        }
        Ok(self.inner.load_refreshed(parsed))
    }

    /// Record a completed call with a full token breakdown and pricing tier.
    /// Returns the cost charged (None if the model is unpriced).
    #[pyo3(signature = (
        provider,
        model,
        input_tokens,
        output_tokens,
        cached_input_tokens = 0,
        cache_write_5m_tokens = 0,
        cache_write_1h_tokens = 0,
        tier = "standard",
        estimated = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn record_tiered(
        &self,
        provider: &str,
        model: &str,
        input_tokens: u64,
        output_tokens: u64,
        cached_input_tokens: u64,
        cache_write_5m_tokens: u64,
        cache_write_1h_tokens: u64,
        tier: &str,
        estimated: bool,
    ) -> PyResult<Option<f64>> {
        let tier = Tier::parse(tier)
            .ok_or_else(|| PyValueError::new_err("tier must be 'standard', 'batch' or 'fast'"))?;
        let usage = Usage {
            input_tokens,
            output_tokens,
            cached_input_tokens,
            cache_write_5m_tokens,
            cache_write_1h_tokens,
        };
        Ok(self
            .inner
            .record_tiered(provider, model, &usage, tier, estimated))
    }

    /// Record a completed call and return the cost charged (None if unpriced).
    #[pyo3(signature = (provider, model, input_tokens, output_tokens, estimated = false))]
    fn record(
        &self,
        provider: &str,
        model: &str,
        input_tokens: u64,
        output_tokens: u64,
        estimated: bool,
    ) -> Option<f64> {
        self.inner
            .record(provider, model, input_tokens, output_tokens, estimated)
    }

    #[getter]
    fn total_cost_usd(&self) -> f64 {
        self.inner.totals().cost_usd
    }

    /// Session totals as a dict.
    fn totals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        totals_dict(py, &self.inner.totals())
    }

    /// Per `provider:model` totals, most expensive first.
    fn by_model<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, t) in self.inner.per_model() {
            d.set_item(k, totals_dict(py, &t)?)?;
        }
        Ok(d)
    }

    fn reset(&self) {
        self.inner.reset();
    }

    /// The built-in pricing table as a list of dicts.
    #[staticmethod]
    fn pricing_table<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for row in PRICING.iter().chain(crate::pricing_generated::GENERATED) {
            let pricing = row.pricing.with_provider_tiers(row.provider);
            let d = PyDict::new(py);
            d.set_item("provider", row.provider)?;
            d.set_item("model", row.model)?;
            d.set_item("input_per_million", pricing.input_per_million)?;
            d.set_item("output_per_million", pricing.output_per_million)?;
            d.set_item("long_context_threshold", pricing.long_context_threshold)?;
            d.set_item("cached_input_per_million", pricing.cached_input_per_million)?;
            d.set_item(
                "cache_write_5m_per_million",
                pricing.cache_write_5m_per_million,
            )?;
            d.set_item(
                "cache_write_1h_per_million",
                pricing.cache_write_1h_per_million,
            )?;
            d.set_item("batch_multiplier", pricing.batch_multiplier)?;
            d.set_item("fast_multiplier", pricing.fast_multiplier)?;
            d.set_item("max_output_tokens", row.max_output)?;
            d.set_item("context_window", row.context_window)?;
            list.append(d)?;
        }
        Ok(list)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn longest_prefix_wins() {
        assert_eq!(lookup_static("gpt-4o").unwrap().input_per_million, 2.50);
        assert_eq!(
            lookup_static("gpt-4o-mini").unwrap().input_per_million,
            0.15
        );
        assert_eq!(
            lookup_static("gpt-4o-2024-08-06")
                .unwrap()
                .input_per_million,
            2.50
        );
        assert_eq!(
            lookup_static("gpt-4o-2024-05-13")
                .unwrap()
                .input_per_million,
            5.00
        );
        assert_eq!(
            lookup_static("gpt-4o-mini-2024-07-18")
                .unwrap()
                .input_per_million,
            0.15
        );
        assert_eq!(
            lookup_static("gpt-4.1-mini").unwrap().input_per_million,
            0.40
        );
        assert_eq!(lookup_static("o3-mini").unwrap().input_per_million, 1.10);
        assert_eq!(
            lookup_static("claude-opus-4-1-20250805")
                .unwrap()
                .input_per_million,
            15.0
        );
    }

    #[test]
    fn prefix_requires_boundary() {
        // "gpt-4" must not swallow "gpt-4.1" or "gpt-4o"; "o1" must not match "o10".
        assert_eq!(lookup_static("gpt-4.1").unwrap().input_per_million, 2.00);
        assert!(lookup_static("o10").is_none());
        assert!(lookup_static("my-model").is_none());
    }

    #[test]
    fn provider_spellings_resolve() {
        assert_eq!(
            canonical_model("ft:gpt-4o-mini-2024-07-18:acme::abc"),
            "gpt-4o-mini-2024-07-18"
        );
        assert_eq!(
            canonical_model("anthropic.claude-opus-5-5"),
            "claude-opus-5-5"
        );
        assert_eq!(
            canonical_model("us.anthropic.claude-sonnet-4-5"),
            "claude-sonnet-4-5"
        );
        assert_eq!(canonical_model("openai/gpt-4o"), "gpt-4o");
        assert!(lookup_static("ft:gpt-4o-mini-2024-07-18:acme::abc").is_some());
    }

    #[test]
    fn computes_cost() {
        let l = Ledger::default();
        // 1000 in, 500 out on gpt-4o: 1000*2.5/1e6 + 500*10/1e6
        assert!(close(l.compute("gpt-4o", 1000, 500).unwrap(), 0.0075));
        assert!(l.compute("unknown-model", 1, 1).is_none());
    }

    #[test]
    fn tiered_pricing() {
        let haiku = lookup_static("claude-haiku-5-5").unwrap();
        assert!(close(haiku.cost(100_000, 0), 0.01));
        assert!(close(haiku.cost(100_001, 0), 100_001.0 * 0.5 / 1e6));
    }

    #[test]
    fn ledger_accumulates() {
        let l = Ledger::default();
        for _ in 0..5 {
            l.record("openai", "gpt-4o-mini", 1000, 200, false);
        }
        l.record("x", "mystery", 10, 10, true);
        let t = l.totals();
        assert_eq!(t.requests, 6);
        assert_eq!(t.unpriced_requests, 1);
        assert_eq!(t.estimated_requests, 1);
        assert!(close(
            t.cost_usd,
            5.0 * (1000.0 * 0.15 + 200.0 * 0.60) / 1e6
        ));
        assert_eq!(l.per_model()[0].0, "openai:gpt-4o-mini");
    }

    #[test]
    fn generated_rows_merge_with_hand_rows() {
        let hand = [p("openai", "gpt-4o", Pricing::flat(2.50, 10.00))];
        let generated = [
            // Same model as a hand row: hand must win the tie.
            p("openai", "gpt-4o", Pricing::flat(99.0, 99.0)),
            // A model parry doesn't hand-maintain: filled from the sync.
            p("google", "gemini-3-pro", Pricing::flat(2.00, 12.00)),
            // Longer prefix than any hand row: the sync row wins.
            p("openai", "gpt-4o-audio", Pricing::flat(40.0, 80.0)),
        ];
        // Hand wins the tie on gpt-4o.
        assert_eq!(
            best_row("gpt-4o", &hand, &generated, &[], false)
                .unwrap()
                .pricing
                .input_per_million,
            2.50
        );
        // Gap filled from the generated table.
        assert_eq!(
            best_row("gemini-3-pro", &hand, &generated, &[], false)
                .unwrap()
                .pricing
                .input_per_million,
            2.00
        );
        // Longer generated prefix beats the shorter hand prefix.
        assert_eq!(
            best_row("gpt-4o-audio-preview", &hand, &generated, &[], false)
                .unwrap()
                .pricing
                .input_per_million,
            40.0
        );
        // No match anywhere.
        assert!(best_row("no-such-model", &hand, &generated, &[], false).is_none());
    }

    #[test]
    fn provider_tiers_preserve_explicit_synced_rates() {
        // A synced row carries exact LiteLLM rates; enrichment must not clobber
        // them. 0.99 is deliberately not the derived 0.10x input, to prove it.
        let pr = Pricing::full(
            3.0,
            15.0,
            None,
            3.0,
            15.0,
            Some(0.99),
            None,
            None,
            Some(0.40),
            None,
        );
        let enriched = pr.with_provider_tiers("anthropic");
        assert_eq!(enriched.cached_input_per_million, Some(0.99)); // explicit kept
        assert_eq!(enriched.batch_multiplier, Some(0.40)); // explicit kept (not 0.50)
        assert_eq!(enriched.cache_write_5m_per_million, Some(3.0 * 1.25)); // gap filled
        assert_eq!(enriched.fast_multiplier, Some(2.0)); // gap filled
    }

    #[test]
    fn provider_tiers_are_derived() {
        let oa = lookup_static("gpt-4o").unwrap();
        assert_eq!(oa.cached_input_per_million, Some(0.25)); // 2.50 * 0.10
        assert_eq!(oa.batch_multiplier, Some(0.50));
        assert_eq!(oa.fast_multiplier, Some(1.75));
        assert_eq!(oa.cache_write_5m_per_million, None); // OpenAI: auto-cached

        let an = lookup_static("claude-sonnet-5-5").unwrap();
        assert_eq!(an.cached_input_per_million, Some(0.20)); // 2.00 * 0.10
        assert_eq!(an.cache_write_5m_per_million, Some(2.50)); // 2.00 * 1.25
        assert_eq!(an.cache_write_1h_per_million, Some(4.00)); // 2.00 * 2.00
        assert_eq!(an.fast_multiplier, Some(2.00));
    }

    #[test]
    fn plain_cost_unchanged_by_tier_fields() {
        let p = lookup_static("gpt-4o").unwrap();
        assert!(close(
            p.cost(1000, 500),
            (1000.0 * 2.5 + 500.0 * 10.0) / 1e6
        ));
    }

    #[test]
    fn batch_tier_halves_cost_and_fast_raises_it() {
        let l = Ledger::default();
        let std = l.compute("gpt-4o", 1000, 500).unwrap();
        let u = Usage {
            input_tokens: 1000,
            output_tokens: 500,
            ..Usage::default()
        };
        assert!(close(
            l.compute_tiered("gpt-4o", &u, Tier::Batch).unwrap(),
            std * 0.50
        ));
        assert!(close(
            l.compute_tiered("gpt-4o", &u, Tier::Fast).unwrap(),
            std * 1.75
        ));
    }

    #[test]
    fn cache_read_is_cheaper_than_standard_input() {
        let l = Ledger::default();
        let cached = Usage {
            cached_input_tokens: 1000,
            ..Usage::default()
        };
        let standard = Usage {
            input_tokens: 1000,
            ..Usage::default()
        };
        let c = l
            .compute_tiered("claude-sonnet-5-5", &cached, Tier::Standard)
            .unwrap();
        let s = l
            .compute_tiered("claude-sonnet-5-5", &standard, Tier::Standard)
            .unwrap();
        assert!(close(c, s * 0.10));
    }

    #[test]
    fn unknown_tier_rates_fall_back_to_standard_rate() {
        // A custom override carries no tier rates, so cached tokens bill at the
        // standard input rate and batch is a no-op (never silently free).
        let l = Ledger::default();
        l.set_pricing("my-model", Pricing::flat(3.0, 6.0));
        let cached = Usage {
            cached_input_tokens: 1_000_000,
            ..Usage::default()
        };
        assert!(close(
            l.compute_tiered("my-model", &cached, Tier::Standard)
                .unwrap(),
            3.0
        ));
        let io = Usage {
            input_tokens: 1_000_000,
            ..Usage::default()
        };
        assert!(close(
            l.compute_tiered("my-model", &io, Tier::Batch).unwrap(),
            3.0
        ));
    }

    #[test]
    fn record_tiered_bills_cache_and_folds_token_totals() {
        let l = Ledger::default();
        // 1000 standard + 500 cache-read input, 200 output on claude-sonnet-5-5.
        let u = Usage {
            input_tokens: 1000,
            output_tokens: 200,
            cached_input_tokens: 500,
            ..Usage::default()
        };
        let cost = l
            .record_tiered("anthropic", "claude-sonnet-5-5", &u, Tier::Standard, false)
            .unwrap();
        let expected = (1000.0 * 2.00 + 500.0 * 0.20 + 200.0 * 10.00) / 1e6;
        assert!(close(cost, expected));
        let t = l.totals();
        assert_eq!(t.input_tokens, 1500); // cache tokens fold into the input total
        assert_eq!(t.output_tokens, 200);
        assert_eq!(t.requests, 1);
    }

    #[test]
    fn overrides_take_precedence() {
        let l = Ledger::default();
        l.set_pricing("gpt-4o", Pricing::flat(1.0, 1.0));
        l.set_pricing("my-finetune", Pricing::flat(7.0, 7.0));
        assert!(close(
            l.compute("gpt-4o-2024-08-06", 1_000_000, 0).unwrap(),
            1.0
        ));
        assert!(close(l.compute("my-finetune", 1_000_000, 0).unwrap(), 7.0));
        // Unrelated models still use the table.
        assert!(close(l.compute("gpt-4o-mini", 1_000_000, 0).unwrap(), 0.15));
    }

    fn with_limits(mut row: ModelPricing, max_output: u64, context_window: u64) -> ModelPricing {
        row.max_output = Some(max_output);
        row.context_window = Some(context_window);
        row
    }

    fn refreshed(model: &str, input: f64, output: f64, limits: Limits) -> RefreshedRow {
        RefreshedRow {
            provider: "test".to_owned(),
            model: model.to_owned(),
            pricing: Pricing::flat(input, output),
            limits,
        }
    }

    #[test]
    fn limits_come_from_longest_row_with_limits() {
        let hand = [p("openai", "gpt-4o-mini", Pricing::flat(0.15, 0.60))];
        let generated = [
            with_limits(
                p("openai", "gpt-4o", Pricing::flat(2.5, 10.0)),
                16384,
                128_000,
            ),
            with_limits(
                p("openai", "gpt-4o-audio", Pricing::flat(40.0, 80.0)),
                1000,
                2000,
            ),
        ];
        let l = Ledger::default();
        // The hand row has the longer price match but no limits, so the limits
        // come from the longest row that carries any.
        let r = l.resolve_in("gpt-4o-mini-2024-07-18", &hand, &generated);
        assert_eq!(r.pricing.unwrap().input_per_million, 0.15);
        assert_eq!(
            r.limits,
            Some(Limits {
                max_output: Some(16384),
                context_window: Some(128_000)
            })
        );
        let r = l.resolve_in("gpt-4o-audio-preview", &hand, &generated);
        assert_eq!(r.limits.unwrap().max_output, Some(1000));
        assert!(l.resolve_in("no-such", &hand, &generated).limits.is_none());
        // Real tables: a hand-only model has no limits.
        assert!(l.limits("my-unknown-model").is_none());
    }

    #[test]
    fn refreshed_rows_lose_ties_to_hand_rows() {
        let l = Ledger::default();
        let n = l.load_refreshed(vec![
            refreshed("gpt-4o", 99.0, 99.0, Limits::default()),
            refreshed("zz-model", 1.0, 2.0, Limits::default()),
        ]);
        assert_eq!(n, 2);
        // Equal length: the hand row wins.
        assert_eq!(l.pricing("gpt-4o").unwrap().input_per_million, 2.50);
        // A gap is filled.
        assert_eq!(l.pricing("zz-model").unwrap().input_per_million, 1.0);

        // Against explicit tables: refreshed beats generated on a tie, and a
        // longer refreshed prefix beats a shorter hand prefix.
        let hand = [p("openai", "gpt-4o", Pricing::flat(2.5, 10.0))];
        let generated = [p("x", "gen-model", Pricing::flat(1.0, 1.0))];
        let l = Ledger::default();
        l.load_refreshed(vec![
            refreshed("gen-model", 2.0, 2.0, Limits::default()),
            refreshed("gpt-4o-audio", 40.0, 80.0, Limits::default()),
        ]);
        let price = |m: &str| l.resolve_in(m, &hand, &generated).pricing.unwrap();
        assert_eq!(price("gen-model").input_per_million, 2.0);
        assert_eq!(price("gpt-4o-audio-x").input_per_million, 40.0);
        assert_eq!(price("gpt-4o").input_per_million, 2.5);
    }

    #[test]
    fn user_limits_override_table() {
        let l = Ledger::default();
        l.load_refreshed(vec![refreshed(
            "zz-model",
            1.0,
            1.0,
            Limits {
                max_output: Some(10),
                context_window: Some(20),
            },
        )]);
        assert_eq!(l.limits("zz-model-1").unwrap().max_output, Some(10));
        // A user row of the same length wins the tie.
        l.set_limits(
            "zz-model",
            Limits {
                max_output: Some(5),
                context_window: None,
            },
        );
        let got = l.limits("zz-model-1").unwrap();
        assert_eq!((got.max_output, got.context_window), (Some(5), None));
        // A shorter user row loses to a longer table row.
        l.set_limits(
            "zz",
            Limits {
                max_output: Some(1),
                context_window: Some(1),
            },
        );
        assert_eq!(l.limits("zz-other").unwrap().max_output, Some(1));
        assert_eq!(l.limits("zz-model-1").unwrap().max_output, Some(5));
        // Clearing a user row falls back to the table.
        l.set_limits("zz-model", Limits::default());
        assert_eq!(l.limits("zz-model-1").unwrap().max_output, Some(10));
    }

    #[test]
    fn memo_is_cleared_on_override() {
        let l = Ledger::default();
        assert_eq!(l.pricing("gpt-4o").unwrap().input_per_million, 2.50);
        assert!(l.limits("zz-model").is_none());
        assert_eq!(l.memo.lock().len(), 2);

        l.set_pricing("gpt-4o", Pricing::flat(1.0, 1.0));
        assert!(l.memo.lock().is_empty());
        assert_eq!(l.pricing("gpt-4o").unwrap().input_per_million, 1.0);

        l.set_limits(
            "zz-model",
            Limits {
                max_output: Some(7),
                context_window: None,
            },
        );
        assert!(l.memo.lock().is_empty());
        assert_eq!(l.limits("zz-model").unwrap().max_output, Some(7));

        assert_eq!(l.pricing("zz-model"), None);
        l.load_refreshed(vec![refreshed("zz-model", 3.0, 3.0, Limits::default())]);
        assert!(l.memo.lock().is_empty());
        assert_eq!(l.pricing("zz-model").unwrap().input_per_million, 3.0);
    }

    #[test]
    fn memo_is_bounded() {
        let l = Ledger::default();
        for i in 0..(MEMO_CAP + 10) {
            l.pricing(&format!("model-{i}"));
        }
        assert!(l.memo.lock().len() <= MEMO_CAP);
    }
}
